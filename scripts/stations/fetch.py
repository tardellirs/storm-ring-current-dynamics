"""Download single-station SuperMAG magnetometer data for the station test, as 5-min means.

The SuperMAG data API (https://supermag.jhuapl.edu/services/data-api.php) serves one station per request and
needs a free registered SuperMAG user name ('logon', no password). Give it with --logon or the environment
variable SUPERMAG_USER; it is never printed, logged or written to disk, and errors are reported without the URL.

Subcommands, in the order of the pipeline:
  inventory   stations with data on the 1st of each month, 1996-2026            -> meta/inventory.parquet
  geometry    one hour per station-year (first inventory date of the year) with magnetic local time and
              coordinates, baseline=none: geographic latitude and longitude, magnetic latitude, MLT - UT
              offset, inclination and dip latitude of the main field                -> meta/geometry.parquet
  download    the station-years of meta/selected.parquet (select_stations.py) with |magnetic latitude| <=
              --maxlat, only the days of meta/plan_days.parquet (plan.py): event days for the default
              baseline, event and quiet days for the yearly baseline. N, E, Z in the local magnetic (NEZ)
              frame, 5-min means with at least 3 valid minutes, float32 -> <baseline>/<IAGA>_<YYYY>.parquet.
              Resumable (existing files are skipped). The JSON responses are parsed in memory only.

Files go to data/supermag_stations/. Use SuperMAG data under its rules of the road and acknowledge it
(https://supermag.jhuapl.edu/info/?page=rulesoftheroad); the downloaded data are not redistributed.

Usage:
  export SUPERMAG_USER=<your SuperMAG user name>
  uv run python scripts/stations/fetch.py inventory
  uv run python scripts/stations/fetch.py geometry
  uv run python scripts/stations/fetch.py download --baseline default
  uv run python scripts/stations/fetch.py download --baseline yearly
"""
import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "supermag_stations"
META = DATA / "meta"
BASE = "https://supermag.jhuapl.edu/services/"
_lock = threading.Lock()
_stats = {"calls": 0, "bytes": 0, "sec": 0.0, "fail": 0}


def log(*a):
    with _lock:
        print(time.strftime("%H:%M:%S"), *a, flush=True)


def _get(url, logon, tries=6, timeout=600):
    """GET with retries; the URL carries the logon as @LOGON@ and is never printed."""
    for k in range(tries):
        t = time.time()
        try:
            r = requests.get(url.replace("@LOGON@", logon), timeout=timeout)
            r.raise_for_status()
            with _lock:
                _stats["calls"] += 1; _stats["bytes"] += len(r.content); _stats["sec"] += time.time() - t
            return r.text
        except Exception as e:  # noqa: BLE001
            with _lock:
                _stats["fail"] += 1
            log(f"  attempt {k + 1} failed ({type(e).__name__})")
            time.sleep(20 * (k + 1))
    raise RuntimeError("request failed")


def _json(txt, logon):
    txt = txt.strip()
    if txt.startswith("ERROR"):
        raise RuntimeError(txt[:120].replace(logon, "***"))
    txt = re.sub(r":\s*-?nan\b", ": NaN", txt)
    txt = re.sub(r":\s*(-?)inf\b", r": \1Infinity", txt)
    return json.loads(txt) if txt.startswith("[") else []


# ------------------------------------------------------------------ inventory and geometry
def cmd_inventory(logon, workers):
    dates = pd.date_range("1996-01-01", "2026-12-01", freq="MS")
    dates = dates[dates < pd.Timestamp.now().normalize() - pd.Timedelta("2D")]

    def one(d):
        url = f"{BASE}inventory.php?python&nohead&start={d:%Y-%m-%dT%H:%M}&logon=@LOGON@&extent={86400:012d}"
        txt = _get(url, logon, timeout=120)
        lines = [ln.strip() for ln in txt.splitlines()]
        sta = [ln for ln in lines if len(ln) == 3 and ln.isalnum() and ln.isupper()]
        if not sta and "\t" in txt:
            sta = [s.strip() for s in txt.split("\t") if len(s.strip()) == 3 and s.strip().isalnum()]
        return [(d, s) for s in sta]
    rows = []
    with ThreadPoolExecutor(workers) as ex:
        for r in ex.map(one, dates):
            rows += r
    inv = pd.DataFrame(rows, columns=["date", "iaga"])
    META.mkdir(parents=True, exist_ok=True)
    inv.to_parquet(META / "inventory.parquet")
    log(f"inventory: {inv.date.nunique()} dates, {inv.iaga.nunique()} stations, {len(inv)} station-months")


def cmd_geometry(logon, workers):
    inv = pd.read_parquet(META / "inventory.parquet")
    inv["year"] = inv.date.dt.year
    first = inv.sort_values("date").groupby(["iaga", "year"]).date.first().reset_index()
    nmon = inv.groupby(["iaga", "year"]).size().rename("n_months").reset_index()
    first = first.merge(nmon, on=["iaga", "year"])
    done = pd.read_parquet(META / "geometry.parquet") if (META / "geometry.parquet").exists() else None

    def one(r):
        url = (f"{BASE}data-api.php?python&nohead&start={r.date:%Y-%m-%dT%H:%M}&logon=@LOGON@&extent={3600:012d}"
               f"&station={r.iaga}&mlt&mag&geo&baseline=none")
        try:
            rec = _json(_get(url, logon, timeout=120), logon)
        except Exception as e:  # noqa: BLE001
            return {"iaga": r.iaga, "year": r.year, "err": type(e).__name__}
        out = {"iaga": r.iaga, "year": r.year, "date": r.date, "n_months": r.n_months}
        if not rec:
            return out | {"err": "empty"}
        g = pd.DataFrame([{"tval": x["tval"], "glat": x.get("glat"), "glon": x.get("glon"), "mlt": x.get("mlt"),
                           "mcolat": x.get("mcolat"),
                           "N": (x.get("N") or {}).get("nez"), "E": (x.get("E") or {}).get("nez"),
                           "Z": (x.get("Z") or {}).get("nez")} for x in rec]).apply(pd.to_numeric, errors="coerce")
        g = g.mask(g.abs() >= 999998)
        ut = (g.tval % 86400) / 3600.0
        dm = ((g.mlt - ut + 12) % 24 - 12)
        H = np.hypot(g.N, g.E)
        inc = np.degrees(np.arctan2(g.Z, H))
        out |= {"glat": float(g.glat.median()), "glon": float(g.glon.median()), "mlat": float(90 - g.mcolat.median()),
                "mlt_minus_ut": float(dm.median()), "F_total": float(np.sqrt(H ** 2 + g.Z ** 2).median()),
                "inc": float(inc.median()), "dip_lat": float(np.degrees(np.arctan(np.tan(np.radians(inc.median())) / 2))),
                "n_valid_1h": int(g.N.notna().sum())}
        return out
    todo = first
    if done is not None:
        ok = done[done.get("err").isna()] if "err" in done else done
        todo = first.merge(ok[["iaga", "year"]], how="left", indicator=True)
        todo = todo[todo._merge == "left_only"].drop(columns="_merge")
    rows = [] if done is None else done.to_dict("records")
    rows = [r for r in rows if not (isinstance(r.get("err"), str))]
    log(f"geometry: {len(todo)} station-years to query")
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(one, r) for r in todo.itertuples()]
        for k, f in enumerate(as_completed(futs)):
            rows.append(f.result())
            if (k + 1) % 200 == 0:
                log(f"  {k + 1}/{len(futs)}")
                pd.DataFrame(rows).to_parquet(META / "geometry.parquet")
    G = pd.DataFrame(rows)
    G.to_parquet(META / "geometry.parquet")
    ok = G[G.get("mlat").notna()] if "mlat" in G else G
    log(f"geometry: {len(G)} rows, {len(ok)} with coordinates, |mlat|<=55: {(ok.mlat.abs() <= 55).sum()}")


# ------------------------------------------------------------------ download
def _intervals(days):
    """Merge sorted days into [start, end) intervals of at most 30 days."""
    out = []
    if not len(days):
        return out
    days = pd.DatetimeIndex(sorted(days))
    s = prev = days[0]
    for d in days[1:]:
        if d - prev > pd.Timedelta("1D") or d - s >= pd.Timedelta("30D"):
            out.append((s, prev + pd.Timedelta("1D")))
            s = d
        prev = d
    out.append((s, prev + pd.Timedelta("1D")))
    return out


def _to5(rec):
    t = np.fromiter((x["tval"] for x in rec), float, len(rec))
    arr = {}
    for c in ("N", "E", "Z"):
        arr[c] = np.fromiter(((x.get(c) or {}).get("nez", np.nan) if isinstance(x.get(c), dict) else np.nan
                              for x in rec), float, len(rec))
    d = pd.DataFrame(arr, index=pd.to_datetime(t, unit="s"))
    d = d.mask(d.abs() >= 999998)
    d = d[~d.index.duplicated()]
    g = d.resample("5min")
    m, n = g.mean(), g.count()
    return m.where(n >= 3).dropna(how="all").astype(np.float32)


def cmd_download(logon, baseline, workers, maxlat):
    G = pd.read_parquet(META / "geometry_clean.parquet")
    G = G[G.mlat.notna() & (G.mlat.abs() <= maxlat) & (G.year >= 1996)]
    sel = pd.read_parquet(META / "selected.parquet")
    sel = sel[sel.yearly] if baseline == "yearly" else sel
    G = G[G.iaga.isin(sel.iaga)]
    P = pd.read_parquet(META / "plan_days.parquet")
    days = P.day if baseline == "yearly" else P.day[P.need_event]
    days = pd.DatetimeIndex(days)
    days = days[days < pd.Timestamp.now().normalize() - pd.Timedelta("2D")]
    out = DATA / baseline
    out.mkdir(parents=True, exist_ok=True)
    bl = "" if baseline == "default" else f"&baseline={baseline}"
    jobs = []
    for r in G.sort_values(["year", "iaga"]).itertuples():
        f = out / f"{r.iaga}_{r.year}.parquet"
        if f.exists():
            continue
        dd = days[days.year == r.year]
        if len(dd):
            jobs.append((r.iaga, int(r.year), dd, f))
    ndays = sum(len(j[2]) for j in jobs)
    log(f"download {baseline}: {len(jobs)} station-years, {ndays} station-days to fetch")
    t0 = time.time()
    done_days = [0]

    def one(job):
        iaga, year, dd, f = job
        parts = []
        for a, b in _intervals(dd):
            ext = int((b - a).total_seconds())
            url = (f"{BASE}data-api.php?python&nohead&start={a:%Y-%m-%dT%H:%M}&logon=@LOGON@"
                   f"&extent={ext:012d}&station={iaga}{bl}")
            for k in range(5):  # truncated responses occur (about 1 in 400 calls): retry the request
                try:
                    rec = _json(_get(url, logon), logon)
                    break
                except json.JSONDecodeError:
                    log(f"  {iaga} {a:%Y-%m-%d}: corrupted JSON, retry {k + 1}")
                    time.sleep(10 * (k + 1))
            else:
                raise RuntimeError("corrupted JSON 5 times")
            if rec:
                parts.append(_to5(rec))
            time.sleep(0.5)
        d = pd.concat(parts) if parts else pd.DataFrame(columns=["N", "E", "Z"], dtype=np.float32)
        d = d[~d.index.duplicated()].sort_index()
        d.index.name = "time"
        tmp = f.with_suffix(".tmp")
        d.to_parquet(tmp, compression="zstd")
        tmp.rename(f)
        with _lock:
            done_days[0] += len(dd)
            el = time.time() - t0
            rate = done_days[0] / el
            print(time.strftime("%H:%M:%S"), f"{iaga} {year}: {len(d)} rows | {done_days[0]}/{ndays} station-days, "
                  f"ETA {(ndays - done_days[0]) / max(rate, 1e-9) / 3600:.1f} h | "
                  f"{_stats['bytes'] / 1e9:.1f} GB, {_stats['calls']} calls, {_stats['fail']} failures", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(one, j) for j in jobs]
        for f in as_completed(futs):
            try:
                f.result()
            except Exception as e:  # noqa: BLE001
                log(f"job failed: {type(e).__name__}: {str(e)[:100].replace(logon, '***')}")
    log(f"download {baseline} done in {(time.time() - t0) / 3600:.2f} h")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=["inventory", "geometry", "download"])
    ap.add_argument("--logon", default=os.environ.get("SUPERMAG_USER"),
                    help="SuperMAG user name (default: environment variable SUPERMAG_USER)")
    ap.add_argument("--baseline", default="default", choices=["default", "yearly"])
    ap.add_argument("--workers", type=int, default=3, help="concurrent connections (at most 4)")
    ap.add_argument("--maxlat", type=float, default=55.0)
    a = ap.parse_args()
    if not a.logon:
        sys.exit("give the SuperMAG user name with --logon or the environment variable SUPERMAG_USER")
    if a.what == "inventory":
        cmd_inventory(a.logon, a.workers)
    elif a.what == "geometry":
        cmd_geometry(a.logon, a.workers)
    else:
        cmd_download(a.logon, a.baseline, min(a.workers, 4), a.maxlat)
