"""Download GOES geosynchronous magnetometer data and reduce it to compact 5-min parquet files.

Sources (public, no login):
  GOES 8-15  NOAA NCEI SEM archive, 5-min averages (monthly CSV, hp/he/hn/ht + daily west longitude)
             https://www.ncei.noaa.gov/data/goes-space-environment-monitor/access/avg/YYYY/MM/goesNN/csv/
  GOES 16-18 NOAA NCEI space-weather archive (S3 behind archive.data.noaa.gov), L2 1-min averages
             (daily netCDF4, b_epn = Earthward, Poleward(=Hp), Normal), reduced here to 5-min means.

GOES 8-12 files are 5-min averages; GOES 13-15 files are 1-min values (magnetometer 1, quality flag 0), and
GOES 16-18 1-min values (quality flag applied where the file populates it); both are reduced to 5-min means of
at least 3 minutes. Every original file goes to data/goes/tmp/, is reduced to data/goes/frag/<sat>/<key>.parquet
and deleted. Resumable (existing fragments are skipped). At most 4 connections.

Usage: uv run python scripts/goes/fetch.py [legacy|goesr|all] [NCONN]
Then:  uv run python scripts/goes/fetch.py merge     -> data/goes/hp5_<sat>.parquet
"""
import io
import re
import sys
import time
import traceback
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
GD = ROOT / "data" / "goes"
TMP, FRAG, LOG = GD / "tmp", GD / "frag", GD / "fetch_goes.log"
UA = {"User-Agent": "ring-current-goes-fetch"}
NCEI = "https://www.ncei.noaa.gov/data/goes-space-environment-monitor/access/avg"
S3 = "https://archive.data.noaa.gov/satellite-spaceweather"
GOESR = {"g16": ("GOES-16", 2017, 2025), "g17": ("GOES-17", 2018, 2023), "g18": ("GOES-18", 2022, 2025)}


def log(*a):
    GD.mkdir(parents=True, exist_ok=True)
    s = time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(map(str, a))
    print(s, flush=True)
    with open(LOG, "a") as f:
        f.write(s + "\n")


def get(url, tries=4, timeout=120):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404 or k == tries - 1:
                raise
            time.sleep(5 * (k + 1))
        except Exception:  # noqa: BLE001
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))


# ------------------------------------------------------------------ GOES 8-15 (NCEI 5-min CSV)
# operating spans with magnetometer data in the NCEI archive (files are requested directly inside these spans;
# months without data return 404)
LEG_SPANS = {"g08": ("1996-01", "2003-06"), "g09": ("1996-01", "1998-07"), "g10": ("1998-07", "2009-12"),
             "g11": ("2003-06", "2011-12"), "g12": ("2003-01", "2013-08"), "g13": ("2010-04", "2017-12"),
             "g14": ("2012-01", "2020-03"), "g15": ("2010-04", "2020-03")}  # storage years (no data) excluded


def parse_legacy_csv(txt):
    lines = txt.splitlines()
    i_loc = next(i for i, ln in enumerate(lines) if ln.startswith("time_tag_orbit,"))
    i_dat = next(i for i, ln in enumerate(lines) if ln.startswith("data:"))
    loc = pd.read_csv(io.StringIO("\n".join(lines[i_loc:i_dat])), na_values=["-99999", "-99999.0"])
    loc["time_tag_orbit"] = pd.to_datetime(loc.time_tag_orbit, format="mixed")
    d = pd.read_csv(io.StringIO("\n".join(lines[i_dat + 1:])), skipinitialspace=True)
    d["time"] = pd.to_datetime(d.time_tag, format="mixed")
    if "hp" in d:  # GOES 8-12, 5-min file
        for c in ("hp", "he", "hn", "ht"):
            d[c] = d[c].astype("float32").where(d[c] > -9999)
        d = d.set_index("time")[["hp", "he", "hn", "ht"]]
        d["npts"] = np.int16(1)
    else:  # GOES 13-15, 1-min file: magnetometer 1, quality flag 0, then 5-min means of >= 3 minutes
        out = {}
        for c in ("HP", "HE", "HN", "HT"):
            v = d[f"{c}_1"].where((d[f"{c}_1_QUAL_FLAG"] == 0) & (d[f"{c}_1"] > -9999) & (d[f"{c}_1_NUM_PTS"] > 0))
            out[c.lower()] = v.to_numpy(float)
        x = pd.DataFrame(out, index=d.time)
        g = x.resample("5min")
        d = g.mean()
        d["npts"] = g.hp.count().astype("int16")
        d.loc[d.npts < 3, ["hp", "he", "hn", "ht"]] = np.nan
        d = d.astype({c: "float32" for c in ("hp", "he", "hn", "ht")})
    lon = -loc.set_index("time_tag_orbit").west_longitude.astype(float)  # east longitude
    lon = lon[~lon.index.duplicated()].reindex(d.index.normalize()).to_numpy()
    d["lon"] = lon.astype("float32")
    return d


def do_legacy(sat, y, mo):
    out = FRAG / sat / f"{y}{mo:02d}.parquet"
    if out.exists():
        return "skip"
    url = f"{NCEI}/{y}/{mo:02d}/goes{sat[1:]}/csv/"
    last = (pd.Timestamp(y, mo, 1) + pd.offsets.MonthEnd(0)).strftime("%Y%m%d")
    raw = None
    for res in (("1m", "5m") if int(sat[1:]) >= 13 else ("5m", "1m")):  # GOES 13-15: only 1-min files
        fn = [f"g{sat[1:]}_magneto_{res}_{y}{mo:02d}01_{last}.csv"]
        try:
            raw = get(url + fn[0], tries=3, timeout=300)
            break
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
    if raw is None:
        return "nofile"
    tmp = TMP / fn[0]
    tmp.write_bytes(raw)
    d = parse_legacy_csv(tmp.read_text(encoding="latin-1"))
    out.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(out)
    tmp.unlink()
    return f"ok {len(d)} {d.hp.notna().mean():.2f}"


# ------------------------------------------------------------------ GOES 16-18 (L2 1-min netCDF)
def s3_list(prefix):
    keys, token = [], None
    while True:
        url = f"{S3}?list-type=2&prefix={prefix}" + (f"&continuation-token={urllib.request.quote(token)}" if token else "")
        x = get(url).decode()
        keys += re.findall(r"<Key>([^<]+\.nc)</Key>", x)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", x)
        if not m:
            return keys
        token = m.group(1)


def goesr_tasks():
    tasks = []
    for sat, (name, y0, y1) in GOESR.items():
        for y in range(y0, y1 + 1):
            for k in s3_list(f"GOES-R/{name}/MAG/magn-l2-avg1m/{y}/"):
                m = re.search(r"_d(\d{8})_", k)
                if m:
                    tasks.append(("goesr", sat, m.group(1), k))
    return tasks


def do_goesr(sat, day, key):
    out = FRAG / sat / f"{day}.parquet"
    if out.exists():
        return "skip"
    import h5py
    tmp = TMP / Path(key).name
    tmp.write_bytes(get(f"{S3}/{key}"))
    with h5py.File(tmp) as f:
        t = f["time"][...]
        b = f["b_epn"][...].astype("float64")
        q = f["b_quality"][...] if "b_quality" in f else np.full(len(t), 255, np.uint8)
        npt = f["num_points"][...]
        llr = f["orbit_llr_geo"][...].astype("float64")
    tmp.unlink()
    b[b <= -9990] = np.nan
    b[(npt == 0) | (npt == 65535)] = np.nan
    llr[llr <= -9990] = np.nan
    # b_quality is unpopulated (=2 'bad' everywhere) in many files; apply it only when the file uses it
    q_used = bool(np.isin(q, [0, 1]).any())
    if q_used:
        b[q == 2] = np.nan
    tt = pd.to_datetime("2000-01-01 12:00:00") + pd.to_timedelta(t, unit="s")
    d = pd.DataFrame({"he": b[:, 0], "hp": b[:, 1], "hn": b[:, 2], "lon": llr[:, 1]}, index=tt)
    d["ht"] = np.sqrt(d.he ** 2 + d.hp ** 2 + d.hn ** 2)
    g = d.resample("5min")
    r = g.mean()
    r["npts"] = g.hp.count().astype("int16")
    r.loc[r.npts < 3, ["hp", "he", "hn", "ht"]] = np.nan
    r = r.astype({c: "float32" for c in ("hp", "he", "hn", "ht", "lon")})
    r["q_used"] = q_used
    out.parent.mkdir(parents=True, exist_ok=True)
    r.to_parquet(out)
    return f"ok {r.hp.notna().mean():.2f} q_used={q_used}"


def run(tasks, nconn):
    TMP.mkdir(parents=True, exist_ok=True)
    n_ok = n_fail = 0

    def work(t):
        if t[0] == "legacy":
            return do_legacy(*t[1:])
        return do_goesr(*t[1:])
    with ThreadPoolExecutor(nconn) as ex:
        futs = {ex.submit(work, t): t for t in tasks}
        for i, fu in enumerate(as_completed(futs)):
            t = futs[fu]
            try:
                r = fu.result()
                n_ok += 1
                if i % 50 == 0 or not r.startswith(("ok", "skip")):
                    log(i, len(tasks), t[:3], r)
            except Exception as e:  # noqa: BLE001
                n_fail += 1
                log("FAIL", t, repr(e)[:200])
                traceback.print_exc()
    log("done", n_ok, "ok", n_fail, "fail")


def merge():
    for sd in sorted(FRAG.iterdir()):
        fs = sorted(sd.glob("*.parquet"))
        d = pd.concat([pd.read_parquet(f) for f in fs]).sort_index()
        d = d[~d.index.duplicated()]
        d.to_parquet(GD / f"hp5_{sd.name}.parquet")
        log("merged", sd.name, len(fs), "files", d.index.min(), d.index.max(), f"valid {d.hp.notna().mean():.2f}")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    nconn = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    if what == "merge":
        merge()
        sys.exit()
    tasks = []
    if what in ("legacy", "all"):
        tl = sorted([("legacy", sat, m.year, m.month) for sat, (a, b) in LEG_SPANS.items()
                     for m in pd.period_range(a, b, freq="M")], key=lambda t: (t[2], t[3]))
        log("legacy tasks", len(tl))
        tasks += tl
    if what in ("goesr", "all"):
        tr = goesr_tasks()
        log("goesr tasks", len(tr))
        tasks += tr
    run(tasks, nconn)
