"""Download the Van Allen Probes and Arase ion data used by the in situ analysis.

Subcommands:
  lists   file listings of every dataset from the CDAWeb REST service (orig_data endpoint), one JSON per
          dataset in data/insitu/lists/
  files   whole daily CDF files from the SPDF HTTPS archive, for the days needed: the union over the analysis
          events of [f_start - 72 h, f_end + 72 h] and the five quiet days of every month (common.quiet_days),
          inside the mission spans. Each file is reduced to a compact CDF with the variables in KEEP (and every
          DEPEND_* they point to), written to data/insitu/raw/<DATASET>/<DATASET>_<YYYYMMDD>.cdf, and the
          original is deleted. Resumable (existing compact files are skipped). About 100 GB are transferred and
          about 15 GB kept.

Usage: uv run python scripts/insitu/fetch.py lists
       uv run python scripts/insitu/fetch.py files [--nconn 4]
"""
import argparse
import json
import re
import sys
import time
import traceback
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cdflib
import pandas as pd
from cdflib.cdfwrite import CDF as CDFW

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, LISTS, RAW, events, quiet_days  # noqa: E402

TMP = DATA / "tmp"
LOG = DATA / "fetch.log"
UA = {"User-Agent": "ring-current-insitu-fetch"}
CDAS = "https://cdaweb.gsfc.nasa.gov/WS/cdasr/1/dataviews/sp_phys/datasets"

POS = ["L", "MLT", "Position_SM", "Epoch"]
KEEP = {}
for p in ("A", "B"):
    KEEP[f"RBSP-{p}-RBSPICE_LEV-3-PAP_TOFXEH"] = ["FPDU_PerpPressure", "FPDU_ParaPressure", "FPDU_Density",
                                                  "FPDU_OmniFlux", "FPDU_Energy", "Position_Quality"] + POS
    KEEP[f"RBSP-{p}-RBSPICE_LEV-3-PAP_TOFXPHOHELT"] = ["FODU_PerpPressure", "FODU_ParaPressure", "FODU_Density",
                                                       "FODU_OmniFlux", "FODU_Energy"] + POS
    for k in ("TOFXEO", "TOFXEO-0"):
        KEEP[f"RBSP-{p}-RBSPICE_LEV-3-PAP_{k}"] = ["FODU_PerpPressure", "FODU_ParaPressure", "FODU_Density"] + POS
    KEEP[f"RBSP{p}_REL04_ECT-HOPE-MOM-L3"] = [
        "Dens_p_30", "Dens_o_30", "Dens_he_30", "Tperp_p_30", "Tpar_p_30", "Tperp_o_30", "Tpar_o_30",
        "Tperp_he_30", "Tpar_he_30", "p_Dens_flag", "o_Dens_flag", "he_Dens_flag", "L", "MLT", "Position",
        "Epoch_Ion"]
KEEP["ERG_MEPI_L2_OMNIFLUX"] = ["FPDO", "FODO", "FHEDO", "FIDO_Energy", "epoch"]
KEEP["ERG_LEPI_L2_OMNIFLUX"] = ["FPDO", "FODO", "FHEDO", "FPDO_Energy", "Epoch"]
KEEP["ERG_ORB_L2"] = ["pos_rmlatmlt", "pos_Lm", "pos_eq", "pos_sm", "epoch"]

SPANS = {"RBSP": ("2012-10-25", "2019-10-15"), "ERG": ("2017-03-24", "2025-09-01")}


def log(msg):
    DATA.mkdir(parents=True, exist_ok=True)
    s = f"{pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M:%S} {msg}"
    print(s, flush=True)
    with LOG.open("a") as f:
        f.write(s + "\n")


def lists():
    """File listings (name, URL, times, length) of each dataset over its mission span."""
    LISTS.mkdir(parents=True, exist_ok=True)
    for ds in KEEP:
        a, b = SPANS["ERG" if ds.startswith("ERG") else "RBSP"]
        t0, t1 = pd.Timestamp(a).strftime("%Y%m%dT000000Z"), pd.Timestamp(b).strftime("%Y%m%dT000000Z")
        req = urllib.request.Request(f"{CDAS}/{ds}/orig_data/{t0},{t1}", headers={**UA, "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            d = json.loads(r.read())
        (LISTS / f"{ds}.json").write_text(json.dumps(d))
        log(f"list {ds}: {len(d.get('FileDescription', []))} files")
        time.sleep(2)


def needed_days():
    ev = events()
    s = set()
    for a, b in zip(ev.f_start, ev.f_end):
        s.update(pd.date_range((a - pd.Timedelta("72h")).normalize(), (b + pd.Timedelta("72h")).normalize(), freq="D"))
    s.update(quiet_days().index)
    return s


def compact(src, dst, keep):
    c = cdflib.CDF(str(src))
    info = c.cdf_info()
    allv = set(info.zVariables) | set(info.rVariables)
    want, stack = [], [v for v in keep if v in allv]
    while stack:
        v = stack.pop()
        if v in want:
            continue
        want.append(v)
        for k, val in c.varattsget(v).items():
            if k.startswith("DEPEND_") and isinstance(val, str) and val in allv and val not in want:
                stack.append(val)
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(".part.cdf")
    if part.exists():
        part.unlink()
    w = CDFW(str(part), cdf_spec={"Compressed": False})
    for v in want:
        vi = c.varinq(v)
        try:
            data = c.varget(v)
        except ValueError:  # variable with no records
            continue
        at = {k: val for k, val in c.varattsget(v).items() if k in ("FILLVAL", "DEPEND_0", "DEPEND_1", "DEPEND_2", "UNITS")}
        spec = {"Variable": v, "Data_Type": vi.Data_Type, "Num_Elements": vi.Num_Elements, "Rec_Vary": vi.Rec_Vary,
                "Dim_Sizes": list(vi.Dim_Sizes), "Compress": 6}
        w.write_var(spec, var_attrs=at, var_data=data)
    w.close()
    part.rename(dst)
    return len(want)


def job(ds, day, url, length):
    dst = RAW / ds / f"{ds}_{day:%Y%m%d}.cdf"
    if dst.exists():
        return 0, "skip"
    tmp = TMP / Path(url).name
    for k in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r, tmp.open("wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
            if length and tmp.stat().st_size != length:
                raise IOError(f"size {tmp.stat().st_size} != {length}")
            break
        except Exception as e:  # noqa: BLE001
            if k == 4:
                log(f"FAIL {ds} {day:%Y-%m-%d} {e}")
                tmp.unlink(missing_ok=True)
                return 0, "fail"
            time.sleep(15 * (k + 1))
    n = tmp.stat().st_size
    try:
        compact(tmp, dst, KEEP[ds])
    except Exception:  # noqa: BLE001
        log(f"COMPACT_FAIL {ds} {day:%Y-%m-%d} {traceback.format_exc(limit=2)!r}")
        tmp.unlink(missing_ok=True)
        return n, "cfail"
    tmp.unlink(missing_ok=True)
    return n, "ok"


def jobs(days):
    out = {}
    for ds in KEEP:
        lf = LISTS / f"{ds}.json"
        if not lf.exists():
            continue
        span = SPANS["ERG" if ds.startswith("ERG") else "RBSP"]
        for f in json.loads(lf.read_text()).get("FileDescription", []):
            mt = re.search(r"_(\d{8})_v", f["Name"])  # file date from the name (StartTime may begin the day before)
            if not mt:
                continue
            day = pd.Timestamp(mt.group(1))
            if day in days and span[0] <= f"{day:%Y-%m-%d}" < span[1]:
                url = f["Name"].replace("https://cdaweb.gsfc.nasa.gov/sp_phys/data/", "https://spdf.gsfc.nasa.gov/pub/data/")
                out[(ds, day)] = (ds, day, url, int(f.get("Length", 0)))  # last listed version wins
    return list(out.values())


def files(nconn):
    TMP.mkdir(parents=True, exist_ok=True)
    js = jobs(needed_days())
    todo = [j for j in js if not (RAW / j[0] / f"{j[0]}_{j[1]:%Y%m%d}.cdf").exists()]
    tot = sum(j[3] for j in todo)
    log(f"START {len(js)} files needed, {len(todo)} to fetch, {tot / 1e9:.1f} GB, {nconn} connections")
    t0, done, nb, st = time.time(), 0, 0, {}
    with ThreadPoolExecutor(nconn) as ex:
        futs = [ex.submit(job, *j) for j in todo]
        for fu in as_completed(futs):
            n, s = fu.result()
            st[s] = st.get(s, 0) + 1
            done += 1
            nb += n
            if done % 50 == 0 or done == len(todo):
                el = time.time() - t0
                log(f"{done}/{len(todo)} files, {nb / 1e9:.2f}/{tot / 1e9:.1f} GB, {nb / 1e6 / el:.1f} MB/s, {st}")
    log(f"DONE {st}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["lists", "files"])
    ap.add_argument("--nconn", type=int, default=4)
    a = ap.parse_args()
    lists() if a.cmd == "lists" else files(a.nconn)
