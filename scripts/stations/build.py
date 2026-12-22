"""Per-event station quantities and rebuilt SMR-like indices for the station test.

Input: data/supermag_stations/{default,yearly}/<IAGA>_<YYYY>.parquet (fetch.py; 5-min N in the local magnetic
frame), meta/geometry_clean.parquet (select_stations.py), meta/events.parquet and meta/quiet_days.parquet
(plan.py). Only events of the lowest (F1) and highest (F3) F10.7 terciles are used.

Per station s and event e:
  x_s(t) = N_s(t) / cos(mlat_s)                       (normalization of Newell & Gjerloev, 2012)
  baselines:  def  = SuperMAG default baseline (as SMR)
              defq = def minus a per-event quiet-day reference (median in each 5-min UT slot over the 5 days
                     of lowest mean SME in the 27 days before the forcing, at least 3 days with >= 80%
                     coverage, 1-h circular smoothing)
              yrq  = SuperMAG yearly baseline minus the same quiet-day reference
  y_s(t) = x_s(t) - median of x_s over [window start, forcing start]   (at least 12 samples)
Station categories: EQ |dip latitude| < 10 deg; LOW 10 <= |mlat| < 30 (not EQ); MID 30 <= |mlat| <= 55.
Magnetic local time from a centred dipole; solar zenith angle at the station.

Index sets (subcommands), each a list of (event, grid index of the window start, {name: (index, n_stations)})
on the [window start, window end] 5-min grid; an index averages y_s over the stations of each SMR local time
sector (21-03, 03-09, 09-15, 15-21 MLT) and then over the sectors:
  main          all stations within 50 deg (ALL50), without EQ (NOEQ50), within 55 deg (ALL55), night side
                (NIGHT: 00 + 06 sectors), dayside (DAY: 12 + 18), by latitude category, local season and
                hemisphere, and the same station subset in the three baselines (YSUB*); also writes
                station_event.parquet, one row per (event, station, baseline) with the mean of y_s over 10-48,
                10-24 and 24-48 h after the end of forcing by MLT sector (samples after the window end excluded)
  sectors       single-sector indices (S0-S3 for the 00, 06, 12, 18 sectors; by latitude), 30-55 deg split at
                45 deg and into inland and coastal or island stations, the yearly-baseline stations on the
                dayside and night side, and sunlit (solar zenith angle < 90 deg) or dark (>= 96 deg) samples at
                dawn and dusk and the noon sector by solar zenith angle (dip-equator stations excluded)
  bands         sunlit and dark samples in 3-h MLT bands (16-19, 17-20, 18-21 and 05-08 MLT; all stations
                outside the dip equator, and 30-55 deg only)

Outputs in data/stations/: station_event.parquet, indices.pkl (main), indices_sectors.pkl, indices_bands.pkl.
Usage: uv run python scripts/stations/build.py main|sectors|bands [--workers N]
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rc import geo  # noqa: E402

DATA = ROOT / "data" / "supermag_stations"
META = DATA / "meta"
WORK = ROOT / "data" / "stations"
T0 = pd.Timestamp("1996-01-01")
STEP = pd.Timedelta("5min")
NDAY = 288
SECS = {"NI": (21, 3), "DA": (3, 9), "NO": (9, 15), "DU": (15, 21), "ALL": (0, 24), "DAY": (6, 18), "NIGHT": (18, 6)}
WINS = {"10_48": (10, 48), "10_24": (10, 24), "24_48": (24, 48)}
BLS = ("def", "defq", "yrq")
# stations at 30-55 deg on a coast or an island (the others at 30-55 deg are inland)
COAST = {"KOU", "GUA", "KTB", "BIK", "YAP", "GAN", "HUA", "SJG", "KDU", "PPT", "ASC", "HON", "GUI", "DRW", "KNY", "KAG",
         "LRM", "VAL", "HER", "AIA", "EYR", "PST", "MGD", "MSR"}


def gi(t):
    return ((pd.DatetimeIndex(np.atleast_1d(t)) - T0) // STEP).to_numpy()


def in_sec(m, s):
    a, b = SECS[s]
    if s == "ALL":
        return np.isfinite(m)
    return (m >= a) & (m < b) if a < b else (m >= a) | (m < b)


def sec4(m):
    return np.select([(m >= 21) | (m < 3), (m >= 3) & (m < 9), (m >= 9) & (m < 15), (m >= 15) & (m < 21)],
                     [0, 1, 2, 3], -1)


# ------------------------------------------------------------------ data
def load_station_arrays():
    G = pd.read_parquet(META / "geometry_clean.parquet")
    G = G[G.mlat.notna()].copy()
    stations = sorted({p.stem.split("_")[0] for p in (DATA / "default").glob("*.parquet")})
    n = int(gi(pd.Timestamp("2027-01-01"))[0])
    A = {}
    for bl, sub in (("def", "default"), ("yr", "yearly")):
        arr = {}
        for s in stations:
            fs = sorted((DATA / sub).glob(f"{s}_*.parquet"))
            if not fs:
                continue
            x = np.full(n, np.nan, np.float32)
            for f in fs:
                d = pd.read_parquet(f, columns=["N"])
                if not len(d):
                    continue
                i = gi(d.index)
                ok = (i >= 0) & (i < n)
                v = d.N.to_numpy(np.float32)[ok]
                v[np.abs(v) > 3000] = np.nan          # gross outliers
                x[i[ok]] = v
            arr[s] = x
        A[bl] = arr
    # per-station geometry: median over years of glat/glon; mlat and dip latitude per year
    geom = {}
    for s in stations:
        g = G[G.iaga == s].sort_values("year")
        if not len(g):
            continue
        geom[s] = {"glat": float(g.glat.median()), "glon": float(g.glon.median()),
                   "mlat_by_year": dict(zip(g.year.astype(int), g.mlat.astype(float))),
                   "dip_by_year": dict(zip(g.year.astype(int), g.dip_lat.astype(float))),
                   "mlat": float(g.mlat.median()), "dip": float(g.dip_lat.median())}
    return A, geom


def category(mlat, dip):
    if abs(dip) < 10:
        return "EQ"
    if abs(mlat) < 30:
        return "LOW"
    if abs(mlat) <= 55:
        return "MID"
    return None


def quiet_ref(x, qdays):
    rows = []
    for d0 in qdays:
        a = int(gi(pd.Timestamp(d0))[0])
        h = x[a:a + NDAY].astype(float)
        if len(h) == NDAY and np.isfinite(h).mean() >= 0.8:
            rows.append(h)
    if len(rows) < 3:
        return None
    return geo.smooth_circ(np.nanmedian(np.vstack(rows), 0))


# globals shared with forked workers
_A = _GEO = _EV = _QD = None


def season_of(ts):
    m = ts.month
    return "NHsum" if m in (5, 6, 7, 8) else ("NHwin" if m in (11, 12, 1, 2) else "equ")


def _combine(ser, defs, L_):
    """Sector-balanced mean of the station series selected by each definition."""
    idxs = {}
    for name, (bl, f, zc, secs, nsec) in defs.items():
        num = np.zeros((4, L_)); den = np.zeros((4, L_)); nst = 0
        for r in ser:
            if r["bl"] != bl or not f(r):
                continue
            nst += 1
            y, sc = r["y"], r["sec"]
            ok = np.isfinite(y) if zc is None else (np.isfinite(y) & zc(r["sza"], r["mlt"]))
            for k in secs:
                mk = ok & (sc == k)
                num[k, mk] += y[mk]; den[k, mk] += 1
        with np.errstate(invalid="ignore"):
            sm = (num / den)[list(secs)]
        ns = np.isfinite(sm).sum(0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            v = (np.where(ns >= nsec, np.nanmean(np.where(np.isfinite(sm), sm, np.nan), 0), np.nan) if nst
                 else np.full(L_, np.nan))
        idxs[name] = (v.astype(np.float32), nst)
    return idxs


# ------------------------------------------------------------------ main index set and station table
def _main_defs():
    def all_(r):
        return True
    m50 = lambda r: r["m50"]  # noqa: E731
    D = {"ALL50": ("def", m50, None, (0, 1, 2, 3), 3),
         "NOEQ50": ("def", lambda r: r["m50"] and r["cat"] != "EQ", None, (0, 1, 2, 3), 3),
         "ALL55": ("def", all_, None, (0, 1, 2, 3), 3),
         "NIGHT": ("def", m50, None, (0, 1), 2),
         "DAY": ("def", m50, None, (2, 3), 2),
         "NIGHT_NOEQ": ("def", lambda r: r["m50"] and r["cat"] != "EQ", None, (0, 1), 2),
         "EQ": ("def", lambda r: r["cat"] == "EQ", None, (0, 1, 2, 3), 3),
         "LOW": ("def", lambda r: r["cat"] == "LOW", None, (0, 1, 2, 3), 3),
         "MID": ("def", lambda r: r["cat"] == "MID", None, (0, 1, 2, 3), 3),
         "SUM": ("def", lambda r: r["season"] == "sum", None, (0, 1, 2, 3), 3),
         "WIN": ("def", lambda r: r["season"] == "win", None, (0, 1, 2, 3), 3),
         "NH": ("def", lambda r: r["hemi"] == "N", None, (0, 1, 2, 3), 3),
         "SH": ("def", lambda r: r["hemi"] == "S", None, (0, 1, 2, 3), 3)}
    # night (00 + 06) and dayside (12 + 18) indices by latitude category and by local season
    for half, secs in (("N", (0, 1)), ("D", (2, 3))):
        for c_ in ("EQ", "LOW", "MID"):
            D[f"{c_}_{half}"] = ("def", (lambda cc: (lambda r: r["cat"] == cc))(c_), None, secs, 2)
        for se_ in ("sum", "win"):
            D[f"{se_.upper()}_{half}"] = ("def", (lambda ss: (lambda r: r["season"] == ss))(se_), None, secs, 2)
    for bl in BLS:  # the stations with yearly-baseline data, in the three baselines
        D[f"YSUB_{bl}"] = (bl, lambda r: r["has_yr"], None, (0, 1, 2, 3), 3)
        D[f"YSUBEQ_{bl}"] = (bl, lambda r: r["has_yr"] and r["cat"] == "EQ", None, (0, 1, 2, 3), 2)
        D[f"YSUBNOEQ_{bl}"] = (bl, lambda r: r["has_yr"] and r["cat"] != "EQ", None, (0, 1, 2, 3), 3)
    return D


def do_event_main(k):
    e = _EV.iloc[k]
    ws, fs, fe, we = (int(gi(e[c])[0]) for c in ("w_start", "f_start", "f_end", "w_end"))
    end = max(we, fe + 48 * 12) + 1
    idx = np.arange(ws, end)
    times = T0 + STEP * idx
    rel = (idx - fe) / 12.0
    year = int(e.f_start.year)
    seas = season_of(e.f_start)
    qd = _QD.get(e.event, [])
    rows, ser = [], []
    for s, x_def in _A["def"].items():
        g = _GEO.get(s)
        if g is None:
            continue
        mlat = g["mlat_by_year"].get(year, g["mlat"]); dip = g["dip_by_year"].get(year, g["dip"])
        cat = category(mlat, dip)
        if cat is None:
            continue
        c = np.cos(np.radians(mlat))
        raw = {"def": x_def[ws:end].astype(float)}
        if np.isfinite(raw["def"][:fs - ws + 1]).sum() < 12 or np.isfinite(raw["def"]).sum() < 48:
            continue
        slot = idx % NDAY
        q = quiet_ref(x_def, qd)
        if q is not None:
            raw["defq"] = raw["def"] - q[slot]
        xy = _A["yr"].get(s)
        if xy is not None and q is not None:
            qy = quiet_ref(xy, qd)
            if qy is not None:
                raw["yrq"] = xy[ws:end].astype(float) - qy[slot]
        m = geo.mlt_station(times, g["glat"], g["glon"])
        hemi = "N" if mlat >= 0 else "S"
        loc_seas = "equ" if seas == "equ" else ("sum" if (seas == "NHsum") == (hemi == "N") else "win")
        for bl, x in raw.items():
            x = x / c
            pre = np.nanmedian(x[:fs - ws + 1])
            if not np.isfinite(pre) or np.isfinite(x[:fs - ws + 1]).sum() < 12:
                continue
            y = x - pre
            row = {"event": e.event, "station": s, "bl": bl, "cat": cat, "mlat": mlat, "dip": dip, "hemi": hemi,
                   "season": loc_seas, "has_yr": int("yrq" in raw)}
            ok_t = idx <= we
            for w, (h0, h1) in WINS.items():
                mw = (rel >= h0) & (rel < h1) & ok_t
                for sn in SECS:
                    mm = mw & in_sec(m, sn) & np.isfinite(y)
                    row[f"L_{sn}_{w}"] = float(y[mm].mean()) if mm.sum() >= 12 else np.nan
                    row[f"n_{sn}_{w}"] = int(mm.sum())
            rows.append(row)
            ser.append({"station": s, "bl": bl, "y": y[: we - ws + 1].astype(np.float32),
                        "sec": sec4(m[: we - ws + 1]).astype(np.int8), "cat": cat, "hemi": hemi, "season": loc_seas,
                        "m50": abs(mlat) <= 50, "has_yr": "yrq" in raw})
    return rows, (e.event, ws, _combine(ser, _main_defs(), we - ws + 1))


# ------------------------------------------------------------------ sector, latitude and illumination sets
def _sector_defs():
    D = {}
    m50 = lambda r: r["amlat"] <= 50  # noqa: E731
    for kk in range(4):
        D[f"S{kk}"] = ("def", m50, None, (kk,), 1)
        D[f"S{kk}_MID"] = ("def", lambda r: r["cat"] == "MID", None, (kk,), 1)
        D[f"S{kk}_LE"] = ("def", lambda r: r["cat"] != "MID", None, (kk,), 1)
    for half, secs in (("D", (2, 3)), ("N", (0, 1))):
        D[f"MIDLO_{half}"] = ("def", lambda r: r["cat"] == "MID" and r["amlat"] < 45, None, secs, 2)
        D[f"MIDHI_{half}"] = ("def", lambda r: r["cat"] == "MID" and r["amlat"] >= 45, None, secs, 2)
        D[f"MIDIN_{half}"] = ("def", lambda r: r["cat"] == "MID" and r["station"] not in COAST, None, secs, 2)
        D[f"MIDCO_{half}"] = ("def", lambda r: r["cat"] == "MID" and r["station"] in COAST, None, secs, 2)
        for bl in ("def", "yrq"):
            D[f"YSUB{half}_{bl}"] = (bl, lambda r: r["has_yr"], None, secs, 2)
    # sunlit and dark samples at dawn (sector 1) and dusk (sector 3), stations outside the dip equator
    noeq = lambda r: r["cat"] != "EQ"  # noqa: E731
    for kk, nm in ((1, "DAWN"), (3, "DUSK")):
        D[f"{nm}_SUN"] = ("def", noeq, lambda z, m: z < 90, (kk,), 1)
        D[f"{nm}_DARK"] = ("def", noeq, lambda z, m: z >= 96, (kk,), 1)
    # noon sector: Sun high against Sun low
    D["NOON_HI"] = ("def", noeq, lambda z, m: z < 45, (2,), 1)
    D["NOON_LO"] = ("def", noeq, lambda z, m: (z >= 45) & (z < 90), (2,), 1)
    return D


def _band_defs():
    D = {}
    noeq = lambda r: r["cat"] != "EQ"  # noqa: E731
    mid = lambda r: r["cat"] == "MID"  # noqa: E731
    for lo_, hi_, nm in ((17.0, 20.0, "D1720"), (16.0, 19.0, "D1619"), (18.0, 21.0, "D1821"), (5.0, 8.0, "M0508")):
        sec_ = int(sec4(np.array([(lo_ + hi_) / 2]))[0])
        sun = (lambda lo, hi: (lambda z, m: (z < 90) & (m >= lo) & (m < hi)))(lo_, hi_)
        dark = (lambda lo, hi: (lambda z, m: (z >= 96) & (m >= lo) & (m < hi)))(lo_, hi_)
        D[f"{nm}_SUN"] = ("def", noeq, sun, (sec_,), 1)
        D[f"{nm}_DARK"] = ("def", noeq, dark, (sec_,), 1)
        D[f"{nm}_SUNMID"] = ("def", mid, sun, (sec_,), 1)
        D[f"{nm}_DARKMID"] = ("def", mid, dark, (sec_,), 1)
    return D


_DEFS = None


def do_event_extra(k):
    """Station series on [window start, window end] for the sector and band index sets."""
    e = _EV.iloc[k]
    ws, fs, fe, we = (int(gi(e[c])[0]) for c in ("w_start", "f_start", "f_end", "w_end"))
    idx = np.arange(ws, we + 1); times = T0 + STEP * idx
    year = int(e.f_start.year); qd = _QD.get(e.event, [])
    ser = []
    for s, x_def in _A["def"].items():
        g = _GEO.get(s)
        if g is None:
            continue
        mlat = g["mlat_by_year"].get(year, g["mlat"]); dip = g["dip_by_year"].get(year, g["dip"])
        cat = category(mlat, dip)
        if cat is None:
            continue
        c = np.cos(np.radians(mlat))
        raw = {"def": x_def[ws:we + 1].astype(float)}
        if np.isfinite(raw["def"][:fs - ws + 1]).sum() < 12 or np.isfinite(raw["def"]).sum() < 24:
            continue
        xy = _A["yr"].get(s)
        if xy is not None:
            q = quiet_ref(x_def, qd); qy = quiet_ref(xy, qd) if q is not None else None
            if qy is not None:
                raw["yrq"] = xy[ws:we + 1].astype(float) - qy[idx % NDAY]
        m = geo.mlt_station(times, g["glat"], g["glon"]); sc = sec4(m)
        z = geo.sza(times, g["glat"], g["glon"])
        for bl, x in raw.items():
            x = x / c; pre = np.nanmedian(x[:fs - ws + 1])
            if not np.isfinite(pre):
                continue
            ser.append({"station": s, "bl": bl, "y": (x - pre).astype(np.float32), "sec": sc, "sza": z, "mlt": m,
                        "cat": cat, "amlat": abs(mlat), "has_yr": "yrq" in raw})
    return (e.event, ws, _combine(ser, _DEFS, we - ws + 1))


def main():
    global _A, _GEO, _EV, _QD, _DEFS
    ap = argparse.ArgumentParser()
    ap.add_argument("set", choices=["main", "sectors", "bands"])
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    t0 = time.time()
    _A, _GEO = load_station_arrays()
    print(f"loaded {len(_A['def'])} default, {len(_A['yr'])} yearly stations in {time.time() - t0:.0f} s", flush=True)
    ev = pd.read_parquet(META / "events.parquet")
    _EV = ev[ev.fq != "F2"].reset_index(drop=True)
    qd = pd.read_parquet(META / "quiet_days.parquet")
    _QD = dict(zip(qd.event, qd.quiet_days))
    fn = do_event_main if a.set == "main" else do_event_extra
    _DEFS = {"sectors": _sector_defs, "bands": _band_defs}.get(a.set, lambda: None)()
    if a.workers > 1:
        with get_context("fork").Pool(a.workers) as pool:
            res = pool.map(fn, range(len(_EV)), chunksize=8)
    else:
        res = [fn(k) for k in range(len(_EV))]
    WORK.mkdir(parents=True, exist_ok=True)
    if a.set == "main":
        S = pd.DataFrame([r for rr, _ in res for r in rr])
        S.to_parquet(WORK / "station_event.parquet")
        res = [x for _, x in res]
        print(f"station-event rows {len(S)}", flush=True)
    name = {"main": "indices.pkl", "sectors": "indices_sectors.pkl", "bands": "indices_bands.pkl"}[a.set]
    with open(WORK / name, "wb") as f:
        pickle.dump(res, f)
    print(f"{a.set}: events {len(_EV)}, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
