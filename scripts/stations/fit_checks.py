"""Station test: recovery-time ratios of rebuilt station indices under alternative fit windows and levels,
and paired comparisons of local time, latitude, season, illumination, baseline and coast.

For each check set, every listed index is fitted (model and estimator of the paper) on the events common to
all of them, in each variant:
  base     the full fit window
  trunc10  the window ending 10 h after the end of forcing (the forcing and the first 10 h)
  trunc24  the window ending 24 h after the end of forcing
  ufix0    the rest level fixed at the pre-event level (u_e = 0)
  direct   an added term c Q(t), an instantaneous response to the driving
The ratio low/high (F1/F3) of tau and alpha comes with an event bootstrap within terciles (B draws, the same
draws for all indices of a set), so ratios of ratios between indices (X_over_Y) are paired. In the base
variant, 'clock' gives the slope of log tau per 100 sfu on the 81-day centred F10.7 and on the departure of
the previous day from it, in cells of tercile x half of the departure.

Check sets (indices from build.py; outputs in results/stations/):
  all        SMR, rebuilt index, night side, dayside and dayside/night-side latitude bands, on the events covered
             at all latitudes                                                  -> fit_window_all.json
  solstice   the same with local summer and winter, on the events of the solstice months
                                                                               -> fit_window_solstice.json
  sec, seclat, midlat, coast, ysub, dusk, dawn, noon (indices_sectors.pkl) and d1619, d1720, d1720m, d1821,
  m0508 (indices_bands.pkl): single sectors, latitude within sectors, 45-55 against 30-45 deg, inland against
             coastal, yearly against default baseline, sunlit against dark samples in MLT bands, Sun high
             against Sun low at noon                                           -> bands_<set>.json

Usage: uv run python scripts/stations/fit_checks.py SET [--B 500] [--workers 1]
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as A  # noqa: E402
from rc.analysis import event_stats, fit_stats  # noqa: E402
from rc.data import load_5min  # noqa: E402

T0, STEP = A.T0, A.STEP
SETS = {  # name: (index file, indices, variants, output)
    "all": ("indices.pkl", "SMR_official,ALL50,DAY,NIGHT,MID_D,LOW_D,EQ_D,MID_N,EQ_N", "base,trunc10,ufix0",
            "fit_window_all.json"),
    "solstice": ("indices.pkl", "SMR_official,ALL50,DAY,NIGHT,MID_D,EQ_D,MID_N,SUM_D,WIN_D,SUM_N,WIN_N",
                 "base,trunc10,trunc24,ufix0,direct", "fit_window_solstice.json"),
    "sec": ("indices_sectors.pkl", "S0,S1,S2,S3", "base,trunc10", None),
    "seclat": ("indices_sectors.pkl", "S2_MID,S2_LE,S3_MID,S3_LE", "base,trunc10", None),
    "midlat": ("indices_sectors.pkl", "MIDHI_D,MIDLO_D,MIDHI_N,MIDLO_N", "base,trunc10", None),
    "coast": ("indices_sectors.pkl", "MIDIN_D,MIDCO_D", "base,trunc10", None),
    "ysub": ("indices_sectors.pkl", "YSUBD_def,YSUBD_yrq,YSUBN_def,YSUBN_yrq", "base,trunc10", None),
    "dusk": ("indices_sectors.pkl", "DUSK_SUN,DUSK_DARK", "base,trunc10", None),
    "dawn": ("indices_sectors.pkl", "DAWN_SUN,DAWN_DARK", "base,trunc10", None),
    "noon": ("indices_sectors.pkl", "NOON_HI,NOON_LO", "base,trunc10", None),
    "d1619": ("indices_bands.pkl", "D1619_SUN,D1619_DARK", "base,trunc10", None),
    "d1720": ("indices_bands.pkl", "D1720_SUN,D1720_DARK", "base,trunc10", None),
    "d1720m": ("indices_bands.pkl", "D1720_SUNMID,D1720_DARKMID", "base,trunc10", None),
    "d1821": ("indices_bands.pkl", "D1821_SUN,D1821_DARK", "base,trunc10", None),
    "m0508": ("indices_bands.pkl", "M0508_SUN,M0508_DARK", "base,trunc10", None),
}
# paired comparisons reported when both indices are in the set
PAIRS = (("S2", "S0"), ("S3", "S1"), ("S2", "S3"), ("S2_MID", "S2_LE"), ("S3_MID", "S3_LE"), ("MIDHI_D", "MIDLO_D"),
         ("MIDHI_N", "MIDLO_N"), ("MIDIN_D", "MIDCO_D"), ("YSUBD_yrq", "YSUBD_def"), ("YSUBN_yrq", "YSUBN_def"),
         ("DUSK_SUN", "DUSK_DARK"), ("DAWN_SUN", "DAWN_DARK"), ("NOON_HI", "NOON_LO"))
FIXED = (("DAY", "NIGHT"), ("MID_D", "MID_N"), ("EQ_D", "MID_D"), ("SUM_D", "WIN_D"), ("SUM_N", "WIN_N"))

_JOBS, _EV, _D = {}, None, None


def _job(key):
    vname, n = key
    P = A.panel_from(_EV, _D, _JOBS[key])
    kw = {}
    if vname == "ufix0":
        kw["u_fix"] = np.zeros(len(P.events))
    if vname == "direct":
        kw["direct"] = True
    G, h, tt, _ = event_stats(P, False, **kw)
    return key, (G, h, tt, P.events, np.array(P.groups)[P.g])


def run(set_name, B, workers):
    global _EV, _D
    indf, names, variants, outn = SETS[set_name]
    names, variants = names.split(","), variants.split(",")
    out_path = A.OUT / (outn or f"bands_{set_name}.json")
    with open(A.WORK / indf, "rb") as f:
        L = pickle.load(f)
    ev = pd.read_parquet(A.META / "events.parquet")
    ev = ev[ev.fq != "F2"].reset_index(drop=True)
    d = load_5min(["SMR", "VBs", "sqrtP"], 1996, 2026)
    _EV, _D = ev, d
    Ym = {n: {} for n in names}
    for evn, ws, ix in L:
        for k, (v, nst) in ix.items():
            if k in Ym and np.isfinite(v).sum() >= 24:
                Ym[k][evn] = (ws, v.astype(float))
    si = ((d.index - T0) // STEP).to_numpy()
    arr = np.full(int(si.max()) + 1, np.nan); arr[si[si >= 0]] = d.SMR.to_numpy()[si >= 0]
    if "SMR_official" in Ym:
        for _, e in ev.iterrows():
            ws, we = int((e.w_start - T0) // STEP), int((e.w_end - T0) // STEP)
            Ym["SMR_official"][e.event] = (ws, arr[ws:we + 1])
    fe_i = {e.event: int((e.f_end - T0) // STEP) for _, e in ev.iterrows()}

    def trunc(Y, hours):
        o = {}
        for evn, (ws, v) in Y.items():
            v = v.copy(); cut = fe_i[evn] - ws + int(hours * 12) + 1
            if cut < len(v):
                v[max(cut, 0):] = np.nan
            o[evn] = (ws, v)
        return o

    for vname in variants:
        for n in names:
            Y = Ym[n]
            if vname == "trunc10":
                Y = trunc(Y, 10)
            if vname == "trunc24":
                Y = trunc(Y, 24)
            _JOBS[(vname, n)] = Y
    t0 = time.time()
    if workers > 1:
        with get_context("fork").Pool(workers) as pool:
            ST = dict(pool.map(_job, list(_JOBS), chunksize=1))
    else:
        ST = dict(map(_job, list(_JOBS)))
    print(f"{set_name}: sufficient statistics in {time.time() - t0:.0f} s", flush=True)

    # departure of the previous day's F10.7 from its 81-day centred mean
    sw = pd.read_csv(ROOT / "data" / "ext" / "SW-All.csv", usecols=["DATE", "F10.7_OBS", "F10.7_OBS_CENTER81"],
                     parse_dates=["DATE"]).set_index("DATE")
    dev = sw["F10.7_OBS"] - sw["F10.7_OBS_CENTER81"]
    D = ev.f_start.dt.normalize()
    ev["dev_pre"] = dev.reindex(D - pd.Timedelta("1D")).to_numpy()
    ev["F81"] = sw["F10.7_OBS_CENTER81"].reindex(D).to_numpy()
    evx = ev.set_index("event")

    RES = {"B": B}
    for vname in variants:
        keys = [(vname, n) for n in names]
        common = set(ST[keys[0]][3])
        for k in keys[1:]:
            common &= set(ST[k][3])
        lab = evx.fq
        ids1 = sorted(e for e in common if lab[e] == "F1"); ids3 = sorted(e for e in common if lab[e] == "F3")
        rng = np.random.default_rng(4242)
        draws = [(rng.choice(ids1, len(ids1)), rng.choice(ids3, len(ids3))) for _ in range(B)]
        out = {}; LR = {}
        for k in keys:
            G, h, tt, evs, lb = ST[k]; pos = {e: i for i, e in enumerate(evs)}

            def fit(i1, i3):
                return (fit_stats(G, h, tt, np.array([pos[e] for e in i1])),
                        fit_stats(G, h, tt, np.array([pos[e] for e in i3])))
            p1, p3 = fit(ids1, ids3)
            lr, la = [], []
            for i1, i3 in draws:
                a1, a3 = fit(i1, i3); lr.append(np.log(a1["tau"] / a3["tau"])); la.append(np.log(a1["alpha"] / a3["alpha"]))
            LR[k[1]] = (np.array(lr), np.array(la))
            out[k[1]] = {"n": [len(ids1), len(ids3)], "tau_h": [p1["tau"], p3["tau"]], "alpha": [p1["alpha"], p3["alpha"]],
                         "tau_ratio": p1["tau"] / p3["tau"], "ci": A.q95(np.exp(lr)),
                         "alpha_ratio": p1["alpha"] / p3["alpha"], "alpha_ci": A.q95(np.exp(la)),
                         "gain_ratio": p1["alpha"] * p1["tau"] / (p3["alpha"] * p3["tau"])}
            if "c" in p1:
                out[k[1]]["c"] = [p1["c"], p3["c"]]

        def pdiff(a, b):
            if a in out and b in out:
                est = out[a]["tau_ratio"] / out[b]["tau_ratio"]
                return {"ratio_of_ratios": est, "ci": A.q95(np.exp(LR[a][0] - LR[b][0])),
                        "frac_le1": float(np.mean(LR[a][0] - LR[b][0] >= 0))}
        for a_, b_ in PAIRS + (((names[0], names[1]),) if outn is None else ()):
            r = pdiff(a_, b_)
            if r is not None:
                out[f"{a_}_over_{b_}"] = r
        for a_, b_ in FIXED:
            out[f"{a_}_over_{b_}"] = pdiff(a_, b_)
        # season x side interaction: (SUM_D/WIN_D)/(SUM_N/WIN_N)
        if all(x in LR for x in ("SUM_D", "WIN_D", "SUM_N", "WIN_N")):
            dd = (LR["SUM_D"][0] - LR["WIN_D"][0]) - (LR["SUM_N"][0] - LR["WIN_N"][0])
            est = (out["SUM_D"]["tau_ratio"] / out["WIN_D"]["tau_ratio"]) / (out["SUM_N"]["tau_ratio"] / out["WIN_N"]["tau_ratio"])
            out["season_x_side"] = {"est": est, "ci": A.q95(np.exp(dd))}
        out["n_common"] = [len(ids1), len(ids3)]
        RES[vname] = out
        print(vname, {k: (round(v["tau_ratio"], 3), v["ci"]) for k, v in out.items() if isinstance(v, dict) and "tau_ratio" in v},
              flush=True)
        out_path.write_text(json.dumps(RES, indent=1, default=float))

    # daily against 81-day F10.7 (base variant): cells of tercile x half of the departure
    if "base" in variants:
        keys = [("base", n) for n in names]
        common = set(ST[keys[0]][3])
        for k in keys[1:]:
            common &= set(ST[k][3])
        sub = evx.loc[sorted(common)]
        sub = sub[np.isfinite(sub.dev_pre)]
        cells = {}
        for f in ("F1", "F3"):
            s = sub[sub.fq == f]; med = s.dev_pre.median()
            cells[(f, "lo")] = s.index[s.dev_pre <= med].to_numpy(); cells[(f, "hi")] = s.index[s.dev_pre > med].to_numpy()
        mdev = {c: sub.loc[v].dev_pre.mean() for c, v in cells.items()}; mf = {c: sub.loc[v].F81.mean() for c, v in cells.items()}
        ddev = np.mean([mdev[(f, "hi")] - mdev[(f, "lo")] for f in ("F1", "F3")])
        d81 = np.mean([mf[("F3", x)] - mf[("F1", x)] for x in ("lo", "hi")])
        rng = np.random.default_rng(777)
        dr = [{c: rng.choice(v, len(v)) for c, v in cells.items()} for _ in range(B)]
        CK = {"ddev_sfu": ddev, "d81_sfu": d81, "n_cells": {f"{a}_{b}": len(v) for (a, b), v in cells.items()}}
        BD = {}
        for k in keys:
            G, h, tt, evs, lb = ST[k]; pos = {e: i for i, e in enumerate(evs)}

            def slopes(cc):
                lt = {c: np.log(fit_stats(G, h, tt, np.array([pos[e] for e in v]))["tau"]) for c, v in cc.items()}
                bdev = np.mean([lt[(f, "hi")] - lt[(f, "lo")] for f in ("F1", "F3")]) / ddev * 100
                b81 = np.mean([lt[("F3", x)] - lt[("F1", x)] for x in ("lo", "hi")]) / d81 * 100
                return bdev, b81
            e0 = slopes(cells); bs = np.array([slopes(c) for c in dr])
            BD[k[1]] = bs
            CK[k[1]] = {"b_dev_per100": e0[0], "b_dev_ci": A.q95(bs[:, 0]), "b_81_per100": e0[1], "b_81_ci": A.q95(bs[:, 1]),
                        "kappa": e0[0] / e0[1], "kappa_ci": A.q95(bs[:, 0] / bs[:, 1])}
        if "DAY" in BD and "NIGHT" in BD:
            dd = BD["DAY"][:, 0] - BD["NIGHT"][:, 0]; d8 = BD["DAY"][:, 1] - BD["NIGHT"][:, 1]
            e_dd = CK["DAY"]["b_dev_per100"] - CK["NIGHT"]["b_dev_per100"]; e_d8 = CK["DAY"]["b_81_per100"] - CK["NIGHT"]["b_81_per100"]
            CK["DAY_minus_NIGHT"] = {"b_dev": e_dd, "b_dev_ci": A.q95(dd), "b_81": e_d8, "b_81_ci": A.q95(d8),
                                     "kappa_excess": e_dd / e_d8, "kappa_excess_ci": A.q95(dd / d8)}
        RES["clock"] = CK
        out_path.write_text(json.dumps(RES, indent=1, default=float))
    print(f"{set_name}: written {out_path.name}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("set", choices=list(SETS) + ["bands"], help="a check set, or 'bands' for all sector and band sets")
    ap.add_argument("--B", type=int, default=500)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    for s in ([k for k in SETS if k not in ("all", "solstice")] if a.set == "bands" else [a.set]):
        _JOBS.clear()
        run(s, a.B, a.workers)
