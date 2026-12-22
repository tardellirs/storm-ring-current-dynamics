"""Calibration study of the event bootstrap.

Uses the real events (SC23-SC25, common forcing range, real cycle labels and
real forcing) but replaces the index with a synthetic one of KNOWN physics
(Burton, VBs) with process noise, measurement noise and random per-event u_e.
For each scenario, R realizations; in each, a fit and a stratified bootstrap
with B replicates. Measures:
  - coverage of the 95% CI of the ratios alpha_SC24/alpha_SC23 and tau_SC24/tau_SC23;
  - frequency of each verdict under the fixed decision criteria.

Scenarios:
  null     alpha and tau equal across cycles (the correct verdict is "equal" or "inconclusive")
  alpha09  alpha_SC24 = 0.9 * alpha_SC23 (the correct verdict is "lower (H2)")
  tau13    tau_SC24 = 1.3 * tau_SC23

Usage: python scripts/coverage_cycles.py INDEX R B WORKERS
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rc import estimator as F  # noqa: E402
from rc.data import PROC, RESULTS, load_5min  # noqa: E402
from rc.inference import CYCLES, _init_worker, _P, common_range, decide, save_panel  # noqa: E402

SCEN = {"null": ({}, {}), "alpha09": ({"SC24": 0.9}, {}), "tau13": ({}, {"SC24": 1.3})}
ALPHA, TAU, B_P = -4.0, 8.0, 8.0
SIG_P, SIG_M = 2.0, 1.0


def synth_Y(P, a_mult, t_mult, rng):
    E, L = P.Y.shape
    gname = np.array(P.groups)[P.g]
    alpha = ALPHA * np.array([a_mult.get(x, 1.0) for x in gname])
    tau = TAU * np.array([t_mult.get(x, 1.0) for x in gname])
    u = rng.normal(0, 8, E)
    x = rng.normal(-5, 8, E)
    Y = np.empty((E, L))
    for k in range(L):
        Y[:, k] = x + u + B_P * (P.S[:, k] - P.S[:, 0])
        x = x + F.DT_H * (alpha * P.Q[0, :, k] - x / tau) + rng.normal(0, SIG_P, E)
    Y += rng.normal(0, SIG_M, (E, L))
    return np.where(P.M, Y, np.nan)


def one_realization(args):
    scen, rep, B = args
    P0 = _P["panel"]
    a_mult, t_mult = SCEN[scen]
    rng = np.random.default_rng(1000 * rep + list(SCEN).index(scen))  # hash() varies between processes
    P = F.Panel(**{**P0.__dict__, "Y": synth_Y(P0, a_mult, t_mult, rng)})
    r = F.fit(P, "burton")
    x0 = r["theta"].to_numpy()
    draws = []
    for b in range(B):
        idx = np.concatenate([rng.choice(np.where(P.g == k)[0], (P.g == k).sum())
                              for k in range(len(P.groups))])
        draws.append(F.readable(F.fit(F.subset(P, idx), "burton", x0=x0, light=True)["theta"]))
    bs = pd.DataFrame(draws)
    ra = bs["alpha_VBs@SC24"] / bs["alpha_VBs@SC23"]
    rt = bs["tau_h@SC24"] / bs["tau_h@SC23"]
    true_a, true_t = a_mult.get("SC24", 1.0), t_mult.get("SC24", 1.0)
    da, dt = decide(ra), decide(rt)
    return dict(scen=scen, rep=rep, a_lo=da["lo"], a_hi=da["hi"], a_med=da["med"], a_verdict=da["verdict"],
                a_cover=bool(da["lo"] <= true_a <= da["hi"]), t_lo=dt["lo"], t_hi=dt["hi"], t_med=dt["med"],
                t_cover=bool(dt["lo"] <= true_t <= dt["hi"]))


def main(index_col, R, B, workers):
    out = RESULTS / "coverage" / "cycles"
    out.mkdir(parents=True, exist_ok=True)
    ev = pd.read_parquet(PROC / "events_thr1.parquet")
    ev = ev[(ev.vbs_valid >= 0.8) & (ev[f"{index_col.lower()}_valid"] >= 0.95) & ev.cycle.isin(CYCLES)
            & (ev.f_start >= "1996-08-01") & ~ev.after_rc_end]
    lo, hi = common_range(ev)
    ev = ev[(ev.vbs_max >= lo) & (ev.vbs_max <= hi)]
    d = load_5min(["VBs", "sqrtP", index_col], (ev.w_start.min() - pd.Timedelta("1D")).year,
                  ev.w_end.dt.year.max())
    P = F.prepare(ev, d, index_col, ["VBs"], 0, group_col="cycle")
    print(f"{len(P.n)} events {dict(zip(P.groups, np.bincount(P.g)))}; L={P.Y.shape[1]}", flush=True)
    folder = out / "panel"
    folder.mkdir(exist_ok=True)
    save_panel(P, folder)
    t = time.time()
    tasks = [(s, r, B) for s in SCEN for r in range(R)]
    with get_context("spawn").Pool(workers, initializer=_init_worker, initargs=(str(folder),)) as pool:
        rows = []
        for i, res in enumerate(pool.imap_unordered(one_realization, tasks)):
            rows.append(res)
            pd.DataFrame(rows).to_parquet(out / "coverage.parquet")
            print(f"[{i+1}/{len(tasks)}] {time.time()-t:.0f} s {res}", flush=True)
    df = pd.DataFrame(rows)
    summ = df.groupby("scen").agg(n=("rep", "size"), coverage_alpha=("a_cover", "mean"),
                                  coverage_tau=("t_cover", "mean"), a_med=("a_med", "median"),
                                  t_med=("t_med", "median"))
    verd = pd.crosstab(df["scen"], df["a_verdict"], normalize="index").round(2)
    print(summ.round(3).to_string()); print(verd.to_string())
    (out / "summary.json").write_text(json.dumps({"summary": summ.round(4).to_dict(),
                                                  "verdicts": verd.to_dict()}, indent=1))


if __name__ == "__main__":
    a = sys.argv
    main(a[1], int(a[2]), int(a[3]), int(a[4]))
