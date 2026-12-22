"""Parameter-recovery test of the output-error estimator on synthetic data.

Uses the REAL forcing of the events (VBs, sqrt(P)) in a given period and
generates synthetic indices with known parameters, process noise (a random
walk added at every 5-min step), measurement noise and random resting levels
u_e, then checks that rc.estimator recovers the parameters.

Scenarios:
  A  one group, Burton alpha = -4, tau = 8 h, b = 8
  B  two groups with IDENTICAL parameters (the estimator must not invent a difference)
  C  two groups with tau = 8 h and tau = 12 h (the estimator must detect the difference)

Groups in B and C are drawn at random per event (half each), unrelated to
the physics.

Usage: uv run python scripts/estimator_recovery.py [YEAR0 YEAR1]
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rc.estimator import DT_H, fit, prepare, readable  # noqa: E402
from rc.data import PROC, RESULTS, load_5min  # noqa: E402


def synth(P, alpha, tau, b, sig_p, sig_m, rng, tau_by_group=None):
    E, L = P.Y.shape
    taus = np.full(E, tau) if tau_by_group is None else np.array(tau_by_group)[P.g]
    u = rng.normal(0, 8, E)
    x = rng.normal(-5, 8, E)  # initial residual ring current
    Y = np.full((E, L), np.nan)
    for k in range(L):
        Y[:, k] = x + u + b * (P.S[:, k] - P.S[:, 0])
        x = x + DT_H * (alpha * P.Q[0, :, k] - x / taus) + rng.normal(0, sig_p, E)
    Y = Y + rng.normal(0, sig_m, (E, L))
    P.Y = np.where(P.M, Y, np.nan)
    return P


def equation_error(P, block=12):
    """Burton parameters by equation error on the same panel: for blocks of `block` 5-min steps,
    regress the change of the index on the integrals of the forcing and of the index and on the
    change of sqrt(P), with a free intercept per event (removed by demeaning within events)."""
    w = np.ones(block + 1)
    w[[0, -1]] = 0.5
    rows, eid = [], []
    for i in range(len(P.n)):
        Y, Q, S = P.Y[i, :P.n[i]], P.Q[0, i, :P.n[i]], P.S[i, :P.n[i]]
        for j in range((P.n[i] - 1) // block):
            sl = slice(j * block, j * block + block + 1)
            y = Y[sl]
            if not np.isfinite(y).all():
                continue
            rows.append([y[-1] - y[0], DT_H * (w @ Q[sl]), DT_H * (w @ y), S[sl][-1] - S[sl][0], DT_H * (w @ S[sl])])
            eid.append(i)
    df = pd.DataFrame(rows, columns=["dY", "Q", "Y", "dS", "S"])
    dm = df - df.groupby(np.array(eid)).transform("mean")
    A = dm[["Q", "Y", "dS", "S"]].to_numpy()
    c = np.linalg.lstsq(A, dm["dY"].to_numpy(), rcond=None)[0]
    return {"alpha": round(float(c[0]), 3), "tau": round(float(-1 / c[1]), 3), "b": round(float(c[2]), 3)}


def main(y0=1998, y1=2001):
    ev = pd.read_parquet(PROC / "events_thr1.parquet")
    ev = ev[(ev.w_start >= f"{y0}-01-02") & (ev.w_end < f"{y1}-12-30")
            & (ev.vbs_valid >= 0.8) & (ev.sym_h_valid >= 0.95)].copy()
    rng = np.random.default_rng(42)
    ev["grp"] = np.where(rng.random(len(ev)) < 0.5, "g1", "g2")
    d = load_5min(["VBs", "sqrtP", "SYM_H"], y0 - 1, y1)
    out = []
    for sig_p, sig_m in [(0.0, 0.0), (1.15, 1.0), (2.0, 1.0)]:
        for scen in ["A", "B", "C"]:
            P = prepare(ev, d, "SYM_H", ["VBs"], lag_min=0, group_col=None if scen == "A" else "grp")
            tg = [8.0, 12.0] if scen == "C" else None
            P = synth(P, -4.0, 8.0, 8.0, sig_p, sig_m, np.random.default_rng(7), tau_by_group=tg)
            t = time.time()
            r = fit(P, "burton")
            th = readable(r["theta"]).round(2).to_dict()
            print(f"process noise {sig_p} measurement {sig_m} | scenario {scen} | {len(P.n)} events | "
                  f"{time.time()-t:.0f} s, {r['nfev']} evaluations | {th}", flush=True)
            row = {"process_noise": sig_p, "measurement_noise": sig_m, "scenario": scen,
                   "events": int(len(P.n)), "output_error": th}
            if scen == "A":
                row["equation_error"] = equation_error(P)
                print(f"  equation error: {row['equation_error']}", flush=True)
            out.append(row)
    o = RESULTS / "estimator_recovery"
    o.mkdir(parents=True, exist_ok=True)
    (o / "recovery.json").write_text(json.dumps({"years": [y0, y1], "truth": {"alpha": -4.0, "tau": 8.0, "b": 8.0},
                                               "runs": out}, indent=1))


if __name__ == "__main__":
    a = sys.argv
    main(int(a[1]), int(a[2])) if len(a) > 2 else main()
