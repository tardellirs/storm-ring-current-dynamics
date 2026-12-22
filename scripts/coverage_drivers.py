"""Calibration of R2: is the per-driver tau biased when the injection is misspecified?

Uses the real events with a driver label (ICME, sheath and SIR/HSS, all
cycles), the real forcing and the real labels. The index is replaced by a
synthetic Burton index with **the same tau for all drivers**, so any
tau_driver/tau_ICME ratio different from 1 is an artifact. Each realization
fits a Burton model per driver and runs a stratified bootstrap.

Scenarios (truth -> fitted model):
  vbs_vbs     injection alpha*VBs -> fit with VBs (correct specification; coverage)
  vbsP_vbs    injection (alpha + gamma_P z_P)*VBs, with gamma_P from H-mec -> fit with VBs without P
  dphip_vbs   injection alpha'*dPhi/dt*sqrt(P) (Newell-P) -> fit with VBs
  vbs_dphip   injection alpha*VBs -> fit with Newell-P

The true parameters come from a single-group Burton fit to the real SMR with
each coupling function. Process and measurement noise are the same as in the
cycle calibration.

Usage: python scripts/coverage_drivers.py INDEX R B WORKERS
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import replace  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rc import estimator as F  # noqa: E402
from rc.data import PROC, RESULTS, load_5min  # noqa: E402
from rc.inference import CYCLES, DRIVERS, _init_worker, _P, decide, save_panel  # noqa: E402

SIG_P, SIG_M = 2.0, 1.0
GAMMA_P = -0.52          # H-mec, SMR, VBs: nT/h per mV/m per standard deviation of P
SCEN = ["vbs_vbs", "vbsP_vbs", "dphip_vbs", "vbs_dphip"]


def synth_Y(P, truth, scen, rng):
    """P tem inj = [VBs, dPhiP] e Z[:, 0] = z_P."""
    E, L = P.Y.shape
    if scen.startswith("dphip"):
        a, tau, b = truth["dPhiP"]
        Qt = a * P.Q[1]
    else:
        a, tau, b = truth["VBs"]
        alpha_e = a + (GAMMA_P * P.Z[:, 0] if scen == "vbsP_vbs" else np.zeros(E))
        Qt = alpha_e[:, None] * P.Q[0]
    u = rng.normal(0, 8, E)
    x = rng.normal(-5, 8, E)
    Y = np.empty((E, L))
    for k in range(L):
        Y[:, k] = x + u + b * (P.S[:, k] - P.S[:, 0])
        x = x + F.DT_H * (Qt[:, k] - x / tau) + rng.normal(0, SIG_P, E)
    Y += rng.normal(0, SIG_M, (E, L))
    return np.where(P.M, Y, np.nan)


def fit_panel(P, scen):
    j = 1 if scen.endswith("dphip") else 0
    return replace(P, Q=np.ascontiguousarray(P.Q[[j]]), inj=[P.inj[j]], Z=P.Z[:, :0], mods=[])


def one_realization(args):
    scen, rep, B, truth = args
    P0 = _P["panel"]
    rng = np.random.default_rng(10_000 + 1000 * rep + SCEN.index(scen))
    P = fit_panel(replace(P0, Y=synth_Y(P0, truth, scen, rng)), scen)
    r = F.fit(P, "burton")
    x0 = r["theta"].to_numpy()
    draws = []
    for _ in range(B):
        idx = np.concatenate([rng.choice(np.where(P.g == k)[0], (P.g == k).sum())
                              for k in range(len(P.groups))])
        draws.append(F.readable(F.fit(F.subset(P, idx), "burton", x0=x0, light=True)["theta"]))
    bs = pd.DataFrame(draws)
    out = dict(scen=scen, rep=rep)
    for d in ["sir_hss", "sheath"]:
        v = decide(bs[f"tau_h@{d}"] / bs["tau_h@icme"])
        out.update({f"t_{d}_med": v["med"], f"t_{d}_lo": v["lo"], f"t_{d}_hi": v["hi"],
                    f"t_{d}_verdict": v["verdict"], f"t_{d}_cover": bool(v["lo"] <= 1 <= v["hi"])})
    return out


def main(index_col, R, B, workers):
    out = RESULTS / "coverage" / "drivers"
    out.mkdir(parents=True, exist_ok=True)
    ev = pd.read_parquet(PROC / "events_thr1.parquet")
    ev = ev[(ev.vbs_valid >= 0.8) & (ev[f"{index_col.lower()}_valid"] >= 0.95) & ev.cycle.isin(CYCLES)
            & (ev.f_start >= "1996-08-01") & ~ev.after_rc_end & ev.driver_final.isin(DRIVERS)].copy()
    d = load_5min(["VBs", "dPhiP", "sqrtP", "P", index_col], (ev.w_start.min() - pd.Timedelta("1D")).year,
                  ev.w_end.dt.year.max())
    ev["mod_P"] = [d.loc[a:b, "P"].median() for a, b in zip(ev.f_start, ev.f_end)]
    P = F.prepare(ev, d, index_col, ["VBs", "dPhiP"], 0, group_col="driver_final", mod_cols=["mod_P"])
    print(f"{len(P.n)} events {dict(zip(P.groups, np.bincount(P.g)))}; L={P.Y.shape[1]}", flush=True)
    # Truth: single-group Burton fit to the real index, for each coupling
    truth = {}
    for j, c in enumerate(P.inj):
        P1 = replace(P, Q=np.ascontiguousarray(P.Q[[j]]), inj=[c], Z=P.Z[:, :0], mods=[],
                     g=np.zeros_like(P.g), groups=["all"])
        th = F.readable(F.fit(P1, "burton")["theta"])
        truth[c] = (float(th[f"alpha_{c}"]), float(th["tau_h"]), float(th["b"]))
    print("truth:", truth, flush=True)
    folder = out / "panel"
    folder.mkdir(exist_ok=True)
    save_panel(P, folder)
    t = time.time()
    tasks = [(s, r, B, truth) for s in SCEN for r in range(R)]
    rows = []
    with get_context("spawn").Pool(workers, initializer=_init_worker, initargs=(str(folder),)) as pool:
        for i, res in enumerate(pool.imap_unordered(one_realization, tasks)):
            rows.append(res)
            pd.DataFrame(rows).to_parquet(out / "coverage_driver.parquet")
            print(f"[{i+1}/{len(tasks)}] {time.time()-t:.0f} s {res['scen']} "
                  f"sir/icme {res['t_sir_hss_med']:.3f} {res['t_sir_hss_verdict']} | "
                  f"sheath/icme {res['t_sheath_med']:.3f} {res['t_sheath_verdict']}", flush=True)
    df = pd.DataFrame(rows)
    summ = df.groupby("scen").agg(n=("rep", "size"),
                                  sir_med=("t_sir_hss_med", "median"), sir_cover=("t_sir_hss_cover", "mean"),
                                  sheath_med=("t_sheath_med", "median"), sheath_cover=("t_sheath_cover", "mean"))
    verd = pd.crosstab(df["scen"], df["t_sir_hss_verdict"], normalize="index").round(2)
    print(summ.round(3).to_string()); print(verd.to_string())
    (out / "summary.json").write_text(json.dumps({"truth": truth, "summary": summ.round(4).to_dict(),
                                                  "verdicts_sir": verd.to_dict()}, indent=1))


if __name__ == "__main__":
    a = sys.argv
    main(a[1], int(a[2]), int(a[3]), int(a[4]))
