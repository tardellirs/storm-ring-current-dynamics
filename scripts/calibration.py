"""Synthetic calibration of the cycle and driver tests.

Usage: uv run python scripts/calibration.py CMD [options]

Subcommands:
  cycle_calib_gauss  cycle ratios on synthetic indices (SC23/SC24, common forcing range): null,
                     alpha_SC24 = 0.95 and 0.90 alpha_SC23, between-event heterogeneity, misspecified
                     coupling and mixed truth, Gaussian noise; coverage and verdict frequencies
  cycle_calib_resid  the same with noise transplanted from the residuals of the real fit
  driver_calib       mixed (VBs + Newell-P) truth with the same tau for all drivers, fitted with VBs,
                     Newell-P or both
  activity_coverage  coverage of the event-bootstrap intervals of the F1/F3 ratios on synthetic SMR with
                     the fitted tercile parameters as truth and real residuals (homogeneous and
                     heterogeneous truths)
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import replace  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rc import analysis as A  # noqa: E402
from rc import estimator as F  # noqa: E402
from rc import events as EV  # noqa: E402
from rc.data import RESULTS  # noqa: E402
from rc.analysis import (add_f, ashna_metric, data, dump, panel_dir, per_event, per_event_verdict, say,  # noqa: E402
                         stats_contrast, strat_idx)
from rc.events import evc_common, events  # noqa: E402
from rc.inference import chan, common_range, decide, load_panel, one_group  # noqa: E402
from rc.synthetic import lognorm_mult, real_resid, synth, synth_r, truth_Q, truths  # noqa: E402

OUT = RESULTS / "calibration"
A.OUT = OUT
WORKERS = 15


# ------------------------------------------------------------------ cycles
CYCLE_GAUSS_SCEN = {  # name: (truth, fit, alpha multiplier per cycle, per-event heterogeneity)
    "null": ("VBs", [0], {}, False),
    "a095": ("VBs", [0], {"SC24": 0.95}, False),
    "a090": ("VBs", [0], {"SC24": 0.90}, False),
    "het": ("VBs", [0], {}, True),
    "mis_dphip": ("dPhiP", [0], {}, False),
    "mix_vbs": ("mix", [0], {}, False),
    "mix_dphip": ("mix", [1], {}, False),
}

EXTRA = {"null", "het", "mix_vbs"}  # per-event fit and Ashna metric

def _w_cycle_calib_gauss(args):
    folder, scen, rep, B, t = args
    P0 = load_panel(folder)
    rng = np.random.default_rng(200_000 + 1000 * rep + list(CYCLE_GAUSS_SCEN).index(scen))
    nm, js, amul, het = CYCLE_GAUSS_SCEN[scen]
    gname = np.array(P0.groups)[P0.g]
    mult = np.array([amul.get(x, 1.0) for x in gname])
    tau = np.full(len(P0.n), t[nm]["tau"])
    if het:
        mult = mult * np.exp(rng.normal(0, 0.4, len(P0.n)))
        tau = tau * np.exp(rng.normal(0, 0.4, len(P0.n)))
    Y = synth(P0, truth_Q(P0, t, nm, mult), tau, t[nm]["b"], rng)
    P = chan(replace(P0, Y=Y), js)
    r = F.fit(P, "burton")
    x0 = r["theta"].to_numpy()
    c = P.inj[0]
    draws = []
    for _ in range(B):
        draws.append(F.readable(F.fit(F.subset(P, strat_idx(P, rng)), "burton", x0=x0, light=True)["theta"]))
    bs = pd.DataFrame(draws)
    out = dict(scen=scen, rep=rep)
    for k, col in [("a", f"alpha_{c}"), ("t", "tau_h")]:
        v = decide(bs[f"{col}@SC24"] / bs[f"{col}@SC23"])
        out.update({f"{k}_med": v["med"], f"{k}_lo": v["lo"], f"{k}_hi": v["hi"], f"{k}_verdict": v["verdict"]})
    if scen in EXTRA:
        pe = per_event(P)
        v, fb = per_event_verdict(pe, P.g, rng)
        out.update(pe_med=v["med"], pe_lo=v["lo"], pe_hi=v["hi"], pe_verdict=v["verdict"], pe_at_bound=fb)
        mins = np.array([np.nanmin(Y[e]) for e in range(len(P.n))])
        for cut, lab in [(-85, "cut85"), (np.inf, "all")]:
            rr, nsel, _ = ashna_metric(P, Y, cut, mins)
            out.update({f"ashna_{lab}": rr, f"ashna_{lab}_n": nsel})
    return out

def cmd_cycle_calib_gauss(a):
    ev = events(a.index)
    lo, hi = common_range(ev)
    evc = ev[(ev.vbs_max >= lo) & (ev.vbs_max <= hi) & ev.cycle.isin(["SC23", "SC24"])]
    d = data(evc, ["dPhiP", a.index])
    P = F.prepare(evc, d, a.index, ["VBs", "dPhiP"], 0, group_col="cycle")
    t = truths(P)
    say(f"cycle_calib_gauss {a.index}: {len(P.n)} SC23/SC24 events; truth {t}")
    folder = panel_dir("cycle_calib_gauss", P)
    tasks = [(folder, s, r, a.B, t) for s in CYCLE_GAUSS_SCEN for r in range(a.R)]
    rows, t0 = [], time.time()
    with get_context("spawn").Pool(a.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(_w_cycle_calib_gauss, tasks)):
            rows.append(res)
            if (i + 1) % 20 == 0 or i + 1 == len(tasks):
                pd.DataFrame(rows).to_parquet(OUT / "cycle_calib_gauss.parquet")
                say(f"   [{i+1}/{len(tasks)}] {time.time()-t0:.0f} s")
    df = pd.DataFrame(rows)
    true_a = {s: CYCLE_GAUSS_SCEN[s][2].get("SC24", 1.0) for s in CYCLE_GAUSS_SCEN}
    df["a_cover"] = [(r.a_lo <= true_a[r.scen] <= r.a_hi) for r in df.itertuples()]
    summ = {"truth": t,
            "alpha": df.groupby("scen")[["a_med", "a_cover"]].mean().round(4).to_dict(),
            "alpha_verdict": pd.crosstab(df.scen, df.a_verdict, normalize="index").round(3).to_dict(),
            "tau_verdict": pd.crosstab(df.scen, df.t_verdict, normalize="index").round(3).to_dict()}
    ex = df[df.scen.isin(EXTRA)]
    if len(ex):
        summ["per_event"] = {"med": ex.groupby("scen").pe_med.describe().round(4).to_dict(),
                             "verdict": pd.crosstab(ex.scen, ex.pe_verdict, normalize="index").round(3).to_dict(),
                             "at_bound": ex.groupby("scen").pe_at_bound.mean().round(3).to_dict()}
        summ["ashna"] = {c: ex.groupby("scen")[c].describe().round(4).to_dict()
                         for c in ["ashna_cut85", "ashna_all", "ashna_cut85_n"]}
    (OUT / "cycle_calib_gauss.json").write_text(json.dumps(summ, indent=1))
    say(json.dumps(summ, indent=1))

CYCLE_RESID_SCEN = {  # name: (truth, fit, alpha multiplier per cycle, heterogeneity)
    "null": ("VBs", [0], {}, False),
    "a095": ("VBs", [0], {"SC24": 0.95}, False),
    "a090": ("VBs", [0], {"SC24": 0.90}, False),
    "het": ("VBs", [0], {}, True),
    "mix_vbs": ("mix", [0], {}, False),
    "mix_dphip": ("mix", [1], {}, False),
}

EXTRA3 = {"null", "het", "mix_vbs"}

def _w_cycle_calib_resid(args):
    folder, scen, rep, B, t = args
    P0 = load_panel(folder)
    Rres = np.load(Path(folder) / "resid.npy")
    rng = np.random.default_rng(500_000 + 1000 * rep + list(CYCLE_RESID_SCEN).index(scen))
    nm, js, amul, het = CYCLE_RESID_SCEN[scen]
    gname = np.array(P0.groups)[P0.g]
    mult = np.array([amul.get(x, 1.0) for x in gname])
    tau = np.full(len(P0.n), t[nm]["tau"])
    if het:
        mult = mult * lognorm_mult(rng, len(P0.n))
        tau = tau * lognorm_mult(rng, len(P0.n))
    Y = synth_r(P0, truth_Q(P0, t, nm, mult), tau, t[nm]["b"], rng, Rres)
    P = chan(replace(P0, Y=Y), js)
    r = F.fit(P, "burton")
    x0 = r["theta"].to_numpy()
    c = P.inj[0]
    draws = [F.readable(F.fit(F.subset(P, strat_idx(P, rng)), "burton", x0=x0, light=True)["theta"])
             for _ in range(B)]
    bs = pd.DataFrame(draws)
    out = dict(scen=scen, rep=rep, rmse=float(r["rmse"]))
    for k, col in [("a", f"alpha_{c}"), ("t", "tau_h")]:
        v = decide(bs[f"{col}@SC24"] / bs[f"{col}@SC23"])
        out.update({f"{k}_med": v["med"], f"{k}_lo": v["lo"], f"{k}_hi": v["hi"], f"{k}_verdict": v["verdict"]})
    if scen in EXTRA3:
        pe = per_event(P)
        v, fb = per_event_verdict(pe, P.g, rng)
        out.update(pe_med=v["med"], pe_lo=v["lo"], pe_hi=v["hi"], pe_verdict=v["verdict"], pe_at_bound=fb)
    return out

def cmd_cycle_calib_resid(a):
    """cycle_calib_gauss with noise drawn from the real residuals."""
    ev = events(a.index)
    lo, hi = common_range(ev)
    evc = ev[(ev.vbs_max >= lo) & (ev.vbs_max <= hi) & ev.cycle.isin(["SC23", "SC24"])]
    d = data(evc, ["dPhiP", a.index])
    P = F.prepare(evc, d, a.index, ["VBs", "dPhiP"], 0, group_col="cycle")
    t = truths(P)
    Rres = real_resid(chan(P, [0]))
    say(f"cycle_calib_resid {a.index}: {len(P.n)} events; real RMSE {np.sqrt(np.nanmean(Rres**2)):.2f} nT; truth {t}")
    folder = panel_dir("cycle_calib_resid", P)
    np.save(Path(folder) / "resid.npy", Rres)
    tasks = [(folder, s, r, a.B, t) for s in CYCLE_RESID_SCEN for r in range(a.R)]
    rows, t0 = [], time.time()
    with get_context("spawn").Pool(a.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(_w_cycle_calib_resid, tasks)):
            rows.append(res)
            if (i + 1) % 20 == 0 or i + 1 == len(tasks):
                pd.DataFrame(rows).to_parquet(OUT / "cycle_calib_resid.parquet")
                say(f"   [{i+1}/{len(tasks)}] {time.time()-t0:.0f} s")
    df = pd.DataFrame(rows)
    true_a = {s: CYCLE_RESID_SCEN[s][2].get("SC24", 1.0) for s in CYCLE_RESID_SCEN}
    df["a_cover"] = [(r.a_lo <= true_a[r.scen] <= r.a_hi) for r in df.itertuples()]
    df["a_width"] = df.a_hi - df.a_lo
    summ = {"truth": t, "rmse_real": float(np.sqrt(np.nanmean(Rres ** 2))),
            "alpha": df.groupby("scen")[["a_med", "a_cover", "a_width", "rmse"]].mean().round(4).to_dict(),
            "alpha_verdict": pd.crosstab(df.scen, df.a_verdict, normalize="index").round(3).to_dict(),
            "tau_verdict": pd.crosstab(df.scen, df.t_verdict, normalize="index").round(3).to_dict()}
    ex = df[df.scen.isin(EXTRA3)]
    summ["per_event"] = {"med": ex.groupby("scen").pe_med.describe().round(4).to_dict(),
                         "verdict": pd.crosstab(ex.scen, ex.pe_verdict, normalize="index").round(3).to_dict(),
                         "at_bound": ex.groupby("scen").pe_at_bound.mean().round(3).to_dict()}
    (OUT / "cycle_calib_resid.json").write_text(json.dumps(summ, indent=1))
    say(json.dumps(summ, indent=1))


# ------------------------------------------------------------------ drivers
DRV_SCEN = {"mix_vbs": [0], "mix_dphip": [1], "mix_joint": [0, 1]}

def _w_driver_calib(args):
    folder, scen, rep, B, t = args
    P0 = load_panel(folder)
    rng = np.random.default_rng(300_000 + 1000 * rep + list(DRV_SCEN).index(scen))
    Y = synth(P0, truth_Q(P0, t, "mix"), t["mix"]["tau"], t["mix"]["b"], rng)
    P = chan(replace(P0, Y=Y), DRV_SCEN[scen])
    x0 = F.fit(P, "burton")["theta"].to_numpy()
    bs = pd.DataFrame([F.readable(F.fit(F.subset(P, strat_idx(P, rng)), "burton", x0=x0, light=True)["theta"])
                       for _ in range(B)])
    out = dict(scen=scen, rep=rep)
    for dd in ["sir_hss", "sheath"]:
        v = decide(bs[f"tau_h@{dd}"] / bs["tau_h@icme"])
        out.update({f"{dd}_med": v["med"], f"{dd}_lo": v["lo"], f"{dd}_hi": v["hi"], f"{dd}_verdict": v["verdict"],
                    f"{dd}_cover": bool(v["lo"] <= 1 <= v["hi"])})
    return out

def cmd_driver_calib(a):
    ev = events(a.index, drivers=True)
    d = data(ev, ["dPhiP", a.index])
    P = F.prepare(ev, d, a.index, ["VBs", "dPhiP"], 0, group_col="driver_final")
    t = truths(P)
    say(f"driver_calib {a.index}: {len(P.n)} events; mixed truth {t['mix']}")
    folder = panel_dir("driver_calib", P)
    tasks = [(folder, s, r, a.B, t) for s in DRV_SCEN for r in range(a.R)]
    rows = []
    with get_context("spawn").Pool(a.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(_w_driver_calib, tasks)):
            rows.append(res)
            if (i + 1) % 16 == 0:
                pd.DataFrame(rows).to_parquet(OUT / "driver_calib.parquet")
                say(f"   [{i+1}/{len(tasks)}]")
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / "driver_calib.parquet")
    summ = {"truth": t, "sir": df.groupby("scen")[["sir_hss_med", "sir_hss_cover"]].mean().round(4).to_dict(),
            "sheath": df.groupby("scen")[["sheath_med", "sheath_cover"]].mean().round(4).to_dict(),
            "sir_verdict": pd.crosstab(df.scen, df.sir_hss_verdict, normalize="index").round(3).to_dict()}
    (OUT / "driver_calib.json").write_text(json.dumps(summ, indent=1))
    say(json.dumps(summ, indent=1))


# ------------------------------------------------------------------ activity contrast
def _w_activity_coverage(args):
    folder, scen, prm_t, r, B = args
    P = load_panel(folder)
    Rres = np.load(Path(folder) / "Rres.npy")
    rng = np.random.default_rng(750_000 + r + 10_000 * (scen == "het"))
    a_e = np.array([prm_t["alpha"][P.groups[k]] for k in P.g])
    t_e = np.array([prm_t["tau"][P.groups[k]] for k in P.g])
    if scen == "het":
        a_e = a_e * lognorm_mult(rng, len(a_e)); t_e = t_e * lognorm_mult(rng, len(t_e))
    Y = synth_r(P, a_e[:, None] * P.Q[0], t_e, prm_t["b"], rng, Rres)
    Ps = replace(P, Y=np.where(P.M, Y, np.nan))
    lab = np.array([P.groups[k] for k in P.g])
    rr = stats_contrast(Ps, lab, "F3", B, 750_500 + r)["F1/F3"]
    return {"scen": scen, "rep": r, **{f"{q}_{k}": rr[q][k] for q in ("tau", "alpha", "gain") for k in ("med", "lo", "hi")}}

def cmd_activity_coverage(a):
    """Coverage of the event-bootstrap 95% CI of the F1/F3 ratios (τ, α, gain) on synthetic SMR indices with the
    fitted tercile parameters as truth, real residuals; homogeneous and heterogeneous (σ = 0.4 in α and τ) truths."""
    ev, _ = add_f(evc_common("SMR"))
    d = data(ev, ["SMR"])
    P = F.prepare(ev, d, "SMR", ["VBs"], 0, group_col="fq")
    folder = panel_dir("cover", P)
    np.save(Path(folder) / "Rres.npy", real_resid(P))
    th = F.readable(F.fit(P, "burton")["theta"])
    prm = {"alpha": {g: th[f"alpha_VBs@{g}"] for g in P.groups}, "tau": {g: th[f"tau_h@{g}"] for g in P.groups},
           "b": float(F.readable(F.fit(one_group(P), "burton")["theta"])["b"])}
    truth = {"tau": prm["tau"]["F1"] / prm["tau"]["F3"], "alpha": prm["alpha"]["F1"] / prm["alpha"]["F3"]}
    truth["gain"] = truth["tau"] * truth["alpha"]
    tasks = [(folder, sc, prm, r, a.B) for sc in ("hom", "het") for r in range(a.R)]
    with get_context("spawn").Pool(a.workers) as pool:
        rows = pool.map(_w_activity_coverage, tasks)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / "activity_coverage_SMR.parquet")
    summ = {"truth": truth, "R": a.R, "B": a.B}
    for sc, g in df.groupby("scen"):
        summ[sc] = {}
        for q in ("tau", "alpha", "gain"):
            cov = float(((g[f"{q}_lo"] <= truth[q]) & (g[f"{q}_hi"] >= truth[q])).mean())
            summ[sc][q] = {"coverage": cov, "median_est": float(g[f"{q}_med"].median()),
                           "mean_width": float((g[f"{q}_hi"] - g[f"{q}_lo"]).mean()),
                           "sd_est": float(g[f"{q}_med"].std())}
        say(f"activity_coverage {sc}: {summ[sc]}")
    dump("activity_coverage_SMR", summ)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=sorted(n[4:] for n in list(globals()) if n.startswith("cmd_")))
    ap.add_argument("--B", type=int, default=1000, help="bootstrap replicates")
    ap.add_argument("--R", type=int, default=200, help="synthetic realizations")
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--index", default="SMR", help="SMR, SYM_H or Dst")
    ap.add_argument("--frac", type=float, default=1.0, help="random fraction of the events (quick tests)")
    a = ap.parse_args()
    WORKERS = A.WORKERS = a.workers
    EV.FRAC = a.frac
    OUT.mkdir(parents=True, exist_ok=True)
    say(f"\n===== {time.strftime('%Y-%m-%d %H:%M')} {a.cmd} B={a.B} R={a.R} index={a.index}")
    t0 = time.time()
    globals()[f"cmd_{a.cmd}"](a)
    say(f"done {a.cmd} ({(time.time() - t0) / 60:.1f} min)")
