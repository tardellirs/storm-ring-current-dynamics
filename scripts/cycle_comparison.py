"""Cycle comparison of injection efficiency, decay time and storm gain (H1-H3).

Usage: uv run python scripts/cycle_comparison.py CMD [options]

Subcommands:
  joint                 joint VBs + Newell-P injection (Burton) for the cycles and the drivers, SMR,
                        SYM-H and Dst, with the effective alpha and the single-channel RMSE
  storm_gain            alpha*tau ratios between cycles from the stored bootstrap draws of main_fits
  common_window         cycle ratios with a common post-forcing window (24 h, 48 h)
  threshold             coupling threshold Q = max(VBs - Ec, 0): Ec grid, bootstrap at 0.5 mV/m and at
                        the best Ec, and by forcing tercile
  matched_forcing       SC24 events matched 1:1 to SC23 events in log peak VBs, log integrated VBs
                        and log duration
  cycle_by_forcing      alpha24/23 per forcing tercile within the common range, with per-event fits
  by_forcing_bin        cycle ratios by bin of peak VBs including events beyond the common range,
                        with VBs and joint injection, and by driver class with joint injection
  block                 27-day block bootstrap within cycles, all couplings, Burton and OBM
  block_long            81-day and 365-day block bootstrap for the cycle and F10.7 contrasts
  index_paired          SMR, SYM-H and Dst on the same events with the same resamples
  monitor               alpha24/23 on single-monitor subsets (ACE only, Wind only), tercile panel
  monitor_boot          the same with the stratified event bootstrap on the common forcing range
  isolated              events >= 12 h and >= 24 h after the previous forcing, all windows and a
                        common 24-h window
  storm_subsets         storm-like subsets selected by forcing: predicted index minimum <= -30,
                        -50 and -100 nT (pooled regression on the forcing); index-minimum distribution
  storm_subsets_common  the same inside the common forcing range
  data_gaps             solar wind validity by cycle and the ratios with >= 95% valid VBs
  shared_b              pressure coefficient b shared by all cycles
  explained_variance    variance explained by the model against a rest level and pressure-only fit
  published_models      Burton et al. (1975) and O'Brien & McPherron (2000) run on the events:
                        RMSE by cycle and a cycle scale factor with event bootstrap
  matched_conditions    median P_dyn and Alfven Mach number in SC23/SC24 events matched in forcing
  driver_mix            driver labels of the events by cycle
  observed_storms       index minima by cycle; cycle ratios for storms with minimum <= -50 nT
  nonlinear_coupling    power-law and saturating transforms of VBs: pooled RMSE and cycle ratios by forcing bin
  coupling_gaps         coupling gaps interpolated instead of set to zero, and events with >= 95% valid VBs
  descriptive           event statistics quoted in the text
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
from rc.analysis import (HI_T, LO_T, add_f, boot, cycle_fit, data, dump, fmt, fq_test, panel_dir,  # noqa: E402
                         pool_map, post24, predicted_min, ratios, run_variants, say, show, strat_idx,
                         tercile_panel)
from rc.data import RESULTS, f107_series  # noqa: E402
from rc.events import evc_common, events  # noqa: E402
from rc.inference import DRIVERS, chan, common_range, decide, load_panel, one_group  # noqa: E402

OUT = RESULTS / "cycle_comparison"
A.OUT = OUT
WORKERS = 15


# ------------------------------------------------------------------ joint
def cmd_joint(a):
    summ = {}
    for ix in ["SMR", "SYM_H", "Dst"]:
        summ[ix] = {}
        ev = events(ix)
        d = data(ev, ["dPhiP", ix])
        # R2: per driver
        evd = ev[ev.driver_final.isin(DRIVERS)]
        P = F.prepare(evd, d, ix, ["VBs", "dPhiP"], 0, group_col="driver_final")
        r = F.fit(P, "burton")
        bs = boot(f"joint_R2_{ix}", P, "burton", a.B, a.workers, 80_000)
        bs.to_parquet(OUT / f"joint_R2_{ix}.parquet")
        res = {"point": F.readable(r["theta"]).round(4).to_dict(), "rmse": r["rmse"], "n": int(len(P.n))}
        for dd in ["sir_hss", "sheath"]:
            res[f"{dd}/icme"] = ratios(bs, dd, "icme", ["tau_h", "alpha_VBs", "alpha_dPhiP"])
        rmse1 = {c: F.fit(chan(P, [j]), "burton")["rmse"] for j, c in enumerate(P.inj)}
        res["rmse_single"] = rmse1
        summ[ix]["R2"] = res
        say(f"joint R2 {ix} n={len(P.n)} RMSE {r['rmse']:.3f} (VBs {rmse1['VBs']:.3f}, dPhiP {rmse1['dPhiP']:.3f}) | "
            f"τ sir/icme {fmt(res['sir_hss/icme']['tau_h'])} | τ sheath/icme {fmt(res['sheath/icme']['tau_h'])}")
        # H: per cycle, common range
        lo, hi = common_range(ev)
        evc = ev[(ev.vbs_max >= lo) & (ev.vbs_max <= hi)]
        P = F.prepare(evc, d, ix, ["VBs", "dPhiP"], 0, group_col="cycle")
        r = F.fit(P, "burton")
        bs = boot(f"joint_H_{ix}", P, "burton", a.B, a.workers, 81_000)
        res = {"point": F.readable(r["theta"]).round(4).to_dict(), "rmse": r["rmse"], "n": int(len(P.n))}
        for c in ["SC24", "SC25"]:
            res[f"{c}/SC23"] = ratios(bs, c, "SC23", ["tau_h", "alpha_VBs", "alpha_dPhiP"])
            # effective efficiency: mean response to the mean forcing of each channel in cycle 23
            q = P.Q[:, P.g == 0][:, P.M[P.g == 0]].mean(1)
            eff = lambda g: bs[f"alpha_VBs@{g}"] * q[0] + bs[f"alpha_dPhiP@{g}"] * q[1]  # noqa: E731
            res[f"{c}/SC23"]["alpha_eff"] = decide(eff(c) / eff("SC23"))
        summ[ix]["H"] = res
        say(f"joint H {ix} n={len(P.n)} | α_eff 24/23 {fmt(res['SC24/SC23']['alpha_eff'])} | "
            f"τ 24/23 {fmt(res['SC24/SC23']['tau_h'])} | α_eff 25/23 {fmt(res['SC25/SC23']['alpha_eff'])}")
        (OUT / "joint.json").write_text(json.dumps(summ, indent=1))


# ------------------------------------------------------------------ storm gain, windows, threshold, matched forcing
def cmd_storm_gain(a):
    summ = {}
    for ix in ["SMR", "SYM_H", "Dst"]:
        for cpl in ["VBs", "EKL", "dPhi", "dPhiP"]:
            for dec in ["burton", "obm"]:
                f = RESULTS / "main_fits" / ix / f"H_{cpl}_{dec}.parquet"
                if not f.exists():
                    continue
                bs = pd.read_parquet(f)
                tc = "tau_h" if dec == "burton" else "tau0_h"
                al = bs[f"alpha_{cpl}@SC24"] / bs[f"alpha_{cpl}@SC23"]
                ta = bs[f"{tc}@SC24"] / bs[f"{tc}@SC23"]
                r = {"alpha": decide(al), "tau": decide(ta), "gain": decide(al * ta),
                     "corr_alpha_tau": float(np.corrcoef(al, ta)[0, 1])}
                summ[f"{ix}_{cpl}_{dec}"] = r
                say(f"storm_gain {ix:5s} {cpl:5s} {dec:6s}: α {fmt(r['alpha'])} | τ {fmt(r['tau'])} | "
                    f"ατ {fmt(r['gain'])} | corr {r['corr_alpha_tau']:+.2f}")
    dump("storm_gain", summ)

def cmd_common_window(a):
    ev = evc_common(a.index)
    d = data(ev, ["dPhiP", a.index])
    post = (ev.w_end - ev.f_end) / pd.Timedelta("1h")
    pre = (ev.f_start - ev.w_start) / pd.Timedelta("1h")
    summ = {"post_h_median": ev.assign(p=post).groupby("cycle").p.median().to_dict()}
    say(f"common_window {a.index}: post-forcing window median by cycle {summ['post_h_median']}")
    variants = {"base": ev}
    for W in (24, 48):
        e = ev[(post >= W) & (pre >= 6)].copy()
        e["w_end"] = e.f_end + pd.Timedelta(f"{W}h")
        variants[f"post{W}"] = e
        e2 = e[e.prev_gap_h.isna() | (e.prev_gap_h >= 12)]
        variants[f"post{W}_iso12"] = e2
    for name, e in variants.items():
        summ[name] = {}
        for inj, dec in [(["VBs"], "burton"), (["VBs"], "obm"), (["dPhiP"], "burton"), (["VBs", "dPhiP"], "burton")]:
            key = "+".join(inj) + "_" + dec
            B = a.B if key == "VBs_burton" else a.B // 2
            res = cycle_fit(f"win_{name}_{key}", e, d, a.index, inj, dec, B, 110_000)
            summ[name][key] = res
            show(f"common_window {name} {key}", res)
            dump(f"common_window_{a.index}", summ)

def cmd_threshold(a):
    ev = evc_common(a.index)
    d = data(ev, [a.index])
    grid = [0.0, 0.25, 0.5, 0.75, 1.0]
    for x in grid:
        d[f"VBs_ec{x}"] = (d["VBs"] - x).clip(lower=0)
    summ = {"grid": {}}
    for x in grid:
        P = F.prepare(ev, d, a.index, [f"VBs_ec{x}"], 0, group_col="cycle")
        for dec in ["burton", "obm"]:
            r = F.fit(P, dec)
            th = F.readable(r["theta"])
            summ["grid"][f"{x}_{dec}"] = {"rmse": float(r["rmse"]),
                                         "alpha24/23": float(th[f"alpha_VBs_ec{x}@SC24"] / th[f"alpha_VBs_ec{x}@SC23"])}
            say(f"threshold {x:4.2f} {dec:6s}: RMSE {r['rmse']:.4f}  α24/23 {summ['grid'][f'{x}_{dec}']['alpha24/23']:.3f}")
    dump(f"threshold_{a.index}", summ)
    best = min(grid, key=lambda x: summ["grid"][f"{x}_burton"]["rmse"])
    summ["best_burton"] = best
    for x in sorted({0.5, best}):
        for dec in ["burton", "obm"]:
            res = cycle_fit(f"ec{x}_{dec}", ev, d, a.index, [f"VBs_ec{x}"], dec, a.B, 120_000)
            res = {k.replace(f"VBs_ec{x}", "VBs"): v for k, v in res.items()}
            summ[f"ec{x}_{dec}"] = res
            show(f"threshold {x} {dec}", res)
            dump(f"threshold_{a.index}", summ)
    edges = ev.vbs_max.quantile([0, 1 / 3, 2 / 3, 1]).to_numpy()
    ev["fbin"] = pd.cut(ev.vbs_max, edges, labels=["T1", "T2", "T3"], include_lowest=True).astype(str)
    for tb in ["T1", "T2", "T3"]:
        res = cycle_fit(f"ec0.5_{tb}", ev[ev.fbin == tb], d, a.index, ["VBs_ec0.5"], "burton", a.B // 2, 121_000)
        summ[f"ec0.5_burton_{tb}"] = res
        show(f"threshold 0.5 burton {tb}", res)
        dump(f"threshold_{a.index}", summ)

def cmd_matched_forcing(a):
    ev = evc_common(a.index)
    ev = ev[ev.cycle.isin(["SC23", "SC24"])].copy()
    X = np.column_stack([np.log(ev.vbs_max), np.log(ev.vbs_int), np.log(ev.dur_h)])
    X = (X - X.mean(0)) / X.std(0)
    i23, i24 = np.where(ev.cycle == "SC23")[0], np.where(ev.cycle == "SC24")[0]
    rng = np.random.default_rng(5)
    used, pairs, cal = np.zeros(len(ev), bool), [], 0.2
    for j in rng.permutation(i24):
        dist = np.sqrt(((X[i23] - X[j]) ** 2).sum(1))
        dist[used[i23]] = np.inf
        k = int(np.argmin(dist))
        if dist[k] <= cal:
            used[i23[k]] = True
            pairs.append((j, i23[k]))
    keep = np.array([p for pr in pairs for p in pr])
    em = ev.iloc[np.sort(keep)]

    def smd(e):
        out = {}
        for c in ["vbs_max", "vbs_int", "dur_h"]:
            x, y = np.log(e.loc[e.cycle == "SC24", c]), np.log(e.loc[e.cycle == "SC23", c])
            out[c] = float((x.mean() - y.mean()) / np.sqrt((x.var() + y.var()) / 2))
        return out
    summ = {"n_pairs": len(pairs), "n_SC24_total": int(len(i24)), "caliper_sd": cal,
            "smd_before": smd(ev), "smd_after": smd(em)}
    say(f"matched_forcing {a.index}: {len(pairs)} of {len(i24)} SC24 events matched; SMD before "
        f"{summ['smd_before']}, after {summ['smd_after']}")
    d = data(em, ["dPhiP", a.index])
    for inj, dec in [(["VBs"], "burton"), (["VBs"], "obm"), (["dPhiP"], "burton"), (["VBs", "dPhiP"], "burton")]:
        key = "+".join(inj) + "_" + dec
        res = cycle_fit(f"match_{key}", em, d, a.index, inj, dec, a.B if key == "VBs_burton" else a.B // 2, 130_000)
        summ[key] = res
        show(f"matched_forcing {key}", res)
        dump(f"matched_forcing_{a.index}", summ)


# ------------------------------------------------------------------ forcing dependence
def cmd_cycle_by_forcing(a):
    """alpha24/23 per forcing tercile (vbs_max) within the common range: does the cycle
    effect depend on the forcing regime (Yamauchi 2015: deficit in the weak-forcing regime)?
    Also the median of the per-event fits per tercile (a different estimand)."""
    ev = events(a.index)
    lo, hi = common_range(ev)
    evc = ev[(ev.vbs_max >= lo) & (ev.vbs_max <= hi)].copy()
    edges = evc.vbs_max.quantile([0, 1 / 3, 2 / 3, 1]).to_numpy()
    evc["fbin"] = pd.cut(evc.vbs_max, edges, labels=["T1", "T2", "T3"], include_lowest=True).astype(str)
    d = data(evc, ["dPhi", "dPhiP", a.index])
    summ = {"edges": [float(x) for x in edges]}
    pe_all = pd.read_parquet(RESULTS / "per_event" / a.index / "per_event_burton.parquet") \
        if (RESULTS / "per_event" / a.index / "per_event_burton.parquet").exists() else None
    for tb in ["T1", "T2", "T3"]:
        e = evc[evc.fbin == tb]
        summ[tb] = {"n": e.cycle.value_counts().to_dict()}
        for inj, dec in [(["VBs"], "burton"), (["VBs"], "obm"), (["dPhi"], "burton"), (["VBs", "dPhiP"], "burton")]:
            P = F.prepare(e, d, a.index, inj, 0, group_col="cycle")
            key = "+".join(inj) + "_" + dec
            bs = boot(f"cycle_by_forcing_{tb}_{key}", P, dec, a.B, a.workers, 99_000)
            col = "tau_h" if dec == "burton" else "tau0_h"
            if len(inj) == 1:
                ra = lambda c: bs[f"alpha_{inj[0]}@{c}"]  # noqa: E731
            else:
                q = P.Q[:, P.g == 0][:, P.M[P.g == 0]].mean(1)
                ra = lambda c: bs[f"alpha_VBs@{c}"] * q[0] + bs[f"alpha_dPhiP@{c}"] * q[1]  # noqa: E731
            res = {f"alpha_{c}/SC23": decide(ra(c) / ra("SC23")) for c in ["SC24", "SC25"]}
            res.update({f"tau_{c}/SC23": decide(bs[f"{col}@{c}"] / bs[f"{col}@SC23"]) for c in ["SC24", "SC25"]})
            summ[tb][key] = res
            say(f"cycle_by_forcing {tb} [{e.vbs_max.min():.2f},{e.vbs_max.max():.2f}] {key:14s} n={len(P.n)}: "
                f"α24/23 {fmt(res['alpha_SC24/SC23'])} | τ24/23 {fmt(res['tau_SC24/SC23'])} | α25/23 {fmt(res['alpha_SC25/SC23'])}")
        if pe_all is not None:
            pe = pe_all[pe_all.event.isin(e.event)]
            pe = pe[(pe.tau_h > LO_T * 1.01) & (pe.tau_h < HI_T * 0.99)]
            rng = np.random.default_rng(99_500)
            a23, a24 = pe[pe.cycle == "SC23"].alpha.to_numpy(), pe[pe.cycle == "SC24"].alpha.to_numpy()
            r = [np.median(rng.choice(a24, len(a24))) / np.median(rng.choice(a23, len(a23))) for _ in range(2000)]
            summ[tb]["per_event_median"] = decide(np.array(r))
            say(f"   {tb} per-event median α24/23 {fmt(summ[tb]['per_event_median'])}")
        (OUT / f"cycle_by_forcing_{a.index}.json").write_text(json.dumps(summ, indent=1))

def cmd_by_forcing_bin(a):
    ev = events(a.index)
    ev = ev[ev.cycle.isin(["SC23", "SC24"])]
    d = data(ev, ["dPhiP", a.index])
    lo, hi = common_range(events(a.index))
    bins = [0, 1.5, 2.2, 3.5, hi, np.inf]
    ev["fb"] = pd.cut(ev.vbs_max, bins, labels=["b1", "b2", "b3", "b4", "beyond"]).astype(str)
    summ = {"bins": bins[1:-1]}
    for inj in (["VBs"], ["VBs", "dPhiP"]):
        key = "+".join(inj)
        summ[key] = {}
        for b, e in ev.groupby("fb"):
            res = cycle_fit(f"h3f_{key}_{b}", e, d, a.index, inj, "burton", a.B, 400_000 + len(b))
            summ[key][b] = res
            show(f"h3force {key} {b}", res)
            dump(f"by_forcing_bin_{a.index}", summ)
    evc = evc_common(a.index)
    evc = evc[evc.cycle.isin(["SC23", "SC24"])]
    for drv, sel in {"SIR": ["sir_hss"], "CME+sheath": ["icme", "sheath"]}.items():
        e = evc[evc.driver_final.isin(sel)]
        res = cycle_fit(f"h3f_drv_{drv}", e, d, a.index, ["VBs", "dPhiP"], "burton", a.B, 410_000 + len(drv))
        summ[f"driver_joint_{drv}"] = res
        show(f"h3force joint {drv}", res)
        dump(f"by_forcing_bin_{a.index}", summ)


# ------------------------------------------------------------------ resampling and indices
def cmd_block(a):
    ev = events(a.index)
    lo, hi = common_range(ev)
    evc = ev[(ev.vbs_max >= lo) & (ev.vbs_max <= hi)]
    d = data(evc, ["EKL", "dPhi", "dPhiP", a.index])
    summ = {}
    for cpl in ["VBs", "EKL", "dPhi", "dPhiP"]:
        P = F.prepare(evc, d, a.index, [cpl], 0, group_col="cycle")
        blk = ((evc.set_index("event").loc[P.events].f_start - pd.Timestamp("1996-01-01")).dt.days // 27).to_numpy()
        for dec in ["burton", "obm"]:
            bs = boot(f"block_{cpl}_{dec}", P, dec, a.B, a.workers, 10_000, block=blk)
            col = "tau_h" if dec == "burton" else "tau0_h"
            res = {}
            for c in ["SC24", "SC25"]:
                res[f"alpha_{c}/SC23"] = decide(bs[f"alpha_{cpl}@{c}"] / bs[f"alpha_{cpl}@SC23"])
                res[f"tau_{c}/SC23"] = decide(bs[f"{col}@{c}"] / bs[f"{col}@SC23"])
            summ[f"{cpl}_{dec}"] = res
            say(f"block27 {cpl} {dec}: α24/23 {fmt(res['alpha_SC24/SC23'])} | α25/23 {fmt(res['alpha_SC25/SC23'])} | "
                f"τ24/23 {fmt(res['tau_SC24/SC23'])}")
            (OUT / f"block_{a.index}.json").write_text(json.dumps(summ, indent=1))

def cmd_block_long(a):
    ev = evc_common(a.index)
    d = data(ev, ["dPhiP", a.index])
    f = f107_series()
    summ = {}
    for days in (81, 365):
        P = F.prepare(ev, d, a.index, ["VBs"], 0, group_col="cycle")
        blk = ((ev.set_index("event").loc[P.events].f_start - pd.Timestamp("1996-01-01")).dt.days // days).to_numpy()
        bs = boot(f"blk{days}_cyc", P, "burton", a.B, a.workers, 230_000, block=blk)
        al = bs["alpha_VBs@SC24"] / bs["alpha_VBs@SC23"]
        ta = bs["tau_h@SC24"] / bs["tau_h@SC23"]
        r = {"alpha24/23": decide(al), "tau24/23": decide(ta), "gain24/23": decide(al * ta),
             "n_blocks": int(len(np.unique(blk)))}
        e = ev.copy()
        e["F107"] = f.reindex(e.f_start.dt.normalize()).to_numpy()
        e = e.dropna(subset=["F107"])
        edges = e.F107.quantile([0, 1 / 3, 2 / 3, 1]).to_numpy()
        e["fq"] = pd.cut(e.F107, edges, labels=["F1", "F2", "F3"], include_lowest=True).astype(str)
        Pf = F.prepare(e, d, a.index, ["VBs"], 0, group_col="fq")
        blkf = ((e.set_index("event").loc[Pf.events].f_start - pd.Timestamp("1996-01-01")).dt.days // days).to_numpy()
        bf = boot(f"blk{days}_f107", Pf, "burton", a.B, a.workers, 231_000, block=blkf)
        r["tau_F1/F3"] = decide(bf["tau_h@F1"] / bf["tau_h@F3"])
        r["alpha_F1/F3"] = decide(bf["alpha_VBs@F1"] / bf["alpha_VBs@F3"])
        r["gain_F1/F3"] = decide(bf["tau_h@F1"] / bf["tau_h@F3"] * bf["alpha_VBs@F1"] / bf["alpha_VBs@F3"])
        summ[f"block{days}"] = r
        say(f"blockyr {days} d ({r['n_blocks']} blocks): α24/23 {fmt(r['alpha24/23'])} | τ24/23 {fmt(r['tau24/23'])} | "
            f"gain {fmt(r['gain24/23'])} | τF1/F3 {fmt(r['tau_F1/F3'])} | gain F1/F3 {fmt(r['gain_F1/F3'])}")
        dump(f"block_long_{a.index}", summ)

def _w_index_paired(args):
    folders, decay, seed = args
    Ps = [load_panel(f) for f in folders]
    rng = np.random.default_rng(seed)
    idx = strat_idx(Ps[0], rng)
    return [F.readable(F.fit(F.subset(P, idx), decay, light=True)["theta"]).to_dict() for P in Ps]

def cmd_index_paired(a):
    IX = ["SMR", "SYM_H", "Dst"]
    ev = events("SMR")
    for ix in IX[1:]:
        ev = ev[ev[f"{ix.lower()}_valid"] >= 0.95]
    lo, hi = common_range(ev)
    evc = ev[(ev.vbs_max >= lo) & (ev.vbs_max <= hi)]
    d = data(evc, ["dPhi"] + IX)
    summ = {"n_events_in": int(len(evc))}
    for cpl in ["VBs", "dPhi"]:
        Ps = {ix: F.prepare(evc, d, ix, [cpl], 0, group_col="cycle") for ix in IX}
        common = sorted(set.intersection(*[set(P.events) for P in Ps.values()]))
        folders = []
        for ix, P in Ps.items():
            pos = {e: i for i, e in enumerate(P.events)}
            Ps[ix] = F.subset(P, np.array([pos[e] for e in common]))
            folders.append(panel_dir(f"index_paired_{cpl}_{ix}", Ps[ix]))
        assert all((Ps[ix].g == Ps["SMR"].g).all() for ix in IX)
        for dec in ["burton", "obm"]:
            rows = pool_map(_w_index_paired, [(folders, dec, 10_000 + b) for b in range(a.B)], a.workers,
                            chunksize=max(1, a.B // (a.workers * 4)))
            col = "tau_h" if dec == "burton" else "tau0_h"
            res = {"n": len(common)}
            rat = {}
            for j, ix in enumerate(IX):
                bs = pd.DataFrame([r[j] for r in rows])
                rat[ix] = {"alpha": bs[f"alpha_{cpl}@SC24"] / bs[f"alpha_{cpl}@SC23"],
                           "tau": bs[f"{col}@SC24"] / bs[f"{col}@SC23"]}
                res[ix] = {k: decide(v) for k, v in rat[ix].items()}
            for ix in IX[1:]:
                for k in ["alpha", "tau"]:
                    dlt = (rat[ix][k] - rat["SMR"][k]).to_numpy()
                    res[f"{ix}-SMR_{k}"] = [float(x) for x in np.percentile(dlt, [2.5, 50, 97.5])]
            summ[f"{cpl}_{dec}"] = res
            say(f"paired {cpl} {dec} n={len(common)}: " + " | ".join(
                f"{ix} α {res[ix]['alpha']['med']:.3f} τ {res[ix]['tau']['med']:.3f}" for ix in IX)
                + f" | Δτ SYM-H−SMR {res['SYM_H-SMR_tau']} | Δτ Dst−SMR {res['Dst-SMR_tau']}")
            (OUT / "index_paired.json").write_text(json.dumps(summ, indent=1))


# ------------------------------------------------------------------ monitors
def cmd_monitor(a):
    """alpha_SC24/alpha_SC23 (VBs, Burton) on single-monitor subsets: all events, ACE only
    (OMNI spacecraft id 71) and Wind only (id 51), with a stratified event bootstrap."""
    P, _ = tercile_panel(a.index)
    sc = events(a.index).set_index("event").loc[P.events, "sc"].to_numpy()
    keep = P.g < 2
    summ = {}
    for label, mask in [("all", np.ones_like(keep)), ("ACE", sc == 71), ("Wind", sc == 51)]:
        idx = np.where(mask & keep)[0]
        Ps = replace(F.subset(chan(P, [0]), idx), groups=["SC23", "SC24"])
        r = F.readable(F.fit(Ps, "burton", light=True)["theta"])
        rng = np.random.default_rng(3)
        rat = []
        for _ in range(a.B):
            ii = np.concatenate([rng.choice(np.where(Ps.g == k)[0], (Ps.g == k).sum()) for k in range(2)])
            th = F.readable(F.fit(F.subset(Ps, ii), "burton", light=True)["theta"])
            rat.append(th["alpha_VBs@SC24"] / th["alpha_VBs@SC23"])
        summ[label] = {"n_SC23": int((Ps.g == 0).sum()), "n_SC24": int((Ps.g == 1).sum()),
                       "point": float(r["alpha_VBs@SC24"] / r["alpha_VBs@SC23"]),
                       "ci": decide(np.array(rat))}
        say(f"monitor {a.index} {label}: {json.dumps(summ[label])}")
    (OUT / f"monitor_{a.index}.json").write_text(json.dumps(summ, indent=1))

def cmd_monitor_boot(a):
    ev = evc_common(a.index)
    ev = ev[ev.cycle.isin(["SC23", "SC24"])]
    d = data(ev, [a.index])
    summ = {}
    for label, e in [("all", ev), ("ACE", ev[ev.sc == 71]), ("Wind", ev[ev.sc == 51])]:
        res = cycle_fit(f"mon_{label}", e, d, a.index, ["VBs"], "burton", a.B, 160_000)
        summ[label] = res
        show(f"monitor_boot {label}", res)
        dump(f"monitor_boot_{a.index}", summ)


# ------------------------------------------------------------------ event subsets
def cmd_isolated(a):
    ev = evc_common(a.index)
    d = data(ev, ["dPhiP", a.index])
    variants = {}
    for h in (12, 24):
        e = ev[ev.prev_gap_h.isna() | (ev.prev_gap_h >= h)].copy()
        variants[f"iso{h}"] = e
        variants[f"iso{h}_post24"] = post24(e)
    run_variants("isolated", variants, d, a, 210_000)

def cmd_storm_subsets(a):
    ev = events(a.index)
    pred, obs, coef, r2 = predicted_min(ev, a.index)
    ev["pred_min"], ev["obs_min"] = pred, obs
    summ = {"regression": {"coef": coef.tolist(), "r2": float(r2)}, "distribution": {}}
    for c, g in ev.groupby("cycle"):
        q = g.obs_min.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(1).to_dict()
        summ["distribution"][c] = {"n": len(g), "quantiles_nT": q,
                                   "frac_le_-30": float((g.obs_min <= -30).mean()),
                                   "frac_le_-50": float((g.obs_min <= -50).mean()),
                                   "frac_le_-100": float((g.obs_min <= -100).mean()),
                                   "pred_le_-50": int((g.pred_min <= -50).sum()),
                                   "pred_le_-100": int((g.pred_min <= -100).sum())}
    say(f"intens {a.index}: regression R2 {r2:.2f}; distribution {summ['distribution']}")
    dump(f"storm_subsets_{a.index}", summ)
    d = data(ev, ["dPhiP", a.index])
    variants = {"pred50": ev[ev.pred_min <= -50].copy(), "pred100": ev[ev.pred_min <= -100].copy(),
                "pred30": ev[ev.pred_min <= -30].copy()}
    summ["fits"] = run_variants("storm_subsets_fits", variants, d, a, 220_000)
    dump(f"storm_subsets_{a.index}", summ)

def cmd_storm_subsets_common(a):
    """As intens, inside the common forcing range (same forcing support in all cycles), with the
    regression fitted on all events (same mapping as intens)."""
    ev = events(a.index)
    pred, obs, coef, r2 = predicted_min(ev, a.index)
    ev["pred_min"] = pred
    evc = evc_common(a.index).merge(ev[["event", "pred_min"]], on="event")
    d = data(evc, ["dPhiP", a.index])
    variants = {"pred30c": evc[evc.pred_min <= -30].copy(), "pred50c": evc[evc.pred_min <= -50].copy()}
    run_variants("storm_subsets_common", variants, d, a, 225_000)

def cmd_data_gaps(a):
    ev = evc_common(a.index)
    summ = {"vbs_valid": {c: {"median": float(g.vbs_valid.median()), "mean": float(g.vbs_valid.mean()),
                              "frac_ge_0.95": float((g.vbs_valid >= 0.95).mean()),
                              "frac_eq_1": float((g.vbs_valid >= 0.999).mean())}
                          for c, g in ev.groupby("cycle")}}
    say(f"gaps {a.index}: {summ['vbs_valid']}")
    dump(f"data_gaps_{a.index}", summ)
    d = data(ev, ["dPhiP", a.index])
    summ["fits"] = run_variants("data_gaps_fits", {"valid95": ev[ev.vbs_valid >= 0.95].copy()}, d, a, 270_000,
                                configs=[(["VBs"], "burton"), (["dPhiP"], "burton")])
    dump(f"data_gaps_{a.index}", summ)


# ------------------------------------------------------------------ pressure coefficient and fit quality
def _w_shared_b(args):
    folder, seed = args
    P = load_panel(folder)
    rng = np.random.default_rng(seed)
    idx = strat_idx(P, rng)
    return F.readable(F.fit(F.subset(P, idx), "burton", shared=("b",))["theta"]).to_dict()

def cmd_shared_b(a):
    ev = evc_common(a.index)
    d = data(ev, [a.index])
    P = F.prepare(ev, d, a.index, ["VBs"], 0, group_col="cycle")
    r = F.fit(P, "burton", shared=("b",))
    say(f"sharedb point: {F.readable(r['theta']).round(3).to_dict()} RMSE {r['rmse']:.3f}")
    folder = panel_dir("sharedb", P)
    with get_context("spawn").Pool(a.workers) as pool:
        rows = pool.map(_w_shared_b, [(folder, 250_000 + b) for b in range(a.B)], chunksize=2)
    bs = pd.DataFrame(rows)
    bs.to_parquet(OUT / f"shared_b_{a.index}.parquet")
    al = bs["alpha_VBs@SC24"] / bs["alpha_VBs@SC23"]
    ta = bs["tau_h@SC24"] / bs["tau_h@SC23"]
    summ = {"point": {k: float(v) for k, v in F.readable(r["theta"]).items()}, "rmse": float(r["rmse"]),
            "alpha24/23": decide(al), "tau24/23": decide(ta), "gain24/23": decide(al * ta)}
    say(f"sharedb: α24/23 {fmt(summ['alpha24/23'])} | τ24/23 {fmt(summ['tau24/23'])} | gain {fmt(summ['gain24/23'])}")
    dump(f"shared_b_{a.index}", summ)

def ue_only_sse(P):
    """SSE of Y = u_e + b (S - S0), u_e per event and b per group (linear least squares)."""
    sse = {}
    for k, gr in enumerate(P.groups):
        ii = P.g == k
        Y = np.where(P.M[ii], P.Y[ii], np.nan)
        S = np.where(P.M[ii], P.S[ii] - P.S[ii, :1], np.nan)
        Yc = Y - np.nanmean(Y, 1, keepdims=True)
        Sc = S - np.nanmean(S, 1, keepdims=True)
        b = np.nansum(Yc * Sc) / np.nansum(Sc * Sc)
        sse[gr] = (float(np.nansum((Yc - b * Sc) ** 2)), float(np.nansum(Yc ** 2)))
    return sse

def cmd_explained_variance(a):
    ev = evc_common(a.index)
    ev["obs_min"] = ev[f"{a.index.lower()}_min"] - ev[f"{a.index.lower()}_base"]
    d = data(ev, [a.index])
    summ = {}
    for cls, e in {"all": ev, "min>-30": ev[ev.obs_min > -30], "-30..-50": ev[(ev.obs_min <= -30) & (ev.obs_min > -50)],
                   "<=-50": ev[ev.obs_min <= -50]}.items():
        P = F.prepare(e, d, a.index, ["VBs"], 0, group_col="cycle")
        r = F.fit(P, "burton")
        res = np.where(P.M, P.Y - r["Ysim"], np.nan)
        base = ue_only_sse(P)
        out = {}
        for k, gr in enumerate(P.groups):
            sse_m = float(np.nansum(res[P.g == k] ** 2))
            sse_u, sst = base[gr]
            out[gr] = {"n": int((P.g == k).sum()), "rmse_model": float(np.sqrt(np.nanmean(res[P.g == k] ** 2))),
                       "rmse_ue_only": float(np.sqrt(sse_u / np.isfinite(res[P.g == k]).sum())),
                       "R2_vs_ue_only": 1 - sse_m / sse_u, "R2_vs_event_mean": 1 - sse_m / sst}
        summ[cls] = out
        say(f"r2 {cls:9s} " + " | ".join(f"{g}: n={v['n']} RMSE {v['rmse_model']:.2f} vs {v['rmse_ue_only']:.2f} "
                                         f"R2 {v['R2_vs_ue_only']:.2f}" for g, v in out.items()))
        dump(f"explained_variance_{a.index}", summ)

PUB = {  # Q in nT/h from VBs (mV/m); tau in h; b in nT/sqrt(nPa)
    "burton1975": dict(q=lambda v: -5.4 * np.maximum(v - 0.5, 0), tau=lambda v: np.full_like(v, 7.7), b=15.8),
    "obrien2000": dict(q=lambda v: -4.4 * np.maximum(v - 0.49, 0),
                       tau=lambda v: 2.4 * np.exp(9.74 / (4.69 + np.maximum(v, 0))), b=7.26),
}

def pub_run(P, m):
    """X(t) of a published model from X = 0 at the window start (relative to the pre-event level)."""
    E, L = P.Y.shape
    X = np.zeros((E, L))
    x = np.zeros(E)
    VB = np.nan_to_num(P.VB)
    for k in range(L):
        X[:, k] = x
        x = x + F.DT_H * (m["q"](VB[:, k]) - x / m["tau"](VB[:, k]))
    return X

def scale_fit(Y, X, S, M, ii):
    """Per-group LS of Y = k X + u_e + b (S - S0), u_e per event (within-event demeaning)."""
    Yd, Xd, Sd = [np.where(M[ii], Z[ii], np.nan) for Z in (Y, X, S - S[:, :1])]
    Yd, Xd, Sd = [Z - np.nanmean(Z, 1, keepdims=True) for Z in (Yd, Xd, Sd)]
    m = np.isfinite(Yd)
    A = np.column_stack([Xd[m], Sd[m]])
    coef, *_ = np.linalg.lstsq(A, Yd[m], rcond=None)
    return coef

def cmd_published_models(a):
    ev = evc_common(a.index)
    d = data(ev, [a.index])
    P = F.prepare(ev, d, a.index, ["VBs"], 0, group_col="cycle")
    r = F.fit(P, "burton")
    res_ours = np.where(P.M, P.Y - r["Ysim"], np.nan)
    summ = {"ours_rmse": {g: float(np.sqrt(np.nanmean(res_ours[P.g == k] ** 2))) for k, g in enumerate(P.groups)}}
    rng = np.random.default_rng(260_000)
    for name, m in PUB.items():
        X = pub_run(P, m)
        # fixed published model: free u_e only (event mean of Y - X - b dS), published b
        Z = np.where(P.M, P.Y - X - m["b"] * (P.S - P.S[:, :1]), np.nan)
        res = Z - np.nanmean(Z, 1, keepdims=True)
        out = {"rmse_fixed": {g: float(np.sqrt(np.nanmean(res[P.g == k] ** 2))) for k, g in enumerate(P.groups)}}
        ks = {g: scale_fit(P.Y, X, P.S, P.M, P.g == k) for k, g in enumerate(P.groups)}
        out["k"] = {g: float(v[0]) for g, v in ks.items()}
        out["b_fit"] = {g: float(v[1]) for g, v in ks.items()}
        draws = []
        for _ in range(a.B):
            kk = {}
            for k, g in enumerate(P.groups):
                ii = np.where(P.g == k)[0]
                jj = rng.choice(ii, len(ii))
                Yb, Xb, Sb, Mb = P.Y[jj], X[jj], P.S[jj], P.M[jj]
                kk[g] = scale_fit(Yb, Xb, Sb, Mb, np.ones(len(jj), bool))[0]
            draws.append(kk)
        dr = pd.DataFrame(draws)
        out["k24/23"] = decide(dr["SC24"] / dr["SC23"])
        out["k25/23"] = decide(dr["SC25"] / dr["SC23"])
        summ[name] = out
        say(f"bench {name}: RMSE fixed {np.round(list(out['rmse_fixed'].values()), 2).tolist()} "
            f"(ours {np.round(list(summ['ours_rmse'].values()), 2).tolist()}) | k {np.round(list(out['k'].values()), 3).tolist()} "
            f"| k24/23 {fmt(out['k24/23'])}")
        dump(f"published_models_{a.index}", summ)


# ------------------------------------------------------------------ matched-forcing conditions and driver mix
def cmd_matched_conditions(a):
    """Median dynamic pressure and Alfven Mach number during the forcing of SC23 and SC24 events
    matched 1:1 in log peak VBs, log integrated VBs and log duration (nearest neighbour, caliper
    0.2 SD, SC24 events in random order)."""
    ev = evc_common(a.index)
    ev = ev[ev.cycle.isin(["SC23", "SC24"])].copy()
    X = np.column_stack([np.log(ev.vbs_max), np.log(ev.vbs_int), np.log(ev.dur_h)])
    X = (X - X.mean(0)) / X.std(0)
    i23, i24 = np.where(ev.cycle == "SC23")[0], np.where(ev.cycle == "SC24")[0]
    rng = np.random.default_rng(5)
    used = np.zeros(len(ev), bool)
    pairs = []
    for j in rng.permutation(i24):
        dist = np.sqrt(((X[i23] - X[j]) ** 2).sum(1))
        dist[used[i23]] = np.inf
        k = int(np.argmin(dist))
        if dist[k] <= 0.2:
            used[i23[k]] = True
            pairs.append((j, i23[k]))
    em = ev.iloc[np.sort(np.array([p for pr in pairs for p in pr]))].copy()
    d = data(em, ["P", "MA"])
    for m in ("P", "MA"):
        em[m] = [d.loc[x:y, m].median() for x, y in zip(em.f_start, em.f_end)]
    med = em.groupby("cycle")[["P", "MA"]].median().astype(float)
    res = {"pairs": len(pairs), "median_P_nPa": med.P.round(3).to_dict(), "median_MA": med.MA.round(3).to_dict()}
    say(f"matched_conditions {a.index}: {res}")
    dump(f"matched_conditions_{a.index}", res)


def cmd_driver_mix(a):
    """Driver labels of the events in the common forcing range, by cycle: counts, shares of all
    events and shares of the labelled events (ICME, sheath, SIR/HSS)."""
    ev = evc_common(a.index)
    lab = ev.driver_final.fillna("none")
    res = {}
    for c, g in lab.groupby(ev.cycle):
        n = g.value_counts()
        labelled = int(n.reindex(["icme", "sheath", "sir_hss"]).fillna(0).sum())
        res[c] = {"events": int(len(g)), "counts": {k: int(v) for k, v in n.items()},
                  "share_of_all": (n / len(g)).round(4).to_dict(),
                  "labelled_share": round(labelled / len(g), 4),
                  "share_of_labelled": {k: round(float(n.get(k, 0)) / labelled, 4)
                                        for k in ("icme", "sheath", "sir_hss")}}
    say(f"driver_mix {a.index}: " + json.dumps(res))
    dump(f"driver_mix_{a.index}", res)


# ------------------------------------------------------------------ observed storms, coupling form and coupling gaps
def cmd_observed_storms(a):
    summ = {}
    for ix in ("SMR", "SYM_H", "Dst"):
        ev = events(ix)
        ev["obs_min"] = ev[f"{ix.lower()}_min"] - ev[f"{ix.lower()}_base"]
        h = {}
        for c, g in ev.groupby("cycle"):
            h[c] = {"n": int(len(g)), "median_min": float(g.obs_min.median()),
                    **{f"n_le_{t}": int((g.obs_min <= -t).sum()) for t in (30, 50, 100)}}
        summ[ix] = {"minima": h,
                    "hist_edges": list(range(-300, 21, 10)),
                    "hist": {c: np.histogram(g.obs_min.clip(-300, 20), bins=range(-300, 21, 10))[0].tolist() for c, g in ev.groupby("cycle")}}
        say(f"observed_storms {ix} minima: {h}")
        post = (ev.w_end - ev.f_end) / pd.Timedelta("1h")
        lo, hi = common_range(events(ix))
        d = data(ev, ["dPhiP", ix])
        e50 = ev[(ev.obs_min <= -50) & (post >= 24) & ev.cycle.isin(["SC23", "SC24", "SC25"])]
        for nm, e in {"le50_all": e50, "le50_common": e50[e50.vbs_max.between(lo, hi)]}.items():
            for inj in (["VBs"], ["VBs", "dPhiP"]):
                key = f"{nm}_{'+'.join(inj)}"
                res = cycle_fit(f"st_{ix}_{key}", e, d, ix, inj, "burton", a.B, 490_000 + len(key))
                summ[ix][key] = res
                show(f"storms {ix} {key}", res)
                dump("observed_storms", summ)

TRANSFORMS = {"pow0.7": lambda x: x ** 0.7, "pow0.85": lambda x: x ** 0.85, "pow1.15": lambda x: x ** 1.15,
              "pow1.3": lambda x: x ** 1.3, "sat5": lambda x: x / (1 + x / 5), "sat10": lambda x: x / (1 + x / 10),
              "sat20": lambda x: x / (1 + x / 20)}

def cmd_nonlinear_coupling(a):
    ev = events(a.index)
    ev = ev[ev.cycle.isin(["SC23", "SC24"])].copy()
    d = data(ev, [a.index])
    for k, f in TRANSFORMS.items():
        d[f"Q_{k}"] = f(d.VBs.clip(lower=0))
    summ = {"rmse_pooled": {}}
    for k in ["VBs"] + [f"Q_{t}" for t in TRANSFORMS]:
        P = one_group(F.prepare(ev, d, a.index, [k], 0, group_col="cycle"))
        summ["rmse_pooled"][k] = float(F.fit(P, "burton")["rmse"])
    best = min(summ["rmse_pooled"], key=summ["rmse_pooled"].get)
    summ["best"] = best
    say(f"nonlinear_coupling {a.index} pooled RMSE: {json.dumps({k: round(v, 4) for k, v in summ['rmse_pooled'].items()})} best {best}")
    lo, hi = common_range(events(a.index))
    bins = [0, 1.5, 2.2, 3.5, hi, np.inf]
    ev["fb"] = pd.cut(ev.vbs_max, bins, labels=["b1", "b2", "b3", "b4", "beyond"]).astype(str)
    for k in dict.fromkeys([best, "Q_sat10", "Q_pow0.85"]):
        summ[k] = {}
        for b, e in ev.groupby("fb"):
            res = cycle_fit(f"nl_{k}_{b}", e, d, a.index, [k], "burton", a.B, 480_000 + len(b))
            summ[k][b] = res
            show(f"nonlin {k} {b}", res)
            dump(f"nonlinear_coupling_{a.index}", summ)
        res = cycle_fit(f"nl_{k}_common", ev[ev.vbs_max.between(lo, hi)], d, a.index, [k], "burton", a.B, 481_000)
        summ[k]["common"] = res
        show(f"nonlin {k} common", res)
        dump(f"nonlinear_coupling_{a.index}", summ)

def cmd_coupling_gaps(a):
    """Sensitivity to the treatment of coupling gaps: interpolate VBs across all gaps inside the
    window (instead of setting gaps > 1 h to zero), and events with >= 95% valid VBs."""
    summ = {}
    ev0 = evc_common(a.index)
    d = data(ev0, [a.index])
    di = d.copy()
    di["VBs"] = di.VBs.interpolate(limit_area="inside")
    for nm, dd, ev in (("zero_gaps", d, ev0), ("interp_all", di, ev0), ("valid95", d, ev0[ev0.vbs_valid >= 0.95])):
        res = cycle_fit(f"qi_{nm}", ev, dd, a.index, ["VBs"], "burton", a.B, 510_000 + len(nm))
        summ[nm] = res
        show(f"qinterp {nm}", res)
        e, _ = add_f(ev)
        summ[nm]["F1/F3"] = fq_test(f"qi_f_{nm}", e, dd, a.index, a.B, a.workers, 511_000 + len(nm))
        say(f"coupling_gaps {nm} F1/F3 τ {fmt(summ[nm]['F1/F3']['tau'])}")
        dump(f"coupling_gaps_{a.index}", summ)


# ------------------------------------------------------------------ descriptive
def cmd_descriptive(a):
    """Descriptive event statistics quoted in the text: the share of event windows that end
    with the forcing (the next forcing episode starts immediately), and the median quiet
    interval before each event by forcing tercile and cycle, for the per-event fits whose
    tau is not at a search bound."""
    ev = events(a.index)
    post_h = (ev.w_end - ev.f_end).dt.total_seconds() / 3600
    summ = {"n_events": int(len(ev)), "share_window_ends_with_forcing": float((post_h <= 0).mean())}
    pe = pd.read_parquet(RESULTS / "per_event" / a.index / "per_event_burton.parquet")
    lo, hi = common_range(ev)
    evc = ev[(ev.vbs_max >= lo) & (ev.vbs_max <= hi)]
    edges = evc.vbs_max.quantile([0, 1 / 3, 2 / 3, 1]).to_numpy()
    d = pe.merge(ev[["event", "vbs_max", "prev_gap_h"]], on="event")
    d = d[(d.tau_h > LO_T * 1.01) & (d.tau_h < HI_T * 0.99)]
    d["T"] = pd.cut(d.vbs_max, edges, labels=["T1", "T2", "T3"], include_lowest=True).astype(str)
    gap = d[d["T"] != "nan"].groupby(["T", "cycle"]).prev_gap_h.median().round(2)
    summ["median_quiet_interval_h"] = {f"{t}@{c}": float(v) for (t, c), v in gap.items()}
    # Spearman correlations between the per-event moderators (medians over the forcing),
    # common forcing range
    dd = data(evc, ["MA", "Mms", "beta", "P", "B"])
    m = pd.DataFrame({k: [dd.loc[a0:b0, k].median() for a0, b0 in zip(evc.f_start, evc.f_end)]
                      for k in ["MA", "Mms", "beta", "P", "B"]}, index=evc.index)
    m["logbeta"], m["logB"] = np.log10(m.pop("beta")), np.log10(m.pop("B"))
    m["vbs_max"] = evc.vbs_max
    m = m.dropna()
    summ["moderators"] = {"n_events": int(len(m)), "median_MA": float(m.MA.median()),
                          "share_MA_gt_6": float((m.MA > 6).mean()), "share_MA_gt_8": float((m.MA > 8).mean()),
                          "spearman": m[["MA", "Mms", "logbeta", "P", "logB", "vbs_max"]]
                          .corr(method="spearman").round(3).to_dict()}
    say(f"descriptive {a.index}: {json.dumps(summ)}")
    (OUT / f"descriptive_{a.index}.json").write_text(json.dumps(summ, indent=1))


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
