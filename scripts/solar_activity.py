"""Decay time, injection efficiency and storm gain against solar activity (F10.7).

F10.7 is the 81-day centred (or trailing) mean of the observed flux from data/ext/SW-All.csv.

Usage: uv run python scripts/solar_activity.py CMD [options]

Subcommands:
  f107_tercile        alpha and tau by F10.7 tercile, pooled and within cycles
  f107_cycle          cycle ratios inside common F10.7 terciles
  f107_moderator      F10.7 as moderator of alpha, with and without pressure
  f107_bins           alpha, tau, gain by F10.7 quintile and tercile (centred and trailing means),
                      pooled and within SC23 and SC24; tau24/23 predicted from tau(F10.7)
  f107_strata         tau, alpha, gain F1/F3 within driver classes, forcing terciles and pressure terciles
  cycle22             Cycle 22 as an independent sample (F10.7 terciles inside the cycle; SYM-H, Dst, SMR)
  epoch               superposed epoch of forcing-matched isolated events, lowest vs highest tercile
  epoch_window        the same with curves cut at the window end and post-forcing driving controlled;
                      recovered fraction after 6 and 12 h
  exp_recovery        per-event exponential recovery from the index minimum, with the level free,
                      pressure-corrected, or fixed at the pre-event level
  nested              tau-only, alpha-only, both or neither varying with the F10.7 tercile:
                      10-fold out-of-event RMSE
  identification      synthetic truths where only tau or only alpha varies with F10.7 (and a null),
                      residuals transplanted within the F10.7 tercile
  storms              F10.7 contrast for storms (observed minimum <= -50 nT with >= 24 h of recovery;
                      forcing-predicted minimum <= -50 nT)
  cross_cycle         parameters fitted on SC23, out-of-sample error on SC24 and SC25 with constant tau,
                      tau by F10.7 tercile or alpha by F10.7 tercile
  event_regression    regression of per-event log tau on F10.7 and event covariates
  diagnostics         windows, rest levels, season and gaps by cycle and F10.7 tercile; misfit profile in tau
  misspecified_decay  equal-cycle truths with non-Burton decay fitted with Burton: bias of the cycle and
                      F10.7 contrasts in tau
  prior_activity      F1/F3 for events after long quiet intervals or with a flat prior index, and a
                      per-event regression of log tau with prior-activity covariates
  local_time_sectors  F1/F3 in the four local-time SMR sectors and in equinox and solstice months
  cycle_phase         F1/F3 in the rising and declining phases, and declining/rising within terciles
  f107_cycle_window   SC24/SC23 inside common F10.7 terciles, as fitted and with a common 24-h window
  rest_level_trend    F1/F3 and cycle ratios with a linear trend added to the per-event rest level
  activity_vs_cycle   out-of-event comparison of parameters by F10.7 tercile, by cycle, both, or constant
  cycle22_data        data coverage and interpolation in the events of Cycles 22-25
  cycle22_complete    Cycle 22 F1/F3 restricted to events with few gaps in VBs over the whole window
  activity_controls   F1/F3 with the rest level fixed or with a slow second time scale, common 24-h and
                      48-h windows, within and without each cycle, other coupling functions, speed and
                      prior-activity strata, 27-day F10.7 modulation, recovery asymmetry, and cycle
                      ratios predicted from the Cycle 23 quintile dependence
  rest_level          per-event rest level from the model at the fitted tercile parameters, relative to
                      the pre-event level (SMR, SYM-H)
  activity_balance    injection threshold E_c, common 6-h and 12-h windows, model-free early recovery,
                      UT quadrant of the forcing end, inverse-propensity weighting on nine covariates,
                      electrojet and polar cap regressions with the Alfven Mach number (SMR)
  recovery_components  F1/F3 from forcing-only and post-forcing-only fits; model epoch curves (tercile vs
                      shared parameters) and the implied asymptotic level; two-component model; nightside
                      SMR and the noon sector by season; inverse-propensity weights re-estimated in each
                      draw; power of the isolated subsets (SMR)
  pre_event_level     F1/F3 with the rest level fixed at the pre-event level (all windows, common windows,
                      injection thresholds, slow component) and the model rest level u_e (SMR, SYM-H)
  parameters          alpha, tau, b, gain by F10.7 tercile and by cycle (Table 1)
  overview            data for Figure 1 (events and F10.7), so the figure needs no analysis base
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
from rc.analysis import (TAUS, add_f, boot, ci_point, cycle_fit, data, dump, event_cov, event_stats,  # noqa: E402
                         fit_stats, fmt, fq_panel, fq_test, group_boot, panel_dir, post24, post_win,
                         predicted_min, ratios_by, rmse_pred, say, show, stats_contrast)
from rc.data import PROC, RESULTS, ROOT, f107, f107_series, load_5min  # noqa: E402
from rc.events import evc_common, events, events_all  # noqa: E402
from rc.inference import common_range, decide, load_panel, one_group  # noqa: E402
from rc.synthetic import real_resid, synth_decay, synth_r  # noqa: E402

OUT = RESULTS / "solar_activity"
A.OUT = OUT
WORKERS = 15


# ------------------------------------------------------------------ F10.7 terciles
def cmd_f107_tercile(a):
    """alpha and tau by F10.7 tercile (81-day centred mean), pooled and within each cycle
    (terciles of that cycle), all windows and a common 24-h post-forcing window. Tests whether
    the faster SC24 decay follows solar EUV (geocoronal hydrogen, charge exchange)."""
    ev = evc_common(a.index)
    d = data(ev, ["dPhiP", a.index])
    f = f107_series()
    ev["F107"] = f.reindex(ev.f_start.dt.normalize()).to_numpy()
    ev = ev.dropna(subset=["F107"])
    post = (ev.w_end - ev.f_end) / pd.Timedelta("1h")
    pre = (ev.f_start - ev.w_start) / pd.Timedelta("1h")
    e24 = ev[(post >= 24) & (pre >= 6)].copy()
    e24["w_end"] = e24.f_end + pd.Timedelta("24h")
    summ = {}
    for wname, base in [("all", ev), ("post24", e24)]:
        for cyc in [["SC23", "SC24", "SC25"], ["SC23"], ["SC24"]]:
            e = base[base.cycle.isin(cyc)].copy()
            edges = e.F107.quantile([0, 1 / 3, 2 / 3, 1]).to_numpy()
            e["fq"] = pd.cut(e.F107, edges, labels=["F1", "F2", "F3"], include_lowest=True).astype(str)
            for inj in (["VBs"], ["dPhiP"]):
                if wname == "post24" and inj != ["VBs"]:
                    continue
                P = F.prepare(e, d, a.index, inj, 0, group_col="fq")
                bs = boot(f"ftau_{wname}_{'_'.join(cyc)}_{inj[0]}", P, "burton", a.B, a.workers, 190_000)
                res = {"n": {g: int((P.g == k).sum()) for k, g in enumerate(P.groups)},
                       "edges_sfu": [float(x) for x in edges]}
                for g in ["F1", "F2"]:   # low and middle EUV relative to high
                    al = bs[f"alpha_{inj[0]}@{g}"] / bs[f"alpha_{inj[0]}@F3"]
                    ta = bs[f"tau_h@{g}"] / bs["tau_h@F3"]
                    res[f"alpha_{g}/F3"], res[f"tau_{g}/F3"] = decide(al), decide(ta)
                res["median"] = {k: float(v) for k, v in bs.median().items()}
                key = f"{wname}_{'+'.join(cyc)}_{inj[0]}"
                summ[key] = res
                say(f"f107_tercile {key:26s} n={res['n']} F edges {np.round(edges).tolist()} | "
                    f"α F1/F3 {fmt(res['alpha_F1/F3'])} | τ F1/F3 {fmt(res['tau_F1/F3'])}")
                dump(f"f107_tercile_{a.index}", summ)

def cmd_f107_cycle(a):
    """tau24/23 and alpha24/23 inside common F10.7 terciles (edges from SC23 + SC24 together):
    does the cycle difference in decay remain once solar EUV is matched?"""
    ev = evc_common(a.index)
    ev = ev[ev.cycle.isin(["SC23", "SC24"])].copy()
    d = data(ev, ["dPhiP", a.index])
    f = f107_series()
    ev["F107"] = f.reindex(ev.f_start.dt.normalize()).to_numpy()
    ev = ev.dropna(subset=["F107"])
    edges = ev.F107.quantile([0, 1 / 3, 2 / 3, 1]).to_numpy()
    ev["fq"] = pd.cut(ev.F107, edges, labels=["F1", "F2", "F3"], include_lowest=True).astype(str)
    ev["grp"] = ev.cycle + "_" + ev.fq
    summ = {"edges_sfu": [float(x) for x in edges], "n": ev.grp.value_counts().to_dict()}
    say(f"f107_cycle: edges {np.round(edges).tolist()} n {summ['n']}")
    for inj in (["VBs"], ["dPhiP"]):
        P = F.prepare(ev, d, a.index, inj, 0, group_col="grp")
        bs = boot(f"ftau2_{inj[0]}", P, "burton", a.B, a.workers, 195_000)
        for fq in ["F1", "F2", "F3"]:
            if f"SC24_{fq}" not in P.groups or f"SC23_{fq}" not in P.groups:
                continue
            al = bs[f"alpha_{inj[0]}@SC24_{fq}"] / bs[f"alpha_{inj[0]}@SC23_{fq}"]
            ta = bs[f"tau_h@SC24_{fq}"] / bs[f"tau_h@SC23_{fq}"]
            r = {"alpha24/23": decide(al), "tau24/23": decide(ta), "gain24/23": decide(al * ta)}
            summ[f"{inj[0]}_{fq}"] = r
            say(f"f107_cycle {inj[0]:5s} {fq}: α24/23 {fmt(r['alpha24/23'])} | τ24/23 {fmt(r['tau24/23'])} | "
                f"gain {fmt(r['gain24/23'])}")
        summ[f"{inj[0]}_median"] = {k: float(v) for k, v in bs.median().items()}
        dump(f"f107_cycle_{a.index}", summ)

def cmd_f107_moderator(a):
    ev = evc_common(a.index)
    d = data(ev, ["P", "dPhiP", a.index])
    f = f107_series()
    ev["mod_F107"] = f.reindex(ev.f_start.dt.normalize()).to_numpy()
    ev["mod_P"] = [d.loc[x:y, "P"].median() for x, y in zip(ev.f_start, ev.f_end)]
    ev = ev.dropna(subset=["mod_F107", "mod_P"])
    summ = {"F107_median_by_cycle": ev.groupby("cycle").mod_F107.median().to_dict(),
            "spearman_F107_P": float(ev[["mod_F107", "mod_P"]].corr("spearman").iloc[0, 1])}
    say(f"f107_moderator: {len(ev)} events; {summ}")
    for mods in (["mod_F107"], ["mod_P", "mod_F107"], ["mod_P"]):
        for cpl in ["VBs", "dPhiP"]:
            P = F.prepare(ev, d, a.index, [cpl], 0, group_col="cycle", mod_cols=mods)
            r = F.fit(P, "burton")
            th = F.readable(r["theta"])
            bs = boot(f"f107_{'_'.join(mods)}_{cpl}", P, "burton", a.B, a.workers, 150_000)
            res = {"alpha24/23": decide(bs[f"alpha_{cpl}@SC24"] / bs[f"alpha_{cpl}@SC23"]),
                   "tau24/23": decide(bs["tau_h@SC24"] / bs["tau_h@SC23"])}
            for m in mods:
                q = np.percentile(bs[f"gmod_{m}"], [2.5, 50, 97.5])
                res[m] = [float(x) for x in q]
                res[m + "_rel"] = float(q[1] / -th[f"alpha_{cpl}@SC23"])
            key = f"{'+'.join(mods)}_{cpl}"
            summ[key] = res
            say(f"f107_moderator {key:22s} α24/23 {fmt(res['alpha24/23'])} | " +
                " ".join(f"{m[4:]} {res[m][1]:+.3f} [{res[m][0]:+.3f},{res[m][2]:+.3f}] ({res[m + '_rel']:+.1%})"
                         for m in mods))
            dump(f"f107_moderator_{a.index}", summ)


# ------------------------------------------------------------------ shape, strata and Cycle 22
def cmd_f107_bins(a):
    ev0 = evc_common(a.index)
    d = data(ev0, [a.index])
    summ = {}
    for col in ("F10.7_OBS_CENTER81", "F10.7_OBS_LAST81"):
        tag = "c81" if "CENTER" in col else "l81"
        for nq in (3, 5):
            ev, edges = add_f(ev0, col, nq)
            P, bs, n = group_boot(f"fb_{tag}_{nq}", ev, d, a.index, "fq", a.B, a.workers, 300_000 + nq)
            ref = f"F{nq}"
            r = {"edges": edges[1:-1].tolist(), "n": n,
                 "F_median": ev.groupby("fq").F107.median().to_dict(),
                 "tau_h": {g: decide(bs[f"tau_h@{g}"]) for g in P.groups},
                 "ratios": ratios_by(bs, P.groups, ref)}
            summ[f"{tag}_q{nq}"] = r
            say(f"f107_bins {a.index} {tag} q{nq} edges {np.round(edges[1:-1], 1).tolist()} | "
                + " | ".join(f"{k}: τ {fmt(v['tau'])} α {fmt(v['alpha'])} gain {fmt(v['gain'])}"
                             for k, v in r["ratios"].items()))
            if tag == "c81" and nq == 5:
                # tau24/23 predicted from log tau(F10.7) (piecewise linear in the quintile medians)
                fm = np.array([r["F_median"][g] for g in P.groups])
                o = np.argsort(fm)
                Fs = {c: g.F107.to_numpy() for c, g in ev.groupby("cycle")}
                pr = []
                for _, row in bs.iterrows():
                    lt = np.log(np.array([row[f"tau_h@{g}"] for g in P.groups]))[o]
                    m = {c: np.mean(np.interp(v, fm[o], lt)) for c, v in Fs.items()}
                    pr.append({"SC24/SC23": np.exp(m["SC24"] - m["SC23"]), "SC25/SC23": np.exp(m["SC25"] - m["SC23"])})
                pr = pd.DataFrame(pr)
                r["pred_tau24/23"] = decide(pr["SC24/SC23"])
                r["pred_tau25/23"] = decide(pr["SC25/SC23"])
                r["F_median_cycle"] = {c: float(np.median(v)) for c, v in Fs.items()}
                say(f"f107_bins predicted τ24/23 from τ(F10.7): {fmt(r['pred_tau24/23'])} | τ25/23 {fmt(r['pred_tau25/23'])} "
                    f"| F medians {r['F_median_cycle']}")
            dump(f"f107_bins_{a.index}", summ)
    # per cycle, quintile-free: terciles inside SC23 and inside SC24 with pooled edges
    ev, edges = add_f(ev0)
    for c in ("SC23", "SC24"):
        e = ev[ev.cycle == c]
        P, bs, n = group_boot(f"fb_{c}", e, d, a.index, "fq", a.B, a.workers, 310_000 + int(c[-1]))
        summ[f"within_{c}"] = {"n": n, "ratios": ratios_by(bs, P.groups, "F3")}
        say(f"f107_bins within {c}: " + " | ".join(f"{k}: τ {fmt(v['tau'])} gain {fmt(v['gain'])}"
                                              for k, v in summ[f"within_{c}"]["ratios"].items()))
        dump(f"f107_bins_{a.index}", summ)

def cmd_f107_strata(a):
    ev, _ = add_f(evc_common(a.index))
    d = data(ev, [a.index, "P", "V"])
    ev = event_cov(ev, d)
    ev["drv"] = ev.driver_final.map({"sir_hss": "SIR", "icme": "CME", "sheath": "CME"})
    ev["ft"] = pd.qcut(ev.vbs_max, 3, labels=["W", "M", "S"]).astype(str)
    ev["pt"] = pd.qcut(ev.Pf, 3, labels=["P1", "P2", "P3"]).astype(str)
    summ = {}
    for key, col in (("driver", "drv"), ("forcing", "ft"), ("pressure", "pt")):
        e = ev.dropna(subset=[col])
        e = e[e[col] != "nan"].copy()
        e["grp"] = e[col] + "_" + e.fq
        P, bs, n = group_boot(f"st_{key}", e, d, a.index, "grp", a.B, a.workers, 320_000 + len(key))
        summ[key] = {}
        for s in sorted(e[col].unique()):
            if f"tau_h@{s}_F1" not in bs or f"tau_h@{s}_F3" not in bs:
                continue
            al = bs[f"alpha_VBs@{s}_F1"] / bs[f"alpha_VBs@{s}_F3"]
            ta = bs[f"tau_h@{s}_F1"] / bs[f"tau_h@{s}_F3"]
            summ[key][s] = {"n_F1": n.get(f"{s}_F1"), "n_F3": n.get(f"{s}_F3"),
                            "tau": decide(ta), "alpha": decide(al), "gain": decide(al * ta)}
            say(f"f107_strata {key} {s}: n {n.get(f'{s}_F1')}/{n.get(f'{s}_F3')} | τ F1/F3 {fmt(summ[key][s]['tau'])} | "
                f"α {fmt(summ[key][s]['alpha'])} | gain {fmt(summ[key][s]['gain'])}")
        dump(f"f107_strata_{a.index}", summ)

def cmd_cycle22(a):
    summ = {}
    lo, hi = common_range(events(a.index))
    for ix in ("SYM_H", "Dst", "SMR"):
        ev = events_all(ix)
        ev = ev[(ev.cycle == "SC22") & (ev.vbs_max >= lo) & (ev.vbs_max <= hi)]
        if len(ev) < 150:
            say(f"cycle22 {ix}: only {len(ev)} events, skipped")
            continue
        ev, edges = add_f(ev)  # terciles inside SC22
        d = data(ev, [ix])
        P, bs, n = group_boot(f"sc22_{ix}", ev, d, ix, "fq", a.B, a.workers, 330_000 + len(ix))
        summ[ix] = {"n": n, "edges": edges[1:-1].tolist(), "years": [int(ev.f_start.dt.year.min()), int(ev.f_start.dt.year.max())],
                    "tau_h": {g: decide(bs[f"tau_h@{g}"]) for g in P.groups}, "ratios": ratios_by(bs, P.groups, "F3")}
        r = summ[ix]["ratios"]["F1/F3"]
        say(f"cycle22 {ix}: n {n} edges {np.round(edges[1:-1], 1).tolist()} | τ F1/F3 {fmt(r['tau'])} | "
            f"α {fmt(r['alpha'])} | gain {fmt(r['gain'])}")
        dump(f"cycle22_{a.index}", summ)


# ------------------------------------------------------------------ model-free and model-light recovery
def cmd_epoch(a):
    ev, _ = add_f(evc_common(a.index))
    ix = a.index
    post = (ev.w_end - ev.f_end) / pd.Timedelta("1h")
    ev = ev[(post >= 24) & (ev.prev_gap_h.isna() | (ev.prev_gap_h >= 12)) & ev.fq.isin(["F1", "F3"])].copy()
    # nearest-neighbour matching F1 -> F3 on (log peak VBs, log integrated VBs), caliper 0.2 SD, no replacement
    A, Bv = ev[ev.fq == "F1"], ev[ev.fq == "F3"]
    Xa = np.column_stack([np.log(A.vbs_max), np.log(A.vbs_int.clip(lower=1e-3))])
    Xb = np.column_stack([np.log(Bv.vbs_max), np.log(Bv.vbs_int.clip(lower=1e-3))])
    sd = np.vstack([Xa, Xb]).std(0)
    used, pairs = set(), []
    rng = np.random.default_rng(340_000)
    for i in rng.permutation(len(A)):
        dd = np.sqrt((((Xb - Xa[i]) / sd) ** 2).sum(1))
        dd[list(used)] = np.inf
        j = int(np.argmin(dd))
        if dd[j] <= 0.2:
            used.add(j)
            pairs.append((A.index[i], Bv.index[j]))
    ia, ib = [p[0] for p in pairs], [p[1] for p in pairs]
    d = data(ev, [ix])
    t = np.arange(-6, 36.01, 5 / 60)

    def curves(sub, align):
        out = []
        for _, e in sub.iterrows():
            base = e[f"{ix.lower()}_base"]
            t0 = e.f_end if align == "fend" else d.loc[e.f_start:e.f_end + pd.Timedelta("6h"), ix].idxmin()
            s = d.loc[t0 - pd.Timedelta("6h"):t0 + pd.Timedelta("36h"), ix]
            y = np.interp(t, (s.index - t0) / pd.Timedelta("1h"), s.to_numpy() - base, left=np.nan, right=np.nan)
            out.append(y)
        return np.array(out)

    summ = {"n_pairs": len(pairs), "F_median": {"F1": float(ev.loc[ia].F107.median()), "F3": float(ev.loc[ib].F107.median())},
            "forcing_median": {"F1": [float(ev.loc[ia].vbs_max.median()), float(ev.loc[ia].vbs_int.median())],
                               "F3": [float(ev.loc[ib].vbs_max.median()), float(ev.loc[ib].vbs_int.median())]}}
    arrs = {}
    for align in ("fend", "min"):
        ca, cb = curves(ev.loc[ia], align), curves(ev.loc[ib], align)
        arrs[align] = (ca, cb)
        # model-free recovery time: time after alignment for the median curve, normalised to its value
        # at t = 0 (min alignment) to fall to 1/e; bootstrap over pairs
        def efold(c):
            m = np.nanmedian(c, 0)
            k0 = np.searchsorted(t, 0)
            y0 = m[k0]
            if not np.isfinite(y0) or y0 >= 0:
                return np.nan
            r = m[k0:] / y0
            k = np.where(r <= np.exp(-1))[0]
            return float(t[k0 + k[0]]) if len(k) else np.nan
        ef = []
        for _ in range(a.B):
            jj = rng.integers(0, len(pairs), len(pairs))
            ea, eb = efold(ca[jj]), efold(cb[jj])
            ef.append({"F1": ea, "F3": eb, "ratio": ea / eb if eb and np.isfinite(eb) else np.nan})
        ef = pd.DataFrame(ef)
        summ[align] = {"efold_F1": decide(ef.F1.dropna()), "efold_F3": decide(ef.F3.dropna()),
                       "ratio_F1/F3": decide(ef.ratio.dropna()),
                       "min_median": {"F1": float(np.nanmin(np.nanmedian(ca, 0))), "F3": float(np.nanmin(np.nanmedian(cb, 0)))}}
        say(f"epoch {ix} {align}: {len(pairs)} pairs | e-fold F1 {fmt(summ[align]['efold_F1'])} h, F3 {fmt(summ[align]['efold_F3'])} h"
            f" | ratio {fmt(summ[align]['ratio_F1/F3'])}")
    np.savez(OUT / f"epoch_{ix}.npz", t=t, fend_F1=arrs["fend"][0], fend_F3=arrs["fend"][1],
             min_F1=arrs["min"][0], min_F3=arrs["min"][1])
    dump(f"epoch_{ix}", summ)

def cmd_epoch_window(a):
    """SEA restricted to the event window, with post-forcing driving controlled.
    Variants: win (all, curves cut at the window end), quiet (mean VBs < 0.3 and max VBs < 1 mV/m
    in the 24 h after forcing), match3 (pairs also matched on post-forcing mean VBs)."""
    ix = a.index
    ev, _ = add_f(evc_common(ix))
    post = (ev.w_end - ev.f_end) / pd.Timedelta("1h")
    ev = ev[(post >= 24) & (ev.prev_gap_h.isna() | (ev.prev_gap_h >= 12)) & ev.fq.isin(["F1", "F3"])].copy()
    d = data(ev, [ix])
    pm, px = [], []
    for y in ev.f_end:
        s = d.loc[y:y + pd.Timedelta("24h"), "VBs"]
        pm.append(s.mean()); px.append(s.max())
    ev["vpost"], ev["vpostmax"] = pm, px
    t = np.arange(-6, 30.01, 5 / 60)
    summ = {"post_vbs_median": ev.groupby("fq").vpost.median().to_dict()}
    say(f"epoch_window {ix}: post-forcing mean VBs median by tercile {summ['post_vbs_median']}")

    def match(A, Bv, cols, caliper=0.2):
        Xa = np.column_stack([A[c] for c in cols]); Xb = np.column_stack([Bv[c] for c in cols])
        sd = np.vstack([Xa, Xb]).std(0)
        used, pairs = set(), []
        rng = np.random.default_rng(341_000)
        for i in rng.permutation(len(A)):
            dd = np.sqrt((((Xb - Xa[i]) / sd) ** 2).sum(1))
            dd[list(used)] = np.inf
            j = int(np.argmin(dd))
            if dd[j] <= caliper:
                used.add(j); pairs.append((A.index[i], Bv.index[j]))
        return pairs

    def curve(e, align):
        base = e[f"{ix.lower()}_base"]
        t0 = e.f_end if align == "fend" else d.loc[e.f_start:e.f_end + pd.Timedelta("6h"), ix].idxmin()
        s = d.loc[t0 - pd.Timedelta("6h"):min(t0 + pd.Timedelta("30h"), e.w_end), ix]
        return np.interp(t, (s.index - t0) / pd.Timedelta("1h"), s.to_numpy() - base, left=np.nan, right=np.nan)

    ev["lmax"], ev["lint"] = np.log(ev.vbs_max), np.log(ev.vbs_int.clip(lower=1e-3))
    variants = {"win": (ev, ["lmax", "lint"]),
                "quiet": (ev[(ev.vpost < 0.3) & (ev.vpostmax < 1)], ["lmax", "lint"]),
                "calm48": (ev[ev.prev_gap_h.isna() | (ev.prev_gap_h >= 48)], ["lmax", "lint"]),
                "storm50": (ev[(ev[f"{ix.lower()}_min"] - ev[f"{ix.lower()}_base"]) <= -50], ["lmax", "lint"])}
    rng = np.random.default_rng(342_000)
    k0 = np.searchsorted(t, 0)
    arrs = {"t": t}
    for name, (e, cols) in variants.items():
        pairs = match(e[e.fq == "F1"], e[e.fq == "F3"], cols, 0.5 if name == "storm50" else 0.2)
        if len(pairs) < 3:
            say(f"epoch_window {ix} {name}: {len(pairs)} pairs, skipped"); continue
        ia, ib = [p[0] for p in pairs], [p[1] for p in pairs]
        out = {"n_pairs": len(pairs), "vpost_med": [float(ev.loc[ia].vpost.median()), float(ev.loc[ib].vpost.median())],
               "F_med": [float(ev.loc[ia].F107.median()), float(ev.loc[ib].F107.median())]}
        for align in ("fend", "min"):
            ca = np.array([curve(ev.loc[i], align) for i in ia]); cb = np.array([curve(ev.loc[i], align) for i in ib])
            arrs[f"{name}_{align}_F1"], arrs[f"{name}_{align}_F3"] = ca, cb
            # per-event recovered fraction at +6 h and +12 h after alignment (1 - y(t)/y(0)), y(0) < -5 nT
            res = {}
            for h in (6, 12):
                kh = np.searchsorted(t, h)
                def frac(c):
                    y0, yh = c[:, k0], c[:, kh]
                    ok = np.isfinite(y0) & np.isfinite(yh) & (y0 < -5)
                    return np.where(ok, 1 - yh / np.where(ok, y0, 1), np.nan)
                fa, fb = frac(ca), frac(cb)
                diffs = []
                for _ in range(a.B):
                    jj = rng.integers(0, len(pairs), len(pairs))
                    diffs.append(np.nanmedian(fa[jj]) - np.nanmedian(fb[jj]))
                q = np.nanquantile(diffs, [0.025, 0.5, 0.975])
                res[f"rec{h}h"] = {"F1": float(np.nanmedian(fa)), "F3": float(np.nanmedian(fb)),
                                   "n": [int(np.isfinite(fa).sum()), int(np.isfinite(fb).sum())],
                                   "diff_F1_minus_F3": [float(x) for x in q]}
            out[align] = res
            say(f"epoch_window {ix} {name} {align}: {len(pairs)} pairs (post VBs {out['vpost_med'][0]:.2f}/{out['vpost_med'][1]:.2f}) | "
                + " | ".join(f"{k}: F1 {v['F1']:.2f} F3 {v['F3']:.2f} diff {np.round(v['diff_F1_minus_F3'], 3).tolist()}"
                             for k, v in res.items()))
        summ[name] = out
    np.savez(OUT / f"epoch_window_{ix}.npz", **arrs)
    dump(f"epoch_window_{ix}", summ)

def cmd_exp_recovery(a):
    """Model-light recovery: per event, from the index minimum to the window end (6-30 h), fit
    y(t) = c + A exp(-t/tau) with free asymptote c (tau on a grid, c and A by least squares).
    Variants: raw index; pressure-corrected (y - b (sqrtP - sqrtP(t_min)), b from the pooled fit);
    asymptote fixed at the pre-event level (c = 0 relative to it). Compared across F10.7 terciles."""
    ix = a.index
    ev, _ = add_f(evc_common(ix))
    d = data(ev, [ix])
    P = F.prepare(ev, d, ix, ["VBs"], 0, group_col="fq")
    b = float(F.readable(F.fit(one_group(P), "burton")["theta"])["b"])
    grid = np.exp(np.linspace(np.log(0.5), np.log(100), 121))
    rows = []
    for _, e in ev.iterrows():
        base = e[f"{ix.lower()}_base"]
        tm = d.loc[e.f_start:e.f_end + pd.Timedelta("6h"), ix].idxmin()
        s = d.loc[tm:min(tm + pd.Timedelta("30h"), e.w_end), [ix, "sqrtP", "VBs"]].dropna(subset=[ix])
        if len(s) < 72 or (s.index[-1] - tm) < pd.Timedelta("6h"):
            continue
        tt = ((s.index - tm) / pd.Timedelta("1h")).to_numpy()
        y = s[ix].to_numpy() - base
        sp = s.sqrtP.interpolate(limit_direction="both").to_numpy()
        out = {"event": e.event, "fq": e.fq, "cycle": e.cycle, "F107": e.F107, "ymin": y[0],
               "vpost": float(s.VBs.mean()), "dur_h": tt[-1]}
        for var, yy in (("raw", y), ("pcorr", y - b * (sp - sp[0]))):
            best = (np.inf, np.nan, np.nan)
            for tau in grid:
                X = np.column_stack([np.ones_like(tt), np.exp(-tt / tau)])
                coef, res, *_ = np.linalg.lstsq(X, yy, rcond=None)
                sse = float(((yy - X @ coef) ** 2).sum())
                if sse < best[0] and coef[1] < 0:
                    best = (sse, tau, coef[0])
            out[f"tau_{var}"], out[f"c_{var}"] = best[1], best[2]
            # asymptote fixed at the pre-event level: y = A exp(-t/tau)
            best0 = (np.inf, np.nan)
            for tau in grid:
                x = np.exp(-tt / tau)
                A = (x @ yy) / (x @ x)
                sse = float(((yy - A * x) ** 2).sum())
                if sse < best0[0] and A < 0:
                    best0 = (sse, tau)
            out[f"tau0_{var}"] = best0[1]
        rows.append(out)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / f"exp_recovery_{ix}.parquet")
    rng = np.random.default_rng(343_000)
    summ = {"b": b, "n": df.groupby("fq").size().to_dict()}
    sel = {"all": df, "deep(ymin<=-20)": df[df.ymin <= -20], "quietpost(vpost<0.3)": df[df.vpost < 0.3]}
    for sn, dd in sel.items():
        summ[sn] = {}
        for col in ("tau_raw", "tau_pcorr", "tau0_raw", "tau0_pcorr"):
            # interior estimates only (not at the grid edges)
            x = dd[(dd[col] > grid[1]) & (dd[col] < grid[-2])]
            a1, a3 = np.log(x[x.fq == "F1"][col].to_numpy()), np.log(x[x.fq == "F3"][col].to_numpy())
            r = [np.exp(np.median(rng.choice(a1, len(a1))) - np.median(rng.choice(a3, len(a3)))) for _ in range(a.B)]
            q = np.quantile(r, [0.025, 0.5, 0.975])
            summ[sn][col] = {"n": [len(a1), len(a3)], "med_h": [float(np.exp(np.median(a1))), float(np.exp(np.median(a3)))],
                             "ratio_F1/F3": [float(v) for v in q]}
        say(f"exp_recovery {ix} {sn}: " + " | ".join(f"{c} {v['med_h'][0]:.1f}/{v['med_h'][1]:.1f} h ratio {np.round(v['ratio_F1/F3'], 3).tolist()}"
                                               for c, v in summ[sn].items()))
        summ[sn]["c_raw_med"] = dd.groupby("fq").c_raw.median().to_dict()
    say(f"exp_recovery {ix} free asymptote median by tercile (nT rel. pre-event): {summ['all']['c_raw_med']}")
    dump(f"exp_recovery_{ix}", summ)


# ------------------------------------------------------------------ which parameter varies
NESTED = {"both_free": (), "alpha_shared": ("alpha_VBs",), "tau_shared": ("log_tau",),
          "both_shared": ("alpha_VBs", "log_tau")}

def _w_nested(args):
    folder, model, fold, folds = args
    P = load_panel(folder)
    te = np.where(folds == fold)[0]
    tr = np.where(folds != fold)[0]
    sh = NESTED[model]
    r = F.fit(F.subset(P, tr), "burton", shared=sh, light=True) if sh else F.fit(F.subset(P, tr), "burton", light=True)
    th = r["theta"]
    Pt = F.subset(P, te)
    prm = F.unpack(th.to_numpy(), list(th.index), Pt.groups, Pt.g)
    u = F.solve_u(Pt, prm, "burton", iters=3)
    Ys, _ = F.simulate(Pt, prm, "burton", u)
    res = np.where(Pt.M, Pt.Y - Ys, np.nan)
    return {"model": model, "fold": fold, "sse": float(np.nansum(res ** 2)), "npts": int(np.isfinite(res).sum()),
            **{k: float(v) for k, v in F.readable(th).items()}}

def cmd_nested(a):
    ev, _ = add_f(evc_common(a.index))
    d = data(ev, [a.index])
    P = F.prepare(ev, d, a.index, ["VBs"], 0, group_col="fq")
    rng = np.random.default_rng(350_000)
    folds = np.zeros(len(P.n), int)
    for k in range(len(P.groups)):
        ii = np.where(P.g == k)[0]
        folds[ii] = rng.permutation(np.arange(len(ii)) % 10)
    folder = panel_dir("nested", P)
    tasks = [(folder, m, f, folds) for m in NESTED for f in range(10)]
    with get_context("spawn").Pool(a.workers) as pool:
        rows = pool.map(_w_nested, tasks)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / f"nested_{a.index}.parquet")
    summ = {}
    for m, g in df.groupby("model"):
        summ[m] = {"rmse": float(np.sqrt(g.sse.sum() / g.npts.sum())), "sse_by_fold": g.sort_values("fold").sse.tolist()}
    base = np.array(summ["both_shared"]["sse_by_fold"])
    for m in summ:
        dlt = np.array(summ[m]["sse_by_fold"]) - base
        summ[m]["dSSE_vs_both_shared_pct"] = float(100 * dlt.sum() / base.sum())
        summ[m]["folds_better"] = int((dlt < 0).sum())
    say(f"nested {a.index}: " + " | ".join(f"{m}: RMSE {v['rmse']:.4f} ΔSSE {v['dSSE_vs_both_shared_pct']:+.2f}% "
                                         f"({v['folds_better']}/10 folds better)" for m, v in summ.items()))
    dump(f"nested_{a.index}", summ)

def _w_identification(args):
    folder, scen, prm_t, r = args
    P = load_panel(folder)
    Rres = np.load(Path(folder) / "Rres.npy")
    rng = np.random.default_rng(360_000 + r + 1000 * ["null", "tau_only", "alpha_only"].index(scen))
    E, L = P.Y.shape
    a_e = np.array([prm_t["alpha"][P.groups[k]] for k in P.g])
    t_e = np.array([prm_t["tau"][P.groups[k]] for k in P.g])
    Y = synth_r(P, a_e[:, None] * P.Q[0], t_e, prm_t["b"], rng, Rres)
    th = F.readable(F.fit(replace(P, Y=np.where(P.M, Y, np.nan)), "burton", light=True)["theta"])
    return {"scen": scen, "rep": r, "tauF1/F3": th["tau_h@F1"] / th["tau_h@F3"],
            "alphaF1/F3": th["alpha_VBs@F1"] / th["alpha_VBs@F3"],
            "gainF1/F3": th["tau_h@F1"] * th["alpha_VBs@F1"] / (th["tau_h@F3"] * th["alpha_VBs@F3"])}

def cmd_identification(a):
    ev, _ = add_f(evc_common(a.index))
    d = data(ev, [a.index])
    P = F.prepare(ev, d, a.index, ["VBs"], 0, group_col="fq")
    folder = panel_dir("ident", P)
    np.save(Path(folder) / "Rres.npy", real_resid(P))  # residual pools per F10.7 tercile (Sq-type noise)
    th = F.readable(F.fit(P, "burton")["theta"])
    t1 = F.readable(F.fit(one_group(P), "burton")["theta"])
    gF = {g: th[f"alpha_VBs@{g}"] * th[f"tau_h@{g}"] for g in P.groups}
    scen = {
        "null": {"alpha": {g: t1["alpha_VBs"] for g in P.groups}, "tau": {g: t1["tau_h"] for g in P.groups}},
        "tau_only": {"alpha": {g: t1["alpha_VBs"] for g in P.groups}, "tau": {g: th[f"tau_h@{g}"] for g in P.groups}},
        # alpha carries the whole observed gain contrast, tau constant
        "alpha_only": {"alpha": {g: gF[g] / t1["tau_h"] for g in P.groups}, "tau": {g: t1["tau_h"] for g in P.groups}},
    }
    for s in scen.values():
        s["b"] = float(t1["b"])
    say(f"identification truths: {json.dumps(scen, default=float)}")
    tasks = [(folder, s, scen[s], r) for s in scen for r in range(a.R)]
    with get_context("spawn").Pool(a.workers) as pool:
        rows = pool.map(_w_identification, tasks)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / f"identification_{a.index}.parquet")
    obs = {"tauF1/F3": th["tau_h@F1"] / th["tau_h@F3"], "alphaF1/F3": th["alpha_VBs@F1"] / th["alpha_VBs@F3"]}
    summ = {"observed_point": obs, "truths": scen}
    for s, g in df.groupby("scen"):
        summ[s] = {c: [float(x) for x in g[c].quantile([0.025, 0.5, 0.975])] for c in ["tauF1/F3", "alphaF1/F3", "gainF1/F3"]}
        say(f"identification {s}: " + " | ".join(f"{c} {np.round(v, 3).tolist()}" for c, v in summ[s].items()))
    dump(f"identification_{a.index}", summ)


# ------------------------------------------------------------------ storms and prediction
def cmd_storms(a):
    ev, edges = add_f(events(a.index))
    ev["obs_min"] = ev[f"{a.index.lower()}_min"] - ev[f"{a.index.lower()}_base"]
    pred, *_ = predicted_min(ev, a.index)
    ev["pred_min"] = pred
    d = data(ev, [a.index])
    post = (ev.w_end - ev.f_end) / pd.Timedelta("1h")
    summ = {}
    for name, e in {"obs50_post24": ev[(ev.obs_min <= -50) & (post >= 24)], "pred50": ev[ev.pred_min <= -50],
                    "obs50_post24_c": evc_common(a.index).merge(ev[["event", "fq", "F107"]], on="event")
                    .pipe(lambda x: x[x.event.isin(ev[(ev.obs_min <= -50) & (post >= 24)].event)])}.items():
        e = e[e.fq.isin(["F1", "F2", "F3"])]
        P, bs, n = group_boot(f"s50_{name}", e, d, a.index, "fq", a.B, a.workers, 370_000 + len(name))
        summ[name] = {"n": n, "tau_h": {g: decide(bs[f"tau_h@{g}"]) for g in P.groups}, "ratios": ratios_by(bs, P.groups, "F3")}
        r = summ[name]["ratios"]["F1/F3"]
        say(f"storms {a.index} {name}: n {n} | τ F1/F3 {fmt(r['tau'])} | α {fmt(r['alpha'])} | gain {fmt(r['gain'])}")
        dump(f"storms_{a.index}", summ)

def cmd_cross_cycle(a):
    ev0 = evc_common(a.index)
    d = data(ev0, [a.index])
    summ = {}
    rng = np.random.default_rng(380_000)
    for col in ("F10.7_OBS_CENTER81", "F10.7_OBS_LAST81"):
        tag = "c81" if "CENTER" in col else "l81"
        tr0 = ev0[ev0.cycle == "SC23"]
        _, edges = add_f(tr0, col)  # terciles from the training cycle only
        ev, _ = add_f(ev0, col, edges=edges)
        tr, te = ev[ev.cycle == "SC23"], ev[ev.cycle != "SC23"]
        Ptr = F.prepare(tr, d, a.index, ["VBs"], 0, group_col="fq")
        models = {"const": F.readable(F.fit(one_group(Ptr), "burton")["theta"]),
                  "tauF": F.fit(Ptr, "burton", shared=("alpha_VBs", "b"))["theta"],
                  "alphaF": F.fit(Ptr, "burton", shared=("log_tau", "b"))["theta"],
                  "both": F.fit(Ptr, "burton")["theta"]}
        out = {"edges_SC23": edges[1:-1].tolist(), "params": {k: {n: float(v) for n, v in F.readable(t).items()} for k, t in models.items()}}
        for c in ("SC24", "SC25"):
            e = te[te.cycle == c]
            Pte = F.prepare(e, d, a.index, ["VBs"], 0, group_col="fq")
            # constant model on a one-group panel
            Pc = one_group(Pte)
            thc = F.fit(one_group(Ptr), "burton")["theta"]
            res = {"const": rmse_pred(Pc, thc)}
            for k in ("tauF", "alphaF", "both"):
                th = models[k]
                # align group order: test panel groups may be ordered differently
                Pt2 = replace(Pte, groups=Ptr.groups, g=np.array([Ptr.groups.index(Pte.groups[j]) for j in Pte.g]))
                res[k] = rmse_pred(Pt2, th)
            sse = {k: np.nansum(v ** 2, 1) for k, v in res.items()}
            npt = np.isfinite(res["const"]).sum(1)
            o = {"n_events": int(len(e)), "rmse": {k: float(np.sqrt(v.sum() / npt.sum())) for k, v in sse.items()}}
            for k in ("tauF", "alphaF", "both"):
                dd = []
                for _ in range(a.B):
                    jj = rng.integers(0, len(npt), len(npt))
                    dd.append(100 * (sse[k][jj].sum() - sse["const"][jj].sum()) / sse["const"][jj].sum())
                o[f"dSSE_{k}_pct"] = decide(pd.Series(dd) / 100 + 1)
            out[c] = o
            say(f"cross_cycle {a.index} {tag} {c}: RMSE " + " ".join(f"{k} {v:.4f}" for k, v in o["rmse"].items())
                + " | SSE ratio vs const: " + " ".join(f"{k} {fmt(o[f'dSSE_{k}_pct'])}" for k in ("tauF", "alphaF", "both")))
        summ[tag] = out
        dump(f"cross_cycle_{a.index}", summ)


# ------------------------------------------------------------------ covariates and diagnostics
def cmd_event_regression(a):
    pe = pd.read_parquet(Path(a.pe))
    ev, _ = add_f(evc_common(a.index))
    d = data(ev, [a.index, "P", "V"])
    ev = event_cov(ev, d).merge(pe[["event", "tau_h", "alpha"]], on="event")
    ev = ev[ev.tau_h.between(0.6, 190)].dropna(subset=["Pf", "Vf", "vbs_post", "F107"])
    ev["sir"] = (ev.driver_final == "sir_hss").astype(float)
    ev["cme"] = ev.driver_final.isin(["icme", "sheath"]).astype(float)
    doy = ev.f_start.dt.dayofyear
    ev["season"] = np.cos(4 * np.pi * (doy - 80) / 365.25)  # +1 near equinoxes
    X = pd.DataFrame({"F107": ev.F107, "log_vbs_max": np.log(ev.vbs_max), "log_vbs_int": np.log(ev.vbs_int.clip(lower=1e-3)),
                      "log_P": np.log(ev.Pf), "V": ev.Vf, "vbs_post": ev.vbs_post, "season": ev.season})
    Z = (X - X.mean()) / X.std()
    Z["sir"], Z["cme"] = ev.sir.to_numpy(), ev.cme.to_numpy()
    Z.insert(0, "const", 1.0)
    y = np.log(ev.tau_h.to_numpy())
    summ = {"n": int(len(y))}
    rng = np.random.default_rng(390_000)
    for spec, cols in {"F107_only": ["const", "F107"], "full": list(Z.columns),
                       "full_no_F107": [c for c in Z.columns if c != "F107"]}.items():
        A = Z[cols].to_numpy()
        coef = np.linalg.lstsq(A, y, rcond=None)[0]
        draws = []
        for _ in range(a.B):
            jj = rng.integers(0, len(y), len(y))
            draws.append(np.linalg.lstsq(A[jj], y[jj], rcond=None)[0])
        draws = np.array(draws)
        r2 = 1 - np.var(y - A @ coef) / np.var(y)
        summ[spec] = {"r2": float(r2), "coef": {c: {"point": float(coef[i]),
                                                     "ci": [float(x) for x in np.quantile(draws[:, i], [0.025, 0.975])]}
                                                 for i, c in enumerate(cols)}}
        say(f"event_regression {spec}: R2 {r2:.3f} | " + " ".join(f"{c} {coef[i]:+.3f} [{np.quantile(draws[:, i], 0.025):+.3f},"
                                                       f"{np.quantile(draws[:, i], 0.975):+.3f}]" for i, c in enumerate(cols) if c != "const"))
    # group fit: F tercile x forcing tercile x driver (SIR vs rest), tau F1/F3 pooled over strata by inverse variance
    dump(f"event_regression_{a.index}", summ)

def cmd_diagnostics(a):
    ev, _ = add_f(evc_common(a.index))
    d = data(ev, [a.index])
    P = F.prepare(ev, d, a.index, ["VBs"], 0, group_col="cycle")
    r = F.fit(P, "burton")
    pre = ev.set_index("event").loc[P.events]
    u_rel = r["u"] - (pre[f"{a.index.lower()}_base"].to_numpy() if f"{a.index.lower()}_base" in pre else 0)
    post = ((pre.w_end - pre.f_end) / pd.Timedelta("1h")).to_numpy()
    summ = {"by_cycle": {}, "by_fq": {}}
    for key, lab in (("by_cycle", pre.cycle.to_numpy()), ("by_fq", pre.fq.to_numpy())):
        for g in np.unique(lab):
            m = lab == g
            summ[key][g] = {"n": int(m.sum()), "post_h_q": np.round(np.quantile(post[m], [0.25, 0.5, 0.75]), 2).tolist(),
                            "u_minus_base_q": np.round(np.quantile(u_rel[m], [0.25, 0.5, 0.75]), 2).tolist(),
                            "month_frac_equinox": float(np.isin(pre.f_start.dt.month.to_numpy()[m], [3, 4, 9, 10]).mean()),
                            "vbs_max_med": float(np.median(pre.vbs_max.to_numpy()[m]))}
    # fraction of event-window time with VBs in gaps longer than 1 h (set to zero in the fit)
    for c, g in ev.groupby("cycle"):
        tot = lng = 0
        for x, y in zip(g.w_start, g.w_end):
            s = d.loc[x:y, "VBs"].isna().to_numpy()
            tot += len(s)
            if s.any():
                runs = np.diff(np.flatnonzero(np.diff(np.r_[0, s.astype(int), 0])))[::2]
                lng += runs[runs > 12].sum()
        summ["by_cycle"][c]["frac_long_gap"] = float(lng / max(tot, 1))
    # misfit profile in tau (per cycle; VP: alpha, b, u_e re-solved at each fixed tau)
    prof = {}
    for k, gname in enumerate(P.groups):
        Pg = F.subset(P, np.where(P.g == k)[0])
        Pg = replace(Pg, g=np.zeros(len(Pg.n), int), groups=[gname])
        arr = F._vp_arrays(Pg)
        grid = np.linspace(np.log(3), np.log(30), 41)
        sse = []
        for lt in grid:
            G, h, tt = F._vp_stats(*arr[:5], arr[5], np.exp(-lt), 0.0, F.DT_H)
            coef = np.linalg.solve(G, h)
            sse.append(float(tt - h @ coef))
        sse = np.array(sse)
        npts = int(Pg.M.sum())
        prof[gname] = {"tau_h": np.exp(grid).round(3).tolist(), "rmse": np.sqrt(np.maximum(sse, 0) / npts).round(5).tolist()}
    summ["profile"] = prof
    say(f"diagnostics {a.index}: " + json.dumps({k: v for k, v in summ.items() if k != "profile"}, default=float)[:1500])
    dump(f"diagnostics_{a.index}", summ)


# ------------------------------------------------------------------ decay-form misspecification
def _w_misspecified_decay(args):
    fc, ff, fw, dec, theta, names, r = args
    Pc, Pf, Pw = load_panel(fc), load_panel(ff), load_panel(fw)
    rng = np.random.default_rng(240_000 + r + (0 if dec == "cons_abs" else 50_000))
    out = {"rep": r, "truth": dec}
    Rres = np.load(Path(fc) / "Rres.npy")
    prm = F.unpack(theta, names, ["all"], np.zeros(len(Pc.n), int))
    Y = synth_decay(Pc, prm, dec, rng, Rres)
    th = F.readable(F.fit(replace(Pc, Y=Y), "burton", light=True)["theta"])
    out["tau24/23"] = th["tau_h@SC24"] / th["tau_h@SC23"]
    out["alpha24/23"] = th["alpha_VBs@SC24"] / th["alpha_VBs@SC23"]
    # same synthetic series regrouped by F10.7 tercile (Pf has the same events in the same order)
    th = F.readable(F.fit(replace(Pf, Y=Y), "burton", light=True)["theta"])
    out["tauF1/F3"] = th["tau_h@F1"] / th["tau_h@F3"]
    out["alphaF1/F3"] = th["alpha_VBs@F1"] / th["alpha_VBs@F3"]
    # common 24-h window: own events and windows, own truth draw
    Rw = np.load(Path(fw) / "Rres.npy")
    prmw = F.unpack(theta, names, ["all"], np.zeros(len(Pw.n), int))
    Yw = synth_decay(Pw, prmw, dec, rng, Rw)
    th = F.readable(F.fit(replace(Pw, Y=Yw), "burton", light=True)["theta"])
    out["tau24/23_post24"] = th["tau_h@SC24"] / th["tau_h@SC23"]
    return out

def cmd_misspecified_decay(a):
    ev = evc_common(a.index)
    f = f107_series()
    ev["F107"] = f.reindex(ev.f_start.dt.normalize()).to_numpy()
    ev = ev.dropna(subset=["F107"])
    edges = ev.F107.quantile([0, 1 / 3, 2 / 3, 1]).to_numpy()
    ev["fq"] = pd.cut(ev.F107, edges, labels=["F1", "F2", "F3"], include_lowest=True).astype(str)
    d = data(ev, [a.index])
    Pc = F.prepare(ev, d, a.index, ["VBs"], 0, group_col="cycle")
    Pf = F.prepare(ev, d, a.index, ["VBs"], 0, group_col="fq")
    assert (Pc.events == Pf.events).all()
    ew = post24(ev)
    Pw = F.prepare(ew, d, a.index, ["VBs"], 0, group_col="cycle")
    fc, ff, fw = panel_dir("sd_cyc", Pc), panel_dir("sd_f107", Pf), panel_dir("sd_post24", Pw)
    np.save(Path(fc) / "Rres.npy", real_resid(Pc))
    np.save(Path(fw) / "Rres.npy", real_resid(Pw))
    summ = {"truth": {}}
    tasks = []
    for dec in ("cons_abs", "obm"):
        r = F.fit(one_group(Pc), dec)
        th = r["theta"]
        summ["truth"][dec] = {k: float(v) for k, v in th.items()}
        say(f"synthdec truth {dec}: {summ['truth'][dec]} RMSE {r['rmse']:.3f}")
        tasks += [(fc, ff, fw, dec, th.to_numpy(), list(th.index), i) for i in range(a.R)]
    with get_context("spawn").Pool(a.workers) as pool:
        rows = []
        for i, res in enumerate(pool.imap_unordered(_w_misspecified_decay, tasks)):
            rows.append(res)
            if (i + 1) % 20 == 0:
                say(f"   [{i + 1}/{len(tasks)}]")
                pd.DataFrame(rows).to_parquet(OUT / f"misspecified_decay_{a.index}.parquet")
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / f"misspecified_decay_{a.index}.parquet")
    for dec, g in df.groupby("truth"):
        summ[dec] = {c: [float(x) for x in g[c].quantile([0.025, 0.5, 0.975])]
                     for c in ["tau24/23", "alpha24/23", "tauF1/F3", "alphaF1/F3", "tau24/23_post24"]}
        say(f"synthdec {dec}: " + " | ".join(f"{c} {np.round(v, 3).tolist()}" for c, v in summ[dec].items()))
    dump(f"misspecified_decay_{a.index}", summ)


# ------------------------------------------------------------------ prior activity, local time, season and cycle phase
def prior_cov(ev, d, ix):
    """Prior activity: index level over the 72 h before the pre-window relative to the pre-event level,
    its minimum, and the change over the last 24 h before forcing."""
    m72, min72, slope = [], [], []
    for _, e in ev.iterrows():
        base = e[f"{ix.lower()}_base"]
        s = d.loc[e.f_start - pd.Timedelta("78h"):e.f_start - pd.Timedelta("6h"), ix]
        m72.append(s.mean() - base); min72.append(s.min())
        a = d.loc[e.f_start - pd.Timedelta("30h"):e.f_start - pd.Timedelta("24h"), ix].mean()
        b = d.loc[e.f_start - pd.Timedelta("6h"):e.f_start, ix].mean()
        slope.append(b - a)
    ev = ev.copy()
    ev["prior_m72"], ev["prior_min72"], ev["prior_d24"] = m72, min72, slope
    return ev

def cmd_prior_activity(a):
    summ = {}
    for ix in ("SMR", "SYM_H"):
        ev, _ = add_f(evc_common(ix))
        d = data(ev, [ix])
        ev = prior_cov(ev, d, ix)
        gap = ev.prev_gap_h.fillna(1e9)
        sel = {"gap48": ev[gap >= 48], "gap72": ev[gap >= 72],
               "quiet72": ev[(gap >= 72) & (ev.prior_min72 > -30) & (ev.prior_d24.abs() < 5)],
               "flat24": ev[ev.prior_d24.abs() < 3]}
        summ[ix] = {"prior_by_fq": ev.groupby("fq")[["prior_m72", "prior_min72", "prior_d24", "prev_gap_h"]].median().to_dict()}
        for k, e in sel.items():
            r = fq_test(f"pr_{ix}_{k}", e, d, ix, a.B, a.workers, 450_000 + len(k))
            summ[ix][k] = r
            say(f"prior_activity {ix} {k}: n {r['n']} | τ F1/F3 {fmt(r['tau'])} | α {fmt(r['alpha'])} | gain {fmt(r['gain'])}")
            dump("prior_activity", summ)
        say(f"prior_activity {ix} medians by tercile: {summ[ix]['prior_by_fq']}")
    # per-event regression with prior-activity covariates (SMR)
    pe = pd.read_parquet(Path(a.pe))
    ev, _ = add_f(evc_common("SMR"))
    d = data(ev, ["SMR", "P", "V"])
    ev = prior_cov(event_cov(ev, d), d, "SMR").merge(pe[["event", "tau_h"]], on="event")
    ev = ev[ev.tau_h.between(0.6, 190)].dropna(subset=["Pf", "Vf", "vbs_post", "F107", "prior_m72", "prior_d24"])
    X = pd.DataFrame({"F107": ev.F107, "log_vbs_max": np.log(ev.vbs_max), "log_P": np.log(ev.Pf), "V": ev.Vf,
                      "vbs_post": ev.vbs_post, "prior_m72": ev.prior_m72, "prior_d24": ev.prior_d24,
                      "log_gap": np.log(ev.prev_gap_h.fillna(500).clip(upper=500))})
    Z = (X - X.mean()) / X.std(); Z.insert(0, "const", 1.0)
    y = np.log(ev.tau_h.to_numpy()); A = Z.to_numpy()
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    rng = np.random.default_rng(451_000)
    dr = np.array([np.linalg.lstsq(A[j], y[j], rcond=None)[0] for j in (rng.integers(0, len(y), len(y)) for _ in range(a.B))])
    summ["regression_SMR"] = {"n": int(len(y)), "coef": {c: {"point": float(coef[i]), "ci": np.quantile(dr[:, i], [.025, .975]).tolist()}
                                                       for i, c in enumerate(Z.columns)}}
    say("prior_activity regression: " + " ".join(f"{c} {coef[i]:+.3f} [{np.quantile(dr[:, i], .025):+.3f},{np.quantile(dr[:, i], .975):+.3f}]"
                                         for i, c in enumerate(Z.columns) if c != "const"))
    dump("prior_activity", summ)

def cmd_local_time_sectors(a):
    ev, _ = add_f(evc_common("SMR"))
    cols = ["SMR00", "SMR06", "SMR12", "SMR18"]
    d = data(ev, ["SMR"] + cols)
    summ = {}
    for c in cols:
        r = fq_test(f"sec_{c}", ev, d, c, a.B, a.workers, 460_000 + int(c[-2:]))
        summ[c] = r
        say(f"local_time_sectors {c}: n {r['n']} | τ F1/F3 {fmt(r['tau'])} | α {fmt(r['alpha'])} | gain {fmt(r['gain'])}")
        dump("local_time_sectors", summ)
    m = ev.f_start.dt.month
    for k, e in {"equinox": ev[m.isin([3, 4, 9, 10])], "solstice": ev[m.isin([5, 6, 7, 11, 12, 1])]}.items():
        r = fq_test(f"sea_{k}", e, d, "SMR", a.B, a.workers, 461_000 + len(k))
        summ[k] = r
        say(f"local_time_sectors season {k}: n {r['n']} | τ F1/F3 {fmt(r['tau'])} | gain {fmt(r['gain'])}")
        dump("local_time_sectors", summ)

CYCLE_MAX = {"SC22": "1989-07-01", "SC23": "2001-11-01", "SC24": "2014-04-01", "SC25": "2024-10-01"}

def cmd_cycle_phase(a):
    ev, _ = add_f(evc_common(a.index))
    d = data(ev, [a.index])
    ev["phase"] = np.where(ev.f_start < ev.cycle.map(lambda c: pd.Timestamp(CYCLE_MAX[c])), "rise", "decl")
    summ = {"n_phase_fq": ev.groupby(["phase", "fq"]).size().astype(int).to_dict()}
    summ["n_phase_fq"] = {f"{k[0]}_{k[1]}": v for k, v in summ["n_phase_fq"].items()}
    for ph in ("rise", "decl"):
        r = fq_test(f"ph_{ph}", ev[ev.phase == ph], d, a.index, a.B, a.workers, 470_000 + len(ph))
        summ[f"F1/F3_{ph}"] = r
        say(f"cycle_phase {ph}: n {r['n']} | τ F1/F3 {fmt(r['tau'])} | α {fmt(r['alpha'])} | gain {fmt(r['gain'])}")
    ev["pf"] = ev.phase + "_" + ev.fq
    P, bs, n = group_boot("ph_pf", ev, d, a.index, "pf", a.B, a.workers, 471_000)
    for q in ("F1", "F2", "F3"):
        t = bs[f"tau_h@decl_{q}"] / bs[f"tau_h@rise_{q}"]
        al = bs[f"alpha_VBs@decl_{q}"] / bs[f"alpha_VBs@rise_{q}"]
        summ[f"decl/rise_{q}"] = {"n": [n[f"decl_{q}"], n[f"rise_{q}"]], "tau": decide(t), "alpha": decide(al), "gain": decide(t * al)}
        say(f"cycle_phase declining/rising at {q}: n {summ[f'decl/rise_{q}']['n']} | τ {fmt(decide(t))} | α {fmt(decide(al))}")
    dump(f"cycle_phase_{a.index}", summ)


# ------------------------------------------------------------------ activity and cycle at once
def cmd_f107_cycle_window(a):
    summ = {}
    for ix in ("SMR", "SYM_H", "Dst"):
        ev = evc_common(ix)
        ev = ev[ev.cycle.isin(["SC23", "SC24"])]
        ev, edges = add_f(ev)
        d = data(ev, [ix])
        summ[ix] = {"edges": edges[1:-1].tolist()}
        for win, e0 in {"as_fitted": ev, "common24": post_win(ev, 24)}.items():
            for q in ("F1", "F2", "F3"):
                e = e0[e0.fq == q]
                res = cycle_fit(f"fmw_{ix}_{win}_{q}", e, d, ix, ["VBs"], "burton", a.B, 500_000 + len(win) + int(q[1]))
                t = res["tau_SC24/SC23"]
                res["tau_ci_halfwidth"] = (t["hi"] - t["lo"]) / 2
                summ[ix][f"{win}_{q}"] = res
                show(f"fmatchwin {ix} {win} {q}", res)
            dump("f107_cycle_window", summ)

def cmd_rest_level_trend(a):
    """Per-event linear trend s_e t added to the free rest level: F10.7 tercile contrast and cycle ratios."""
    summ = {}
    for ix in ("SMR", "SYM_H"):
        ev, _ = add_f(evc_common(ix))
        d = data(ev, [ix])
        P = F.prepare(ev, d, ix, ["VBs"], 0, group_col="fq")
        evi = ev.set_index("event").loc[P.events]
        lab = {"fq": evi.fq.to_numpy(), "cycle": evi.cycle.to_numpy()}
        gap = evi.prev_gap_h.fillna(1e9).to_numpy()
        summ[ix] = {}
        for trend in (False, True):
            G, h, tt, npts = event_stats(P, trend)
            key = "trend" if trend else "no_trend"
            out = {}
            rng = np.random.default_rng(530_000 + trend)
            for gname, ref, sel in (("fq", "F3", np.ones(len(gap), bool)), ("cycle", "SC23", np.ones(len(gap), bool)),
                                    ("fq", "F3", gap >= 48)):
                L_ = lab[gname]
                grps = sorted(set(L_[sel]))
                point = {g: fit_stats(G, h, tt, np.where(sel & (L_ == g))[0]) for g in grps}
                draws = []
                for _ in range(a.B):
                    row = {}
                    for g in grps:
                        ii = np.where(sel & (L_ == g))[0]
                        r = fit_stats(G, h, tt, rng.choice(ii, len(ii)))
                        row[g] = (r["alpha"], r["tau"])
                    draws.append(row)
                tag = gname + ("_calm48" if not sel.all() else "")
                out[tag] = {"point": {g: {k: v for k, v in p.items() if k != "j"} for g, p in point.items()},
                            "n": {g: int((sel & (L_ == g)).sum()) for g in grps}}
                for g in grps:
                    if g == ref:
                        continue
                    al = pd.Series([dr[g][0] / dr[ref][0] for dr in draws]); ta = pd.Series([dr[g][1] / dr[ref][1] for dr in draws])
                    out[tag][f"{g}/{ref}"] = {"alpha": decide(al), "tau": decide(ta), "gain": decide(al * ta)}
                    say(f"rest_level_trend {ix} {key} {tag} {g}/{ref}: τ {fmt(decide(ta))} | α {fmt(decide(al))} | gain {fmt(decide(al * ta))}")
            summ[ix][key] = out
            dump("rest_level_trend", summ)

def cmd_activity_vs_cycle(a):
    """Out-of-event comparison: parameters by F10.7 tercile (no cycle terms) vs by cycle vs both vs constant,
    on SC23-SC25, with and without the per-event trend (10-fold CV grouped by event)."""
    summ = {}
    for ix in ("SMR", "SYM_H"):
        ev, _ = add_f(evc_common(ix))
        d = data(ev, [ix])
        P = F.prepare(ev, d, ix, ["VBs"], 0, group_col="fq")
        evi = ev.set_index("event").loc[P.events]
        q5 = pd.qcut(evi.F107, 5, labels=False).astype(str).to_numpy()
        labs = {"const": np.zeros(len(evi), int).astype(str), "F10.7 tercile": evi.fq.to_numpy(), "cycle": evi.cycle.to_numpy(),
                "F10.7 quintile": q5, "cycle x tercile": (evi.cycle + evi.fq).to_numpy()}
        rng = np.random.default_rng(540_000)
        folds = rng.permutation(np.arange(len(evi)) % 10)
        summ[ix] = {}
        for trend in (False, True):
            G, h, tt, npts = event_stats(P, trend)
            res = {}
            for mname, L_ in labs.items():
                sse_ev = np.zeros(len(evi))
                for f in range(10):
                    tr, te = folds != f, folds == f
                    for g in set(L_):
                        p = fit_stats(G, h, tt, np.where(tr & (L_ == g))[0])
                        ii = np.where(te & (L_ == g))[0]
                        th = np.array([p["alpha"], p["b"]]); j = p["j"]
                        sse_ev[ii] = tt[ii, j] - 2 * h[ii, j] @ th + np.einsum("a,eab,b->e", th, G[ii, j], th)
                res[mname] = sse_ev
            base = res["const"]
            out = {}
            for mname, v in res.items():
                dd = [100 * (v[jj].sum() / base[jj].sum() - 1) for jj in (rng.integers(0, len(v), len(v)) for _ in range(a.B))]
                out[mname] = {"rmse": float(np.sqrt(v.sum() / npts.sum())), "dSSE_pct": float(100 * (v.sum() / base.sum() - 1)),
                              "ci": np.quantile(dd, [.025, .975]).tolist()}
            dlt = [100 * (res["F10.7 tercile"][jj].sum() - res["cycle"][jj].sum()) / base[jj].sum()
                   for jj in (rng.integers(0, len(base), len(base)) for _ in range(a.B))]
            out["tercile_minus_cycle_pct"] = {"med": float(np.median(dlt)), "ci": np.quantile(dlt, [.025, .975]).tolist()}
            key = "trend" if trend else "no_trend"
            summ[ix][key] = out
            say(f"activity_vs_cycle {ix} {key}: " + " | ".join(f"{m} ΔSSE {v['dSSE_pct']:+.2f}% [{v['ci'][0]:+.2f},{v['ci'][1]:+.2f}]"
                                                for m, v in out.items() if m != "tercile_minus_cycle_pct")
                + f" | tercile−cycle {out['tercile_minus_cycle_pct']['med']:+.2f}% {np.round(out['tercile_minus_cycle_pct']['ci'], 2).tolist()}")
            dump("activity_vs_cycle", summ)


# ------------------------------------------------------------------ Cycle 22 data
def cmd_cycle22_data(a):
    ev = pd.read_parquet(PROC / "events_thr1.parquet")
    ev = ev[ev.cycle.isin(["SC22", "SC23", "SC24", "SC25"])]
    lo, hi = common_range(events("SMR"))
    out = {}
    for c, g in ev.groupby("cycle"):
        gc = g[g.vbs_max.between(lo, hi)]
        o = {"n_all": int(len(g)), "n_common": int(len(gc)),
             "vbs_valid_median": float(gc.vbs_valid.median()), "frac_vbs_valid_ge80": float((gc.vbs_valid >= 0.8).mean()),
             "frac_vbs_valid_ge95": float((gc.vbs_valid >= 0.95).mean())}
        for ix in ("smr", "sym_h", "dst"):
            o[f"frac_{ix}_valid_ge95"] = float((gc[f"{ix}_valid"] >= 0.95).mean())
        # share of interpolated 1-min values in event windows (OMNI pct_interp) and of missing VBs
        yrs = sorted(set(gc.f_start.dt.year))
        d = load_5min(["VBs", "pct_interp", "imf_sc"], yrs[0], yrs[-1])
        w = pd.concat([d.loc[x:y] for x, y in zip(gc.w_start, gc.w_end)])
        o["frac_vbs_missing_in_windows"] = float(w.VBs.isna().mean())
        o["pct_interp_mean"] = float(w.pct_interp.mean())
        o["imf_sc_share"] = {str(k): float(v) for k, v in w.imf_sc.value_counts(normalize=True).head(4).items()}
        out[c] = o
        say(f"cycle22_data {c}: {o}")
    dump("cycle22_data", out)

def cmd_cycle22_complete(a):
    """SC22 F10.7 test restricted to events whose whole window has few VBs gaps."""
    lo, hi = common_range(events("SMR"))
    summ = {}
    for ix in ("SYM_H", "Dst", "SMR"):
        ev = events_all(ix)
        ev = ev[(ev.cycle == "SC22") & (ev.vbs_max >= lo) & (ev.vbs_max <= hi)]
        d = data(ev, [ix])
        ev = ev.copy()
        ev["wvalid"] = [d.loc[x:y, "VBs"].notna().mean() for x, y in zip(ev.w_start, ev.w_end)]
        ev, edges = add_f(ev)
        summ[ix] = {"wvalid_median": float(ev.wvalid.median())}
        for thr in (0.8, 0.9):
            e = ev[ev.wvalid >= thr]
            r = fq_test(f"sc22b_{ix}_{thr}", e, d, ix, a.B, a.workers, 520_000 + int(thr * 10))
            summ[ix][f"wvalid_ge{thr}"] = r
            say(f"cycle22_complete {ix} window VBs valid >= {thr}: n {r['n']} | τ F1/F3 {fmt(r['tau'])} | α {fmt(r['alpha'])}")
            dump("cycle22_complete", summ)


# ------------------------------------------------------------------ controls of the activity contrast
def cmd_activity_controls(a):
    """Controls of the F10.7 contrast: common windows, fixed rest level, two time scales, within SC25, coupling
    functions, speed strata, 27-day F10.7 modulation, prior state, asymmetry, SC23-only prediction."""
    summ = {}
    def rep(key, r, ref="F3", g="F1"):
        summ[key] = r
        x = r[f"{g}/{ref}"]
        say(f"activity_controls {key}: n {r['n']} | τ {fmt(x['tau'])} | α {fmt(x['alpha'])} | gain {fmt(x['gain'])}")
        dump(f"activity_controls_{a.index}", summ)
    ix = a.index
    ev, _ = add_f(evc_common(ix))
    d = data(ev, [ix, "EKL", "dPhi", "dPhiP", "V", "ASY_H", "SMR06", "SMR18"] if ix == "SMR" else [ix, "EKL", "dPhi", "dPhiP", "V", "ASY_H"])
    P, evi = fq_panel(ev, d, ix)
    lab = evi.fq.to_numpy()
    # 1. fixed rest level, free level, trend, two time scales (same events, as-fitted windows)
    rep("free_level", stats_contrast(P, lab, "F3", a.B, 600_001))
    base = evi[f"{ix.lower()}_base"].to_numpy()
    rep("fixed_level", stats_contrast(P, lab, "F3", a.B, 600_002, u_fix=np.zeros(len(base))))
    rep("fixed_level_slow48h", stats_contrast(P, lab, "F3", a.B, 600_009, u_fix=np.zeros(len(base)), slow=48.0))
    for sl in (24, 48, 96):
        rep(f"slow{sl}h", stats_contrast(P, lab, "F3", a.B, 600_003 + sl, slow=float(sl)))
    # 2. common post-forcing windows
    for h in (24, 48):
        e = post_win(ev, h)
        Pw, ew = fq_panel(e, d, ix)
        rep(f"common{h}h", stats_contrast(Pw, ew.fq.to_numpy(), "F3", a.B, 600_100 + h))
        rep(f"common{h}h_fixed_level", stats_contrast(Pw, ew.fq.to_numpy(), "F3", a.B, 600_200 + h,
                                                       u_fix=np.zeros(len(ew))))
    # 3. within SC25 and leave-one-cycle-out
    for c in ("SC23", "SC24", "SC25"):
        m = (evi.cycle == c).to_numpy()
        Pc = F.subset(P, np.where(m)[0])
        rep(f"within_{c}", stats_contrast(Pc, lab[m], "F3", a.B, 600_300 + int(c[-1])))
        Pn = F.subset(P, np.where(~m)[0])
        rep(f"without_{c}", stats_contrast(Pn, lab[~m], "F3", a.B, 600_400 + int(c[-1])))
    # 4. coupling functions (tau ratio; alpha of the single channel)
    for cpl in ("EKL", "dPhi", "dPhiP"):
        Pq, eq = fq_panel(ev, d, ix, inj=(cpl,))
        rep(f"coupling_{cpl}", stats_contrast(Pq, eq.fq.to_numpy(), "F3", a.B, 600_500 + len(cpl)))
    # 5. solar wind speed strata and prior state (F1/F3 inside each stratum)
    vf = np.array([d.loc[x:y, "V"].median() for x, y in zip(evi.f_start, evi.f_end)])
    vt = pd.qcut(vf, 3, labels=["V1", "V2", "V3"]).astype(str)
    for v in ("V1", "V2", "V3"):
        m = vt == v
        rep(f"speed_{v}", stats_contrast(F.subset(P, np.where(m)[0]), lab[m], "F3", a.B, 600_600 + int(v[1])))
    summ["speed_tercile_edges_kms"] = np.nanquantile(vf, [1 / 3, 2 / 3]).tolist()
    for days in (3, 7, 27):
        pm = np.array([d.loc[x - pd.Timedelta(f"{days}D"):x - pd.Timedelta("6h"), ix].mean() for x in evi.f_start])
        pt = pd.qcut(pm, 3, labels=["quiet", "mid", "active"]).astype(str)
        summ[f"prior{days}d_edges_nT"] = np.nanquantile(pm, [1 / 3, 2 / 3]).tolist()
        summ[f"prior{days}d_median_by_fq"] = {q: float(np.nanmedian(pm[lab == q])) for q in ("F1", "F2", "F3")}
        for s_ in ("quiet", "mid", "active"):
            m = pt == s_
            rep(f"prior{days}d_{s_}", stats_contrast(F.subset(P, np.where(m)[0]), lab[m], "F3", a.B, 600_700 + days + len(s_)))
    # 6. 27-day modulation of F10.7: daily minus 81-day centred mean, terciles, inside each 81-day tercile
    fd = f107("F10.7_OBS").reindex(evi.f_start.dt.normalize()).to_numpy() - evi.F107.to_numpy()
    rt = pd.qcut(fd, 3, labels=["R1", "R2", "R3"]).astype(str)
    summ["rotation_edges_sfu"] = np.nanquantile(fd, [1 / 3, 2 / 3]).tolist()
    rep("rotation_all", stats_contrast(P, rt, "R3", a.B, 600_800), ref="R3", g="R1")
    for q in ("F1", "F2", "F3"):
        m = lab == q
        rep(f"rotation_in_{q}", stats_contrast(F.subset(P, np.where(m)[0]), rt[m], "R3", a.B, 600_810 + int(q[1])), ref="R3", g="R1")
    # 7. asymmetry during recovery (descriptive): mean ASY-H and (SMR18 - SMR06) in the 12 h after forcing
    asy = np.array([d.loc[y:y + pd.Timedelta("12h"), "ASY_H"].mean() for y in evi.f_end])
    depth = (evi[f"{ix.lower()}_min"] - evi[f"{ix.lower()}_base"]).to_numpy()
    summ["asym"] = {q: {"ASY_H_median": float(np.nanmedian(asy[lab == q])), "depth_median": float(np.nanmedian(depth[lab == q])),
                        "ASY_over_depth_median": float(np.nanmedian(asy[lab == q] / np.abs(depth[lab == q]).clip(min=5)))}
                    for q in ("F1", "F2", "F3")}
    if ix == "SMR":
        dd = np.array([(d.loc[y:y + pd.Timedelta("12h"), "SMR18"] - d.loc[y:y + pd.Timedelta("12h"), "SMR06"]).mean() for y in evi.f_end])
        for q in ("F1", "F2", "F3"):
            summ["asym"][q]["SMR18_minus_SMR06_median"] = float(np.nanmedian(dd[lab == q]))
    say(f"activity_controls asym: {summ['asym']}")
    # 8. prediction of cycle tau ratios from the SC23-only quintile dependence, same events and windows
    for win, e0 in (("as_fitted", ev), ("common24", post_win(ev, 24))):
        q5 = pd.qcut(ev.F107, 5, retbins=True)[1]; q5[0], q5[-1] = -np.inf, np.inf
        e0 = e0.copy(); e0["q5"] = pd.cut(e0.F107, q5, labels=[f"Q{i}" for i in range(1, 6)]).astype(str)
        Pq, eq = fq_panel(e0, d, ix, col="q5")
        G, h, tt, _ = event_stats(Pq, False)
        m23 = (eq.cycle == "SC23").to_numpy(); qlab = eq.q5.to_numpy(); cyc = eq.cycle.to_numpy()
        fmed = np.array([np.median(eq.F107[(qlab == f"Q{i}")]) for i in range(1, 6)])
        rng = np.random.default_rng(600_900 + len(win))
        pr, ob = [], []
        for _ in range(a.B):
            lt = []
            for i in range(1, 6):
                ii = np.where(m23 & (qlab == f"Q{i}"))[0]
                lt.append(np.log(fit_stats(G, h, tt, rng.choice(ii, len(ii)))["tau"]))
            mc = {c: np.mean(np.interp(eq.F107[cyc == c], fmed, lt)) for c in ("SC23", "SC24", "SC25")}
            tc = {c: fit_stats(G, h, tt, rng.choice(np.where(cyc == c)[0], (cyc == c).sum()))["tau"] for c in ("SC23", "SC24", "SC25")}
            pr.append({c: np.exp(mc[c] - mc["SC23"]) for c in ("SC24", "SC25")})
            ob.append({c: tc[c] / tc["SC23"] for c in ("SC24", "SC25")})
        pr, ob = pd.DataFrame(pr), pd.DataFrame(ob)
        summ[f"pred_sc23only_{win}"] = {c: {"predicted": decide(pr[c]), "observed": decide(ob[c]), "obs_over_pred": decide(ob[c] / pr[c])}
                                        for c in ("SC24", "SC25")}
        for c in ("SC24", "SC25"):
            v = summ[f"pred_sc23only_{win}"][c]
            say(f"activity_controls pred {win} {c}: predicted {fmt(v['predicted'])} | observed {fmt(v['observed'])} | obs/pred {fmt(v['obs_over_pred'])}")
        dump(f"activity_controls_{a.index}", summ)


# ------------------------------------------------------------------ rest level
def cmd_rest_level(a):
    """Per-event rest level u_e from the model at the fitted tercile parameters (free level, SMR and SYM-H):
    u_e relative to the pre-event base by F10.7 tercile, with a bootstrap CI of the F1 - F3 median difference."""
    out = {}
    rng = np.random.default_rng(760_000)
    for ix in ("SMR", "SYM_H"):
        ev, _ = add_f(evc_common(ix))
        d = data(ev, [ix])
        P, evi = fq_panel(ev, d, ix)
        lab = evi.fq.astype(str).to_numpy()
        G, h, tt, _ = event_stats(P, False)
        prm = {g: fit_stats(G, h, tt, np.where(lab == g)[0]) for g in ("F1", "F2", "F3")}
        E, L = P.Y.shape
        M = P.M.astype(float); Y = np.where(P.M, P.Y, 0.0); Y0 = P.Y[:, 0]
        D = np.where(P.M, P.S - P.S[:, :1], 0.0); Q = P.Q[0]
        u = np.full(E, np.nan)
        for g, pg in prm.items():
            idx = np.where(lab == g)[0]
            f = 1 - F.DT_H / pg["tau"]
            C = np.zeros((len(idx), L)); c = np.zeros(len(idx))
            for k in range(L):
                C[:, k] = c
                c = c * f + F.DT_H * Q[idx, k]
            ek = f ** np.arange(L)
            r = (Y[idx] - Y0[idx, None] * ek[None, :] - pg["alpha"] * C - pg["b"] * D[idx]) * M[idx]
            z = (1 - ek)[None, :] * M[idx]
            u[idx] = (z * r).sum(1) / np.maximum((z * z).sum(1), 1e-9)
        base = evi[f"{ix.lower()}_base"].to_numpy()
        du = u  # Y is already relative to the pre-event median
        res = {"params": {g: {k: v for k, v in p_.items() if k != "j"} for g, p_ in prm.items()},
               "median_u_minus_base": {g: float(np.nanmedian(du[lab == g])) for g in ("F1", "F2", "F3")},
               "median_u_minus_Y0": {g: float(np.nanmedian((u - Y0)[lab == g])) for g in ("F1", "F2", "F3")}}
        i1 = np.where((lab == "F1") & np.isfinite(du))[0]; i3 = np.where((lab == "F3") & np.isfinite(du))[0]
        bs = [np.median(du[rng.choice(i1, len(i1))]) - np.median(du[rng.choice(i3, len(i3))]) for _ in range(a.B)]
        res["F1_minus_F3"] = [float(np.median(du[i1]) - np.median(du[i3]))] + np.quantile(bs, [.025, .975]).tolist()
        out[ix] = res
        say(f"rest_level {ix}: {res['median_u_minus_base']} F1-F3 {np.round(res['F1_minus_F3'], 2).tolist()}")
        dump("rest_level", out)


# ------------------------------------------------------------------ threshold, early recovery, timing and covariate balance
def _fit_w(G, h, tt, idx, ww):
    Gs = np.einsum("e,etab->tab", ww, G[idx]); hs = np.einsum("e,eta->ta", ww, h[idx]); ts = np.einsum("e,et->t", ww, tt[idx])
    th = np.linalg.solve(Gs, hs[..., None])[..., 0]
    sse = ts - np.einsum("ta,ta->t", hs, th)
    j = int(np.clip(np.argmin(sse), 1, len(TAUS) - 2))
    x = np.log(TAUS[j - 1:j + 2]); y = sse[j - 1:j + 2]
    den = (y[0] - 2 * y[1] + y[2])
    lt = x[1] + (0.5 * (x[1] - x[0]) * (y[0] - y[2]) / den if den > 0 else 0.0)
    return {"alpha": float(th[j, 0]), "b": float(th[j, 1]), "tau": float(np.exp(lt))}

def _logit(X, y, iters=50):
    X = np.column_stack([np.ones(len(X)), X]); b = np.zeros(X.shape[1])
    for _ in range(iters):
        p_ = 1 / (1 + np.exp(-X @ b)); W = p_ * (1 - p_)
        b += np.linalg.solve(X.T @ (X * W[:, None]) + 1e-6 * np.eye(X.shape[1]), X.T @ (y - p_))
    return 1 / (1 + np.exp(-X @ b))

def cmd_activity_balance(a):
    """Further controls of the F10.7 contrast (SMR): (1) injection threshold E_c: Q = max(VBs - E_c, 0), free and fixed rest level,
    model rest level; (2) early recovery: common 6-h and 12-h post-forcing windows, model-free half-recovery time and
    recovered fraction at 3 and 6 h after the minimum; (3) UT quadrant of the forcing end; (4) covariate-balanced
    (inverse-propensity weighted) F1/F3 fit; (5) electrojet/PCN regressions adding the Alfven Mach number."""
    summ = {}
    def rep(key, r, ref="F3", g="F1"):
        summ[key] = r
        x = r.get(f"{g}/{ref}")
        say(f"activity_balance {key}: n {r.get('n')} | " + (f"τ {fmt(x['tau'])} | α {fmt(x['alpha'])} | gain {fmt(x['gain'])}" if x else "no contrast"))
        dump("activity_balance_SMR", summ)
    ix = "SMR"
    ev, _ = add_f(evc_common(ix))
    d = data(ev, [ix, "V", "MA", "EKL", "AE", "AL", "SML"])
    P, evi = fq_panel(ev, d, ix)
    lab = evi.fq.astype(str).to_numpy()
    base = evi["smr_base"].to_numpy()
    rng = np.random.default_rng(770_000)
    # (1) threshold
    for ec in (0.5, 1.0):
        Pe = replace(P, Q=np.where(np.isfinite(P.Q), np.maximum(P.Q - ec, 0.0), P.Q))
        rep(f"Ec{ec}_free", stats_contrast(Pe, lab, "F3", a.B, 770_010 + int(10 * ec)))
        rep(f"Ec{ec}_fixed_level", stats_contrast(Pe, lab, "F3", a.B, 770_020 + int(10 * ec), u_fix=np.zeros(len(base))))
        rep(f"Ec{ec}_fixed_level_slow48h", stats_contrast(Pe, lab, "F3", a.B, 770_030 + int(10 * ec), u_fix=np.zeros(len(base)), slow=48.0))
        G, h, tt, _ = event_stats(Pe, False)
        prm = {g: fit_stats(G, h, tt, np.where(lab == g)[0]) for g in ("F1", "F3")}
        E, L = Pe.Y.shape
        M = Pe.M.astype(float); Y = np.where(Pe.M, Pe.Y, 0.0); Y0 = Pe.Y[:, 0]
        D = np.where(Pe.M, Pe.S - Pe.S[:, :1], 0.0); Q = Pe.Q[0]
        u = np.full(E, np.nan)
        for g, pg in prm.items():
            idx = np.where(lab == g)[0]
            f = 1 - F.DT_H / pg["tau"]
            C = np.zeros((len(idx), L)); c = np.zeros(len(idx))
            for k in range(L):
                C[:, k] = c; c = c * f + F.DT_H * np.nan_to_num(Q[idx, k])
            ek = f ** np.arange(L)
            r = (Y[idx] - Y0[idx, None] * ek[None, :] - pg["alpha"] * C - pg["b"] * D[idx]) * M[idx]
            z = (1 - ek)[None, :] * M[idx]
            u[idx] = (z * r).sum(1) / np.maximum((z * z).sum(1), 1e-9)
        du = u  # Y is already relative to the pre-event median
        summ[f"Ec{ec}_rest_level"] = {g: float(np.nanmedian(du[lab == g])) for g in ("F1", "F3")}
        say(f"activity_balance Ec{ec} rest level minus pre-event: {summ[f'Ec{ec}_rest_level']}")
    # (2) early recovery: short common windows
    for hh in (6, 12):
        e = post_win(ev, hh)
        Pw, ew = fq_panel(e, d, ix)
        rep(f"common{hh}h", stats_contrast(Pw, ew.fq.to_numpy(), "F3", a.B, 770_100 + hh))
    # model-free: half-recovery time and recovered fraction after the minimum (relative to pre-event base)
    rows = []
    for _, e in evi.iterrows():
        y = d.loc[e.f_start:e.w_end, ix] - e.smr_base
        if y.notna().sum() < 12:
            rows.append((np.nan, np.nan, np.nan, np.nan)); continue
        tmin = y.idxmin(); depth = y.min()
        if not np.isfinite(depth) or depth > -10:
            rows.append((np.nan, np.nan, np.nan, depth)); continue
        after = y.loc[tmin:]
        hrs = (after.index - tmin) / pd.Timedelta("1h")
        rec = 1 - after.to_numpy() / depth
        k = np.where(rec >= 0.5)[0]
        t50 = float(hrs[k[0]]) if len(k) else np.nan
        f3 = float(np.interp(3, hrs, rec)) if hrs.max() >= 3 else np.nan
        f6 = float(np.interp(6, hrs, rec)) if hrs.max() >= 6 else np.nan
        rows.append((t50, f3, f6, depth))
    mf = pd.DataFrame(rows, columns=["t50", "f3", "f6", "depth"])
    summ["model_free_early"] = {}
    for c in ("t50", "f3", "f6", "depth"):
        x = mf[c].to_numpy()
        i1 = np.where((lab == "F1") & np.isfinite(x))[0]; i3 = np.where((lab == "F3") & np.isfinite(x))[0]
        bs = [np.median(x[rng.choice(i1, len(i1))]) - np.median(x[rng.choice(i3, len(i3))]) for _ in range(a.B)]
        summ["model_free_early"][c] = {"n": [len(i1), len(i3)], "median": [float(np.median(x[i1])), float(np.median(x[i3]))],
                                       "F1_minus_F3": [float(np.median(x[i1]) - np.median(x[i3]))] + np.quantile(bs, [.025, .975]).tolist()}
        say(f"activity_balance model-free {c}: {summ['model_free_early'][c]}")
    dump("activity_balance_SMR", summ)
    # (3) UT quadrant of forcing end
    ut = (evi.f_end.dt.hour // 6).to_numpy()
    for q in range(4):
        m = ut == q
        rep(f"UT{6 * q:02d}", stats_contrast(F.subset(P, np.where(m)[0]), lab[m], "F3", a.B, 770_200 + q))
    # (4) inverse-propensity weighting on covariates
    gap = np.log1p(np.minimum(evi.prev_gap_h.fillna(500).to_numpy(), 500))
    vf = np.array([d.loc[x:y, "V"].mean() for x, y in zip(evi.f_start, evi.f_end)])
    maf = np.array([d.loc[x:y, "MA"].mean() for x, y in zip(evi.f_start, evi.f_end)])
    p72 = np.array([d.loc[x - pd.Timedelta("72h"):x - pd.Timedelta("1h"), ix].mean() for x in evi.f_start])
    p7d = np.array([d.loc[x - pd.Timedelta("7D"):x - pd.Timedelta("6h"), ix].mean() for x in evi.f_start])
    d24 = np.array([d.loc[x - pd.Timedelta("1h"):x, ix].mean() - d.loc[x - pd.Timedelta("25h"):x - pd.Timedelta("24h"), ix].mean() for x in evi.f_start])
    post = np.array([d.loc[y:y + pd.Timedelta("12h"), "VBs"].mean() for y in evi.f_end])
    Xc = np.column_stack([np.log(vf), np.log(np.maximum(maf, 1)), gap, p72, p7d, d24, np.log(evi.vbs_max.to_numpy()), np.log(evi.vbs_int.to_numpy()), post])
    ok = np.all(np.isfinite(Xc), 1) & np.isin(lab, ["F1", "F3"])
    idx = np.where(ok)[0]
    Z = (Xc[idx] - Xc[idx].mean(0)) / Xc[idx].std(0)
    t1 = (lab[idx] == "F1").astype(float)
    ps = np.clip(_logit(Z, t1), 0.05, 0.95)
    w = np.where(t1 == 1, 1 / ps, 1 / (1 - ps))
    keep = (ps > 0.05) & (ps < 0.95)
    idx, w, t1, Zk = idx[keep], w[keep], t1[keep], Z[keep]
    smd_raw = (Zk[t1 == 1].mean(0) - Zk[t1 == 0].mean(0)).tolist()
    smd_w = ((Zk[t1 == 1] * w[t1 == 1, None]).sum(0) / w[t1 == 1].sum() - (Zk[t1 == 0] * w[t1 == 0, None]).sum(0) / w[t1 == 0].sum()).tolist()
    G, h, tt, _ = event_stats(P, False)
    W = np.zeros(len(lab)); W[idx] = w
    i1, i3 = idx[t1 == 1], idx[t1 == 0]
    out = {"tau": [], "alpha": []}
    for b in range(a.B + 1):
        s1 = i1 if b == 0 else rng.choice(i1, len(i1)); s3 = i3 if b == 0 else rng.choice(i3, len(i3))
        p1, p3 = _fit_w(G, h, tt, s1, W[s1]), _fit_w(G, h, tt, s3, W[s3])
        out["tau"].append(p1["tau"] / p3["tau"]); out["alpha"].append(p1["alpha"] / p3["alpha"])
    tau_, al_ = np.array(out["tau"]), np.array(out["alpha"])
    summ["ipw"] = {"n": [int(len(i1)), int(len(i3))], "covariates": ["logV", "logMA", "log gap", "SMR prev 72h", "SMR prev 7d", "SMR change 24h", "log vbs_max", "log vbs_int", "VBs 12h after"],
                   "smd_raw": smd_raw, "smd_weighted": smd_w, "tau": ci_point(tau_), "alpha": ci_point(al_), "gain": ci_point(tau_ * al_)}
    say(f"activity_balance IPW: {summ['ipw']}")
    dump("activity_balance_SMR", summ)
    # (5) electrojet regressions with Mach number added
    pc = pd.read_parquet(ROOT / "data" / "indices" / "pcn_hourly.parquet").PCN
    mo = evi.f_start.dt.month.to_numpy()
    seas = np.where(np.isin(mo, [3, 4, 9, 10]), "equinox", np.where(np.isin(mo, [5, 6, 7, 8]), "june", "december"))
    drv = evi.driver_final.map({"sir_hss": "SIR", "icme": "CME", "sheath": "CME"}).fillna("other").astype(str).to_numpy()
    cyc = evi.cycle.astype(str).to_numpy()
    vb = np.array([d.loc[x:y, "VBs"].mean() for x, y in zip(evi.f_start, evi.f_end)])
    ekl = np.array([d.loc[x:y, "EKL"].mean() for x, y in zip(evi.f_start, evi.f_end)])
    ys = {"AU": np.array([(d.loc[x:y, "AE"] + d.loc[x:y, "AL"]).mean() for x, y in zip(evi.f_start, evi.f_end)]),
          "AL": np.array([-d.loc[x:y, "AL"].mean() for x, y in zip(evi.f_start, evi.f_end)]),
          "SML": np.array([-d.loc[x:y, "SML"].mean() for x, y in zip(evi.f_start, evi.f_end)])}
    pcf = np.array([pc.loc[x - pd.Timedelta("30min"):y + pd.Timedelta("30min")].mean() for x, y in zip(evi.f_start, evi.f_end)])
    dm = lambda arr, lev: (arr == lev).astype(float)
    cov = [np.log(vf), np.log(np.maximum(maf, 1)), dm(drv, "SIR"), dm(drv, "CME"), dm(seas, "june"), dm(seas, "december"), dm(cyc, "SC24"), dm(cyc, "SC25")]
    summ["electrojet_mach"] = {}
    def regb(Y, X):
        beta = np.linalg.lstsq(X, Y, rcond=None)[0]
        bs = np.array([np.linalg.lstsq(X[j], Y[j], rcond=None)[0] for j in (rng.integers(0, len(Y), len(Y)) for _ in range(a.B))])
        return beta, bs
    for c, y in ys.items():
        m = np.isfinite(y) & (y > 1) & np.isfinite(vb) & (vb > 0.3) & np.isin(lab, ["F1", "F3"]) & np.all(np.isfinite(np.column_stack(cov)), 1)
        X = np.column_stack([np.ones(m.sum()), np.log(vb[m]), (lab[m] == "F1").astype(float)] + [z[m] for z in cov])
        beta, bs = regb(np.log(y[m]), X)
        summ["electrojet_mach"][c] = [float(np.exp(beta[2]))] + np.exp(np.quantile(bs[:, 2], [.025, .975])).tolist()
    m = np.isfinite(pcf) & np.isfinite(ekl) & np.isin(lab, ["F1", "F3"]) & np.all(np.isfinite(np.column_stack(cov[:-1])), 1)
    X = np.column_stack([np.ones(m.sum()), ekl[m], (lab[m] == "F1").astype(float)] + [z[m] for z in cov[:-1]])
    beta, bs = regb(pcf[m], X)
    ym = pcf[m][lab[m] == "F3"].mean()
    summ["electrojet_mach"]["PCN_rel"] = [float(beta[2] / ym)] + (np.quantile(bs[:, 2], [.025, .975]) / ym).tolist()
    say(f"activity_balance electrojet with Mach: {summ['electrojet_mach']}")
    dump("activity_balance_SMR", summ)


# ------------------------------------------------------------------ forcing and recovery phases, two time scales, weighting re-estimated per draw
def _ue_pred(P, idx, prm):
    """Per-event free rest level u_e and model prediction for events idx at global params prm (Burton)."""
    E, L = P.Y.shape
    M = P.M[idx].astype(float); Y = np.where(P.M[idx], P.Y[idx], 0.0); Y0 = P.Y[idx, 0]
    D = np.where(P.M[idx], P.S[idx] - P.S[idx, :1], 0.0); Q = P.Q[0][idx]
    f = 1 - F.DT_H / prm["tau"]
    C = np.zeros((len(idx), L)); c = np.zeros(len(idx))
    for k in range(L):
        C[:, k] = c; c = c * f + F.DT_H * Q[:, k]
    ek = f ** np.arange(L)
    r = (Y - Y0[:, None] * ek[None, :] - prm["alpha"] * C - prm["b"] * D) * M
    z = (1 - ek)[None, :] * M
    u = (z * r).sum(1) / np.maximum((z * z).sum(1), 1e-9)
    pred = Y0[:, None] * ek[None, :] + prm["alpha"] * C + prm["b"] * D + u[:, None] * (1 - ek)[None, :]
    return u, pred, C

TAU_F = np.array([0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0])

TAU_S = np.array([6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0, 32.0, 48.0, 72.0])

def event_stats2(P):
    """Two-component Burton: Y = (Y0-u) e_s + af Cf + as Cs + b D + u, per (tau_f, tau_s) pair."""
    E, L = P.Y.shape
    M = P.M.astype(float); Y = np.where(P.M, P.Y, 0.0); Y0 = P.Y[:, 0]
    D = np.where(P.M, P.S - P.S[:, :1], 0.0); Q = P.Q[0]
    def conv(tau):
        f = 1 - F.DT_H / tau; C = np.zeros((E, L)); c = np.zeros(E)
        for k in range(L):
            C[:, k] = c; c = c * f + F.DT_H * Q[:, k]
        return C * M, f ** np.arange(L)
    Cf = {t: conv(t)[0] for t in TAU_F}
    pairs = [(a_, b_) for a_ in TAU_F for b_ in TAU_S]
    G = np.zeros((E, len(pairs), 3, 3)); h = np.zeros((E, len(pairs), 3)); tt = np.zeros((E, len(pairs)))
    cs = {}
    for t in TAU_S:
        cs[t] = conv(t)
    for j, (tf, ts) in enumerate(pairs):
        Cs_, es = cs[ts]
        r = (Y - Y0[:, None] * es[None, :]) * M
        z = (1 - es)[None, :] * M
        X = np.stack([Cf[tf], Cs_, D], -1)
        zz = (z * z).sum(1) + 1e-9
        rt = r - z * ((z * r).sum(1) / zz)[:, None]
        Xt = X - z[..., None] * (np.einsum("el,ela->ea", z, X) / zz[:, None])[:, None, :]
        G[:, j] = np.einsum("ela,elb->eab", Xt, Xt); h[:, j] = np.einsum("ela,el->ea", Xt, rt); tt[:, j] = (rt * rt).sum(1)
    return G, h, tt, pairs

def fit_stats2(G, h, tt, idx, pairs):
    Gs, hs, ts = G[idx].sum(0), h[idx].sum(0), tt[idx].sum(0)
    th = np.linalg.solve(Gs + 1e-9 * np.eye(3), hs[..., None])[..., 0]
    sse = ts - np.einsum("ta,ta->t", hs, th)
    j = int(np.argmin(sse)); tf, ts_ = pairs[j]
    af, as_ = th[j, 0], th[j, 1]
    gf, gs = af * tf, as_ * ts_
    return {"tau_f": tf, "tau_s": ts_, "alpha_f": float(af), "alpha_s": float(as_), "b": float(th[j, 2]),
            "fast_share": float(gf / (gf + gs)) if (gf + gs) != 0 else np.nan, "gain": float(gf + gs), "sse": float(sse[j])}

def cmd_recovery_components(a):
    """Where the F10.7 contrast arises (SMR): (1) forcing-only and post-forcing-only fits;
    (2) posterior-predictive epoch curves (tercile vs shared parameters) aligned at the end of forcing, and the
    implied asymptotic level; (3) two-component model per tercile; (4) nightside SMR (mean of SMR00, SMR06) and
    noon sector by season; (5) IPW with weights re-estimated in each bootstrap draw, extended covariates, ESS,
    trimming vs clipping; (6) power of the isolated subsets."""
    summ = {}
    def rep(key, r, ref="F3", g="F1"):
        summ[key] = r
        x = r.get(f"{g}/{ref}")
        say(f"recovery_components {key}: n {r.get('n')} | " + (f"τ {fmt(x['tau'])} | α {fmt(x['alpha'])} | gain {fmt(x['gain'])}" if x else "no contrast"))
        dump("recovery_components_SMR", summ)
    ix = "SMR"
    ev, _ = add_f(evc_common(ix))
    secs = ["SMR00", "SMR06", "SMR12"]
    d = data(ev, [ix, "V", "MA"] + secs)
    d["SMRn"] = (d["SMR00"] + d["SMR06"]) / 2
    P, evi = fq_panel(ev, d, ix)
    lab = evi.fq.astype(str).to_numpy()
    rng = np.random.default_rng(880_000)
    # (1) forcing only / post-forcing only
    evf = ev.copy(); evf["w_end"] = evf["f_end"]
    Pf, ef = fq_panel(evf, d, ix)
    rep("forcing_only", stats_contrast(Pf, ef.fq.astype(str).to_numpy(), "F3", a.B, 880_001))
    Pp = F.prepare(ev, d, ix, ["VBs"], 0, group_col="fq", start_col="f_end")
    ep = ev.set_index("event").loc[Pp.events]
    rep("post_forcing_only", stats_contrast(Pp, ep.fq.astype(str).to_numpy(), "F3", a.B, 880_002))
    summ["median_window_h"] = {"forcing": float(((ev.f_end - ev.f_start) / pd.Timedelta("1h")).median()),
                               "post": float(((ev.w_end - ev.f_end) / pd.Timedelta("1h")).median())}
    # (2) posterior-predictive epoch curves
    G, h, tt, _ = event_stats(P, False)
    i1, i3 = np.where(lab == "F1")[0], np.where(lab == "F3")[0]
    prm = {"F1": fit_stats(G, h, tt, i1), "F3": fit_stats(G, h, tt, i3), "shared": fit_stats(G, h, tt, np.r_[i1, i3])}
    summ["params"] = {k: {q: v[q] for q in ("alpha", "b", "tau")} for k, v in prm.items()}
    kend = np.round(((evi.f_end - evi.w_start) / pd.Timedelta("5min")).to_numpy()).astype(int)
    lags = np.arange(-72, 289)  # -6 h to +24 h in 5-min steps
    curves = {}
    asym = {}
    for g, idx in (("F1", i1), ("F3", i3)):
        u_g, pr_g, C_g = _ue_pred(P, idx, prm[g])
        u_s, pr_s, _ = _ue_pred(P, idx, prm["shared"])
        obs = np.where(P.M[idx], P.Y[idx], np.nan)
        A = {k: np.full((len(idx), len(lags)), np.nan) for k in ("obs", "pred_tercile", "pred_shared")}
        for n, e in enumerate(idx):
            kk = kend[e] + lags
            ok = (kk >= 0) & (kk < P.Y.shape[1])
            for k, arr in (("obs", obs), ("pred_tercile", np.where(P.M[idx], pr_g, np.nan)), ("pred_shared", np.where(P.M[idx], pr_s, np.nan))):
                A[k][n, ok] = arr[n, kk[ok]]
        curves[g] = {k: np.nanmean(v, 0).tolist() for k, v in A.items()}
        curves[g]["n"] = (np.isfinite(A["obs"])).sum(0).tolist()
        # implied asymptote: u + alpha*tau*Qbar(last 6 h) + b*(S_last6h - S0)
        L = P.Y.shape[1]
        last = np.zeros((len(idx), 2))
        for n, e in enumerate(idx):
            m = np.where(P.M[e])[0]
            sel = m[-72:]
            last[n] = [np.nanmean(P.Q[0][e, sel]), np.nanmean(P.S[e, sel] - P.S[e, 0])]
        base_rel = 0.0  # Y is already relative to the pre-event median
        imp = u_g + prm[g]["alpha"] * prm[g]["tau"] * last[:, 0] + prm[g]["b"] * last[:, 1]
        yend = np.array([np.nanmean(obs[n, np.where(P.M[e])[0][-24:]]) for n, e in enumerate(idx)])
        asym[g] = {"u_e_median": float(np.nanmedian(u_g)), "implied_asymptote_median": float(np.nanmedian(imp)),
                   "observed_last2h_median": float(np.nanmedian(yend)), "Qbar_post_median": float(np.nanmedian(last[:, 0]))}
    summ["epoch_lags_h"] = (lags * F.DT_H).tolist()
    summ["epoch_curves"] = curves
    summ["asymptote"] = asym
    say(f"recovery_components asymptote: {asym}")
    dump("recovery_components_SMR", summ)
    # (3) two-component model per tercile
    G2, h2, tt2, pairs = event_stats2(P)
    pt = {g: fit_stats2(G2, h2, tt2, idx, pairs) for g, idx in (("F1", i1), ("F3", i3))}
    keys = ("tau_f", "tau_s", "alpha_f", "alpha_s", "fast_share", "gain")
    dr = {k: [] for k in keys}
    for _ in range(a.B):
        p1 = fit_stats2(G2, h2, tt2, rng.choice(i1, len(i1)), pairs); p3 = fit_stats2(G2, h2, tt2, rng.choice(i3, len(i3)), pairs)
        for k in keys:
            dr[k].append(p1[k] / p3[k] if p3[k] else np.nan)
    one = fit_stats(G, h, tt, np.r_[i1, i3])
    summ["two_component"] = {"point": pt, "ratios_F1_F3": {k: [float(np.nanmedian(v))] + np.nanquantile(v, [.025, .975]).tolist() for k, v in dr.items()},
                             "sse_two": float(pt["F1"]["sse"] + pt["F3"]["sse"]),
                             "sse_one": float(fit_stats(G, h, tt, i1)["sse"] + fit_stats(G, h, tt, i3)["sse"])}
    say(f"recovery_components two-component: {summ['two_component']}")
    dump("recovery_components_SMR", summ)
    # (4) nightside SMR and noon sector by season
    Pn, en = fq_panel(ev, d, "SMRn")
    rep("nightside_SMR00_06", stats_contrast(Pn, en.fq.astype(str).to_numpy(), "F3", a.B, 880_010))
    P12, e12 = fq_panel(ev, d, "SMR12")
    mo = e12.f_start.dt.month.to_numpy()
    seas = np.where(np.isin(mo, [3, 4, 9, 10]), "equinox", np.where(np.isin(mo, [5, 6, 7, 8]), "june", "december"))
    l12 = e12.fq.astype(str).to_numpy()
    for sname in ("june", "equinox", "december"):
        m = seas == sname
        rep(f"noon_{sname}", stats_contrast(F.subset(P12, np.where(m)[0]), l12[m], "F3", a.B, 880_020 + len(sname)))
    # (5) IPW with weights re-estimated per draw
    gap = np.log1p(np.minimum(evi.prev_gap_h.fillna(500).to_numpy(), 500))
    vf = np.array([d.loc[x:y, "V"].mean() for x, y in zip(evi.f_start, evi.f_end)])
    maf = np.array([d.loc[x:y, "MA"].mean() for x, y in zip(evi.f_start, evi.f_end)])
    p72 = np.array([d.loc[x - pd.Timedelta("72h"):x - pd.Timedelta("1h"), ix].mean() for x in evi.f_start])
    p7d = np.array([d.loc[x - pd.Timedelta("7D"):x - pd.Timedelta("6h"), ix].mean() for x in evi.f_start])
    d24 = np.array([d.loc[x - pd.Timedelta("1h"):x, ix].mean() - d.loc[x - pd.Timedelta("25h"):x - pd.Timedelta("24h"), ix].mean() for x in evi.f_start])
    post = np.array([d.loc[y:y + pd.Timedelta("12h"), "VBs"].mean() for y in evi.f_end])
    mo = evi.f_start.dt.month.to_numpy()
    seas = np.where(np.isin(mo, [3, 4, 9, 10]), "equinox", np.where(np.isin(mo, [5, 6, 7, 8]), "june", "december"))
    drv = evi.driver_final.map({"sir_hss": "SIR", "icme": "CME", "sheath": "CME"}).fillna("other").astype(str).to_numpy()
    cyc = evi.cycle.astype(str).to_numpy()
    base_cov = [np.log(vf), np.log(np.maximum(maf, 1)), gap, p72, p7d, d24, np.log(evi.vbs_max.to_numpy()), np.log(evi.vbs_int.to_numpy()), post]
    ext_cov = base_cov + [(seas == "june").astype(float), (seas == "december").astype(float), (drv == "SIR").astype(float),
                          (drv == "CME").astype(float), (cyc == "SC24").astype(float), (cyc == "SC25").astype(float)]
    summ["ipw2"] = {}
    for cname, cov in (("base", base_cov), ("extended", ext_cov)):
        Xc = np.column_stack(cov)
        ok = np.all(np.isfinite(Xc), 1) & np.isin(lab, ["F1", "F3"])
        idx = np.where(ok)[0]
        Z = (Xc[idx] - Xc[idx].mean(0)) / np.where(Xc[idx].std(0) > 0, Xc[idx].std(0), 1)
        t1 = (lab[idx] == "F1").astype(float)
        def weights(rows, mode):
            ps = _logit(Z[rows], t1[rows])
            if mode == "trim":
                keep = (ps > 0.05) & (ps < 0.95)
            else:
                keep = np.ones(len(rows), bool); ps = np.clip(ps, 0.05, 0.95)
            w = np.where(t1[rows] == 1, 1 / ps, 1 / (1 - ps))
            return rows[keep], w[keep]
        for mode in ("trim", "clip"):
            r0, w0 = weights(np.arange(len(idx)), mode)
            g1, g3 = r0[t1[r0] == 1], r0[t1[r0] == 0]
            W = np.zeros(len(idx)); W[r0] = w0
            ess = [float(W[g1].sum() ** 2 / (W[g1] ** 2).sum()), float(W[g3].sum() ** 2 / (W[g3] ** 2).sum())]
            smd_w = ((Z[g1] * W[g1, None]).sum(0) / W[g1].sum() - (Z[g3] * W[g3, None]).sum(0) / W[g3].sum())
            p1, p3 = _fit_w(G, h, tt, idx[g1], W[g1]), _fit_w(G, h, tt, idx[g3], W[g3])
            tau_, al_ = [p1["tau"] / p3["tau"]], [p1["alpha"] / p3["alpha"]]
            a1, a3 = np.where(t1 == 1)[0], np.where(t1 == 0)[0]
            for _ in range(a.B):
                rows = np.r_[rng.choice(a1, len(a1)), rng.choice(a3, len(a3))]
                rb, wb = weights(rows, mode)
                b1, b3 = t1[rb] == 1, t1[rb] == 0
                Gs1 = np.einsum("e,etab->tab", wb[b1], G[idx[rb[b1]]]); hs1 = np.einsum("e,eta->ta", wb[b1], h[idx[rb[b1]]]); ts1 = np.einsum("e,et->t", wb[b1], tt[idx[rb[b1]]])
                Gs3 = np.einsum("e,etab->tab", wb[b3], G[idx[rb[b3]]]); hs3 = np.einsum("e,eta->ta", wb[b3], h[idx[rb[b3]]]); ts3 = np.einsum("e,et->t", wb[b3], tt[idx[rb[b3]]])
                out = []
                for Gs_, hs_, ts_ in ((Gs1, hs1, ts1), (Gs3, hs3, ts3)):
                    th = np.linalg.solve(Gs_, hs_[..., None])[..., 0]; sse = ts_ - np.einsum("ta,ta->t", hs_, th)
                    j = int(np.clip(np.argmin(sse), 1, len(TAUS) - 2)); x = np.log(TAUS[j - 1:j + 2]); y = sse[j - 1:j + 2]
                    den = (y[0] - 2 * y[1] + y[2]); lt = x[1] + (0.5 * (x[1] - x[0]) * (y[0] - y[2]) / den if den > 0 else 0.0)
                    out.append((float(np.exp(lt)), float(th[j, 0])))
                tau_.append(out[0][0] / out[1][0]); al_.append(out[0][1] / out[1][1])
            tau_, al_ = np.array(tau_), np.array(al_)
            summ["ipw2"][f"{cname}_{mode}"] = {"n": [int(len(g1)), int(len(g3))], "ess": ess, "max_abs_smd_weighted": float(np.abs(smd_w).max()),
                                              "tau": ci_point(tau_), "alpha": ci_point(al_), "gain": ci_point(tau_ * al_)}
            say(f"recovery_components IPW {cname}_{mode}: {summ['ipw2'][f'{cname}_{mode}']}")
            dump("recovery_components_SMR", summ)
    # (6) power of isolated subsets (bootstrap SE of log tau ratio; MDR at 80% power, two-sided 5%)
    summ["power"] = {}
    gapr = evi.prev_gap_h.fillna(1e9).to_numpy()
    for hh in (48, 72):
        m = gapr >= hh
        j1, j3 = np.where(m & (lab == "F1"))[0], np.where(m & (lab == "F3"))[0]
        lr = []
        for _ in range(a.B):
            q1 = fit_stats(G, h, tt, rng.choice(j1, len(j1))); q3 = fit_stats(G, h, tt, rng.choice(j3, len(j3)))
            lr.append(np.log(q1["tau"] / q3["tau"]))
        se = float(np.std(lr))
        summ["power"][f"gap{hh}h"] = {"n": [int(len(j1)), int(len(j3))], "se_log_ratio": se,
                                       "tau_ratio_point": float(np.exp(np.median(lr))), "mdr_80": float(np.exp(-(1.96 + 0.8416) * se))}
        say(f"recovery_components power gap{hh}h: {summ['power'][f'gap{hh}h']}")
    dump("recovery_components_SMR", summ)


# ------------------------------------------------------------------ rest level fixed at the pre-event level
def cmd_pre_event_level(a):
    """Corrected fixed-level variants (u_e = 0, i.e. the pre-event median to which Y is referenced) and corrected
    model rest level u_e (relative to the pre-event level), SMR and SYM-H."""
    summ = {}
    def rep(key, r, ref="F3", g="F1"):
        summ[key] = r
        x = r.get(f"{g}/{ref}")
        say(f"pre_event_level {key}: n {r.get('n')} | sse {r.get('sse_total'):.4g} | " + (f"τ {fmt(x['tau'])} | α {fmt(x['alpha'])} | gain {fmt(x['gain'])}" if x else "no contrast"))
        dump("pre_event_level", summ)
    for ix in ("SMR", "SYM_H"):
        ev, _ = add_f(evc_common(ix))
        d = data(ev, [ix])
        P, evi = fq_panel(ev, d, ix)
        lab = evi.fq.astype(str).to_numpy()
        z = np.zeros(len(lab))
        rep(f"{ix}_free_level", stats_contrast(P, lab, "F3", a.B, 990_001))
        rep(f"{ix}_fixed_level", stats_contrast(P, lab, "F3", a.B, 990_002, u_fix=z))
        rep(f"{ix}_fixed_level_slow48h", stats_contrast(P, lab, "F3", a.B, 990_003, u_fix=z, slow=48.0))
        rep(f"{ix}_free_level_slow48h", stats_contrast(P, lab, "F3", a.B, 990_004, slow=48.0))
        for hh in (24, 48):
            e = post_win(ev, hh)
            Pw, ew = fq_panel(e, d, ix)
            rep(f"{ix}_common{hh}h_fixed_level", stats_contrast(Pw, ew.fq.astype(str).to_numpy(), "F3", a.B, 990_010 + hh, u_fix=np.zeros(len(ew))))
        for ec in (0.5, 1.0):
            Pe = replace(P, Q=np.where(np.isfinite(P.Q), np.maximum(P.Q - ec, 0.0), P.Q))
            rep(f"{ix}_Ec{ec}_fixed_level", stats_contrast(Pe, lab, "F3", a.B, 990_020 + int(10 * ec), u_fix=z))
            rep(f"{ix}_Ec{ec}_fixed_level_slow48h", stats_contrast(Pe, lab, "F3", a.B, 990_030 + int(10 * ec), u_fix=z, slow=48.0))
            G, h, tt, _ = event_stats(Pe, False)
            for g in ("F1", "F3"):
                idx = np.where(lab == g)[0]
                u, _, _ = _ue_pred(Pe, idx, fit_stats(G, h, tt, idx))
                summ.setdefault(f"{ix}_Ec{ec}_u_e_median", {})[g] = float(np.nanmedian(u))
        G, h, tt, _ = event_stats(P, False)
        rng = np.random.default_rng(990_100)
        u_all = np.full(len(lab), np.nan)
        for g in ("F1", "F2", "F3"):
            idx = np.where(lab == g)[0]
            u_all[idx] = _ue_pred(P, idx, fit_stats(G, h, tt, idx))[0]
        i1, i3 = np.where(lab == "F1")[0], np.where(lab == "F3")[0]
        bs = [np.median(u_all[rng.choice(i1, len(i1))]) - np.median(u_all[rng.choice(i3, len(i3))]) for _ in range(a.B)]
        summ[f"{ix}_u_e"] = {"median": {g: float(np.nanmedian(u_all[lab == g])) for g in ("F1", "F2", "F3")},
                             "F1_minus_F3": [float(np.median(u_all[i1]) - np.median(u_all[i3]))] + np.quantile(bs, [.025, .975]).tolist()}
        say(f"pre_event_level {ix} u_e: {summ[f'{ix}_u_e']} | Ec: {summ.get(f'{ix}_Ec0.5_u_e_median')}, {summ.get(f'{ix}_Ec1.0_u_e_median')}")
        dump("pre_event_level", summ)


# ------------------------------------------------------------------ parameters by tercile and cycle; Figure 1 data
def cmd_parameters(a):
    """Burton parameters (VBs, SMR, common range) by F10.7 tercile and by cycle, with event-bootstrap
    95% intervals (the cycle draws are those of scripts/main_fits.py), event counts, F10.7 medians
    and in-sample RMSE (Table 1)."""
    def q(s):
        return [float(s.quantile(.025)), float(s.median()), float(s.quantile(.975))]

    def group_rmse(P, r):
        res = np.where(P.M, P.Y - r["Ysim"], np.nan)
        return {g: float(np.sqrt(np.nanmean(res[P.g == k] ** 2))) for k, g in enumerate(P.groups)}

    ev, _ = add_f(evc_common("SMR"))
    d = data(ev, ["SMR"])
    out = {}
    for col in ("fq", "cycle"):
        P = F.prepare(ev, d, "SMR", ["VBs"], 0, group_col=col)
        r = F.fit(P, "burton")
        rm = group_rmse(P, r)
        if col == "cycle":
            bs = pd.read_parquet(RESULTS / "main_fits" / "SMR" / "H_VBs_burton.parquet")
        else:
            bs = boot("parameters_fq", P, "burton", a.B, a.workers, 550_000)
        evi = ev.set_index("event").loc[P.events]
        for k, g in enumerate(P.groups):
            al, t, b = bs[f"alpha_VBs@{g}"], bs[f"tau_h@{g}"], bs[f"b@{g}"]
            out[g] = {"n": int((P.g == k).sum()), "F107_median": float(evi[evi[col] == g].F107.median()),
                      "alpha": q(al), "tau_h": q(t), "b": q(b), "gain": q(al * t), "rmse": rm[g]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "parameters_SMR.json").write_text(json.dumps(out, indent=1))
    for g, v in out.items():
        say(f"parameters {g}: n {v['n']} | F10.7 {round(v['F107_median'])} | α {np.round(v['alpha'], 2)} | "
            f"τ {np.round(v['tau_h'], 2)} | gain {np.round(v['gain'], 1)} | RMSE {round(v['rmse'], 2)}")


def cmd_overview(a):
    """Data for Figure 1, so the figure needs no analysis base: SMR events of Cycles 23-25 (cycle,
    forcing start, peak VBs, SMR minimum and pre-event level) and the daily 81-day mean F10.7."""
    ev = pd.read_parquet(PROC / "events_thr1.parquet")
    ev = ev[(ev.vbs_valid >= 0.8) & (ev.smr_valid >= 0.95) & ev.cycle.isin(["SC23", "SC24", "SC25"])
            & (ev.f_start >= "1996-08-01") & ~ev.after_rc_end]
    o = RESULTS / "overview"
    o.mkdir(parents=True, exist_ok=True)
    ev[["event", "cycle", "f_start", "vbs_max", "smr_min", "smr_base"]].reset_index(drop=True).to_parquet(
        o / "events_SMR.parquet")
    f107().loc["1996-01-01":].rename("F107").to_frame().to_parquet(o / "f107.parquet")
    say(f"overview: {len(ev)} events")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=sorted(n[4:] for n in list(globals()) if n.startswith("cmd_")))
    ap.add_argument("--B", type=int, default=500, help="bootstrap replicates")
    ap.add_argument("--R", type=int, default=100, help="synthetic realizations")
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--index", default="SMR", help="SMR, SYM_H or Dst")
    ap.add_argument("--frac", type=float, default=1.0, help="random fraction of the events (quick tests)")
    ap.add_argument("--pe", default=str(RESULTS / "per_event" / "SMR" / "per_event_burton.parquet"),
                    help="per-event fits (event_regression)")
    a = ap.parse_args()
    WORKERS = A.WORKERS = a.workers
    EV.FRAC = a.frac
    OUT.mkdir(parents=True, exist_ok=True)
    say(f"\n===== {time.strftime('%Y-%m-%d %H:%M')} {a.cmd} B={a.B} R={a.R} index={a.index}")
    t0 = time.time()
    globals()[f"cmd_{a.cmd}"](a)
    say(f"done {a.cmd} ({(time.time() - t0) / 60:.1f} min)")
