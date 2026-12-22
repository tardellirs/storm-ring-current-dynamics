"""What organizes the activity dependence of the recovery: averaging scale, convection and
electrojet activity, local time, season and the polar cap index.

Usage: uv run python scripts/mechanism.py CMD [options]

Subcommands:
  climate_scale        out-of-event error with parameters by tercile of F10.7 at several averaging scales,
                       sunspot number, ap and 81-day solar wind means; F10.7 contrast within strata of each
                       competitor; electrojet per unit driving and the contrast within strata of
                       post-forcing driving and recovery-phase SME
  electrojet_sectors   electrojet per unit driving by F10.7 tercile within cycles (SME/SML, AE/AL, station
                       count); dayside vs nightside SMR sectors and season classes under a joint bootstrap
  electrojet_matched   electrojet per unit driving at matched driving and log-log regressions (SME, SML,
                       AU, AL); AU by cycle
  electrojet_controls  electrojet regressions with speed, driver, season and cycle controls; SMR and sector
                       fits with a direct term c Q(t); dusk-dawn and ASY-H differences after forcing
  polar_cap            hourly PCN per unit driving during and after forcing, with controls; post-forcing
                       driving; F10.7 contrast inside terciles of PCN per unit E_KL
  joint_sectors        T1: joint four-sector model (common alpha, tau per F10.7 tercile, rest level per sector)
                       with and without a lagged term (gamma kernel), with synthetic identification;
                       T2: pre-event and late levels against longer and quiet-day references (SMR, SYM-H, Dst)
  quiet_reference      E1/E1b: late level against quiet-day references made equally quiet at low and high
                       F10.7; E2: lagged-term contrasts between sectors in the joint four-sector model
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rc import analysis as A  # noqa: E402
from rc import estimator as F  # noqa: E402
from rc import events as EV  # noqa: E402
from rc.data import RESULTS  # noqa: E402
from rc.analysis import (TAUS, add_f, ci_point, data, dump, event_stats, fit_stats, fmt, fq_panel,  # noqa: E402
                         joint_ratios, say, stats_contrast)
from rc.data import ROOT  # noqa: E402
from rc.events import evc_common  # noqa: E402

OUT = RESULTS / "mechanism"
A.OUT = OUT
WORKERS = 15


# ------------------------------------------------------------------ averaging scale and climate variables
def _daily_cov(ev, d):
    """Per-event covariates on the day before forcing onset: F10.7 at several averaging scales, sunspot number,
    ap, and 81-day trailing means of solar wind V, N, |B| and VBs."""
    sw = pd.read_csv(ROOT / "data" / "ext" / "SW-All.csv", usecols=["DATE", "F10.7_OBS", "F10.7_OBS_CENTER81",
                     "F10.7_OBS_LAST81", "ISN", "AP_AVG"], parse_dates=["DATE"]).set_index("DATE")
    f = sw["F10.7_OBS"]
    tr = lambda x, n: x.rolling(n, min_periods=int(0.7 * n)).mean().shift(1)  # noqa: E731
    cov = pd.DataFrame({"F1d": f, "F27": tr(f, 27), "F81c": sw["F10.7_OBS_CENTER81"], "F81t": sw["F10.7_OBS_LAST81"],
                        "F365": tr(f, 365), "ISN81": tr(sw.ISN, 81), "AP81": tr(sw.AP_AVG, 81)})
    dd = d[["V", "N", "B", "VBs"]].resample("1D").mean()
    for c in ("V", "N", "B", "VBs"):
        cov[f"{c}81"] = tr(dd[c], 81).reindex(cov.index)
    return cov.reindex(ev.f_start.dt.normalize()).set_axis(ev.index)

def cmd_climate_scale(a):
    """Mechanism tests: (1) which averaging scale / solar or solar-wind climate variable best organizes recovery
    (out-of-event CV by tercile groups, and the F10.7 contrast within strata of each competitor); (2) convection and
    continued substorm activity: auroral electrojet per unit driving during forcing, electrojet activity during
    recovery, and the F10.7 contrast within strata of post-forcing driving and recovery-phase SME."""
    ix = a.index
    summ = {}
    ev, _ = add_f(evc_common(ix))
    d = data(ev, [ix, "V", "N", "B", "SME", "SML"])
    P, evi = fq_panel(ev, d, ix)
    lab = evi.fq.to_numpy()
    cov = _daily_cov(evi.reset_index(), d).set_axis(evi.index)
    def terc(x):
        return pd.qcut(x, 3, labels=["T1", "T2", "T3"]).astype(str).to_numpy()
    # (1a) out-of-event CV
    G, h, tt, npts = event_stats(P, False)
    rng = np.random.default_rng(700_000)
    folds = rng.permutation(np.arange(len(evi)) % 10)
    cands = ["F1d", "F27", "F81c", "F81t", "F365", "ISN81", "AP81", "V81", "N81", "B81", "VBs81"]
    labs = {"const": np.full(len(evi), "c")}
    for c in cands:
        labs[c] = terc(cov[c].to_numpy())
    for c in ("AP81", "V81", "N81", "B81", "VBs81"):
        labs[f"F81c x {c}"] = np.char.add(labs["F81c"], labs[c])
    res = {}
    ok = np.ones(len(evi), bool)
    for L_ in labs.values():
        ok &= L_ != "nan"
    summ["n_cv"] = int(ok.sum())
    for mname, L_ in labs.items():
        sse_ev = np.full(len(evi), np.nan)
        for f_ in range(10):
            trn, te = (folds != f_) & ok, (folds == f_) & ok
            for g in set(L_[ok]):
                p = fit_stats(G, h, tt, np.where(trn & (L_ == g))[0])
                ii = np.where(te & (L_ == g))[0]
                th = np.array([p["alpha"], p["b"]]); j = p["j"]
                sse_ev[ii] = tt[ii, j] - 2 * h[ii, j] @ th + np.einsum("a,eab,b->e", th, G[ii, j], th)
        res[mname] = sse_ev[ok]
    base = res["const"]
    boots = [rng.integers(0, len(base), len(base)) for _ in range(a.B)]
    out = {}
    for mname, v in res.items():
        dd = [100 * (v[jj].sum() / base[jj].sum() - 1) for jj in boots]
        dref = [100 * (v[jj].sum() - res["F81c"][jj].sum()) / base[jj].sum() for jj in boots]
        out[mname] = {"dSSE_pct": float(100 * (v.sum() / base.sum() - 1)), "ci": np.quantile(dd, [.025, .975]).tolist(),
                      "minus_F81c_pct": float(np.median(dref)), "minus_F81c_ci": np.quantile(dref, [.025, .975]).tolist()}
        say(f"climate_scale {ix} cv {mname}: ΔSSE {out[mname]['dSSE_pct']:+.2f}% {np.round(out[mname]['ci'], 2).tolist()} | "
            f"− F81c {out[mname]['minus_F81c_pct']:+.2f}% {np.round(out[mname]['minus_F81c_ci'], 2).tolist()}")
    summ["cv"] = out
    summ["corr_with_F81c"] = {c: float(pd.Series(cov[c].to_numpy()).corr(pd.Series(cov["F81c"].to_numpy()), method="spearman")) for c in cands}
    dump(f"climate_scale_{ix}", summ)
    summ["contrast"] = {}
    def rep(key, r):
        summ["contrast"][key] = r
        x = r.get("F1/F3") or r.get("T1/T3")
        if x is None:
            say(f"climate_scale {ix} {key}: n {r['n']} | no contrast"); return
        say(f"climate_scale {ix} {key}: n {r['n']} | τ {fmt(x['tau'])} | α {fmt(x['alpha'])} | gain {fmt(x['gain'])}")
        dump(f"climate_scale_{ix}", summ)
    # (1b) F10.7 contrast within strata of each solar-wind / geomagnetic climate variable
    for c in ("AP81", "V81", "N81", "B81", "VBs81"):
        tc = labs[c]
        for t_ in ("T1", "T2", "T3"):
            m = tc == t_
            rep(f"F_within_{c}_{t_}", stats_contrast(F.subset(P, np.where(m)[0]), lab[m], "F3", a.B, 700_100 + len(c) + int(t_[1])))
        # and the competitor's own contrast within F10.7 terciles
        for q in ("F1", "F2", "F3"):
            m = lab == q
            rep(f"{c}_within_{q}", stats_contrast(F.subset(P, np.where(m)[0]), tc[m], "T3", a.B, 700_200 + len(c) + int(q[1])))
    # (2) convection / substorm activity
    fe = []
    for _, e in evi.iterrows():
        sf = d.loc[e.f_start:e.f_end]; sr = d.loc[e.f_end:e.f_end + pd.Timedelta("12h")]; sp = d.loc[e.f_end:e.w_end]
        fe.append((sf.SME.mean(), sf.SML.mean(), sf.VBs.mean(), sr.SME.mean(), sr.SML.mean(), sr.VBs.mean(), sp.VBs.mean()))
    fe = pd.DataFrame(fe, columns=["sme_f", "sml_f", "vbs_f", "sme_r", "sml_r", "vbs_r", "vbs_post"])
    fe["sme_per_vbs"] = fe.sme_f / fe.vbs_f.clip(lower=0.3)
    fe["sml_per_vbs"] = fe.sml_f / fe.vbs_f.clip(lower=0.3)
    desc = {}
    for c in fe.columns:
        x = fe[c].to_numpy()
        med = {q: float(np.nanmedian(x[lab == q])) for q in ("F1", "F2", "F3")}
        i1, i3 = np.where(lab == "F1")[0], np.where(lab == "F3")[0]
        bs = [np.nanmedian(x[rng.choice(i1, len(i1))]) / np.nanmedian(x[rng.choice(i3, len(i3))]) for _ in range(a.B)]
        desc[c] = {"median": med, "F1/F3": np.quantile(bs, [.5, .025, .975]).tolist()}
        say(f"climate_scale {ix} desc {c}: {med} | F1/F3 {np.round(desc[c]['F1/F3'], 3).tolist()}")
    summ["desc"] = desc
    for c in ("vbs_post", "sme_r", "sme_per_vbs"):
        tc = terc(fe[c].to_numpy())
        for t_ in ("T1", "T2", "T3"):
            m = tc == t_
            rep(f"F_within_{c}_{t_}", stats_contrast(F.subset(P, np.where(m)[0]), lab[m], "F3", a.B, 700_300 + len(c) + int(t_[1])))
    dump(f"climate_scale_{ix}", summ)


# ------------------------------------------------------------------ electrojet, sectors and season
def cmd_electrojet_sectors(a):
    """(1) Electrojet per unit driving by F10.7 tercile within each cycle (SuperMAG SME/SML and Kyoto AE/AL),
    against station-network growth; (2) dayside vs nightside sector contrast under a joint bootstrap
    (convection/flow-out loss predicts a larger F10.7 effect on the dayside, charge exchange does not);
    (3) F10.7 contrast by season class with joint bootstrap."""
    summ = {}
    ev, _ = add_f(evc_common("SMR"))
    secs = ["SMR00", "SMR06", "SMR12", "SMR18"]
    d = data(ev, ["SMR", "SME", "SML", "AE", "AL", "SMRnum"] + secs)
    rng = np.random.default_rng(710_000)
    # (1) electrojet per driving
    rows = []
    for _, e in ev.iterrows():
        sf = d.loc[e.f_start:e.f_end]
        v = max(sf.VBs.mean(), 0.3)
        rows.append((sf.SME.mean() / v, sf.SML.mean() / v, sf.AE.mean() / v, sf.AL.mean() / v, sf.SMRnum.mean()))
    fe = pd.DataFrame(rows, columns=["SME", "SML", "AE", "AL", "nsta"], index=ev.index)
    ej = {}
    for cyc in ("all", "SC23", "SC24", "SC25"):
        m = np.ones(len(ev), bool) if cyc == "all" else (ev.cycle == cyc).to_numpy()
        ej[cyc] = {}
        for c in fe.columns:
            x = fe[c].to_numpy()
            i1 = np.where(m & (ev.fq == "F1").to_numpy() & np.isfinite(x))[0]; i3 = np.where(m & (ev.fq == "F3").to_numpy() & np.isfinite(x))[0]
            if len(i1) < 30 or len(i3) < 30:
                continue
            bs = [np.median(x[rng.choice(i1, len(i1))]) / np.median(x[rng.choice(i3, len(i3))]) for _ in range(a.B)]
            ej[cyc][c] = {"n": [len(i1), len(i3)], "ratio": [float(np.median(x[i1]) / np.median(x[i3]))] + np.quantile(bs, [.025, .975]).tolist()}
            say(f"electrojet_sectors ej {cyc} {c}: n {len(i1)}/{len(i3)} F1/F3 {np.round(ej[cyc][c]['ratio'], 3).tolist()}")
    summ["electrojet_per_driving"] = ej
    dump("electrojet_sectors", summ)
    # (2) sectors, joint bootstrap on common events
    Ps = {c: F.prepare(ev, d, c, ["VBs"], 0, group_col="fq") for c in secs}
    common = sorted(set.intersection(*[set(P.events) for P in Ps.values()]))
    for c in secs:
        pos = pd.Index(Ps[c].events).get_indexer(common)
        Ps[c] = F.subset(Ps[c], pos)
    lab = ev.set_index("event").loc[common].fq.astype(str).to_numpy()
    st = {c: event_stats(P, False)[:3] for c, P in Ps.items()}
    jr = joint_ratios(st, lab, "F3", "F1", a.B, 710_100)
    sec = {c: {q: ci_point(v) for q, v in jr[c].items()} for c in secs}
    day = np.sqrt(jr["SMR12"]["tau"] * jr["SMR18"]["tau"]); night = np.sqrt(jr["SMR00"]["tau"] * jr["SMR06"]["tau"])
    sec["day_over_night_tau"] = ci_point(day / night)
    sec["noon_over_midnight_tau"] = ci_point(jr["SMR12"]["tau"] / jr["SMR00"]["tau"])
    sec["dusk_over_dawn_tau"] = ci_point(jr["SMR18"]["tau"] / jr["SMR06"]["tau"])
    sec["n_common"] = len(common)
    for k, v in sec.items():
        say(f"electrojet_sectors sectors {k}: {v}")
    summ["sectors"] = sec
    dump("electrojet_sectors", summ)
    # (3) season classes (SMR), joint F1/F3 by class and ratios between classes
    P = F.prepare(ev, d, "SMR", ["VBs"], 0, group_col="fq")
    evi = ev.set_index("event").loc[P.events]
    mo = evi.f_start.dt.month.to_numpy()
    cls = np.where(np.isin(mo, [3, 4, 9, 10]), "equinox", np.where(np.isin(mo, [5, 6, 7, 8]), "june", np.where(np.isin(mo, [11, 12, 1, 2]), "december", "other")))
    G, h, tt, _ = event_stats(P, False)
    labf = evi.fq.astype(str).to_numpy()
    seas = {}
    draws = {}
    for c in ("equinox", "june", "december"):
        m = cls == c
        idx = np.where(m)[0]
        jr_ = joint_ratios({"x": (G[idx], h[idx], tt[idx])}, labf[m], "F3", "F1", a.B, 710_200 + len(c))
        draws[c] = jr_["x"]["tau"]
        seas[c] = {"n": int(m.sum()), "tau": ci_point(jr_["x"]["tau"]), "alpha": ci_point(jr_["x"]["alpha"])}
        say(f"electrojet_sectors season {c}: {seas[c]}")
    seas["equinox_over_solstice_tau"] = ci_point(draws["equinox"] / np.sqrt(draws["june"] * draws["december"]))
    say(f"electrojet_sectors season equinox/solstice: {seas['equinox_over_solstice_tau']}")
    summ["season"] = seas
    dump("electrojet_sectors", summ)

def cmd_electrojet_matched(a):
    """Electrojet per unit driving at matched driving: F1/F3 ratio inside terciles of the mean forcing VBs, and a
    log-log fit log|X| = a + b log VBs + c [F1] (F1 and F3 events) for SML, AL, AU (= AE + AL) and SME; c is the
    low-activity offset at equal driving. Also AU by cycle (sunlit eastward electrojet, conductance-sensitive)."""
    ev, _ = add_f(evc_common("SMR"))
    d = data(ev, ["SMR", "SME", "SML", "AE", "AL"])
    rows = []
    for _, e in ev.iterrows():
        sf = d.loc[e.f_start:e.f_end]
        rows.append((sf.VBs.mean(), sf.SME.mean(), -sf.SML.mean(), sf.AE.mean() + sf.AL.mean(), -sf.AL.mean()))
    fe = pd.DataFrame(rows, columns=["v", "SME", "SML", "AU", "AL"], index=ev.index)
    fq = ev.fq.astype(str).to_numpy(); cyc = ev.cycle.to_numpy()
    rng = np.random.default_rng(720_000)
    out = {"matched": {}, "loglog": {}, "AU_by_cycle": {}}
    v = fe.v.to_numpy()
    ok_v = np.isfinite(v) & (v > 0.3)
    edges = np.nanquantile(v[ok_v], [1 / 3, 2 / 3]).tolist()
    out["v_edges"] = edges
    vb = np.digitize(v, edges)
    for c in ["SME", "SML", "AU", "AL"]:
        x = fe[c].to_numpy() / np.maximum(v, 0.3)
        out["matched"][c] = {}
        for k in range(3):
            m = ok_v & np.isfinite(x) & (vb == k)
            i1 = np.where(m & (fq == "F1"))[0]; i3 = np.where(m & (fq == "F3"))[0]
            bs = [np.median(x[rng.choice(i1, len(i1))]) / np.median(x[rng.choice(i3, len(i3))]) for _ in range(a.B)]
            out["matched"][c][f"V{k + 1}"] = {"n": [len(i1), len(i3)], "ratio": [float(np.median(x[i1]) / np.median(x[i3]))] + np.quantile(bs, [.025, .975]).tolist()}
            say(f"electrojet_matched matched {c} V{k + 1}: {out['matched'][c][f'V{k + 1}']}")
        y = fe[c].to_numpy()
        m = ok_v & np.isfinite(y) & (y > 1) & np.isin(fq, ["F1", "F3"])
        idx = np.where(m)[0]
        X = np.column_stack([np.ones(len(idx)), np.log(v[idx]), (fq[idx] == "F1").astype(float)])
        Y = np.log(y[idx])
        beta = np.linalg.lstsq(X, Y, rcond=None)[0]
        bs = []
        for _ in range(a.B):
            j = rng.integers(0, len(idx), len(idx))
            bs.append(np.linalg.lstsq(X[j], Y[j], rcond=None)[0])
        bs = np.array(bs)
        out["loglog"][c] = {"n": int(len(idx)), "slope": [float(beta[1])] + np.quantile(bs[:, 1], [.025, .975]).tolist(),
                            "F1_factor": [float(np.exp(beta[2]))] + np.exp(np.quantile(bs[:, 2], [.025, .975])).tolist()}
        say(f"electrojet_matched loglog {c}: {out['loglog'][c]}")
    x = fe.AU.to_numpy() / np.maximum(v, 0.3)
    for cy in ("all", "SC23", "SC24", "SC25"):
        m = np.isfinite(x) & (np.ones(len(x), bool) if cy == "all" else cyc == cy)
        i1 = np.where(m & (fq == "F1"))[0]; i3 = np.where(m & (fq == "F3"))[0]
        bs = [np.median(x[rng.choice(i1, len(i1))]) / np.median(x[rng.choice(i3, len(i3))]) for _ in range(a.B)]
        out["AU_by_cycle"][cy] = {"n": [len(i1), len(i3)], "ratio": [float(np.median(x[i1]) / np.median(x[i3]))] + np.quantile(bs, [.025, .975]).tolist()}
        say(f"electrojet_matched AU {cy}: {out['AU_by_cycle'][cy]}")
    dump("electrojet_matched", out)

def cmd_electrojet_controls(a):
    """Checks of the mechanism: (1) electrojet per unit driving with speed, driver, season and cycle
    controls, and AU by season class; (2) SMR and sector fits with a direct term c Q(t) (instantaneous DP2 /
    penetration response, per group), F1/F3 for tau, alpha, c under a joint bootstrap; (3) bootstrap CI of the
    dusk-minus-dawn (SMR18 - SMR06) and ASY-H difference in the 12 h after forcing."""
    out = {}
    ev, _ = add_f(evc_common("SMR"))
    secs = ["SMR00", "SMR06", "SMR12", "SMR18"]
    d = data(ev, ["SMR", "SME", "SML", "AE", "AL", "V", "ASY_H"] + secs)
    rng = np.random.default_rng(730_000)
    rows = []
    for _, e in ev.iterrows():
        sf = d.loc[e.f_start:e.f_end]
        rec = d.loc[e.f_end:e.f_end + pd.Timedelta(hours=12)]
        rows.append((sf.VBs.mean(), sf.V.mean(), sf.SME.mean(), -sf.SML.mean(), sf.AE.mean() + sf.AL.mean(), -sf.AL.mean(),
                     (rec.SMR18 - rec.SMR06).mean(), rec.ASY_H.mean()))
    fe = pd.DataFrame(rows, columns=["v", "V", "SME", "SML", "AU", "AL", "dd", "asy"], index=ev.index)
    fq = ev.fq.astype(str).to_numpy()
    mo = ev.f_start.dt.month.to_numpy()
    seas = np.where(np.isin(mo, [3, 4, 9, 10]), "equinox", np.where(np.isin(mo, [5, 6, 7, 8]), "june", "december"))
    drv = ev.driver_final.map({"sir_hss": "SIR", "icme": "CME", "sheath": "CME"}).fillna("other").astype(str).to_numpy()
    cyc = ev.cycle.astype(str).to_numpy()
    v, V = fe.v.to_numpy(), fe.V.to_numpy()
    out["V_median"] = {q: float(np.nanmedian(V[fq == q])) for q in ("F1", "F2", "F3")}
    out["driver_share"] = {q: pd.Series(drv[fq == q]).value_counts(normalize=True).round(3).to_dict() for q in ("F1", "F3")}
    def reg(y, m, extra):
        idx = np.where(m)[0]
        cols = [np.ones(len(idx)), np.log(v[idx]), (fq[idx] == "F1").astype(float)]
        names = ["const", "logVBs", "F1"]
        for nm, x in extra:
            cols.append(x[idx]); names.append(nm)
        X = np.column_stack(cols); Y = np.log(y[idx])
        beta = np.linalg.lstsq(X, Y, rcond=None)[0]
        bs = np.array([np.linalg.lstsq(X[j], Y[j], rcond=None)[0] for j in (rng.integers(0, len(idx), len(idx)) for _ in range(a.B))])
        return {"n": int(len(idx)), "F1_factor": [float(np.exp(beta[2]))] + np.exp(np.quantile(bs[:, 2], [.025, .975])).tolist(),
                "coef": {nm: float(b) for nm, b in zip(names, beta)}}
    dum = lambda arr, lev: (arr == lev).astype(float)
    ctrl = [("logV", np.log(V)), ("SIR", dum(drv, "SIR")), ("CME", dum(drv, "CME")), ("june", dum(seas, "june")),
            ("december", dum(seas, "december")), ("SC24", dum(cyc, "SC24")), ("SC25", dum(cyc, "SC25"))]
    out["electrojet_controlled"] = {}
    for c in ["SME", "SML", "AL", "AU"]:
        y = fe[c].to_numpy()
        base = np.isfinite(v) & (v > 0.3) & np.isfinite(y) & (y > 1) & np.isin(fq, ["F1", "F3"]) & np.isfinite(V)
        out["electrojet_controlled"][c] = {"VBs_only": reg(y, base, []), "VBs_V": reg(y, base, ctrl[:1]),
                                          "all_controls": reg(y, base, ctrl)}
        for sc in ("equinox", "june", "december"):
            out["electrojet_controlled"][c][f"season_{sc}"] = reg(y, base & (seas == sc), ctrl[:1])
        for cy in ("SC23", "SC24", "SC25"):
            out["electrojet_controlled"][c][f"cycle_{cy}"] = reg(y, base & (cyc == cy), ctrl[:5])
        say(f"electrojet_controls ej {c}: " + "; ".join(f"{k} {np.round(r['F1_factor'], 3).tolist()}" for k, r in out["electrojet_controlled"][c].items()))
        dump("electrojet_controls", out)
    # (3) asymmetry differences
    for c in ("dd", "asy"):
        x = fe[c].to_numpy()
        i1 = np.where((fq == "F1") & np.isfinite(x))[0]; i3 = np.where((fq == "F3") & np.isfinite(x))[0]
        bs = [np.median(x[rng.choice(i1, len(i1))]) - np.median(x[rng.choice(i3, len(i3))]) for _ in range(a.B)]
        out[f"diff_{c}"] = [float(np.median(x[i1]) - np.median(x[i3]))] + np.quantile(bs, [.025, .975]).tolist()
        say(f"electrojet_controls F1-F3 median {c}: {out[f'diff_{c}']}")
    dump("electrojet_controls", out)
    # (2) direct term
    Ps = {c: F.prepare(ev, d, c, ["VBs"], 0, group_col="fq") for c in ["SMR"] + secs}
    common = sorted(set.intersection(*[set(P.events) for P in Ps.values()]))
    for c in Ps:
        Ps[c] = F.subset(Ps[c], pd.Index(Ps[c].events).get_indexer(common))
    lab = ev.set_index("event").loc[common].fq.astype(str).to_numpy()
    ig, ir = np.where(lab == "F1")[0], np.where(lab == "F3")[0]
    res = {}
    for c, P in Ps.items():
        for dr in (False, True):
            G, h, tt, _ = event_stats(P, False, direct=dr)
            key = f"{c}_{'direct' if dr else 'base'}"
            dr_ = {"tau": [], "alpha": [], "c1": [], "c3": [], "sse": []}
            for b in range(a.B + 1):
                sg = ig if b == 0 else rng.choice(ig, len(ig)); sr = ir if b == 0 else rng.choice(ir, len(ir))
                pg, pr = fit_stats(G, h, tt, sg), fit_stats(G, h, tt, sr)
                dr_["tau"].append(pg["tau"] / pr["tau"]); dr_["alpha"].append(pg["alpha"] / pr["alpha"])
                dr_["c1"].append(pg.get("c", np.nan)); dr_["c3"].append(pr.get("c", np.nan))
                if b == 0:
                    res[key + "_point"] = {"F1": {k: v for k, v in pg.items() if k != "j"}, "F3": {k: v for k, v in pr.items() if k != "j"}}
            if dr:
                dr_["c_ratio"] = list(np.array(dr_["c1"]) / np.array(dr_["c3"]))
            res[key] = {k: ci_point(np.array(x)) for k, x in dr_.items() if (k in ("tau", "alpha") or (dr and k != "sse")) and len(x)}
            say(f"electrojet_controls direct {key}: τ {res[key]['tau']} α {res[key]['alpha']}" + (f" c1 {res[key]['c1']} c3 {res[key]['c3']}" if dr else ""))
            out["direct_term"] = res
            dump("electrojet_controls", out)


# ------------------------------------------------------------------ polar cap index
def cmd_polar_cap(a):
    """Polar cap index (hourly PCN, OMNI2) per unit driving by F10.7 tercile during forcing and in the 12 h after,
    with speed/driver/season/cycle controls (linear: PCN = a + b E + c [F1] + ...), by season and cycle; the τ
    contrast inside terciles of PCN per unit driving (mediation); post-forcing VBs and dPhi/dt by tercile."""
    out = {}
    ev, _ = add_f(evc_common("SMR"))
    d = data(ev, ["SMR", "V", "EKL", "dPhi"])
    pc = pd.read_parquet(ROOT / "data" / "indices" / "pcn_hourly.parquet").PCN
    rng = np.random.default_rng(740_000)
    rows = []
    for _, e in ev.iterrows():
        sf = d.loc[e.f_start:e.f_end]; rec = d.loc[e.f_end:e.f_end + pd.Timedelta(hours=12)]
        pf = pc.loc[e.f_start - pd.Timedelta("30min"):e.f_end + pd.Timedelta("30min")]
        pr = pc.loc[e.f_end:e.f_end + pd.Timedelta(hours=12)]
        rows.append((sf.VBs.mean(), sf.EKL.mean(), sf.V.mean(), pf.mean(), pf.notna().sum(), pr.mean(), rec.VBs.mean(), rec.EKL.mean(),
                     rec.dPhi.mean()))
    fe = pd.DataFrame(rows, columns=["v", "ekl", "V", "pcf", "npc", "pcr", "v_r", "ekl_r", "dphi_r"], index=ev.index)
    fq = ev.fq.astype(str).to_numpy()
    mo = ev.f_start.dt.month.to_numpy()
    seas = np.where(np.isin(mo, [3, 4, 9, 10]), "equinox", np.where(np.isin(mo, [5, 6, 7, 8]), "june", "december"))
    drv = ev.driver_final.map({"sir_hss": "SIR", "icme": "CME", "sheath": "CME"}).fillna("other").astype(str).to_numpy()
    cyc = ev.cycle.astype(str).to_numpy()
    dum = lambda arr, lev: (arr == lev).astype(float)
    def reg(y, x, m, extra):
        idx = np.where(m)[0]
        cols = [np.ones(len(idx)), x[idx], (fq[idx] == "F1").astype(float)] + [z[idx] for _, z in extra]
        X = np.column_stack(cols); Y = y[idx]
        beta = np.linalg.lstsq(X, Y, rcond=None)[0]
        bs = np.array([np.linalg.lstsq(X[j], Y[j], rcond=None)[0] for j in (rng.integers(0, len(idx), len(idx)) for _ in range(a.B))])
        ym = float(np.mean(Y[X[:, 2] == 0]))   # mean in the high-activity group, to express c relative
        return {"n": int(len(idx)), "slope": float(beta[1]), "F1_coef": [float(beta[2])] + np.quantile(bs[:, 2], [.025, .975]).tolist(),
                "F1_rel": [float(beta[2] / ym)] + (np.quantile(bs[:, 2], [.025, .975]) / ym).tolist(), "mean_F3": ym}
    ctrl = [("logV", np.log(fe.V.to_numpy())), ("SIR", dum(drv, "SIR")), ("CME", dum(drv, "CME")), ("june", dum(seas, "june")),
            ("december", dum(seas, "december")), ("SC24", dum(cyc, "SC24"))]
    out["pcn"] = {}
    for per, ycol, xcol in (("forcing", "pcf", "ekl"), ("forcing_VBs", "pcf", "v"), ("recovery", "pcr", "ekl_r")):
        y, x = fe[ycol].to_numpy(), fe[xcol].to_numpy()
        base = np.isfinite(y) & np.isfinite(x) & np.isin(fq, ["F1", "F3"]) & np.isfinite(fe.V.to_numpy()) & (fe.npc.to_numpy() >= 1)
        r = {"driving_only": reg(y, x, base, []), "all_controls": reg(y, x, base, ctrl)}
        for sc in ("equinox", "june", "december"):
            r[f"season_{sc}"] = reg(y, x, base & (seas == sc), ctrl[:3])
        for cy in ("SC23", "SC24"):
            r[f"cycle_{cy}"] = reg(y, x, base & (cyc == cy), ctrl[:5])
        out["pcn"][per] = r
        say(f"polar_cap PCN {per}: " + "; ".join(f"{k} {np.round(v['F1_rel'], 3).tolist()}" for k, v in r.items()))
        dump("polar_cap", out)
    # post-forcing driving by tercile (medians, F1/F3 with CI)
    out["post"] = {}
    for c in ("v_r", "ekl_r", "dphi_r"):
        x = fe[c].to_numpy()
        i1 = np.where((fq == "F1") & np.isfinite(x))[0]; i3 = np.where((fq == "F3") & np.isfinite(x))[0]
        bs = [np.median(x[rng.choice(i1, len(i1))]) / np.median(x[rng.choice(i3, len(i3))]) for _ in range(a.B)]
        out["post"][c] = {"median": {q: float(np.nanmedian(x[fq == q])) for q in ("F1", "F2", "F3")},
                          "F1/F3": [float(np.median(x[i1]) / np.median(x[i3]))] + np.quantile(bs, [.025, .975]).tolist()}
        say(f"polar_cap post {c}: {out['post'][c]}")
    dump("polar_cap", out)
    # mediation: τ contrast inside terciles of PCN per unit E_KL during forcing (events with PCN)
    P, evi = fq_panel(ev, d, "SMR")
    pos = ev.set_index("event").index.get_indexer(P.events)
    ratio = (fe.pcf / fe.ekl.clip(lower=0.3)).to_numpy()[pos]
    lab = evi.fq.astype(str).to_numpy()
    ok = np.isfinite(ratio)
    edges = np.nanquantile(ratio[ok], [1 / 3, 2 / 3])
    st = np.where(ok, np.digitize(ratio, edges), -1)
    out["mediation_pcn"] = {"edges": edges.tolist()}
    sub = np.where(ok)[0]
    r = stats_contrast(F.subset(P, sub), lab[sub], "F3", a.B, 740_100)
    out["mediation_pcn"]["all_with_pcn"] = r["F1/F3"]
    for k in range(3):
        sub = np.where(st == k)[0]
        r = stats_contrast(F.subset(P, sub), lab[sub], "F3", a.B, 740_101 + k)
        out["mediation_pcn"][f"T{k + 1}"] = {"n": r["n"], **(r.get("F1/F3") or {})}
        say(f"polar_cap mediation PCN/EKL T{k + 1}: {out['mediation_pcn'][f'T{k + 1}']}")
    dump("polar_cap", out)


# ------------------------------------------------------------------ joint sector model and quiet references
SECS = ("SMR00", "SMR06", "SMR12", "SMR18")

def _gamma_kernel(peak_h, shape=3.0, span_h=72.0):
    """Gamma kernel with mode at peak_h (shape k: mode = (k-1) theta), unit integral in hours."""
    th = peak_h / (shape - 1)
    t = np.arange(0, span_h, F.DT_H) + F.DT_H / 2
    k = t ** (shape - 1) * np.exp(-t / th)
    return k / (k.sum() * F.DT_H)

def _kconv(Q, ker):
    from scipy.signal import fftconvolve
    out = fftconvolve(Q, ker[None, :] * F.DT_H, axes=1)[:, :Q.shape[1]]
    # lagged by one step, as C (the response at k uses driving up to k-1)
    return np.concatenate([np.zeros((Q.shape[0], 1)), out[:, :-1]], 1)

def sector_stats(Ps, kers, taus=TAUS):
    """Joint 4-sector Burton model, per-event-per-sector free rest level u_es:
        Y_es = (Y_es0 - u_es) e_k + alpha C_k + u_es + b_s D + sum_k d_{s,k} (K_k * Q)
    alpha, tau common to sectors; b_s, d_s per sector. Returns G (E,T,p,p), h, tt and names.
    kers: list of kernels (0, 1 or more lagged terms); each adds one amplitude per sector."""
    S = len(Ps); nk = len(kers)
    p = 1 + S + S * nk
    P0 = next(iter(Ps.values()))
    E = P0.Y.shape[0]
    G = np.zeros((E, len(taus), p, p)); h = np.zeros((E, len(taus), p)); tt = np.zeros((E, len(taus)))
    for si, (s, P) in enumerate(Ps.items()):
        L = P.Y.shape[1]
        M = P.M.astype(float); Y = np.where(P.M, P.Y, 0.0); Y0 = P.Y[:, 0]
        D = np.where(P.M, P.S - P.S[:, :1], 0.0); Q = P.Q[0]
        Ks = [_kconv(Q, k) * M for k in kers]
        gi = [0, 1 + si] + [1 + S + S * j + si for j in range(nk)]
        for j, tau in enumerate(taus):
            f = 1 - F.DT_H / tau
            C = np.zeros((E, L)); c = np.zeros(E)
            for k in range(L):
                C[:, k] = c
                c = c * f + F.DT_H * Q[:, k]
            ek = f ** np.arange(L)
            r = (Y - Y0[:, None] * ek[None, :]) * M
            z = (1 - ek)[None, :] * M
            X = np.stack([C * M, D] + Ks, -1)
            zz = (z * z).sum(1) + 1e-9
            rt = r - z * ((z * r).sum(1) / zz)[:, None]
            Xt = X - z[..., None] * (np.einsum("el,ela->ea", z, X) / zz[:, None])[:, None, :]
            G[:, j][:, np.ix_(gi, gi)[0], np.ix_(gi, gi)[1]] += np.einsum("ela,elb->eab", Xt, Xt)
            h[:, j][:, gi] += np.einsum("ela,el->ea", Xt, rt)
            tt[:, j] += (rt * rt).sum(1)
    names = ["alpha"] + [f"b_{s}" for s in Ps] + [f"d{j}_{s}" for j in range(nk) for s in Ps]
    return G, h, tt, names

def fit_gen(G, h, tt, idx, taus=TAUS):
    Gs, hs, ts = G[idx].sum(0), h[idx].sum(0), tt[idx].sum(0)
    pdim = Gs.shape[-1]
    th = np.linalg.solve(Gs + 1e-9 * np.eye(pdim), hs[..., None])[..., 0]
    sse = ts - np.einsum("ta,ta->t", hs, th)
    j = int(np.clip(np.argmin(sse), 1, len(taus) - 2))
    x = np.log(taus[j - 1:j + 2]); y = sse[j - 1:j + 2]
    den = (y[0] - 2 * y[1] + y[2])
    lt = x[1] + (0.5 * (x[1] - x[0]) * (y[0] - y[2]) / den if den > 0 else 0.0)
    return {"tau": float(np.exp(lt)), "theta": th[j], "sse": float(sse[j]), "j": j, "edge": bool(np.argmin(sse) in (0, len(taus) - 1))}

def _sector_panels(ev, d):
    Ps = {c: F.prepare(ev, d, c, ["VBs"], 0, group_col="fq") for c in SECS}
    common = sorted(set.intersection(*[set(P.events) for P in Ps.values()]))
    for c in SECS:
        Ps[c] = F.subset(Ps[c], pd.Index(Ps[c].events).get_indexer(common))
    lab = ev.set_index("event").loc[common].fq.astype(str).to_numpy()
    return Ps, lab, common

def _joint_pred(Ps, kers, prm_theta, tau, idx):
    """Per-sector predictions (with concentrated u_es) for events idx at given global parameters."""
    S = len(Ps); nk = len(kers); out = {}
    for si, (s, P) in enumerate(Ps.items()):
        L = P.Y.shape[1]
        M = P.M[idx].astype(float); Y = np.where(P.M[idx], P.Y[idx], 0.0); Y0 = P.Y[idx, 0]
        D = np.where(P.M[idx], P.S[idx] - P.S[idx, :1], 0.0); Q = P.Q[0][idx]
        f = 1 - F.DT_H / tau
        C = np.zeros((len(idx), L)); c = np.zeros(len(idx))
        for k in range(L):
            C[:, k] = c; c = c * f + F.DT_H * Q[:, k]
        ek = f ** np.arange(L)
        lin = prm_theta[0] * C + prm_theta[1 + si] * D
        for j, ker in enumerate(kers):
            lin = lin + prm_theta[1 + S + S * j + si] * _kconv(Q, ker)
        r = (Y - Y0[:, None] * ek[None, :] - lin) * M
        z = (1 - ek)[None, :] * M
        u = (z * r).sum(1) / np.maximum((z * z).sum(1), 1e-9)
        out[s] = Y0[:, None] * ek[None, :] + lin + u[:, None] * (1 - ek)[None, :]
    return out

def cmd_joint_sectors(a):
    """Mechanism tests. T1: joint four-sector model with common alpha, tau per F10.7 tercile, per-sector free rest
    level, with and without a lagged (disturbance-dynamo type) term d_s (K*Q) with a gamma kernel; tau ratio F1/F3,
    d_s by tercile and sector, misfit; synthetic identification with transplanted residuals.
    T2: pre-event level and late level (24-48 h after forcing end) against longer references (previous 3 and 7 days,
    5 quietest SME days of the previous 27), by tercile; matched pre-conditions; SMR, SYM-H, Dst."""
    summ = {}
    fout = f"joint_sectors_{a.index}"
    rng = np.random.default_rng(1_200_000)
    def q(x):
        x = np.asarray(x, float)
        return [float(np.nanmedian(x)), float(np.nanquantile(x, .025)), float(np.nanquantile(x, .975))]
    if a.part in ("all", "T1"):
        ev, _ = add_f(evc_common("SMR"))
        d = data(ev, ["SMR"] + list(SECS))
        Ps, lab, common = _sector_panels(ev, d)
        i1, i3 = np.where(lab == "F1")[0], np.where(lab == "F3")[0]
        keep = np.r_[i1, i3]
        Ps = {s: F.subset(P, keep) for s, P in Ps.items()}
        lab = lab[keep]; i1, i3 = np.where(lab == "F1")[0], np.where(lab == "F3")[0]
        T1 = {"n": [int(len(i1)), int(len(i3))]}
        say(f"joint_sectors T1 events F1/F3 {T1['n']}")
        peaks = (3.0, 6.0, 9.0, 12.0)
        models = {"none": []} | {f"lag{int(pk)}h": [_gamma_kernel(pk)] for pk in peaks}
        stats = {}
        for m, kers in models.items():
            stats[m] = sector_stats(Ps, kers)
            say(f"joint_sectors T1 stats {m} done")
        # dayside-only variant for the best lag is derived by dropping d_00, d_06 columns
        def drop(st, names_drop):
            G, h, tt, names = st
            keepc = [i for i, n in enumerate(names) if n not in names_drop]
            return G[:, :, keepc][:, :, :, keepc], h[:, :, keepc], tt, [names[i] for i in keepc]
        # choose lag by pooled SSE (tercile-specific parameters)
        pt = {}
        for m, (G, h, tt, names) in stats.items():
            p1, p3 = fit_gen(G, h, tt, i1), fit_gen(G, h, tt, i3)
            pt[m] = {"F1": {"tau": p1["tau"], **dict(zip(names, map(float, p1["theta"]))), "sse": p1["sse"], "edge": p1["edge"]},
                     "F3": {"tau": p3["tau"], **dict(zip(names, map(float, p3["theta"]))), "sse": p3["sse"], "edge": p3["edge"]},
                     "tau_ratio": p1["tau"] / p3["tau"], "sse_total": p1["sse"] + p3["sse"]}
            pt[m]["dSSE_pct_vs_none"] = 100 * (pt[m]["sse_total"] / (pt["none"]["sse_total"]) - 1) if "none" in pt else 0.0
            say(f"joint_sectors T1 point {m}: τ F1 {p1['tau']:.2f} F3 {p3['tau']:.2f} ratio {pt[m]['tau_ratio']:.3f} ΔSSE {pt[m]['dSSE_pct_vs_none']:+.2f}%")
        T1["point"] = pt
        best = min((m for m in models if m != "none"), key=lambda m: pt[m]["sse_total"])
        T1["best_lag"] = best
        def transform(st, Tm, new_names):
            G, h, tt, names = st
            return np.einsum("ap,etab,bq->etpq", Tm, G, Tm), np.einsum("ap,eta->etp", Tm, h), tt, new_names
        def common_day(st):
            """d_s = d_common + d_day * [s in 12, 18]: a ring-like lagged term plus a dayside excess."""
            names = st[3]; base_ = [n for n in names if not n.startswith("d0_")]
            Tm = np.zeros((len(names), len(base_) + 2))
            for i, n in enumerate(names):
                if n in base_:
                    Tm[i, base_.index(n)] = 1
                else:
                    Tm[i, len(base_)] = 1
                    Tm[i, len(base_) + 1] = float(n.endswith(("SMR12", "SMR18")))
            return transform(st, Tm, base_ + ["d_common", "d_dayexcess"])
        for m in [best] + (["lag6h"] if best != "lag6h" else []):
            stats["dayside_" + m] = drop(stats[m], {"d0_SMR00", "d0_SMR06"})
            stats["commonday_" + m] = common_day(stats[m])
        for m in [k for k in stats if k.startswith(("dayside_", "commonday_"))]:
            G, h, tt, names = stats[m]
            p1, p3 = fit_gen(G, h, tt, i1), fit_gen(G, h, tt, i3)
            pt[m] = {"F1": {"tau": p1["tau"], **dict(zip(names, map(float, p1["theta"]))), "sse": p1["sse"]},
                     "F3": {"tau": p3["tau"], **dict(zip(names, map(float, p3["theta"]))), "sse": p3["sse"]},
                     "tau_ratio": p1["tau"] / p3["tau"], "sse_total": p1["sse"] + p3["sse"],
                     "dSSE_pct_vs_none": 100 * ((p1["sse"] + p3["sse"]) / pt["none"]["sse_total"] - 1)}
            say(f"joint_sectors T1 point {m}: τ ratio {pt[m]['tau_ratio']:.3f} ΔSSE {pt[m]['dSSE_pct_vs_none']:+.2f}%")
        dump(fout, summ | {"T1": T1})
        # joint bootstrap over events (same draws for all models)
        boot_ = {m: {"tau_ratio": [], "tau_F1": [], "tau_F3": [], "alpha_ratio": [], "dsse": []} for m in stats}
        dpar = {m: {"F1": [], "F3": []} for m in stats}
        for b in range(a.B):
            s1, s3 = rng.choice(i1, len(i1)), rng.choice(i3, len(i3))
            sse0 = None
            for m, (G, h, tt, names) in stats.items():
                q1, q3 = fit_gen(G, h, tt, s1), fit_gen(G, h, tt, s3)
                if m == "none":
                    sse0 = q1["sse"] + q3["sse"]
                boot_[m]["tau_ratio"].append(q1["tau"] / q3["tau"]); boot_[m]["tau_F1"].append(q1["tau"]); boot_[m]["tau_F3"].append(q3["tau"])
                boot_[m]["alpha_ratio"].append(q1["theta"][0] / q3["theta"][0])
                boot_[m]["dsse"].append(100 * ((q1["sse"] + q3["sse"]) / sse0 - 1))
                dpar[m]["F1"].append(q1["theta"]); dpar[m]["F3"].append(q3["theta"])
            if (b + 1) % 50 == 0:
                say(f"joint_sectors T1 boot {b + 1}/{a.B}")
        res = {}
        for m, (G, h, tt, names) in stats.items():
            r = {k: q(v) for k, v in boot_[m].items()}
            r["tau_ratio_shift_vs_none"] = q(np.array(boot_[m]["tau_ratio"]) - np.array(boot_["none"]["tau_ratio"]))
            A1, A3 = np.array(dpar[m]["F1"]), np.array(dpar[m]["F3"])
            r["params"] = {nm: {"F1": q(A1[:, i]), "F3": q(A3[:, i]), "F3_minus_F1": q(A3[:, i] - A1[:, i])}
                           for i, nm in enumerate(names) if nm.startswith("d") or nm == "alpha"}
            if any(nm.startswith("d0_") for nm in names):
                ii = {nm: i for i, nm in enumerate(names)}
                if "d0_SMR00" in ii:
                    day1 = (A1[:, ii["d0_SMR12"]] + A1[:, ii["d0_SMR18"]]) / 2 - (A1[:, ii["d0_SMR00"]] + A1[:, ii["d0_SMR06"]]) / 2
                    day3 = (A3[:, ii["d0_SMR12"]] + A3[:, ii["d0_SMR18"]]) / 2 - (A3[:, ii["d0_SMR00"]] + A3[:, ii["d0_SMR06"]]) / 2
                    r["day_minus_night_d"] = {"F1": q(day1), "F3": q(day3), "F3_minus_F1": q(day3 - day1)}
            res[m] = r
            say(f"joint_sectors T1 {m}: τ ratio {np.round(r['tau_ratio'], 3).tolist()} shift {np.round(r['tau_ratio_shift_vs_none'], 3).tolist()} "
                f"ΔSSE {np.round(r['dsse'], 2).tolist()}% " + " ".join(f"{nm} F1 {v['F1'][0]:+.2f} F3 {v['F3'][0]:+.2f}" for nm, v in r['params'].items() if nm.startswith('d')))
        T1["boot"] = res
        dump(fout, summ | {"T1": T1})
        # synthetic identification (point fits): transplant residuals of the best with-lag fit
        kers = models[best]
        Gb, hb, ttb, nb = stats[best]
        Gn, hn, ttn, nn = stats["none"]
        fit_b = {g: fit_gen(Gb, hb, ttb, idx) for g, idx in (("F1", i1), ("F3", i3))}
        fit_n = {g: fit_gen(Gn, hn, ttn, idx) for g, idx in (("F1", i1), ("F3", i3))}
        pooled_b = fit_gen(Gb, hb, ttb, np.r_[i1, i3])
        resid = {}
        for g, idx in (("F1", i1), ("F3", i3)):
            pr = _joint_pred(Ps, kers, fit_b[g]["theta"], fit_b[g]["tau"], idx)
            resid[g] = {s: np.where(Ps[s].M[idx], Ps[s].Y[idx] - pr[s], np.nan) for s in Ps}
        syn = {}
        truths = {
            # C-truth: common tau (pooled), tercile alpha/b/d as fitted with the lag term
            "C_common_tau": {g: (np.r_[fit_b[g]["theta"]], pooled_b["tau"], kers) for g in ("F1", "F3")},
            # A/B-truth: tercile tau from the no-lag fit, no lag term
            "A_tercile_tau_no_lag": {g: (fit_n[g]["theta"], fit_n[g]["tau"], []) for g in ("F1", "F3")},
        }
        for tname, tr in truths.items():
            Psyn = {}
            for s, P in Ps.items():
                Y = P.Y.copy()
                for g, idx in (("F1", i1), ("F3", i3)):
                    th, tau_, kk = tr[g]
                    pr = _joint_pred(Ps, kk, th, tau_, idx)
                    Y[idx] = pr[s] + resid[g][s]
                Psyn[s] = replace(P, Y=np.where(P.M, Y, np.nan))
            out = {}
            for m, kk in (("none", []), (best, kers)):
                Gs_, hs_, tts_, nms = sector_stats(Psyn, kk)
                f1, f3 = fit_gen(Gs_, hs_, tts_, i1), fit_gen(Gs_, hs_, tts_, i3)
                out[m] = {"tau_ratio": f1["tau"] / f3["tau"], "tau": [f1["tau"], f3["tau"]],
                          "d": {nm: [float(f1["theta"][i]), float(f3["theta"][i])] for i, nm in enumerate(nms) if nm.startswith("d")}}
            truth_ratio = tr["F1"][1] / tr["F3"][1]
            syn[tname] = {"truth_tau_ratio": truth_ratio, "fits": out}
            say(f"joint_sectors T1 synthetic {tname}: truth ratio {truth_ratio:.3f} | fit none {out['none']['tau_ratio']:.3f} | fit {best} {out[best]['tau_ratio']:.3f}")
        T1["synthetic"] = syn
        summ["T1"] = T1
        dump(fout, summ)
    if a.part in ("all", "T2"):
        summ["T2"] = {}
        for ix in ("SMR", "SYM_H", "Dst"):
            ev, _ = add_f(evc_common(ix))
            d = data(ev.assign(w_start=ev.w_start - pd.Timedelta("30D")), [ix, "SME"])
            x = d[ix]
            day = x.resample("1D").median()
            sme = d["SME"].resample("1D").agg(["mean", "count"])
            sme_q = sme["mean"].where(sme["count"] >= 0.8 * 288)
            base = ev[f"{ix.lower()}_base"].to_numpy()
            rows = []
            for e, b0 in zip(ev.itertuples(), base):
                fs, fe_ = e.f_start, e.f_end
                r3 = x.loc[fs - pd.Timedelta("3D"):fs - pd.Timedelta("6h")].median()
                r7 = x.loc[fs - pd.Timedelta("7D"):fs - pd.Timedelta("6h")].median()
                dd = sme_q.loc[fs.normalize() - pd.Timedelta("27D"):fs.normalize() - pd.Timedelta("1D")].dropna()
                rq = float(np.nanmedian(day.reindex(dd.nsmallest(5).index))) if len(dd) >= 10 else np.nan
                l24 = x.loc[fe_ + pd.Timedelta("22h"):fe_ + pd.Timedelta("26h")].median()
                l2448 = x.loc[fe_ + pd.Timedelta("24h"):fe_ + pd.Timedelta("48h")].median()
                rows.append((r3, r7, rq, l24, l2448))
            R = pd.DataFrame(rows, columns=["ref3", "ref7", "refQ", "late24", "late24_48"], index=ev.index)
            R["base"] = base
            R["fq"] = ev.fq.astype(str).to_numpy()
            R["clean48"] = ((ev.w_end - ev.f_end) >= pd.Timedelta("48h")).to_numpy()
            R["clean24"] = ((ev.w_end - ev.f_end) >= pd.Timedelta("26h")).to_numpy()
            out = {"n": {g: int((R.fq == g).sum()) for g in ("F1", "F2", "F3")}}
            def contrast(v, m=None):
                v = np.asarray(v, float); m = np.ones(len(v), bool) if m is None else m
                j1 = np.where(m & (R.fq == "F1").to_numpy() & np.isfinite(v))[0]
                j3 = np.where(m & (R.fq == "F3").to_numpy() & np.isfinite(v))[0]
                if len(j1) < 10 or len(j3) < 10:
                    return {"n": [len(j1), len(j3)]}
                bm = [np.median(v[rng.choice(j3, len(j3))]) - np.median(v[rng.choice(j1, len(j1))]) for _ in range(a.B)]
                ba = [np.mean(v[rng.choice(j3, len(j3))]) - np.mean(v[rng.choice(j1, len(j1))]) for _ in range(a.B)]
                return {"n": [len(j1), len(j3)], "median": {"F1": float(np.median(v[j1])), "F3": float(np.median(v[j3]))},
                        "mean": {"F1": float(np.mean(v[j1])), "F3": float(np.mean(v[j3]))},
                        "F3_minus_F1_median": [float(np.median(v[j3]) - np.median(v[j1]))] + np.quantile(bm, [.025, .975]).tolist(),
                        "F3_minus_F1_mean": [float(np.mean(v[j3]) - np.mean(v[j1]))] + np.quantile(ba, [.025, .975]).tolist()}
            # (a) pre-event depression relative to the longer references
            for rf in ("ref3", "ref7", "refQ"):
                out[f"pre_minus_{rf}"] = contrast(R.base - R[rf])
            # (b) late levels relative to pre-event level and to longer references
            for lt, cl in (("late24", "clean24"), ("late24_48", "clean48")):
                for sub, m in (("all", None), ("clean", R[cl].to_numpy())):
                    out[f"{lt}_minus_pre_{sub}"] = contrast(R[lt] - R.base, m)
                    for rf in ("ref7", "refQ"):
                        out[f"{lt}_minus_{rf}_{sub}"] = contrast(R[lt] - R[rf], m)
            # slope of the late overshoot on the pre-event depression (per tercile, clean 48 h)
            sl = {}
            for g in ("F1", "F3"):
                m = (R.fq == g).to_numpy() & R.clean48.to_numpy()
                xx, yy = (R.base - R.refQ).to_numpy()[m], (R.late24_48 - R.base).to_numpy()[m]
                ok = np.isfinite(xx) & np.isfinite(yy)
                if ok.sum() > 10:
                    sl[g] = {"slope": float(np.polyfit(xx[ok], yy[ok], 1)[0]), "n": int(ok.sum()),
                             "spearman": float(pd.Series(xx[ok]).corr(pd.Series(yy[ok]), method="spearman"))}
            out["overshoot_on_depression"] = sl
            # (c) matched pre-conditions: |pre - ref| <= X; tau ratio (free level) and late overshoot
            dmod = data(ev, [ix])
            P, evi = fq_panel(ev, dmod, ix)
            labP = evi.fq.astype(str).to_numpy()
            Rm = R.set_index(ev.event.to_numpy()).loc[P.events]
            out["all_tau"] = stats_contrast(P, labP, "F3", a.B, 1_200_100)
            for rf in ("ref7", "refQ"):
                for X in (3.0, 5.0):
                    dep = (Rm.base - Rm[rf]).to_numpy()
                    m = np.abs(dep) <= X
                    key = f"matched_{rf}_{int(X)}nT"
                    r = stats_contrast(F.subset(P, np.where(m)[0]), labP[m], "F3", a.B, 1_200_200 + int(X) + len(rf))
                    mR = (np.abs(R.base - R[rf]) <= X).to_numpy()
                    r["late24_48_minus_pre_clean"] = contrast(R.late24_48 - R.base, mR & R.clean48.to_numpy())
                    r["late24_minus_pre_clean"] = contrast(R.late24 - R.base, mR & R.clean24.to_numpy())
                    r["late24_48_minus_ref_clean"] = contrast(R.late24_48 - R[rf], mR & R.clean48.to_numpy())
                    r["pre_minus_ref"] = contrast(R.base - R[rf], mR)
                    out[key] = r
                    x_ = r.get("F1/F3")
                    say(f"joint_sectors T2 {ix} {key}: n {r['n']} | τ {fmt(x_['tau']) if x_ else '-'} | overshoot24-48 F3−F1 "
                        f"{np.round(r['late24_48_minus_pre_clean'].get('F3_minus_F1_median', [np.nan]), 2).tolist()}")
            for k, v in out.items():
                if isinstance(v, dict) and "F3_minus_F1_median" in v:
                    say(f"joint_sectors T2 {ix} {k}: n {v['n']} med F1 {v['median']['F1']:+.2f} F3 {v['median']['F3']:+.2f} | "
                        f"F3−F1 {np.round(v['F3_minus_F1_median'], 2).tolist()} (mean {np.round(v['F3_minus_F1_mean'], 2).tolist()})")
            say(f"joint_sectors T2 {ix} slope: {sl} | all τ {fmt(out['all_tau']['F1/F3']['tau'])}")
            summ["T2"][ix] = out
            dump(fout, summ)

def _burton_series(q, alpha, tau):
    """Burton response to a continuous 5-min driving series (same Euler step as the model: the response at k
    uses the driving up to k-1); steady state alpha*tau*Q."""
    from scipy.signal import lfilter
    f = 1 - F.DT_H / tau
    qq = np.r_[0.0, q[:-1]]
    return lfilter([alpha * F.DT_H], [1, -f], qq)

def cmd_quiet_reference(a):
    """E1: late level against quiet-day references made equally quiet at low and high F10.7 (references chosen by
    VBs, by fixed SME and VBs thresholds, regression on the reference-day SME and VBs, and the index with the
    response of a common-parameter Burton model to the ambient driving subtracted); late - quiet and late - pre,
    F3 - F1 with event-bootstrap CIs; SMR, SYM-H, Dst.
    E2: lagged-term contrasts between sectors in the joint four-sector model of joint_sectors T1 (noon - midnight,
    dusk - dawn, mean(noon, dusk) - mean(midnight, dawn)) by tercile and F3 - F1, kernels peaking at 3 and 6 h."""
    T = pd.Timedelta
    fout = "quiet_reference"
    path = OUT / f"{fout}.json"
    summ = json.loads(path.read_text()) if path.exists() else {}

    def q(x):
        x = np.asarray(x, float)
        return [float(np.nanmedian(x)), float(np.nanquantile(x, .025)), float(np.nanquantile(x, .975))]

    if a.part in ("all", "E1"):
        rng = np.random.default_rng(1_300_000)
        E1 = summ.get("E1", {})
        for ix in ("SMR", "SYM_H", "Dst"):
            ev, _ = add_f(evc_common(ix))
            # common Burton parameters (pooled over the three terciles) and per tercile, per index; Y from
            # prepare is already relative to the pre-event median (free rest level per event, as in the paper)
            dmod = data(ev, [ix])
            P, evi = fq_panel(ev, dmod, ix)
            labP = evi.fq.astype(str).to_numpy()
            prm = {}
            for name, ec in (("lin", 0.0), ("Ec0.5", 0.5), ("Ec1.0", 1.0)):
                Pe = P if ec == 0 else replace(P, Q=np.where(np.isfinite(P.Q), np.maximum(P.Q - ec, 0.0), P.Q))
                G, h, tt, _ = event_stats(Pe, False)
                prm[name] = {"pooled": fit_stats(G, h, tt, np.arange(len(labP)))}
                for g in ("F1", "F2", "F3"):
                    prm[name][g] = fit_stats(G, h, tt, np.where(labP == g)[0])
            del dmod, P
            say(f"quiet_reference E1 {ix} Burton params: " + " | ".join(f"{k} pooled α {v['pooled']['alpha']:.2f} τ {v['pooled']['tau']:.2f} b {v['pooled']['b']:.2f}" for k, v in prm.items()))
            d = data(ev.assign(w_start=ev.w_start - T("30D")), [ix, "SME"])
            grid = pd.date_range(d.index.min().floor("5min"), d.index.max(), freq="5min")
            d = d[~d.index.duplicated()].reindex(grid)
            x = d[ix]
            v = d["VBs"]
            # driving as the model sees it (prepare: interpolate gaps up to 1 h, inside, then zero)
            vfill = v.interpolate(limit=12, limit_area="inside").fillna(0.0).to_numpy()
            sP = d["sqrtP"].interpolate(limit=12, limit_area="inside")
            corr = {"raw": x}
            for name in ("lin", "Ec0.5", "Ec1.0"):
                ec = {"lin": 0.0, "Ec0.5": 0.5, "Ec1.0": 1.0}[name]
                qd = np.maximum(vfill - ec, 0.0)
                pp = prm[name]["pooled"]
                corr[f"sub_{name}"] = x - _burton_series(qd, pp["alpha"], pp["tau"])
                if name == "lin":
                    corr["sub_lin_P"] = corr["sub_lin"] - pp["b"] * sP
                    # per-tercile parameters (circular: uses the contrast being tested) - sensitivity only
                    for g in ("F1", "F2", "F3"):
                        corr[f"_terc_{g}"] = x - _burton_series(qd, prm[name][g]["alpha"], prm[name][g]["tau"])
            # daily statistics (coverage >= 80% for SME and VBs; index daily median as in joint_sectors T2)
            day = {k: s.resample("1D").median() for k, s in corr.items()}
            sme = d["SME"].resample("1D").agg(["mean", "count"]); sme_d = sme["mean"].where(sme["count"] >= 0.8 * 288)
            vb = v.resample("1D").agg(["mean", "count"]); vbs_d = vb["mean"].where(vb["count"] >= 0.8 * 288)
            S0, V0 = 80.0, 0.15  # fixed quietness thresholds (near the low-activity reference-day medians)
            base = ev[f"{ix.lower()}_base"].to_numpy()
            rows = []
            for e, b0 in zip(ev.itertuples(), base):
                fs, fe = e.f_start, e.f_end
                g = e.fq
                win = slice(fs.normalize() - T("27D"), fs.normalize() - T("1D"))
                ds, dv = sme_d.loc[win], vbs_d.loc[win]
                ok = pd.concat([ds, dv], axis=1, keys=["s", "v"]).dropna()
                r = {}
                sel = {}
                if len(ok) >= 10:
                    sel["Q"] = ok.s.nsmallest(5).index              # 5 lowest SME (joint_sectors T2)
                    sel["V"] = ok.v.nsmallest(5).index              # 5 lowest VBs (driver-defined)
                    thr = ok[(ok.s < S0) & (ok.v < V0)]
                    if len(thr) >= 3:
                        sel["A"] = thr.s.nsmallest(5).index         # up to 5 lowest SME among days below both thresholds
                for rk, ii in sel.items():
                    r[f"ref{rk}_sme"] = float(sme_d.reindex(ii).mean()); r[f"ref{rk}_vbs"] = float(vbs_d.reindex(ii).mean())
                    r[f"ref{rk}_nd"] = len(ii)
                pre_w = slice(e.w_start, fs)
                late_w = slice(fe + T("24h"), fe + T("48h"))
                late3_w = slice(fe + T("48h"), fe + T("72h"))
                for ck, s in corr.items():
                    if ck.startswith("_terc_"):
                        if ck != f"_terc_{g}":
                            continue
                        ck = "sub_terc"
                    srcd = day[ck if ck != "sub_terc" else f"_terc_{g}"]
                    r[f"pre_{ck}"] = float(s.loc[pre_w].median())
                    r[f"late_{ck}"] = float(s.loc[late_w].median())
                    r[f"late3_{ck}"] = float(s.loc[late3_w].median())
                    for rk, ii in sel.items():
                        r[f"ref{rk}_{ck}"] = float(np.nanmedian(srcd.reindex(ii))) if len(ii) else np.nan
                r["pre_vbs"] = float(v.loc[pre_w].mean()); r["late_vbs"] = float(v.loc[late_w].mean())
                r["late_valid"] = float(x.loc[late_w].notna().mean())
                rows.append(r)
            R = pd.DataFrame(rows, index=ev.index)
            R["base"] = base
            R["fq"] = ev.fq.astype(str).to_numpy()
            R["clean48"] = ((ev.w_end - ev.f_end) >= T("48h")).to_numpy() & (R.late_valid >= 0.8).to_numpy()
            R["clean72"] = ((ev.w_end - ev.f_end) >= T("72h")).to_numpy()
            # sanity: the raw pre-event level equals the stored base (same window)
            dif = (R.pre_raw - R.base).abs()
            say(f"quiet_reference E1 {ix} |pre - base| max {np.nanmax(dif):.3g}")
            R.to_parquet(OUT / f"quiet_reference_E1_{ix}.parquet")

            def contrast(vv, m=None):
                vv = np.asarray(vv, float); m = np.ones(len(vv), bool) if m is None else np.asarray(m, bool)
                j1 = np.where(m & (R.fq == "F1").to_numpy() & np.isfinite(vv))[0]
                j3 = np.where(m & (R.fq == "F3").to_numpy() & np.isfinite(vv))[0]
                if len(j1) < 10 or len(j3) < 10:
                    return {"n": [len(j1), len(j3)]}
                bm = [np.median(vv[rng.choice(j3, len(j3))]) - np.median(vv[rng.choice(j1, len(j1))]) for _ in range(a.B)]
                return {"n": [len(j1), len(j3)], "F1": float(np.median(vv[j1])), "F3": float(np.median(vv[j3])),
                        "F3_minus_F1": [float(np.median(vv[j3]) - np.median(vv[j1]))] + np.quantile(bm, [.025, .975]).tolist()}
            c = R.clean48.to_numpy()
            o = {"params": prm, "thresholds": {"SME_nT": S0, "VBs_mVm": V0}, "n_clean48": contrast(np.zeros(len(R)), c)["n"]}
            # how quiet are the reference days
            for rk in ("Q", "V", "A"):
                o[f"ref{rk}_days"] = {"SME": contrast(R.get(f"ref{rk}_sme", np.nan * np.ones(len(R))), c),
                                      "VBs": contrast(R.get(f"ref{rk}_vbs", np.nan * np.ones(len(R))), c)}
            o["pre_vbs"] = contrast(R.pre_vbs); o["late_vbs_clean"] = contrast(R.late_vbs, c)
            for ck in ("raw", "sub_lin", "sub_Ec0.5", "sub_Ec1.0", "sub_lin_P", "sub_terc"):
                oc = {"late_minus_pre": contrast(R[f"late_{ck}"] - R[f"pre_{ck}"], c)}
                for rk in ("Q", "V", "A"):
                    if f"ref{rk}_{ck}" not in R:
                        continue
                    mk = c & R[f"ref{rk}_{ck}"].notna().to_numpy()
                    oc[f"late_minus_ref{rk}"] = contrast(R[f"late_{ck}"] - R[f"ref{rk}_{ck}"], c)
                    oc[f"pre_minus_ref{rk}"] = contrast(R[f"pre_{ck}"] - R[f"ref{rk}_{ck}"], c)
                    oc[f"late_minus_pre_same_events_ref{rk}"] = contrast(R[f"late_{ck}"] - R[f"pre_{ck}"], mk)
                o[ck] = oc
            # matched-quietness subsets of the 5-lowest-SME reference: reference SME within a common band
            for lo, hi in ((60, 90), (70, 100)):
                m = c & R.refQ_sme.between(lo, hi).to_numpy()
                o[f"refQ_SME_{lo}_{hi}"] = {"late_minus_refQ": contrast(R.late_raw - R.refQ_raw, m),
                                            "late_minus_pre": contrast(R.late_raw - R.pre_raw, m),
                                            "SME": contrast(R.refQ_sme, m), "VBs": contrast(R.refQ_vbs, m)}
            # regression adjustment (mean): late - ref ~ 1 + F3 + (ref SME - 90) + (ref VBs - 0.15), clean F1/F3
            reg = {}
            for rk in ("Q", "V"):
                yv = (R.late_raw - R[f"ref{rk}_raw"]).to_numpy()
                m = c & R.fq.isin(["F1", "F3"]).to_numpy() & np.isfinite(yv) & R[f"ref{rk}_sme"].notna().to_numpy() & R[f"ref{rk}_vbs"].notna().to_numpy()
                yy = yv[m]
                f3 = (R.fq == "F3").to_numpy()[m].astype(float)
                Xs = {"F3_only": np.c_[np.ones(m.sum()), f3],
                      "F3+SME+VBs": np.c_[np.ones(m.sum()), f3, R[f"ref{rk}_sme"].to_numpy()[m] - 90, R[f"ref{rk}_vbs"].to_numpy()[m] - 0.15]}
                for nm, A in Xs.items():
                    co = np.linalg.lstsq(A, yy, rcond=None)[0]
                    bb = np.array([np.linalg.lstsq(A[j], yy[j], rcond=None)[0] for j in (rng.integers(0, len(yy), len(yy)) for _ in range(a.B))])
                    reg[f"ref{rk}_{nm}"] = {"n": int(m.sum()), "F3_coef": [float(co[1])] + np.quantile(bb[:, 1], [.025, .975]).tolist()}
                    if A.shape[1] > 2:
                        reg[f"ref{rk}_{nm}"]["SME_per10nT"] = [float(10 * co[2])] + np.quantile(10 * bb[:, 2], [.025, .975]).tolist()
                        reg[f"ref{rk}_{nm}"]["VBs_per0.1"] = [float(0.1 * co[3])] + np.quantile(0.1 * bb[:, 3], [.025, .975]).tolist()
            o["regression"] = reg
            # E3: 48-72 h after forcing in events clean for 72 h
            c3 = R.clean72.to_numpy()
            o["late48_72"] = {"late3_minus_pre": contrast(R.late3_raw - R.pre_raw, c3), "late3_minus_refQ": contrast(R.late3_raw - R.refQ_raw, c3),
                              "late_minus_pre_same": contrast(R.late_raw - R.pre_raw, c3)}
            E1[ix] = o
            for ck in ("raw", "sub_lin", "sub_Ec0.5", "sub_Ec1.0", "sub_lin_P", "sub_terc"):
                for k, vv in o[ck].items():
                    if "F3_minus_F1" in vv and "same" not in k:
                        say(f"quiet_reference E1 {ix} {ck:10s} {k:22s} n {vv['n']} F1 {vv['F1']:+.2f} F3 {vv['F3']:+.2f} F3−F1 {np.round(vv['F3_minus_F1'], 2).tolist()}")
            for rk in ("Q", "V", "A"):
                s_, v_ = o[f"ref{rk}_days"]["SME"], o[f"ref{rk}_days"]["VBs"]
                if "F1" in s_:
                    say(f"quiet_reference E1 {ix} ref{rk} days: n {s_['n']} SME {s_['F1']:.1f}/{s_['F3']:.1f} VBs {v_['F1']:.3f}/{v_['F3']:.3f}")
            say(f"quiet_reference E1 {ix} regression: {json.dumps(reg)}")
            say(f"quiet_reference E1 {ix} SME bands: " + json.dumps({k: {kk: vv.get('F3_minus_F1') for kk, vv in o[k].items()} for k in o if k.startswith('refQ_SME')}))
            say(f"quiet_reference E1 {ix} 48-72 h: " + json.dumps({k: [vv.get('F1'), vv.get('F3'), vv.get('F3_minus_F1')] for k, vv in o['late48_72'].items()}))
            summ = json.loads(path.read_text()) if path.exists() else {}
            summ.setdefault("E1", {})[ix] = o
            dump(fout, summ)


    if a.part in ("all", "E1b"):
        # strata of reference-day quietness: does the tau ratio and the late rise depend on how quiet the 27 days before are?
        rng = np.random.default_rng(1_300_200)
        E1b = {}
        for ix in ("SMR", "SYM_H"):
            ev, _ = add_f(evc_common(ix))
            R = pd.read_parquet(OUT / f"quiet_reference_E1_{ix}.parquet")
            dmod = data(ev, [ix])
            P, evi = fq_panel(ev, dmod, ix)
            labP = evi.fq.astype(str).to_numpy()
            Rm = R.set_index(ev.event.to_numpy()).loc[P.events]
            sme = Rm.refQ_sme.to_numpy()
            edges = np.nanquantile(sme, [1 / 3, 2 / 3])
            o = {"edges_SME": edges.tolist()}
            strata = {"SME_T1": sme <= edges[0], "SME_T2": (sme > edges[0]) & (sme <= edges[1]), "SME_T3": sme > edges[1],
                      "SME_60_90": (sme >= 60) & (sme <= 90)}
            c = R.clean48.to_numpy()
            for k, m in strata.items():
                m = m & np.isfinite(sme)
                r = stats_contrast(F.subset(P, np.where(m)[0]), labP[m], "F3", a.B, 1_300_300 + len(k))
                mR = R.index.isin(ev.index[ev.event.isin(P.events[m])])
                v = (R.late_raw - R.pre_raw).to_numpy()
                j1 = np.where(mR & c & (R.fq == "F1").to_numpy() & np.isfinite(v))[0]; j3 = np.where(mR & c & (R.fq == "F3").to_numpy() & np.isfinite(v))[0]
                bm = [np.median(v[rng.choice(j3, len(j3))]) - np.median(v[rng.choice(j1, len(j1))]) for _ in range(a.B)]
                r["late_minus_pre"] = {"n": [len(j1), len(j3)], "F1": float(np.median(v[j1])), "F3": float(np.median(v[j3])),
                                       "F3_minus_F1": [float(np.median(v[j3]) - np.median(v[j1]))] + np.quantile(bm, [.025, .975]).tolist()}
                r["SME_median"] = {g: float(np.nanmedian(sme[m & (labP == g)])) for g in ("F1", "F3")}
                o[k] = r
                say(f"quiet_reference E1b {ix} {k}: n {r['n']} τ {fmt(r['F1/F3']['tau'])} | late−pre F3−F1 {np.round(r['late_minus_pre']['F3_minus_F1'], 2).tolist()} n {r['late_minus_pre']['n']} | SME {r['SME_median']}")
            E1b[ix] = o
            summ = json.loads(path.read_text()) if path.exists() else {}
            summ.setdefault("E1b", {})[ix] = o
            dump(fout, summ)

    if a.part in ("all", "E2"):
        rng = np.random.default_rng(1_300_100)
        ev, _ = add_f(evc_common("SMR"))
        d = data(ev, ["SMR"] + list(SECS))
        Ps, lab, common = _sector_panels(ev, d)
        keep = np.r_[np.where(lab == "F1")[0], np.where(lab == "F3")[0]]
        Ps = {s: F.subset(P, keep) for s, P in Ps.items()}
        lab = lab[keep]; i1, i3 = np.where(lab == "F1")[0], np.where(lab == "F3")[0]
        E2 = {"n": [int(len(i1)), int(len(i3))]}
        say(f"quiet_reference E2 events F1/F3 {E2['n']}")
        stats = {f"lag{pk}h": sector_stats(Ps, [_gamma_kernel(float(pk))]) for pk in (3, 6)}
        cons = {"noon_minus_midnight": lambda t, ii: t[:, ii["d0_SMR12"]] - t[:, ii["d0_SMR00"]],
                "dusk_minus_dawn": lambda t, ii: t[:, ii["d0_SMR18"]] - t[:, ii["d0_SMR06"]],
                "noon_dusk_minus_midnight_dawn": lambda t, ii: (t[:, ii["d0_SMR12"]] + t[:, ii["d0_SMR18"]] - t[:, ii["d0_SMR00"]] - t[:, ii["d0_SMR06"]]) / 2,
                "noon_midnight_minus_dawn_dusk": lambda t, ii: (t[:, ii["d0_SMR12"]] + t[:, ii["d0_SMR00"]] - t[:, ii["d0_SMR06"]] - t[:, ii["d0_SMR18"]]) / 2}
        pts = {m: {"F1": fit_gen(*st[:3], i1), "F3": fit_gen(*st[:3], i3)} for m, st in stats.items()}
        draws = {m: {"F1": [], "F3": [], "ratio": []} for m in stats}
        for b in range(a.B):
            s1, s3 = rng.choice(i1, len(i1)), rng.choice(i3, len(i3))
            for m, (G, h, tt, names) in stats.items():
                q1, q3 = fit_gen(G, h, tt, s1), fit_gen(G, h, tt, s3)
                draws[m]["F1"].append(q1["theta"]); draws[m]["F3"].append(q3["theta"]); draws[m]["ratio"].append(q1["tau"] / q3["tau"])
            if (b + 1) % 50 == 0:
                say(f"quiet_reference E2 boot {b + 1}/{a.B}")
        for m, (G, h, tt, names) in stats.items():
            ii = {nm: i for i, nm in enumerate(names)}
            A1, A3 = np.array(draws[m]["F1"]), np.array(draws[m]["F3"])
            p1, p3 = pts[m]["F1"]["theta"][None, :], pts[m]["F3"]["theta"][None, :]
            r = {"tau_ratio": [pts[m]["F1"]["tau"] / pts[m]["F3"]["tau"]] + np.quantile(draws[m]["ratio"], [.025, .975]).tolist(),
                 "d": {nm: {"F1": [float(p1[0, i])] + np.quantile(A1[:, i], [.025, .975]).tolist(),
                            "F3": [float(p3[0, i])] + np.quantile(A3[:, i], [.025, .975]).tolist(),
                            "F3_minus_F1": [float(p3[0, i] - p1[0, i])] + np.quantile(A3[:, i] - A1[:, i], [.025, .975]).tolist()}
                       for nm, i in ii.items() if nm.startswith("d0_")},
                 "contrasts": {}}
            for cn, fn in cons.items():
                c1, c3 = fn(A1, ii), fn(A3, ii)
                r["contrasts"][cn] = {"F1": [float(fn(p1, ii)[0])] + np.quantile(c1, [.025, .975]).tolist(),
                                      "F3": [float(fn(p3, ii)[0])] + np.quantile(c3, [.025, .975]).tolist(),
                                      "F3_minus_F1": [float(fn(p3, ii)[0] - fn(p1, ii)[0])] + np.quantile(c3 - c1, [.025, .975]).tolist()}
                say(f"quiet_reference E2 {m} {cn}: " + " | ".join(f"{k} {np.round(v_, 2).tolist()}" for k, v_ in r["contrasts"][cn].items()))
            E2[m] = r
        summ = json.loads(path.read_text()) if path.exists() else {}
        summ["E2"] = E2
        dump(fout, summ)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=sorted(n[4:] for n in list(globals()) if n.startswith("cmd_")))
    ap.add_argument("--B", type=int, default=1000, help="bootstrap replicates")
    ap.add_argument("--R", type=int, default=200, help="synthetic realizations")
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--index", default="SMR", help="SMR, SYM_H or Dst")
    ap.add_argument("--frac", type=float, default=1.0, help="random fraction of the events (quick tests)")
    ap.add_argument("--part", default="all", choices=["all", "T1", "T2", "E1", "E1b", "E2"],
                    help="part of joint_sectors (T1, T2) or quiet_reference (E1, E1b, E2)")
    a = ap.parse_args()
    WORKERS = A.WORKERS = a.workers
    EV.FRAC = a.frac
    OUT.mkdir(parents=True, exist_ok=True)
    say(f"\n===== {time.strftime('%Y-%m-%d %H:%M')} {a.cmd} B={a.B} R={a.R} index={a.index}")
    t0 = time.time()
    globals()[f"cmd_{a.cmd}"](a)
    say(f"done {a.cmd} ({(time.time() - t0) / 60:.1f} min)")
