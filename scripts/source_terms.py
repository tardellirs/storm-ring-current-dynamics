"""Does continued weak driving produce the activity dependence of the recovery time, and what memory do the
fitted ratios require? Controls on the post-forcing solar wind, alternative injection terms, a loss rate
linear in the driving, and noise-free emulations on the observed events.

Usage: uv run python scripts/source_terms.py CMD [options]

Subcommands (each writes results/source_terms/parts/<index>_<part>.json; `merge` assembles them):
  post_forcing     part A1: mean speed, pressure and VBs 10-48 h after the end of forcing and inside the
                   post-forcing part of the fit window, as strata (thirds and speed x pressure cells), inverse
                   probability weights, 1:1 matching and per-event regression of log tau; late level (24-48 h
                   after forcing minus the pre-event level) adjusted for the same covariates
  injection_terms  part A2: additional injection terms that share the decay time of the VBs term (viscous
                   (V/400)^2 and sqrt(N/5)(V/400)^2, northward V*B_N, a constant source in the recovery,
                   separate efficiencies during forcing and recovery, a term proportional to SML) and fits to
                   the post-forcing interval alone
  loss_rate        part A3: decay rate linear in VBs (O'Brien-McPherron form) by F10.7 tercile (SMR)
  emulation        part C: noise-free synthetic indices on the SMR events, windows and driving with a slow
                   component and a pre-event depression, fitted as the data (full window and post-forcing)
  merge            results/source_terms/source_terms.json from the parts
  emulation_night  the emulation with the night-side main recovery time (tau_m = 10.1 h) and a fit window
                   ending 10 h after the end of forcing -> results/source_terms/emulation_night_side.json
Options: --index SMR|SYM_H|Dst|all (default all) --B N (default 500)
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
from rc.analysis import (TAUS, add_f, data, dump, fq_panel, late_level, logit, ols_boot,  # noqa: E402
                         per_event_log_tau, say)
from rc.data import RESULTS  # noqa: E402
from rc.events import evc_common  # noqa: E402
from rc.inference import decide  # noqa: E402

OUT = RESULTS / "source_terms"
A.OUT = OUT
PARTS = {"post_forcing": "A1", "injection_terms": "A2", "loss_rate": "A3", "emulation": "C"}

# Observed SMR values the emulation is compared with (Table 1, fits to the post-forcing interval and the late rise
# of Table S5); they label the output and select the configurations printed to the log, and enter no fit.
OBSERVED = {"ratio_full": 0.77, "ratio_post_only": 0.72, "tau_F1": 7.14, "tau_F3": 9.28,
            "late_minus_pre_F1_F3_nT": [2.0, 5.8]}


# ------------------------------------------------------------------ helpers
def _aligned(evi, s, P, max_gap=12, fill=0.0):
    """(E, L) array of the 5-min series s aligned with panel P (same rows and columns as estimator.prepare),
    interpolated over gaps <= 1 h, remaining gaps filled, and the matching time stamps."""
    E, L = P.Y.shape
    out = np.zeros((E, L)); tim = np.zeros((E, L), "datetime64[ns]")
    for i, (ws, we) in enumerate(zip(evi.w_start, evi.w_end)):
        w = s.loc[ws:we]
        x = w.interpolate(limit=max_gap, limit_area="inside").fillna(fill).to_numpy(float)
        n = int(P.n[i])
        out[i, :n] = x[len(x) - n:]
        tim[i, :n] = w.index.values[len(x) - n:]
    return out, tim


def event_stats_m(P, Qs, taus=TAUS, u_fix=None):
    """Burton with several injection terms Qs ((E, L) arrays, same decay time) plus the pressure term, rest
    level u_e free per event (u_fix=None) or fixed. Columns of G: the terms in the order of Qs, then pressure."""
    from scipy.signal import lfilter
    E, L = P.Y.shape
    M = P.M.astype(float); Y = np.where(P.M, P.Y, 0.0); Y0 = P.Y[:, 0]
    D = np.where(P.M, P.S - P.S[:, :1], 0.0)
    K = len(Qs) + 1
    G = np.zeros((E, len(taus), K, K)); h = np.zeros((E, len(taus), K)); tt = np.zeros((E, len(taus)))
    for j, tau in enumerate(taus):
        f = 1 - F.DT_H / tau
        ek = f ** np.arange(L)
        X = np.stack([lfilter([0.0, F.DT_H], [1.0, -f], np.nan_to_num(q), axis=1) * M for q in Qs] + [D], -1)
        r = (Y - Y0[:, None] * ek[None, :]) * M
        if u_fix is not None:
            r = r - u_fix[:, None] * (1 - ek)[None, :] * M
        else:
            z = (1 - ek)[None, :] * M
            zz = (z * z).sum(1) + 1e-9
            r = r - z * ((z * r).sum(1) / zz)[:, None]
            X = X - z[..., None] * (np.einsum("el,elk->ek", z, X) / zz[:, None])[:, None, :]
        G[:, j] = np.einsum("ela,elb->eab", X, X)
        h[:, j] = np.einsum("ela,el->ea", X, r)
        tt[:, j] = np.einsum("el,el->e", r, r)
    return G, h, tt


def fit_m(G, h, tt, idx, w=None):
    """Global coefficients and tau (grid + parabolic refinement of log tau) for events idx (weights w)."""
    if w is None:
        Gs, hs, ts = G[idx].sum(0), h[idx].sum(0), tt[idx].sum(0)
    else:
        Gs = np.einsum("e,etab->tab", w, G[idx]); hs = np.einsum("e,eta->ta", w, h[idx]); ts = np.einsum("e,et->t", w, tt[idx])
    K = Gs.shape[-1]
    th = np.linalg.solve(Gs + 1e-9 * np.eye(K), hs[..., None])[..., 0]
    sse = ts - np.einsum("ta,ta->t", hs, th)
    j = int(np.clip(np.argmin(sse), 1, len(TAUS) - 2))
    x = np.log(TAUS[j - 1:j + 2]); y = sse[j - 1:j + 2]
    den = (y[0] - 2 * y[1] + y[2])
    lt = x[1] + (0.5 * (x[1] - x[0]) * (y[0] - y[2]) / den if den > 0 else 0.0)
    return {"tau": float(np.exp(lt)), "coef": th[j].tolist(), "sse": float(sse[j]), "edge": bool(np.argmin(sse) in (0, len(TAUS) - 1))}


def _q(x):
    """[point, 2.5th, 97.5th percentile] from an array whose first element is the point estimate."""
    x = np.asarray(x, float)
    return [float(x[0])] + np.nanquantile(x[1:], [.025, .975]).tolist()


def contrast_m(G, h, tt, lab, B, seed, names, g1="F1", g3="F3"):
    """tau ratio g1/g3, ratio of the first injection coefficient and every coefficient per group; event bootstrap
    within group. Returns [point, lo, hi] (and a verdict for the tau ratio)."""
    i1, i3 = np.where(lab == g1)[0], np.where(lab == g3)[0]
    rng = np.random.default_rng(seed)
    rows = []
    for b in range(B + 1):
        s1 = i1 if b == 0 else rng.choice(i1, len(i1)); s3 = i3 if b == 0 else rng.choice(i3, len(i3))
        rows.append((fit_m(G, h, tt, s1), fit_m(G, h, tt, s3)))
    tr = np.array([p["tau"] / q["tau"] for p, q in rows])
    ar = np.array([p["coef"][0] / q["coef"][0] for p, q in rows])
    out = {"n": [int(len(i1)), int(len(i3))], "tau_ratio": _q(tr), "tau_ratio_verdict": decide(tr[1:])["verdict"],
           "alpha_ratio": _q(ar), "gain_ratio": _q(tr * ar),
           "tau_h": {g1: rows[0][0]["tau"], g3: rows[0][1]["tau"]}, "edge": [rows[0][0]["edge"], rows[0][1]["edge"]],
           "sse": rows[0][0]["sse"] + rows[0][1]["sse"]}
    for k, nm in enumerate(names):
        out[f"coef_{nm}"] = {g1: _q([p["coef"][k] for p, _ in rows]), g3: _q([q["coef"][k] for _, q in rows])}
    return out


def _mean_win(s, t0s, t1s, minfrac=0.5):
    """Mean of s over [t0, t1] for each event, NaN below minfrac coverage."""
    out = np.full(len(t0s), np.nan)
    for i, (a_, b_) in enumerate(zip(t0s, t1s)):
        if b_ <= a_:
            continue
        x = s.loc[a_:b_]
        n = max(int((b_ - a_) / pd.Timedelta("5min")), 1)
        if x.count() >= minfrac * n:
            out[i] = x.mean()
    return out


def _ipw_ratio(G, h, tt, lab, X, B, seed):
    """F1/F3 tau ratio with inverse-propensity weights on covariates X, re-estimated in every draw (trim 0.05-0.95)."""
    ok = np.all(np.isfinite(X), 1) & np.isin(lab, ["F1", "F3"])
    idx = np.where(ok)[0]
    Z = (X[idx] - X[idx].mean(0)) / np.where(X[idx].std(0) > 0, X[idx].std(0), 1)
    t1 = (lab[idx] == "F1").astype(float)
    rng = np.random.default_rng(seed)
    a1, a3 = np.where(t1 == 1)[0], np.where(t1 == 0)[0]
    tr, ar, smd = [], [], None
    for b in range(B + 1):
        rows = np.r_[a1, a3] if b == 0 else np.r_[rng.choice(a1, len(a1)), rng.choice(a3, len(a3))]
        ps = logit(Z[rows], t1[rows])
        keep = (ps > 0.05) & (ps < 0.95)
        rr, pp = rows[keep], ps[keep]
        w = np.where(t1[rr] == 1, 1 / pp, 1 / (1 - pp))
        m1, m3 = t1[rr] == 1, t1[rr] == 0
        p1, p3 = fit_m(G, h, tt, idx[rr[m1]], w[m1]), fit_m(G, h, tt, idx[rr[m3]], w[m3])
        tr.append(p1["tau"] / p3["tau"]); ar.append(p1["coef"][0] / p3["coef"][0])
        if b == 0:
            smd = ((Z[rr[m1]] * w[m1, None]).sum(0) / w[m1].sum() - (Z[rr[m3]] * w[m3, None]).sum(0) / w[m3].sum())
            smd_raw = Z[t1 == 1].mean(0) - Z[t1 == 0].mean(0)
            n_ = [int(m1.sum()), int(m3.sum())]
    tr, ar = np.array(tr), np.array(ar)
    return {"n": n_, "smd_raw": np.round(smd_raw, 3).tolist(), "smd_weighted": np.round(smd, 3).tolist(),
            "tau_ratio": _q(tr), "verdict": decide(tr[1:])["verdict"], "alpha_ratio": _q(ar)}


def _strata_ratio(G, h, tt, lab, s, B, seed, nb=3, edges=None):
    """F1/F3 tau ratio inside quantile strata of s (edges over F1 + F3 events) and the inverse-variance pooled log ratio."""
    ok = np.isfinite(s) & np.isin(lab, ["F1", "F3"])
    if edges is None:
        edges = np.nanquantile(s[ok], np.linspace(0, 1, nb + 1)); edges[0], edges[-1] = -np.inf, np.inf
    st = np.digitize(s, edges[1:-1])
    rng = np.random.default_rng(seed)
    per, D_ = {}, []
    for k in range(nb):
        i1 = np.where(ok & (st == k) & (lab == "F1"))[0]; i3 = np.where(ok & (st == k) & (lab == "F3"))[0]
        if min(len(i1), len(i3)) < 15:
            continue
        lr = [np.log(fit_m(G, h, tt, i1)["tau"] / fit_m(G, h, tt, i3)["tau"])]
        for _ in range(B):
            lr.append(np.log(fit_m(G, h, tt, rng.choice(i1, len(i1)))["tau"] / fit_m(G, h, tt, rng.choice(i3, len(i3)))["tau"]))
        lr = np.array(lr)
        per[f"S{k + 1}"] = {"n": [int(len(i1)), int(len(i3))], "tau_ratio": _q(np.exp(lr)),
                            "s_median": [float(np.median(s[i1])), float(np.median(s[i3]))]}
        D_.append(lr)
    if not D_:
        return {"strata": per}
    D_ = np.array(D_)                       # (strata, B + 1)
    w = 1 / np.var(D_[:, 1:], 1)
    pooled = np.exp((D_ * w[:, None]).sum(0) / w.sum())
    return {"edges": [float(x) for x in edges[1:-1]], "strata": per, "pooled": _q(pooled),
            "pooled_verdict": decide(pooled[1:])["verdict"]}


def _match_ratio(G, h, tt, lab, X, B, seed, caliper=0.5):
    """1:1 nearest-neighbour matching (with replacement) of each F1 event to an F3 event on standardized X;
    caliper on the Euclidean distance (SD units). tau ratio F1/matched F3; bootstrap over F1 events."""
    ok = np.all(np.isfinite(X), 1)
    i1 = np.where(ok & (lab == "F1"))[0]; i3 = np.where(ok & (lab == "F3"))[0]
    sd = X[np.r_[i1, i3]].std(0)
    Z = X / np.where(sd > 0, sd, 1)
    dist = np.sqrt(((Z[i1][:, None, :] - Z[i3][None, :, :]) ** 2).sum(-1))
    nn = dist.argmin(1); dmin = dist[np.arange(len(i1)), nn]
    keep = dmin <= caliper
    a1, a3 = i1[keep], i3[nn[keep]]
    rng = np.random.default_rng(seed)
    tr = []
    for b in range(B + 1):
        k = np.arange(len(a1)) if b == 0 else rng.integers(0, len(a1), len(a1))
        tr.append(fit_m(G, h, tt, a1[k])["tau"] / fit_m(G, h, tt, a3[k])["tau"])
    tr = np.array(tr)
    smd = (Z[a1].mean(0) - Z[a3].mean(0)).tolist()
    return {"n_F1_matched": int(len(a1)), "n_F1": int(len(i1)), "n_F3_distinct": int(len(np.unique(a3))),
            "smd_after": np.round(smd, 3).tolist(), "smd_before": np.round(Z[i1].mean(0) - Z[i3].mean(0), 3).tolist(),
            "tau_ratio": _q(tr), "verdict": decide(tr[1:])["verdict"]}


def _late_ctrl(y, lab, Xd, B, seed):
    """Late level F3 - F1: raw mean and median differences; OLS-adjusted for the covariates Xd; IPW-weighted mean."""
    ok = np.isfinite(y) & np.isin(lab, ["F1", "F3"])
    out = {}
    i1, i3 = np.where(ok & (lab == "F1"))[0], np.where(ok & (lab == "F3"))[0]
    rng = np.random.default_rng(seed)
    md = [np.median(y[i3]) - np.median(y[i1])] + [np.median(y[rng.choice(i3, len(i3))]) - np.median(y[rng.choice(i1, len(i1))]) for _ in range(B)]
    mn = [np.mean(y[i3]) - np.mean(y[i1])] + [np.mean(y[rng.choice(i3, len(i3))]) - np.mean(y[rng.choice(i1, len(i1))]) for _ in range(B)]
    out["n"] = [int(len(i1)), int(len(i3))]
    out["raw_median_diff"] = _q(md); out["raw_mean_diff"] = _q(mn)
    X = Xd.to_numpy(float)
    okc = ok & np.all(np.isfinite(X), 1)
    jj = np.where(okc)[0]
    out["n_cov"] = [int((lab[jj] == "F1").sum()), int((lab[jj] == "F3").sum())]
    Am = np.column_stack([np.ones(len(jj)), (lab[jj] == "F3").astype(float), X[jj]])
    yy = y[jj]
    cf = [np.linalg.lstsq(Am, yy, rcond=None)[0][1]]
    cr = [np.linalg.lstsq(Am[:, :2], yy, rcond=None)[0][1]]
    for _ in range(B):
        k = rng.integers(0, len(jj), len(jj))
        cf.append(np.linalg.lstsq(Am[k], yy[k], rcond=None)[0][1]); cr.append(np.linalg.lstsq(Am[k, :2], yy[k], rcond=None)[0][1])
    out["ols_F3_same_events_nocov"] = _q(cr); out["ols_F3_adjusted"] = _q(cf)
    Z = (X[jj] - X[jj].mean(0)) / np.where(X[jj].std(0) > 0, X[jj].std(0), 1)
    t3 = (lab[jj] == "F3").astype(float)

    def ipw(rows):
        ps = logit(Z[rows], t3[rows]); keep = (ps > 0.05) & (ps < 0.95)
        rr, pp = rows[keep], ps[keep]
        w = np.where(t3[rr] == 1, 1 / pp, 1 / (1 - pp))
        m3, m1 = t3[rr] == 1, t3[rr] == 0
        return np.average(yy[rr[m3]], weights=w[m3]) - np.average(yy[rr[m1]], weights=w[m1])
    a3, a1 = np.where(t3 == 1)[0], np.where(t3 == 0)[0]
    iw = [ipw(np.r_[a1, a3])] + [ipw(np.r_[rng.choice(a1, len(a1)), rng.choice(a3, len(a3))]) for _ in range(B)]
    out["ipw_mean_diff"] = _q(iw)
    return out


def _setup(ix):
    ev, _ = add_f(evc_common(ix))
    d = data(ev, [ix, "V", "P", "N", "Bz", "SML"])
    P, evi = fq_panel(ev, d, ix)
    lab = evi.fq.astype(str).to_numpy()
    return ev, d, P, evi, lab


# ------------------------------------------------------------------ A1: post-forcing solar wind
def part_post_forcing(ix, ev, d, P, evi, lab, B):
    A1 = {}
    G, h, tt = event_stats_m(P, [P.Q[0]])
    A1["base"] = contrast_m(G, h, tt, lab, B, 15_000, ["VBs", "b"])
    say(f"{ix} post_forcing base: tau ratio {A1['base']['tau_ratio']}")
    fe, we = evi.f_end, evi.w_end
    cov = {}
    for nm, col in (("V", "V"), ("P", "P"), ("VBs", "VBs"), ("N", "N")):
        cov[f"{nm}_10_48"] = _mean_win(d[col], fe + pd.Timedelta("10h"), fe + pd.Timedelta("48h"))
        cov[f"{nm}_win"] = _mean_win(d[col], fe, we)
        cov[f"{nm}_24_48"] = _mean_win(d[col], fe + pd.Timedelta("24h"), fe + pd.Timedelta("48h"))
    cov = pd.DataFrame(cov)
    cov.index = evi.index
    A1["cov_medians"] = {g: cov[lab == g].median().round(3).to_dict() for g in ("F1", "F2", "F3")}
    say(f"{ix} post_forcing covariate medians: {A1['cov_medians']}")
    sets = {"post10_48": ["V_10_48", "P_10_48", "VBs_10_48"], "postwin": ["V_win", "P_win", "VBs_win"]}

    def Xof(cols):
        X = cov[cols].to_numpy(float).copy()
        for k, c in enumerate(cols):
            if c.startswith(("V_", "P_", "N_")):
                X[:, k] = np.log(X[:, k])
        return X
    for sname, cols in sets.items():
        X = Xof(cols)
        okx = np.all(np.isfinite(X), 1)
        sub = np.where(okx)[0]
        A1[f"{sname}_same_events"] = contrast_m(G[sub], h[sub], tt[sub], lab[sub], B, 15_001, ["VBs", "b"])
        say(f"{ix} {sname} same events: tau ratio {A1[f'{sname}_same_events']['tau_ratio']} n {A1[f'{sname}_same_events']['n']}")
        for k, c in enumerate(cols):
            A1[f"{sname}_strata_{c}"] = _strata_ratio(G, h, tt, lab, X[:, k], B, 15_010 + k)
            say(f"{ix} strata {c}: pooled {A1[f'{sname}_strata_{c}'].get('pooled')}")
        # speed x pressure (3 x 3 cells)
        vt = np.digitize(X[:, 0], np.nanquantile(X[okx, 0], [1 / 3, 2 / 3]))
        pt = np.digitize(X[:, 1], np.nanquantile(X[okx, 1], [1 / 3, 2 / 3]))
        cell = np.where(okx, vt * 3 + pt, -1).astype(float); cell[~okx] = np.nan
        A1[f"{sname}_strata_VxP"] = _strata_ratio(G, h, tt, lab, cell, B, 15_020, nb=9,
                                                  edges=np.r_[-np.inf, np.arange(0.5, 8.5), np.inf])
        say(f"{ix} strata VxP: pooled {A1[f'{sname}_strata_VxP'].get('pooled')}")
        A1[f"{sname}_ipw"] = _ipw_ratio(G, h, tt, lab, X, B, 15_030)
        say(f"{ix} {sname} IPW: {A1[f'{sname}_ipw']}")
        A1[f"{sname}_match"] = _match_ratio(G, h, tt, lab, X, B, 15_040)
        say(f"{ix} {sname} match: {A1[f'{sname}_match']}")
    # weights on the post-forcing wind plus the forcing, gap, prior-level and driving covariates
    gap = np.log1p(np.minimum(evi.prev_gap_h.fillna(500).to_numpy(), 500))
    vf = _mean_win(d["V"], evi.f_start, evi.f_end); pf = _mean_win(d["P"], evi.f_start, evi.f_end)
    p72 = np.array([d.loc[x - pd.Timedelta("72h"):x - pd.Timedelta("1h"), ix].mean() for x in evi.f_start])
    Xall = np.column_stack([Xof(sets["post10_48"]), Xof(sets["postwin"]), np.log(vf), np.log(pf), gap, p72,
                            np.log(evi.vbs_max.to_numpy()), np.log(evi.vbs_int.to_numpy())])
    A1["ipw_post_plus_forcing"] = _ipw_ratio(G, h, tt, lab, Xall, B, 15_050)
    say(f"{ix} IPW post + forcing: {A1['ipw_post_plus_forcing']}")
    # per-event regression of log tau
    lt = per_event_log_tau(G, h, tt)
    m = np.isin(lab, ["F1", "F3"])
    regs = {}
    base_cols = {"F1": (lab == "F1").astype(float), "log_vbs_max": np.log(evi.vbs_max.to_numpy()),
                 "log_vbs_int": np.log(evi.vbs_int.to_numpy())}
    ext = {"lV": np.log(cov.V_10_48.to_numpy()), "lP": np.log(cov.P_10_48.to_numpy()), "VBs10": cov.VBs_10_48.to_numpy(),
           "lVw": np.log(cov.V_win.to_numpy()), "lPw": np.log(cov.P_win.to_numpy()), "VBsw": cov.VBs_win.to_numpy()}
    for spec, extra in (("none", []), ("forcing", ["log_vbs_max", "log_vbs_int"]),
                        ("post10_48", ["log_vbs_max", "log_vbs_int", "lV", "lP", "VBs10"]),
                        ("postwin", ["log_vbs_max", "log_vbs_int", "lVw", "lPw", "VBsw"]),
                        ("both", ["log_vbs_max", "log_vbs_int", "lV", "lP", "VBs10", "lVw", "lPw", "VBsw"])):
        cols_ = {"F1": base_cols["F1"], **{k: base_cols[k] for k in extra if k in base_cols}}
        for k in extra:
            if k in ext:
                cols_[k] = ext[k]
        Xd = pd.DataFrame(cols_)[m]
        r, _, _ = ols_boot(lt[m], Xd, B, 15_060)
        regs[spec] = {"n": r["n"], "tau_ratio_F1_F3": [float(np.exp(x)) for x in r["F1"]],
                      **{k: v for k, v in r.items() if k not in ("n", "F1")}}
        say(f"{ix} per-event log tau ({spec}): n {r['n']} ratio {regs[spec]['tau_ratio_F1_F3']}")
    A1["per_event_regression"] = regs
    # late level (24-48 h after forcing minus pre-event level), events free of forcing for 48 h
    late, _ = late_level(evi, d, ix)
    Lc = {}
    for spec, cols in (("V_P_VBs_24_48", ["V_24_48", "P_24_48", "VBs_24_48"]),
                       ("V_P_VBs_10_48", ["V_10_48", "P_10_48", "VBs_10_48"]),
                       ("V_P_VBs_N_10_48", ["V_10_48", "P_10_48", "VBs_10_48", "N_10_48"])):
        Xd = pd.DataFrame(Xof(cols), columns=cols)
        Lc[spec] = _late_ctrl(late, lab, Xd, B, 15_070)
        say(f"{ix} late level ({spec}): {Lc[spec]}")
    A1["late_minus_pre"] = Lc
    return A1


# ------------------------------------------------------------------ A2: injection terms
def part_injection_terms(ix, ev, d, P, evi, lab, B):
    A2 = {}
    V, _ = _aligned(evi, d["V"], P)
    N, _ = _aligned(evi, d["N"], P)
    Bz, _ = _aligned(evi, d["Bz"], P)
    SML, _ = _aligned(evi, d["SML"], P)
    _, tim = _aligned(evi, d[ix], P)
    rec = (tim > evi.f_end.to_numpy()[:, None]).astype(float) * (np.arange(P.Y.shape[1])[None, :] < P.n[:, None])
    Q = P.Q[0]
    visc = (V / 400.0) ** 2 * (V > 0)
    terms = {
        "base": ([Q], ["VBs"]),
        "split_forcing_recovery": ([Q * (1 - rec), Q * rec], ["VBs_forcing", "VBs_recovery"]),
        "viscous_V2": ([Q, visc], ["VBs", "V2"]),
        "viscous_N05V2": ([Q, np.sqrt(np.clip(N, 0, None) / 5.0) * visc], ["VBs", "N05V2"]),
        "northward_VBn": ([Q, V * np.clip(Bz, 0, None) * 1e-3], ["VBs", "VBn"]),
        "recovery_constant": ([Q, rec], ["VBs", "const_rec"]),
        "recovery_viscous_V2": ([Q, rec * visc], ["VBs", "V2_rec"]),
        "split_plus_recovery_V2": ([Q * (1 - rec), Q * rec, rec * visc], ["VBs_forcing", "VBs_recovery", "V2_rec"]),
        "SML_channel": ([Q, -SML / 1000.0], ["VBs", "SML"]),
    }
    keys = list(terms) if ix == "SMR" else ["base", "split_forcing_recovery", "viscous_V2", "recovery_viscous_V2",
                                            "split_plus_recovery_V2", "northward_VBn"]
    for k in keys:
        Qs, nm = terms[k]
        G, h, tt = event_stats_m(P, Qs)
        A2[k] = contrast_m(G, h, tt, lab, B, 15_100 + len(k), nm + ["b"])
        x = A2[k]
        say(f"{ix} injection {k}: tau ratio {x['tau_ratio']} ({x['tau_ratio_verdict']}) tau_h {x['tau_h']} | "
            + " ".join(f"{c}: {x['coef_' + c]['F1'][0]:.3g}/{x['coef_' + c]['F3'][0]:.3g}" for c in nm))
    # fits to the post-forcing interval alone (simulation starts at the end of forcing), without and with the viscous term
    Pp = F.prepare(ev, d, ix, ["VBs"], 0, group_col="fq", start_col="f_end")
    ep = ev.set_index("event").loc[Pp.events]
    lp = ep.fq.astype(str).to_numpy()
    Vp, _ = _aligned(ep, d["V"], Pp)
    vp = (Vp / 400.0) ** 2 * (Vp > 0)
    for k, (Qs, nm) in (("post_only_base", ([Pp.Q[0]], ["VBs"])), ("post_only_viscous_V2", ([Pp.Q[0], vp], ["VBs", "V2"]))):
        G, h, tt = event_stats_m(Pp, Qs)
        A2[k] = contrast_m(G, h, tt, lp, B, 15_200 + len(k), nm + ["b"])
        say(f"{ix} injection {k}: tau ratio {A2[k]['tau_ratio']} tau_h {A2[k]['tau_h']}")
    return A2


# ------------------------------------------------------------------ A3: loss rate linear in the driving
def part_loss_rate(ix, ev, d, P, evi, lab, B):
    rng = np.random.default_rng(15_300)
    res = {}
    for g in ("F1", "F3"):
        idx = np.where(lab == g)[0]
        Pg = F.subset(P, idx); Pg = replace(Pg, g=np.zeros(len(idx), int), groups=["all"])
        th, _ = F._obm_vp_group(Pg)
        draws = [th]
        for _ in range(B):
            Pb = F.subset(Pg, rng.choice(len(idx), len(idx)))
            draws.append(F._obm_vp_group(Pb, np.array([th["log_a0"], th["a1"]]))[0])
        res[g] = pd.DataFrame(draws)
    t0 = np.exp(-res["F1"].log_a0.to_numpy()) / np.exp(-res["F3"].log_a0.to_numpy())
    out = {"tau0_ratio": _q(t0), "tau0_h": {g: float(np.exp(-res[g].log_a0.iloc[0])) for g in res},
           "a1": {g: _q(res[g].a1.to_numpy()) for g in res}, "alpha_ratio": _q(res["F1"].alpha_VBs.to_numpy() / res["F3"].alpha_VBs.to_numpy())}
    # effective tau at the median VBs of the recovery (0.2 mV/m) and at 1 mV/m
    for vb in (0.2, 1.0):
        te = (1 / (np.exp(res["F1"].log_a0.to_numpy()) + res["F1"].a1.to_numpy() * vb)) / (1 / (np.exp(res["F3"].log_a0.to_numpy()) + res["F3"].a1.to_numpy() * vb))
        out[f"tau_eff_ratio_VBs{vb}"] = _q(te)
    say(f"{ix} loss rate linear in VBs: {out}")
    return {"obm": out}


# ------------------------------------------------------------------ C: emulation
def emulation(P, evi, d, lab, alpha=-3.2, tau_m=(7.1, 9.3), tau_m_null=(7.1, 9.3), tau_m_both=(7.1,),
              designs=("full_window", "post_forcing_only")):
    """Noise-free emulation on the real event panels (events, windows and forcing), fitted with the free-level
    Burton model with the same pressure regressor. Synthetic index (nT), relative to the pre-event level:
        Y = alpha [(1 - r) conv(Q, tau_m) + r conv(Q, tau_r)] + A_p (1 - exp(-t / tau_p))
    (i)   event remnant: a share r of the injection goes into a component with lifetime tau_r (per tercile);
    (ii)  pre-existing remnant: a pre-event depression A_p relaxes with tau_p (per tercile); 1e6 h = frozen;
    (iii) share contrast: r differs between terciles at a common tau_r;
    (iv)  (ii) + (iii) combined.
    Designs: 'full_window' (as the main fit), 'post_forcing_only' (fit starts at the end of forcing) and 'first10h'
    (full window with the mask of P, which the caller cuts 10 h after forcing). tau_m: main times of (i)-(iii);
    tau_m_null: of the same-dynamics row; tau_m_both: of (iv). Group sums only (point fits). Late level: median
    24-48 h after the end of forcing (events free of forcing for 48 h)."""
    from scipy.signal import lfilter
    E, L = P.Y.shape
    Q = P.Q[0]
    extra = [x for x in dict.fromkeys(tau_m + tau_m_null + tau_m_both) if x not in (7.1, 9.3)]
    TB = [7.1, 9.3] + extra + [4.0, 6.0, 12.0, 18.0, 24.0, 36.0, 48.0, 72.0, 120.0, 240.0, 1e6]
    TP = [6.0, 12.0, 18.0, 24.0, 36.0, 48.0, 72.0, 120.0, 240.0, 1e6]
    t = np.arange(L) * F.DT_H
    Mfull = (np.arange(L)[None, :] < P.n[:, None]).astype(float)
    bases = [alpha * lfilter([0.0, F.DT_H], [1.0, -(1 - F.DT_H / tb)], Q, axis=1) * Mfull for tb in TB]
    bases += [(1 - np.exp(-t / tp))[None, :] * Mfull for tp in TP]
    names = [("inj", x) for x in TB] + [("pre", x) for x in TP]
    nb = len(names)
    grp = {g: np.where(lab == g)[0] for g in ("F1", "F3")}
    nfull = np.array([len(d.loc[ws:we]) for ws, we in zip(evi.w_start, evi.w_end)])
    kend = np.round(((evi.f_end - evi.w_start) / pd.Timedelta("5min")).to_numpy()).astype(int) - (nfull - P.n)
    kend = np.clip(kend, 0, P.n - 1)
    clean = ((evi.w_end - evi.f_end) >= pd.Timedelta("48h")).to_numpy()
    late_b = np.full((E, nb), np.nan)
    for i in np.where(clean)[0]:
        k0, k1 = kend[i] + 288, kend[i] + 576
        if k1 <= P.n[i]:
            late_b[i] = [np.median(b[i, k0:k1]) for b in bases]

    def group_sums(start):
        """Per-group sufficient statistics of the projected regressors (C, D) and bases, fit starting at index start."""
        out = {}
        for g, idx in grp.items():
            n2 = P.n[idx] - start[idx]
            L2 = int(n2.max())

            def cut(A_):
                B_ = np.zeros((len(idx), L2))
                for m, (i, s0) in enumerate(zip(idx, start[idx])):
                    B_[m, :n2[m]] = A_[i, s0:P.n[i]]
                return B_
            M2 = cut(P.M.astype(float)) > 0
            Q2 = cut(Q); S2 = cut(np.nan_to_num(P.S))
            D2 = np.where(M2, S2 - S2[:, :1], 0.0)
            Bs = [cut(b) for b in bases]
            Mf = M2.astype(float)
            Gs = np.zeros((len(TAUS), 2, 2)); Hs = np.zeros((len(TAUS), 2, nb)); Ts = np.zeros((len(TAUS), nb, nb))
            for j, tau in enumerate(TAUS):
                f = 1 - F.DT_H / tau
                ek = f ** np.arange(L2)
                C = lfilter([0.0, F.DT_H], [1.0, -f], Q2, axis=1) * Mf
                z = (1 - ek)[None, :] * Mf
                zz = (z * z).sum(1) + 1e-9
                pr = lambda A_: A_ - z * ((z * A_).sum(1) / zz)[:, None]  # noqa: E731
                X = np.stack([pr(C), pr(D2)], -1).reshape(-1, 2)
                Yb = np.stack([pr((b - b[:, :1] * ek[None, :]) * Mf) for b in Bs], -1).reshape(-1, nb)
                Gs[j] = X.T @ X; Hs[j] = X.T @ Yb; Ts[j] = Yb.T @ Yb
            out[g] = (Gs, Hs, Ts)
        return out

    def fitted(S_, g, c):
        Gs, H, T = S_[g]
        hs = H @ c; ts = np.einsum("tab,a,b->t", T, c, c)
        th = np.linalg.solve(Gs + 1e-9 * np.eye(2), hs[..., None])[..., 0]
        sse = ts - np.einsum("ta,ta->t", hs, th)
        j = int(np.clip(np.argmin(sse), 1, len(TAUS) - 2))
        x = np.log(TAUS[j - 1:j + 2]); y = sse[j - 1:j + 2]
        den = (y[0] - 2 * y[1] + y[2])
        lt = x[1] + (0.5 * (x[1] - x[0]) * (y[0] - y[2]) / den if den > 0 else 0.0)
        return float(np.exp(lt)), bool(np.argmin(sse) in (0, len(TAUS) - 1))

    def vec(r=0.0, tm=7.1, tr=None, ap=0.0, tp=None):
        c = np.zeros(nb); c[names.index(("inj", tm))] += 1 - r
        if r:
            c[names.index(("inj", tr))] += r
        if ap:
            c[names.index(("pre", tp))] += ap
        return c

    def late(g, c):
        return float(np.nanmedian(late_b[grp[g]] @ c))

    out = {"alpha_nT_per_h_per_mVm": alpha, "n": {g: int(len(i)) for g, i in grp.items()},
           "n_clean": {g: int(np.isfinite(late_b[i, 0]).sum()) for g, i in grp.items()}, "observed": OBSERVED}
    starts = {"full_window": np.zeros(E, int), "post_forcing_only": kend, "first10h": np.zeros(E, int)}
    for design in designs:
        S_ = group_sums(starts[design])

        def row(c1, c3, **kw):
            t1, e1 = fitted(S_, "F1", c1); t3, e3 = fitted(S_, "F3", c3)
            return {**kw, "tau_fit_F1": t1, "tau_fit_F3": t3, "ratio": t1 / t3, "edge": e1 or e3,
                    "late_F1_nT": late("F1", c1), "late_F3_nT": late("F3", c3),
                    "late_F3_minus_F1_nT": late("F3", c3) - late("F1", c1)}
        O = out.setdefault(design, {})
        O["null_same_dynamics"] = {f"tau_m{tm}": row(vec(tm=tm), vec(tm=tm), tau_m=tm) for tm in tau_m_null}
        g1 = []
        for tm in tau_m:
            for r in (0.05, 0.1, 0.2, 0.3, 0.5):
                for th_ in (6.0, 12.0, 24.0, 48.0, 72.0):
                    for tl in (4.0, 6.0, 12.0, 24.0, 48.0, 72.0, 120.0, 240.0, 1e6):
                        g1.append(row(vec(r, tm, tl), vec(r, tm, th_), tau_m=tm, r=r, tau_r_high=th_, tau_r_low=tl, contrast=tl / th_))
        O["event_remnant"] = g1
        g2 = []
        for tm in tau_m:
            for ap in (3.5, 7.0, 10.0):
                for th_ in (6.0, 12.0, 18.0, 24.0, 36.0, 48.0, 72.0):
                    for tl in TP:
                        g2.append(row(vec(tm=tm, ap=ap, tp=tl), vec(tm=tm, ap=ap, tp=th_), tau_m=tm, A_p=ap, tau_p_high=th_,
                                      tau_p_low=tl, contrast=tl / th_))
        O["preexisting_remnant"] = g2
        g3 = []
        for tm in tau_m:
            for tr in (24.0, 48.0, 72.0, 1e6):
                for rl in (0.0, 0.05, 0.1, 0.2):
                    for rh in (0.05, 0.1, 0.2, 0.3, 0.5):
                        if rh > rl:
                            g3.append(row(vec(rl, tm, tr), vec(rh, tm, tr), tau_m=tm, tau_r=tr, r_low=rl, r_high=rh))
        O["share_contrast"] = g3
        g4 = []
        for tm in tau_m_both:
            for tr in (24.0, 72.0, 1e6):
                for rl, rh in ((0.0, 0.1), (0.0, 0.2), (0.05, 0.2), (0.1, 0.2), (0.1, 0.3)):
                    for ap in (3.5, 7.0, 10.0):
                        for th_ in (12.0, 24.0, 48.0):
                            for tl in (th_, 120.0, 240.0, 1e6):
                                g4.append(row(vec(rl, tm, tr, ap, tl), vec(rh, tm, tr, ap, th_), tau_m=tm, tau_r=tr, r_low=rl,
                                              r_high=rh, A_p=ap, tau_p_high=th_, tau_p_low=tl))
        O["share_plus_preexisting"] = g4
        say(f"emulation {design} same dynamics: { {k: round(v['ratio'], 3) for k, v in O['null_same_dynamics'].items()} }")
        for key in ("event_remnant", "preexisting_remnant", "share_contrast", "share_plus_preexisting"):
            x = pd.DataFrame(O[key])
            near = x[(x.ratio >= 0.71) & (x.ratio <= 0.83)]
            both = near[(near.late_F3_minus_F1_nT >= 2.2) & (near.late_F3_minus_F1_nT <= 5.4)]
            say(f"emulation {design} {key}: {len(x)} configurations; ratio {x.ratio.min():.2f}-{x.ratio.max():.2f}; "
                f"late F3-F1 {x.late_F3_minus_F1_nT.min():.1f} to {x.late_F3_minus_F1_nT.max():.1f} nT; "
                f"{len(near)} with ratio 0.71-0.83, {len(both)} of them with late F3-F1 2.2-5.4 nT")
    return out


def part_emulation(ix, ev, d, P, evi, lab, B):
    return emulation(P, evi, d, lab)


# ------------------------------------------------------------------ commands
def _run(part, a):
    pdir = OUT / "parts"
    pdir.mkdir(parents=True, exist_ok=True)
    fn = globals()[f"part_{part}"]
    code = PARTS[part]
    indices = ["SMR", "SYM_H", "Dst"] if a.index == "all" else [a.index]
    if part in ("loss_rate", "emulation"):
        indices = [ix for ix in indices if ix == "SMR"]
    for ix in indices:
        ev, d, P, evi, lab = _setup(ix)
        say(f"{part} {ix}: {len(lab)} events; F1 {int((lab == 'F1').sum())} F3 {int((lab == 'F3').sum())}")
        res = fn(ix, ev, d, P, evi, lab, a.B)
        (pdir / f"{ix}_{code}.json").write_text(json.dumps(res, indent=1, default=str))


def cmd_post_forcing(a):
    _run("post_forcing", a)


def cmd_injection_terms(a):
    _run("injection_terms", a)


def cmd_loss_rate(a):
    _run("loss_rate", a)


def cmd_emulation(a):
    _run("emulation", a)


def cmd_merge(a):
    summ = {}
    for f in sorted((OUT / "parts").glob("*.json")):
        ix, part = f.stem.rsplit("_", 1)
        summ.setdefault(ix, {})[part] = json.loads(f.read_text())
    summ["C"] = summ.get("SMR", {}).pop("C", None)
    dump("source_terms", summ)
    say(f"merged: {sorted(summ)}")


def cmd_emulation_night(a):
    """Emulation with the night-side main recovery time (10.1 h) in the slow-component families, over the full
    window and the post-forcing interval, and over a fit window ending 10 h after the end of forcing."""
    import copy
    ev, d, P, evi, lab = _setup("SMR")
    kw = dict(tau_m=(7.1, 10.1), tau_m_null=(7.1, 9.3), tau_m_both=(7.1, 10.1))
    out = emulation(P, evi, d, lab, **kw)
    E = P.Y.shape[0]
    nfull = np.array([len(d.loc[ws:we]) for ws, we in zip(evi.w_start, evi.w_end)])
    kend = np.round(((evi.f_end - evi.w_start) / pd.Timedelta("5min")).to_numpy()).astype(int) - (nfull - P.n)
    kend = np.clip(kend, 0, P.n - 1)
    P2 = copy.copy(P); M = P.M.copy()
    for i in range(E):
        M[i, kend[i] + 121:] = False  # forcing and the first 10 h after its end
    P2.M = M
    out["first10h"] = emulation(P2, evi, d, lab, designs=("first10h",), **kw)["first10h"]
    dump("emulation_night_side", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=sorted(n[4:] for n in list(globals()) if n.startswith("cmd_")))
    ap.add_argument("--B", type=int, default=500, help="bootstrap replicates")
    ap.add_argument("--index", default="all", help="SMR, SYM_H, Dst or all")
    ap.add_argument("--frac", type=float, default=1.0, help="random fraction of the events (quick tests)")
    a = ap.parse_args()
    EV.FRAC = a.frac
    OUT.mkdir(parents=True, exist_ok=True)
    say(f"\n===== {time.strftime('%Y-%m-%d %H:%M')} {a.cmd} B={a.B} index={a.index}")
    t0 = time.time()
    globals()[f"cmd_{a.cmd}"](a)
    say(f"done {a.cmd} ({(time.time() - t0) / 60:.1f} min)")
