"""Helpers shared by the analysis scripts.

OUT is the results folder of the running script (set by the script); panels for the parallel
bootstrap are written under OUT/panels/. WORKERS is the number of worker processes.
"""

import json
from multiprocessing import get_context

import numpy as np
import pandas as pd

from rc import estimator as F
from rc.data import RESULTS, f107, load_5min
from rc.events import events
from rc.inference import common_range, decide, load_panel, save_panel

OUT = RESULTS / "misc"
WORKERS = 15


LO_T, HI_T = np.exp(F.BOUNDS["log_tau"])


def say(*a):
    OUT.mkdir(parents=True, exist_ok=True)
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(OUT / "log.txt", "a") as f:
        f.write(msg + "\n")


def data(ev, cols):
    return load_5min(list(dict.fromkeys(cols + ["VBs", "sqrtP"])),
                     (ev.w_start.min() - pd.Timedelta("1D")).year, ev.w_end.dt.year.max())


def strat_idx(P, rng):
    return np.concatenate([rng.choice(np.where(P.g == k)[0], (P.g == k).sum()) for k in range(len(P.groups))])


def pool_map(fn, tasks, workers, chunksize=1):
    with get_context("spawn").Pool(workers) as pool:
        return pool.map(fn, tasks, chunksize=chunksize)


def panel_dir(name, P):
    f = OUT / "panels" / name
    f.mkdir(parents=True, exist_ok=True)
    save_panel(P, f)
    return str(f)


def _w_boot(args):
    folder, decay, seed, block = args
    P = load_panel(folder)
    rng = np.random.default_rng(seed)
    if block is None:
        idx = strat_idx(P, rng)
    else:
        parts = []
        for k in range(len(P.groups)):
            ii = np.where(P.g == k)[0]
            ub = np.unique(block[ii])
            for u in rng.choice(ub, len(ub)):
                parts.append(ii[block[ii] == u])
        idx = np.concatenate(parts)
    return F.readable(F.fit(F.subset(P, idx), decay, light=True)["theta"]).to_dict()


def boot(name, P, decay, B, workers, seed0, block=None):
    folder = panel_dir(name, P)
    rows = pool_map(_w_boot, [(folder, decay, seed0 + b, block) for b in range(B)], workers,
                    chunksize=max(1, B // (workers * 4)))
    return pd.DataFrame(rows)


def ratios(bs, num, den, keys):
    return {k: decide(bs[f"{k}@{num}"] / bs[f"{k}@{den}"]) for k in keys}


def fmt(d):
    return f"{d['med']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}] {d['verdict'].split()[0]}"


def per_event(P):
    """Event-by-event Burton fit (as in scripts/per_event_fits.py): alpha and tau per event."""
    out = np.full((len(P.n), 2), np.nan)
    for e in range(len(P.n)):
        Pe = F.subset(P, np.array([e]))
        Pe.g = np.zeros(1, dtype=P.g.dtype); Pe.groups = ["e"]
        try:
            th = F.readable(F.fit(Pe, "burton", light=True)["theta"])
            al = [v for k, v in th.items() if k.startswith("alpha_")][0]
            out[e] = [al, th["tau_h@e"] if "tau_h@e" in th else th["tau_h"]]
        except Exception:
            pass
    return out


def per_event_verdict(pe, g, rng, B=300):
    ok = np.isfinite(pe[:, 1]) & (pe[:, 1] > LO_T * 1.01) & (pe[:, 1] < HI_T * 0.99)
    a23, a24 = pe[ok & (g == 0), 0], pe[ok & (g == 1), 0]
    r = [np.median(rng.choice(a24, len(a24))) / np.median(rng.choice(a23, len(a23))) for _ in range(B)]
    return decide(np.array(r)), float(1 - ok.mean())


def ashna_metric(P, Y, cut, mins):
    """Integral of the index / integral of VBs from onset to the minimum, per event; cycle means and 24/23 ratio.
    cut: threshold on the index minimum (outcome); mins: minimum used for the cut (E,)."""
    E = len(P.n)
    ratio = np.full(E, np.nan)
    for e in range(E):
        y = Y[e, :P.n[e]]
        if not np.isfinite(y).any():
            continue
        k = int(np.nanargmin(y))
        q = P.Q[0, e, :k + 1].sum()
        if q > 0:
            ratio[e] = np.nansum(y[:k + 1]) / q
    sel = np.isfinite(ratio) & (mins <= cut)
    m = [np.mean(ratio[sel & (P.g == k)]) for k in range(2)]
    return m[1] / m[0], int(sel.sum()), ratio


def tercile_panel(index):
    """Events in the common forcing range, split into terciles of peak VBs (edges from all
    three cycles, as in cycle_by_forcing), stacked T1, T2, T3 into one panel with the joint
    VBs + Newell-P channels. Returns the panel and the tercile of each event."""
    ev = events(index)
    lo, hi = common_range(ev)
    evc = ev[(ev.vbs_max >= lo) & (ev.vbs_max <= hi)].copy()
    edges = evc.vbs_max.quantile([0, 1 / 3, 2 / 3, 1]).to_numpy()
    evc["fbin"] = pd.cut(evc.vbs_max, edges, labels=["T1", "T2", "T3"], include_lowest=True).astype(str)
    d = data(evc, ["dPhi", "dPhiP", index])
    parts = [F.prepare(evc[evc.fbin == tb], d, index, ["VBs", "dPhiP"], 0, group_col="cycle")
             for tb in ["T1", "T2", "T3"]]
    L = max(p.Q.shape[2] for p in parts)

    def pad(x, fill):
        w = [(0, 0)] * x.ndim
        w[-1] = (0, L - x.shape[-1])
        return np.pad(x, w, constant_values=fill)

    S = pd.DataFrame(np.concatenate([pad(p.S, np.nan) for p in parts])).ffill(axis=1).to_numpy()
    P = F.Panel(np.concatenate([pad(p.Q, 0.0) for p in parts], axis=1),
                np.concatenate([pad(p.VB, 0.0) for p in parts]), S,
                np.concatenate([pad(p.Y, np.nan) for p in parts]),
                np.concatenate([pad(p.M, False) for p in parts]),
                np.concatenate([p.n for p in parts]), np.concatenate([p.g for p in parts]),
                ["SC23", "SC24", "SC25"], ["VBs", "dPhiP"], np.concatenate([p.events for p in parts]),
                np.zeros((sum(len(p.n) for p in parts), 0)), [])
    tb = np.concatenate([np.full(len(p.n), k) for k, p in enumerate(parts)])
    return P, tb


def alpha_eff(P, bs, inj, c):
    """Injection efficiency: alpha for one channel; for several, sum_j alpha_j * mean Q_j (SC23 points)."""
    if len(inj) == 1:
        return bs[f"alpha_{inj[0]}@{c}"]
    k0 = P.groups.index("SC23")
    q = P.Q[:, P.g == k0][:, P.M[P.g == k0]].mean(1)
    return sum(bs[f"alpha_{j}@{c}"] * q[i] for i, j in enumerate(inj))


def cycle_fit(name, ev, d, index, inj, dec, B, seed, groups_col="cycle"):
    P = F.prepare(ev, d, index, inj, 0, group_col=groups_col)
    bs = boot(name, P, dec, B, WORKERS, seed)
    tc = "tau_h" if dec == "burton" else "tau0_h"
    res = {"n": {g: int((P.g == k).sum()) for k, g in enumerate(P.groups)}}
    for c in [g for g in P.groups if g != "SC23"]:
        a = alpha_eff(P, bs, inj, c) / alpha_eff(P, bs, inj, "SC23")
        t = bs[f"{tc}@{c}"] / bs[f"{tc}@SC23"]
        res[f"alpha_{c}/SC23"] = decide(a)
        res[f"tau_{c}/SC23"] = decide(t)
        res[f"gain_{c}/SC23"] = decide(a * t)
    res["point_median"] = {k: float(v) for k, v in bs.median().items()}
    return res


def show(tag, res):
    say(f"{tag:34s} n={res['n']} | α24/23 {fmt(res['alpha_SC24/SC23'])} | τ24/23 {fmt(res['tau_SC24/SC23'])}"
        f" | gain24/23 {fmt(res['gain_SC24/SC23'])}")


def dump(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=1, default=str))


def post24(ev):
    post = (ev.w_end - ev.f_end) / pd.Timedelta("1h")
    pre = (ev.f_start - ev.w_start) / pd.Timedelta("1h")
    e = ev[(post >= 24) & (pre >= 6)].copy()
    e["w_end"] = e.f_end + pd.Timedelta("24h")
    return e


CONFIGS = [(["VBs"], "burton"), (["VBs"], "obm"), (["dPhiP"], "burton"), (["VBs", "dPhiP"], "burton")]


def run_variants(tag, variants, d, a, seed, configs=CONFIGS):
    summ = {}
    for name, e in variants.items():
        summ[name] = {}
        for inj, dec in configs:
            key = "+".join(inj) + "_" + dec
            B = a.B if key == "VBs_burton" else a.B // 2
            res = cycle_fit(f"{tag}_{name}_{key}", e, d, a.index, inj, dec, B, seed)
            summ[name][key] = res
            show(f"{tag} {name} {key}", res)
            dump(f"{tag}_{a.index}", summ)
    return summ


def predicted_min(ev, index):
    y = (ev[f"{index.lower()}_min"] - ev[f"{index.lower()}_base"]).to_numpy()
    X = np.column_stack([np.ones(len(ev)), np.log(ev.vbs_max), np.log(ev.vbs_int.clip(lower=1e-3)),
                         np.log(ev.dur_h)])
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    coef, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
    r2 = 1 - np.var(y[ok] - X[ok] @ coef) / np.var(y[ok])
    return X @ coef, y, coef, r2


def add_f(ev, col="F10.7_OBS_CENTER81", nq=3, name="fq", edges=None):
    ev = ev.copy()
    ev["F107"] = f107(col).reindex(ev.f_start.dt.normalize()).to_numpy()
    ev = ev.dropna(subset=["F107"])
    if edges is None:
        edges = ev.F107.quantile(np.linspace(0, 1, nq + 1)).to_numpy().copy()
        edges[0], edges[-1] = -np.inf, np.inf
    ev[name] = pd.cut(ev.F107, edges, labels=[f"F{i + 1}" for i in range(len(edges) - 1)],
                      include_lowest=True).astype(str)
    return ev, edges


def ratios_by(bs, groups, ref, tc="tau_h", inj="VBs"):
    out = {}
    for g in groups:
        if g == ref:
            continue
        a = bs[f"alpha_{inj}@{g}"] / bs[f"alpha_{inj}@{ref}"]
        t = bs[f"{tc}@{g}"] / bs[f"{tc}@{ref}"]
        out[f"{g}/{ref}"] = {"alpha": decide(a), "tau": decide(t), "gain": decide(a * t)}
    return out


def group_boot(tag, ev, d, index, col, B, workers, seed, inj=("VBs",)):
    P = F.prepare(ev, d, index, list(inj), 0, group_col=col)
    bs = boot(tag, P, "burton", B, workers, seed)
    n = {g: int((P.g == k).sum()) for k, g in enumerate(P.groups)}
    return P, bs, n


def post_win(ev, h=24):
    post = (ev.w_end - ev.f_end) / pd.Timedelta("1h")
    pre = (ev.f_start - ev.w_start) / pd.Timedelta("1h")
    e = ev[(post >= h) & (pre >= 6)].copy()
    e["w_end"] = e.f_end + pd.Timedelta(f"{h}h")
    return e


def event_cov(ev, d):
    """Per-event covariates: median P and V during forcing, mean VBs after forcing."""
    P_, V_, post = [], [], []
    for x, y, w in zip(ev.f_start, ev.f_end, ev.w_end):
        s = d.loc[x:y]
        P_.append(s["P"].median() if "P" in s else np.nan)
        V_.append(s["V"].median() if "V" in s else np.nan)
        post.append(d.loc[y:w, "VBs"].mean())
    ev = ev.copy()
    ev["Pf"], ev["Vf"], ev["vbs_post"] = P_, V_, post
    return ev


def rmse_pred(P, th):
    prm = F.unpack(th.to_numpy(), list(th.index), P.groups, P.g)
    u = F.solve_u(P, prm, "burton", iters=3)
    Ys, _ = F.simulate(P, prm, "burton", u)
    return np.where(P.M, P.Y - Ys, np.nan)


def fq_test(tag, e, d, ix, B, workers, seed):
    P, bs, n = group_boot(tag, e, d, ix, "fq", B, workers, seed)
    r = ratios_by(bs, P.groups, "F3")["F1/F3"]
    return {"n": n, **r}


TAUS = np.exp(np.linspace(np.log(2.0), np.log(40.0), 91))


def event_stats(P, trend, taus=TAUS, free_u=True, slow=None, u_fix=None, direct=False):
    """Concentrated sufficient statistics per event and tau for the Burton model
    Y = (Y0 - u) e_k + alpha C_k + u + s t_k + b D_k (s only if trend), with u (and s) per event.
    Returns G (E,T,k,k), h (E,T,k), tt (E,T), npts (E,) for the global parameters (alpha, b[, c]);
    direct=True adds a term c Q(t), an instantaneous response to the driving (e.g. penetration/DP2 field)."""
    E, L = P.Y.shape
    M = P.M.astype(float)
    Y = np.where(P.M, P.Y, 0.0)
    Y0 = P.Y[:, 0]
    D = np.where(P.M, P.S - P.S[:, :1], 0.0)
    Q = P.Q[0]
    t = np.arange(L) * F.DT_H
    k_ = 3 if direct else 2
    G = np.zeros((E, len(taus), k_, k_)); h = np.zeros((E, len(taus), k_)); tt = np.zeros((E, len(taus)))
    for j, tau in enumerate(taus):
        f = 1 - F.DT_H / tau
        C = np.zeros((E, L)); c = np.zeros(E)
        for k in range(L):
            C[:, k] = c
            c = c * f + F.DT_H * Q[:, k]
        ek = f ** np.arange(L)
        r = (Y - Y0[:, None] * ek[None, :]) * M
        if u_fix is not None:  # rest level fixed per event (e.g. pre-event mean)
            r = r - u_fix[:, None] * (1 - ek)[None, :] * M
        Z = [np.broadcast_to(1 - ek, (E, L)) * M] if (free_u and u_fix is None) else []
        if trend:
            Z.append(np.broadcast_to(t, (E, L)) * M)
        if slow is not None:  # per-event slow relaxation with a shared time constant (h)
            Z.append(np.broadcast_to(1 - np.exp(-t / slow), (E, L)) * M)
        if not Z:
            Z.append(np.zeros((E, L)))
        Z = np.stack(Z, -1)                                   # (E, L, z)
        X = np.stack([C * M, D] + ([np.where(P.M, Q, 0.0)] if direct else []), -1)  # (E, L, k)
        ZZ = np.einsum("elz,elw->ezw", Z, Z) + 1e-9 * np.eye(Z.shape[-1])
        ZZi = np.linalg.inv(ZZ)

        def proj(A):  # residual after projecting out Z, per event
            ZtA = np.einsum("elz,el...->ez...", Z, A)
            coef = np.einsum("ezw,ew...->ez...", ZZi, ZtA)
            return A - np.einsum("elz,ez...->el...", Z, coef)
        rt, Xt = proj(r), proj(X)
        G[:, j] = np.einsum("ela,elb->eab", Xt, Xt)
        h[:, j] = np.einsum("ela,el->ea", Xt, rt)
        tt[:, j] = np.einsum("el,el->e", rt, rt)
    return G, h, tt, P.M.sum(1)


def fit_stats(G, h, tt, idx):
    """Global (alpha, b, tau) for the events idx: tau by grid + parabolic refinement of log tau."""
    Gs, hs, ts = G[idx].sum(0), h[idx].sum(0), tt[idx].sum(0)
    th = np.linalg.solve(Gs, hs[..., None])[..., 0]
    sse = ts - np.einsum("ta,ta->t", hs, th)
    j = int(np.clip(np.argmin(sse), 1, len(TAUS) - 2))
    x = np.log(TAUS[j - 1:j + 2]); y = sse[j - 1:j + 2]
    den = (y[0] - 2 * y[1] + y[2])
    lt = x[1] + (0.5 * (x[1] - x[0]) * (y[0] - y[2]) / den if den > 0 else 0.0)
    out = {"alpha": float(th[j, 0]), "b": float(th[j, 1]), "tau": float(np.exp(lt)), "j": j, "sse": float(sse[j])}
    if th.shape[1] > 2:
        out["c"] = float(th[j, 2])
    return out


def stats_contrast(P, lab, ref, B, seed, **kw):
    """F1/F3-type ratios from concentrated stats (fast bootstrap); kw passed to event_stats."""
    G, h, tt, npts = event_stats(P, kw.pop("trend", False), **kw)
    lab = np.asarray(lab).astype(str)
    grps = sorted(g for g in set(lab) if g not in ("nan", "None") and (lab == g).sum() >= 10)
    rng = np.random.default_rng(seed)
    point = {g: fit_stats(G, h, tt, np.where(lab == g)[0]) for g in grps}
    draws = []
    for _ in range(B):
        draws.append({g: fit_stats(G, h, tt, rng.choice(np.where(lab == g)[0], (lab == g).sum())) for g in grps})
    out = {"n": {g: int((lab == g).sum()) for g in grps},
           "point": {g: {k: v for k, v in p.items() if k != "j"} for g, p in point.items()},
           "sse_total": float(sum(p["sse"] for p in point.values()))}
    for g in grps:
        if g == ref or ref not in grps:
            continue
        al = pd.Series([d[g]["alpha"] / d[ref]["alpha"] for d in draws]); ta = pd.Series([d[g]["tau"] / d[ref]["tau"] for d in draws])
        out[f"{g}/{ref}"] = {"alpha": decide(al), "tau": decide(ta), "gain": decide(al * ta)}
    return out


def fq_panel(ev, d, ix, col="fq", inj=("VBs",)):
    P = F.prepare(ev, d, ix, list(inj), 0, group_col=col)
    evi = ev.set_index("event").loc[P.events]
    return P, evi


def joint_ratios(stats, lab, ref, g, B, seed):
    """tau, alpha ratios g/ref for several panels (same events, same order) under a common event bootstrap."""
    rng = np.random.default_rng(seed)
    ig, ir = np.where(lab == g)[0], np.where(lab == ref)[0]
    out = {k: {"tau": [], "alpha": []} for k in stats}
    for b in range(B + 1):
        sg = ig if b == 0 else rng.choice(ig, len(ig)); sr = ir if b == 0 else rng.choice(ir, len(ir))
        for k, (G, h, tt) in stats.items():
            pg, pr = fit_stats(G, h, tt, sg), fit_stats(G, h, tt, sr)
            out[k]["tau"].append(pg["tau"] / pr["tau"]); out[k]["alpha"].append(pg["alpha"] / pr["alpha"])
    return {k: {q: np.array(v) for q, v in d_.items()} for k, d_ in out.items()}


def ci_point(x):
    return {"point": float(x[0]), "med": float(np.median(x[1:])), "lo": float(np.quantile(x[1:], .025)), "hi": float(np.quantile(x[1:], .975))}


# ------------------------------------------------------------------ per-event regressions (activity_clock.py, source_terms.py)
def late_level(evi, d, ix):
    """Late level per event: median index 24-48 h after the end of forcing minus the pre-event level, and minus the
    median of the 7 days before forcing (to 6 h before it); NaN unless the window extends 48 h after forcing."""
    x = d[ix]
    base = evi[f"{ix.lower()}_base"].to_numpy()
    late = np.array([x.loc[fe + pd.Timedelta("24h"):fe + pd.Timedelta("48h")].median() for fe in evi.f_end])
    ref7 = np.array([x.loc[fs - pd.Timedelta("7D"):fs - pd.Timedelta("6h")].median() for fs in evi.f_start])
    clean = ((evi.w_end - evi.f_end) >= pd.Timedelta("48h")).to_numpy()
    return np.where(clean, late - base, np.nan), np.where(clean, late - ref7, np.nan)


def per_event_log_tau(G, h, tt):
    """Per-event Burton fit (free level) from event_stats: log tau at the grid minimum; NaN at the grid bounds."""
    E, T = tt.shape
    Gr = G + 1e-9 * np.eye(G.shape[-1])
    th = np.linalg.solve(Gr, h[..., None])[..., 0]
    sse = tt - np.einsum("eta,eta->et", h, th)
    j = np.argmin(sse, 1)
    lt = np.log(TAUS[j]).astype(float)
    lt[(j == 0) | (j == T - 1)] = np.nan
    return lt


def ols_boot(y, Xd, B, seed):
    """OLS of y on the columns of the DataFrame Xd (with a constant), event bootstrap.
    Returns ({col: [point, lo, hi]} with 'n'), the bootstrap draws of the slopes and the point slopes."""
    ok = np.isfinite(y) & np.isfinite(Xd.to_numpy()).all(1)
    yy = y[ok]; A = np.column_stack([np.ones(ok.sum()), Xd.to_numpy()[ok]])
    c = np.linalg.lstsq(A, yy, rcond=None)[0]
    rng = np.random.default_rng(seed)
    D_ = np.array([np.linalg.lstsq(A[j], yy[j], rcond=None)[0] for j in (rng.integers(0, len(yy), len(yy)) for _ in range(B))])
    return {"n": int(ok.sum()), **{col: [float(c[i + 1])] + np.quantile(D_[:, i + 1], [.025, .975]).tolist()
                                    for i, col in enumerate(Xd.columns)}}, D_[:, 1:], c[1:]


def logit(X, y, iters=50):
    """Fitted probabilities of a logistic regression of y (0/1) on X (with a constant), Newton iterations."""
    X = np.column_stack([np.ones(len(X)), X]); b = np.zeros(X.shape[1])
    for _ in range(iters):
        p_ = 1 / (1 + np.exp(-X @ b)); W = p_ * (1 - p_)
        b += np.linalg.solve(X.T @ (X * W[:, None]) + 1e-6 * np.eye(X.shape[1]), X.T @ (y - p_))
    return 1 / (1 + np.exp(-X @ b))
