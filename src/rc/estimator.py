"""Output-error estimator for the ring-current model .

For each event e, the ODE is integrated from the observed forcing:
    dX*/dt = sum_j alpha_j[g] Q_j(t) - L(X*; theta[g])        (5-min Euler step)
    Y(t)   = X*(t) + u_e + b[g] * (sqrt(P(t)) - sqrt(P(t0)))
where Y = index minus the pre-event level, g is the event group (cycle,
driver or "all"), and u_e is the event's resting level relative to the
pre-event level (the residual ring of the previous storm decays towards it),
with X*(t0) = Y(t0) - u_e.

The fit minimizes sum (Y_obs - Y_sim)^2 over all valid points. The simulated
trajectory depends only on the (exogenous) forcing, not on the noisy index,
so the estimator remains consistent in the presence of process noise. This
is unlike the equation-error estimator (rc.data), which is biased for tau.

Decay forms L(X):
  burton     X/tau
  obm        X (a0 + a1 VBs)                       (O'Brien and McPherron 2000)
  cons_abs   a0 X + a2 X_- |X_-|^(3/2)             (Consolini et al. 2026, absolute)
  cons_norm  a0 X + a2 X_- |X_-|^(3/2) / |X*min|^(3/2)
             (normalized by the minimum reached so far)
  with X_- = min(X, 0): the Consolini term applies during the storm phase
  only. For X > 0 and X*min close to 0 it would diverge numerically.

u_e: given theta, the prediction depends on u_e through X0 = Y0 - u_e. u_e is
solved by vectorized Gauss-Newton, using the tangent sensitivity
s_k = dX_k/dX_0 propagated alongside the simulation, so that
dY_sim/du_e = 1 - s_k. Two iterations are enough (the solution is exact for
linear models).

Usage: library module. See tests/ and scripts/estimator_recovery.py for the synthetic-data tests.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import least_squares, minimize, minimize_scalar
from scipy.signal import lfilter

DT_H = 5 / 60
PRE_H = 6


@dataclass
class Panel:
    Q: np.ndarray        # (J, E, L) injection forcing
    VB: np.ndarray       # (E, L) VBs (for obm)
    S: np.ndarray        # (E, L) sqrt(P)
    Y: np.ndarray        # (E, L) index minus pre-event level (NaN outside)
    M: np.ndarray        # (E, L) mask of points used in the fit
    n: np.ndarray        # (E,) length of each event
    g: np.ndarray        # (E,) group index
    groups: list
    inj: list
    events: np.ndarray
    Z: np.ndarray = None  # (E, K) standardized per-event moderators
    mods: list = field(default_factory=list)


def prepare(ev: pd.DataFrame, d: pd.DataFrame, index_col: str, inj: list, lag_min: int,
            group_col: str | None = None, max_gap: int = 12, start_col: str | None = None,
            mod_cols: list | None = None) -> Panel:
    """Stack the events into (E, L) matrices. d is the 5-min base table (unlagged).

    start_col: column of ev with the time at which the simulation starts (for
    example, the index minimum, to fit the recovery phase only). The
    pre-event level is still measured in the original pre-window.
    mod_cols: columns of ev with per-event moderators; they are standardized
    and add to the injection efficiency: alpha_e = alpha_g + sum gamma_m z_m.
    """
    mod_cols = list(mod_cols or [])
    d = d.copy()
    cols = list(dict.fromkeys(inj + ["VBs"]))
    d[cols] = d[cols].shift(lag_min // 5)
    pieces = []
    for _, e in ev.iterrows():
        w = d.loc[e["w_start"]:e["w_end"]]
        pre = w.loc[:e["f_start"], index_col]
        if pre.notna().sum() < 12:
            continue
        Y = (w[index_col] - pre.median()).to_numpy(np.float64)
        S = w["sqrtP"].interpolate(limit=max_gap, limit_area="inside").to_numpy(np.float64)
        F = np.stack([w[c].interpolate(limit=max_gap, limit_area="inside").fillna(0).to_numpy(np.float64)
                      for c in inj])
        VB = w["VBs"].interpolate(limit=max_gap, limit_area="inside").fillna(0).to_numpy(np.float64)
        ok = np.isfinite(Y) & np.isfinite(S)
        if ok.sum() < 24:
            continue
        if start_col is not None:
            ok &= np.asarray(w.index >= e[start_col])
            if ok.sum() < 24:
                continue
        k0 = np.argmax(ok)  # start at the first point with valid Y and sqrt(P)
        zraw = np.array([e[c] for c in mod_cols], dtype=np.float64)
        if mod_cols and not np.isfinite(zraw).all():
            continue
        pieces.append((e["event"], e[group_col] if group_col else "all",
                       F[:, k0:], VB[k0:], S[k0:], Y[k0:], zraw))
    E = len(pieces)
    L = max(len(p[5]) for p in pieces)
    J = len(inj)
    Q = np.zeros((J, E, L)); VBa = np.zeros((E, L))
    Sa = np.full((E, L), np.nan); Ya = np.full((E, L), np.nan)
    n = np.zeros(E, int)
    groups = sorted({p[1] for p in pieces})
    g = np.array([groups.index(p[1]) for p in pieces])
    for i, (_, _, F, VB, S, Y, _z) in enumerate(pieces):
        m = len(Y)
        Q[:, i, :m] = F; VBa[i, :m] = VB; Sa[i, :m] = S; Ya[i, :m] = Y; n[i] = m
    M = np.isfinite(Ya) & np.isfinite(Sa)
    # Missing sqrt(P) in the middle: carry the last value forward so the simulation can proceed
    Sa = pd.DataFrame(Sa).ffill(axis=1).to_numpy()
    Z = np.array([p[6] for p in pieces]).reshape(E, len(mod_cols))
    if mod_cols:
        Z = (Z - Z.mean(0)) / Z.std(0)
    return Panel(Q, VBa, Sa, Ya, M, n, g, groups, inj, np.array([p[0] for p in pieces]), Z, mod_cols)


# ----------------------------- parameters -----------------------------

def param_names(decay: str, inj: list, groups: list, shared: tuple = (), mods: tuple = ()) -> list:
    """Parameter names; 'shared' lists those common to all groups.
    Moderator coefficients (gmod_*) are always common."""
    base = [f"alpha_{c}" for c in inj] + ["b"]
    base += {"burton": ["log_tau"], "obm": ["log_a0", "a1"],
             "cons_abs": ["log_a0", "log_a2"], "cons_norm": ["log_a0", "log_a2"]}[decay]
    names = []
    for p in base:
        if p in shared or len(groups) == 1:
            names.append(p)
        else:
            names += [f"{p}@{gr}" for gr in groups]
    return names + [f"gmod_{m}" for m in mods]


def unpack(theta, names, groups, g):
    """Return a dict mapping parameter -> per-event vector of shape (E,)."""
    out = {}
    for v, nm in zip(theta, names):
        p, _, gr = nm.partition("@")
        if gr:
            out.setdefault(p, np.zeros(len(g)))
            out[p][g == groups.index(gr)] = v
        else:
            out[p] = np.full(len(g), v)
    return out


def initial(names, inj):
    x0 = []
    for nm in names:
        p = nm.split("@")[0]
        x0.append({"b": 8.0, "log_tau": np.log(8.0), "log_a0": np.log(1 / 8.0), "a1": 0.0,
                   "log_a2": np.log(1e-4)}.get(p, -4.0 if p.startswith("alpha_") else 0.0))
    return np.array(x0)


# ----------------------------- simulation -----------------------------

DECAY_CODE = {"burton": 0, "obm": 1, "cons_abs": 2, "cons_norm": 3}


@njit(cache=True)
def _sim_kernel(Qtot, VB, x0, n, a0, a1, a2, code, dt):
    """Integrate X* event by event (Euler, step dt) together with the sensitivity s = dX/dX0."""
    E, L = Qtot.shape
    X = np.zeros((E, L))
    s = np.zeros((E, L))
    for i in range(E):
        x = x0[i]
        sk = 1.0
        xmin = min(x, -1.0)
        for k in range(n[i]):
            X[i, k] = x
            s[i, k] = sk
            if code == 0:
                rate = a0[i] * x
                drate = a0[i]
            elif code == 1:
                lam = max(a0[i] + a1[i] * VB[i, k], 1e-3)
                rate = lam * x
                drate = lam
            elif code == 2:
                xn = min(x, 0.0)
                ax = -xn
                rate = a0[i] * x + a2[i] * xn * ax ** 1.5
                drate = a0[i] + 2.5 * a2[i] * ax ** 1.5
            else:
                xmin = min(xmin, x)
                xn = min(x, 0.0)
                ax = -xn
                nrm = abs(xmin) ** 1.5
                rate = a0[i] * x + a2[i] * xn * ax ** 1.5 / nrm
                drate = a0[i] + 2.5 * a2[i] * ax ** 1.5 / nrm
            x = x + dt * (Qtot[i, k] - rate)
            if x < -3000.0:
                x = -3000.0
            elif x > 1000.0:
                x = 1000.0
            sk = sk * (1.0 - dt * drate)
    return X, s


def simulate(P: Panel, prm: dict, decay: str, u: np.ndarray):
    E, L = P.Y.shape
    alpha = np.stack([prm[f"alpha_{c}"] for c in P.inj])          # (J, E)
    Qtot = np.einsum("je,jel->el", alpha, P.Q)
    if P.mods:
        # Additive moderators: alpha_e,j = alpha_g,j + sum_m gamma_m,j z_e,m. With a single
        # coupling the parameter is gmod_{m}; with J > 1 (_burton_vp_mods) it is
        # gmod_{m}_{c}, one gamma per coupling.
        for j, c in enumerate(P.inj):
            keys = [(i, f"gmod_{m}_{c}" if f"gmod_{m}_{c}" in prm else f"gmod_{m}")
                    for i, m in enumerate(P.mods)]
            keys = [(i, k) for i, k in keys if k in prm and (j == 0 or k.endswith(f"_{c}"))]
            if keys:
                dalpha = sum(prm[k] * P.Z[:, i] for i, k in keys)
                Qtot = Qtot + dalpha[:, None] * P.Q[j]
    a0 = np.exp(-prm["log_tau"]) if decay == "burton" else np.exp(prm["log_a0"])
    a1 = prm.get("a1", np.zeros(E))
    a2 = np.exp(prm["log_a2"]) if "log_a2" in prm else np.zeros(E)
    X, s = _sim_kernel(np.ascontiguousarray(Qtot), np.ascontiguousarray(P.VB, dtype=np.float64),
                       np.ascontiguousarray(P.Y[:, 0] - u), np.asarray(P.n, dtype=np.int64),
                       np.asarray(a0, dtype=np.float64), np.asarray(a1, dtype=np.float64),
                       np.asarray(a2, dtype=np.float64), DECAY_CODE[decay], DT_H)
    Ysim = X + u[:, None] + prm["b"][:, None] * (P.S - P.S[:, :1])
    return Ysim, s


def solve_u(P, prm, decay, iters=2):
    u = np.zeros(len(P.n))
    for _ in range(iters):
        Ysim, s = simulate(P, prm, decay, u)
        r = np.where(P.M, P.Y - Ysim, 0.0)
        jac = np.where(P.M, 1 - s, 0.0)
        u = u + (r * jac).sum(1) / np.maximum((jac ** 2).sum(1), 1e-9)
    return u


def residuals(theta, P, decay, names):
    prm = unpack(theta, names, P.groups, P.g)
    u = solve_u(P, prm, decay)
    Ysim, _ = simulate(P, prm, decay, u)
    return (P.Y - Ysim)[P.M]


def nested_start(P: Panel, decay: str, shared: tuple = ()) -> np.ndarray:
    """Starting point for a model that nests Burton, taken from the Burton solution.

    obm with a1 = 0 and cons_* with a2 close to 0 reduce to Burton; starting
    from there avoids local minima.
    """
    rb = fit(P, "burton", shared)["theta"]
    names = param_names(decay, P.inj, P.groups, shared, P.mods)
    x0 = []
    for nm in names:
        p, _, gr = nm.partition("@")
        tag = f"@{gr}" if gr else ""
        if p == "log_a0":
            x0.append(-rb["log_tau" + tag])
        elif p == "a1":
            x0.append(0.0)
        elif p == "log_a2":
            x0.append(np.log(1e-6))
        else:
            x0.append(rb[nm])
    return np.array(x0)


BOUNDS = {  # physical domain; keeps the optimizer from overflowing exp()
    "log_tau": (np.log(0.5), np.log(200.0)),
    "log_a0": (-np.log(200.0), -np.log(0.5)),
    "a1": (0.0, 1.0),               # 1/h per mV/m; >= 0 as in O'Brien and McPherron (tau does not grow with VBs)
    "log_a2": (-40.0, 0.0),
    "b": (-50.0, 50.0),             # nT/√nPa
    "gmod": (-20.0, 20.0),          # nT/h per mV/m, per standard deviation of the moderator
}


def bounds(names):
    lo, hi = [], []
    for nm in names:
        p = nm.split("@")[0]
        p = "gmod" if p.startswith("gmod_") else p
        l, h = BOUNDS.get(p, (-50.0, 5.0) if p.startswith("alpha_") else (-np.inf, np.inf))
        lo.append(l); hi.append(h)
    return np.array(lo), np.array(hi)


@njit(cache=True)
def _vp_stats(Q, S, Y, M, VB, n, a0, a1, dt):
    """One pass per event: sufficient statistics for variable projection.

    Linear decay with rate lambda_k = max(a0 + a1 VBs_k, 1e-3): Burton
    (a1 = 0) or O'Brien and McPherron. rho_k = 1 - dt lambda_k varies in time.

    Regressors r = (A_1..A_J, sqrt(P) - sqrt(P0)), target T = Y - Y0 rho^k,
    resting-level column C = 1 - rho^k. Returns G = sum_e R'R projected off C
    (per event), h = sum_e R'T projected, and tt = sum_e T'T projected. No
    temporary (E, L) matrices are created.
    """
    J, E, L = Q.shape
    K = J + 1
    G = np.zeros((K, K)); h = np.zeros(K); tt = 0.0
    r = np.zeros(K); A = np.zeros(J)
    sCR = np.zeros(K); sRR = np.zeros((K, K)); sRT = np.zeros(K)
    for i in range(E):
        sCC = 0.0; sCT = 0.0; sTT = 0.0
        sCR[:] = 0.0; sRR[:, :] = 0.0; sRT[:] = 0.0
        A[:] = 0.0
        D = 1.0
        S0 = S[i, 0]; Y0 = Y[i, 0]
        for k in range(n[i]):
            lam = a0 + a1 * VB[i, k]
            if lam < 1e-3:
                lam = 1e-3
            rho = 1.0 - dt * lam
            if M[i, k]:
                for j in range(J):
                    r[j] = A[j]
                r[J] = S[i, k] - S0
                T = Y[i, k] - Y0 * D
                C = 1.0 - D
                sCC += C * C; sCT += C * T; sTT += T * T
                for a in range(K):
                    sCR[a] += C * r[a]
                    sRT[a] += r[a] * T
                    for b2 in range(K):
                        sRR[a, b2] += r[a] * r[b2]
            for j in range(J):
                A[j] = rho * A[j] + dt * Q[j, i, k]
            D *= rho
        if sCC > 0.0:
            for a in range(K):
                h[a] += sRT[a] - sCR[a] * sCT / sCC
                for b2 in range(K):
                    G[a, b2] += sRR[a, b2] - sCR[a] * sCR[b2] / sCC
            tt += sTT - sCT * sCT / sCC
        else:
            for a in range(K):
                h[a] += sRT[a]
                for b2 in range(K):
                    G[a, b2] += sRR[a, b2]
            tt += sTT
    return G, h, tt


@njit(cache=True)
def _vp_event_stats(Q, S, Y, M, VB, n, a0v, a1v, dt):
    """Like _vp_stats, but returns the projected statistics PER EVENT, with
    per-event rates a0, a1 (tau per group). Ge (E,K,K), he (E,K), tte (E)."""
    J, E, L = Q.shape
    K = J + 1
    Ge = np.zeros((E, K, K)); he = np.zeros((E, K)); tte = np.zeros(E)
    r = np.zeros(K); A = np.zeros(J)
    sCR = np.zeros(K); sRR = np.zeros((K, K)); sRT = np.zeros(K)
    for i in range(E):
        sCC = 0.0; sCT = 0.0; sTT = 0.0
        sCR[:] = 0.0; sRR[:, :] = 0.0; sRT[:] = 0.0
        A[:] = 0.0
        D = 1.0
        S0 = S[i, 0]; Y0 = Y[i, 0]
        for k in range(n[i]):
            lam = a0v[i] + a1v[i] * VB[i, k]
            if lam < 1e-3:
                lam = 1e-3
            rho = 1.0 - dt * lam
            if M[i, k]:
                for j in range(J):
                    r[j] = A[j]
                r[J] = S[i, k] - S0
                T = Y[i, k] - Y0 * D
                C = 1.0 - D
                sCC += C * C; sCT += C * T; sTT += T * T
                for a in range(K):
                    sCR[a] += C * r[a]
                    sRT[a] += r[a] * T
                    for b2 in range(K):
                        sRR[a, b2] += r[a] * r[b2]
            for j in range(J):
                A[j] = rho * A[j] + dt * Q[j, i, k]
            D *= rho
        c = 1.0 / sCC if sCC > 0.0 else 0.0
        for a in range(K):
            he[i, a] = sRT[a] - sCR[a] * sCT * c
            for b2 in range(K):
                Ge[i, a, b2] = sRR[a, b2] - sCR[a] * sCR[b2] * c
        tte[i] = sTT - sCT * sCT * c
    return Ge, he, tte


def _burton_vp_mods(P: Panel):
    """Burton with ADDITIVE moderators by variable projection.

    alpha_e,j = alpha_g,j + sum_m gamma_m,j z_e,m; b per group; tau per group
    (the only nonlinear parameters, optimized jointly). The groups are coupled
    through the common gamma.
    """
    arr = _vp_arrays(P)
    J, G_ = len(P.inj), len(P.groups)
    K0 = J + 1
    Mm = len(P.mods)
    Kg = G_ * K0 + Mm * J
    E = len(P.n)
    # W maps the basis (A_1..A_J, Sd) to the global coefficients (alpha_g,j, b_g per group; gamma_m,j)
    W = np.zeros((E, K0, Kg))
    for e in range(E):
        g = P.g[e]
        for j in range(J):
            W[e, j, g * K0 + j] = 1.0
            for m in range(Mm):
                W[e, j, G_ * K0 + m * J + j] = P.Z[e, m]
        W[e, J, g * K0 + J] = 1.0

    def solve(lt):
        a0v = np.exp(-np.asarray(lt))[P.g]
        Ge, he, tte = _vp_event_stats(*arr[:5], arr[5], a0v, np.zeros(E), DT_H)
        Gm = np.einsum("eak,eab,ebl->kl", W, Ge, W)
        hm = np.einsum("eak,ea->k", W, he)
        coef = np.linalg.solve(Gm, hm)
        return tte.sum() - hm @ coef, coef

    lo, hi = BOUNDS["log_tau"]
    st = np.full(G_, np.log(8.0))
    r = minimize(lambda z: solve(z)[0], st, method="L-BFGS-B", bounds=[(lo, hi)] * G_,
                 options={"ftol": 1e-13, "gtol": 1e-9})
    _, coef = solve(r.x)
    out = {}
    for k, gr in enumerate(P.groups):
        for j, c in enumerate(P.inj):
            out[f"alpha_{c}@{gr}"] = coef[k * K0 + j]
        out[f"b@{gr}"] = coef[k * K0 + J]
        out[f"log_tau@{gr}"] = r.x[k]
    for m, mn in enumerate(P.mods):
        for j, c in enumerate(P.inj):
            out[f"gmod_{mn}" + (f"_{c}" if J > 1 else "")] = coef[G_ * K0 + m * J + j]
    return pd.Series(out), r.nfev


def _vp_arrays(P: Panel):
    return (np.ascontiguousarray(P.Q, dtype=np.float64), np.ascontiguousarray(P.S, dtype=np.float64),
            np.ascontiguousarray(np.where(P.M, P.Y, 0.0)), np.ascontiguousarray(P.M),
            np.ascontiguousarray(P.VB, dtype=np.float64), np.asarray(P.n, dtype=np.int64))


def _burton_vp_group(P: Panel):
    """Burton by variable projection (sufficient-statistics version)."""
    arr = _vp_arrays(P)

    def solve(log_tau):
        G, h, tt = _vp_stats(*arr[:5], arr[5], np.exp(-log_tau), 0.0, DT_H)
        coef = np.linalg.solve(G, h)
        return tt - h @ coef, coef

    lo, hi = BOUNDS["log_tau"]
    r = minimize_scalar(lambda lt: solve(lt)[0], bounds=(lo, hi), method="bounded",
                        options={"xatol": 1e-5})
    _, coef = solve(r.x)
    return dict(zip([f"alpha_{c}" for c in P.inj] + ["b", "log_tau"], list(coef) + [r.x])), r.nfev


def _obm_vp_group(P: Panel, start=None):
    """O'Brien and McPherron by variable projection: only (log a0, a1) are nonlinear."""
    arr = _vp_arrays(P)

    def solve(z):
        G, h, tt = _vp_stats(*arr[:5], arr[5], np.exp(z[0]), z[1], DT_H)
        coef = np.linalg.solve(G, h)
        return tt - h @ coef, coef

    if start is None:
        thb, _ = _burton_vp_group(P)
        start = np.array([-thb["log_tau"], 0.0])
    r = minimize(lambda z: solve(z)[0], start, method="L-BFGS-B",
                 bounds=[BOUNDS["log_a0"], BOUNDS["a1"]], options={"ftol": 1e-12, "gtol": 1e-8})
    _, coef = solve(r.x)
    return dict(zip([f"alpha_{c}" for c in P.inj] + ["b", "log_a0", "a1"], list(coef) + list(r.x))), r.nfev


def _burton_vp_group_dense(P: Panel):
    """Burton by variable projection, for a panel with a SINGLE group.

    With tau fixed and rho = 1 - dt/tau, the Euler recursion gives
        Y_k - Y_0 rho^k = sum_j alpha_j A_jk + b (sqrt(P_k) - sqrt(P_0)) + u_e (1 - rho^k)
    with A_j the recursive filter of Q_j (A_0 = 0). It is linear in alpha, b
    and u_e: u_e is eliminated by projection within each event and (alpha, b)
    by least squares over the group. Only tau is optimized (one-dimensional
    search in log tau).
    """
    J = len(P.inj)
    W = P.M.astype(np.float64)
    Sd = np.where(P.M, P.S - P.S[:, :1], 0.0)
    kk = np.arange(P.Y.shape[1])[None, :]
    Yz = np.where(P.M, P.Y, 0.0)
    Y0 = P.Y[:, :1]

    def solve(log_tau):
        rho = 1.0 - DT_H * np.exp(-log_tau)
        D = rho ** kk
        A = [lfilter([0.0, DT_H], [1.0, -rho], P.Q[j], axis=1) * W for j in range(J)]
        T = (Yz - Y0 * D) * W
        C = (1.0 - D) * W
        cc = (C * C).sum(1, keepdims=True)
        proj = lambda V: V - C * ((V * C).sum(1, keepdims=True) / cc)  # noqa: E731
        Tr = proj(T)
        R = np.stack([proj(a).ravel() for a in A] + [proj(Sd * W).ravel()], 1)
        coef, *_ = np.linalg.lstsq(R, Tr.ravel(), rcond=None)
        res = Tr.ravel() - R @ coef
        return float(res @ res), coef

    lo, hi = BOUNDS["log_tau"]
    r = minimize_scalar(lambda lt: solve(lt)[0], bounds=(lo, hi), method="bounded",
                        options={"xatol": 1e-5})
    _, coef = solve(r.x)
    return dict(zip([f"alpha_{c}" for c in P.inj] + ["b", "log_tau"], list(coef) + [r.x])), r.nfev


def fit(P: Panel, decay: str = "burton", shared: tuple = (), x0=None, verbose=0, fast: bool = True,
        light: bool = False):
    """Output-error fit.

    fast=True uses two EXACT reductions: (1) without shared parameters or
    moderators the groups are independent and are fitted one at a time;
    (2) Burton is solved by variable projection (only tau is nonlinear).
    light=True returns the parameters only (no u_e, trajectory or RMSE), for
    the bootstrap.
    """
    if fast and P.mods and decay == "burton" and not shared:
        theta, nfev = _burton_vp_mods(P)
        return _finish(P, decay, theta, nfev, light)
    if fast and not shared and not P.mods:
        if len(P.groups) > 1:
            parts, nfev = {}, 0
            for k, gr in enumerate(P.groups):
                Pg = subset(P, np.where(P.g == k)[0])
                Pg = Panel(**{**Pg.__dict__, "g": np.zeros(len(Pg.n), int), "groups": [gr]})
                x0g = None
                if x0 is not None:
                    nm_all = param_names(decay, P.inj, P.groups, shared, P.mods)
                    x0g = np.array([v for nm, v in zip(nm_all, x0) if nm.endswith(f"@{gr}")])
                rg = fit(Pg, decay, x0=x0g, fast=True, light=True)
                nfev += rg["nfev"]
                parts.update({f"{nm}@{gr}": v for nm, v in rg["theta"].items()})
            names = param_names(decay, P.inj, P.groups, shared, P.mods)
            theta = pd.Series([parts[nm] for nm in names], index=names)
            return _finish(P, decay, theta, nfev, light)
        if decay in ("burton", "obm"):
            if decay == "burton":
                th, nfev = _burton_vp_group(P)
            else:
                st = None
                if x0 is not None:
                    nm = param_names(decay, P.inj, P.groups, shared, P.mods)
                    st = np.array([x0[nm.index("log_a0")], x0[nm.index("a1")]])
                th, nfev = _obm_vp_group(P, st)
            names = param_names(decay, P.inj, P.groups, shared, P.mods)
            return _finish(P, decay, pd.Series([th[nm] for nm in names], index=names), nfev, light)
    r = _fit_general(P, decay, shared, x0, verbose)
    return r


def _finish(P, decay, theta, nfev, light=False):
    if light:
        return dict(theta=theta, nfev=nfev, rmse=np.nan, success=True)
    prm = unpack(theta.to_numpy(), list(theta.index), P.groups, P.g)
    u = solve_u(P, prm, decay, iters=3)
    Ysim, _ = simulate(P, prm, decay, u)
    res = np.where(P.M, P.Y - Ysim, np.nan)
    return dict(theta=theta, u=u, rmse=np.sqrt(np.nanmean(res ** 2)), Ysim=Ysim, success=True, nfev=nfev)


def _fit_general(P: Panel, decay: str = "burton", shared: tuple = (), x0=None, verbose=0):
    names = param_names(decay, P.inj, P.groups, shared, P.mods)
    if x0 is None:
        x0 = initial(names, P.inj) if decay == "burton" else nested_start(P, decay, shared)
    lo, hi = bounds(names)
    x0 = np.clip(x0, lo + 1e-9, hi - 1e-9)
    r = least_squares(residuals, x0, args=(P, decay, names), method="trf", x_scale="jac",
                      bounds=(lo, hi), diff_step=1e-3, verbose=verbose, max_nfev=400)
    prm = unpack(r.x, names, P.groups, P.g)
    u = solve_u(P, prm, decay)
    Ysim, _ = simulate(P, prm, decay, u)
    res = np.where(P.M, P.Y - Ysim, np.nan)
    rmse = np.sqrt(np.nanmean(res ** 2))
    return dict(theta=pd.Series(r.x, index=names), u=u, rmse=rmse, Ysim=Ysim, success=r.success,
                nfev=r.nfev)


def readable(theta: pd.Series) -> pd.Series:
    """Convert log_tau, log_a0, etc. to physical units (tau in h)."""
    out = {}
    for nm, v in theta.items():
        p, _, gr = nm.partition("@")
        tag = f"@{gr}" if gr else ""
        if p == "log_tau":
            out["tau_h" + tag] = np.exp(v)
        elif p == "log_a0":
            out["tau0_h" + tag] = np.exp(-v)
        elif p == "log_a2":
            out["a2" + tag] = np.exp(v)
        else:
            out[nm] = v
    return pd.Series(out)


# ----------------------------- bootstrap -----------------------------

def subset(P: Panel, idx: np.ndarray) -> Panel:
    """Panel with the events idx (repetition allowed: event-level bootstrap)."""
    return Panel(P.Q[:, idx], P.VB[idx], P.S[idx], P.Y[idx], P.M[idx], P.n[idx], P.g[idx],
                 P.groups, P.inj, P.events[idx], P.Z[idx], P.mods)


def bootstrap(P: Panel, decay: str, B: int = 200, seed: int = 0, shared: tuple = (),
              theta0: pd.Series | None = None, stratified: bool = True) -> pd.DataFrame:
    """Resample events with replacement (within each group if stratified).

    Returns one row per replicate with the parameters in physical units.
    """
    rng = np.random.default_rng(seed)
    full = fit(P, decay, shared) if theta0 is None else None
    x0 = (full["theta"] if theta0 is None else theta0).to_numpy()
    out = []
    for b in range(B):
        if stratified:
            idx = np.concatenate([rng.choice(np.where(P.g == k)[0], (P.g == k).sum())
                                  for k in range(len(P.groups))])
        else:
            idx = rng.integers(0, len(P.n), len(P.n))
        r = fit(subset(P, idx), decay, shared, x0=x0)
        out.append(readable(r["theta"]))
    return pd.DataFrame(out)
