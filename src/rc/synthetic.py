"""Synthetic indices on the real forcing, windows and pressure of the events."""

from dataclasses import replace

import numpy as np

from rc import estimator as F
from rc.inference import chan, one_group

SIG_P, SIG_M = 2.0, 1.0


def synth(P, Qt, tau, b, rng):
    """Qt (E, L), already multiplied by the efficiency; tau scalar or (E,)."""
    E, L = P.Y.shape
    tau = np.broadcast_to(np.asarray(tau, float), (E,))
    u = rng.normal(0, 8, E)
    x = rng.normal(-5, 8, E)
    Y = np.empty((E, L))
    for k in range(L):
        Y[:, k] = x + u + b * (P.S[:, k] - P.S[:, 0])
        x = x + F.DT_H * (Qt[:, k] - x / tau) + rng.normal(0, SIG_P, E)
    Y += rng.normal(0, SIG_M, (E, L))
    return np.where(P.M, Y, np.nan)


def truths(P):
    """Single-group Burton fit to the real index: VBs, dPhiP and joint."""
    t = {}
    for js, nm in [([0], "VBs"), ([1], "dPhiP"), ([0, 1], "mix")]:
        th = F.readable(F.fit(one_group(chan(P, js)), "burton")["theta"])
        t[nm] = {"alpha": [float(th[f"alpha_{P.inj[j]}"]) for j in js], "tau": float(th["tau_h"]),
                 "b": float(th["b"])}
    return t


def truth_Q(P, t, nm, mult=None):
    """True injection (E, L); mult (E,) scales the efficiency per event."""
    js = {"VBs": [0], "dPhiP": [1], "mix": [0, 1]}[nm]
    Qt = sum(al * P.Q[j] for al, j in zip(t[nm]["alpha"], js))
    if mult is not None:
        Qt = Qt * mult[:, None]
    return Qt


def real_resid(P):
    """Output-error residuals of the real fit (Burton, per group): (E, L), NaN outside the mask."""
    r = F.fit(P, "burton")
    return np.where(P.M, P.Y - r["Ysim"], np.nan)


def resid_noise(P, Rres, rng):
    """Transplanted noise: each event receives the residual series of a real event of the same
    group (circular, random start). Preserves the real autocorrelation, tails and scale."""
    E, L = P.Y.shape
    out = np.zeros((E, L))
    pools = {k: [v[np.isfinite(v)] for v in Rres[P.g == k]] for k in range(len(P.groups))}
    pools = {k: [v for v in vs if len(v) >= 24] for k, vs in pools.items()}
    for e in range(E):
        vs = pools[int(P.g[e])]
        v = vs[rng.integers(len(vs))]
        out[e] = v[(rng.integers(len(v)) + np.arange(L)) % len(v)]
    return out


def synth_r(P, Qt, tau, b, rng, Rres):
    """Like synth, but deterministic plus transplanted real residuals (no process noise)."""
    E, L = P.Y.shape
    tau = np.broadcast_to(np.asarray(tau, float), (E,))
    u = rng.normal(0, 8, E)
    x = rng.normal(-5, 8, E)
    Y = np.empty((E, L))
    for k in range(L):
        Y[:, k] = x + u + b * (P.S[:, k] - P.S[:, 0])
        x = x + F.DT_H * (Qt[:, k] - x / tau)
    Y += resid_noise(P, Rres, rng)
    return np.where(P.M, Y, np.nan)


def lognorm_mult(rng, E, s=0.4):
    return np.exp(rng.normal(0, s, E) - s * s / 2)  # mean 1


def synth_decay(P, prm, dec, rng, Rres):
    """Deterministic truth with decay `dec` (per-event parameter arrays in prm) + transplanted
    real residuals. Initial level and u_e as in synth_r."""
    E, L = P.Y.shape
    u = rng.normal(0, 8, E)
    x0 = rng.normal(-5, 8, E)
    Pt = replace(P, Y=np.where(np.arange(L)[None, :] == 0, (x0 + u)[:, None], 0.0))
    Ysim, _ = F.simulate(Pt, prm, dec, u)
    Y = Ysim + resid_noise(P, Rres, rng)
    return np.where(P.M, Y, np.nan)
