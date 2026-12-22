"""Parameter recovery of the output-error estimator on fully synthetic data.

Needs no downloaded data, so it runs in continuous integration. Synthetic events
with random forcing are generated from the Burton model with known parameters,
per-event rest levels and measurement noise; the estimator must recover the
injection efficiency alpha, the decay time tau and the pressure coefficient b,
must not invent a difference between two groups with equal physics, and must
detect a real difference in tau.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rc import estimator as F  # noqa: E402

E, L = 300, 600  # events, 5-min steps (50 h per event)


def make_panel(rng, alpha, tau, b=8.0, groups=1):
    """Synthetic panel: half-wave forcing pulses of random amplitude and duration."""
    t = np.arange(L) * F.DT_H
    Q = np.zeros((1, E, L))
    for e in range(E):
        t0, dur, amp = rng.uniform(2, 10), rng.uniform(3, 15), rng.uniform(1, 8)
        on = (t >= t0) & (t <= t0 + dur)
        Q[0, e, on] = amp * np.sin(np.pi * (t[on] - t0) / dur)
    S = 1.5 + 0.3 * rng.standard_normal((E, 1)) + 0.005 * np.cumsum(rng.standard_normal((E, L)), axis=1)
    g = rng.integers(0, groups, E) if groups > 1 else np.zeros(E, int)
    al = np.asarray(alpha, float)[g]
    ta = np.asarray(tau, float)[g]
    u = rng.normal(0, 5, E)
    x = rng.normal(-5, 5, E)
    Y = np.empty((E, L))
    for k in range(L):
        Y[:, k] = x + u + b * (S[:, k] - S[:, 0])
        x = x + F.DT_H * (al * Q[0, :, k] - x / ta)
    Y += rng.normal(0, 1.0, (E, L))
    M = np.ones((E, L), bool)
    names = [f"G{k}" for k in range(groups)]
    return F.Panel(Q, Q[0].copy(), S, Y, M, np.full(E, L), g, names, ["VBs"], np.arange(E),
                   np.zeros((E, 0)), [])


def fitted(P, decay="burton"):
    return F.readable(F.fit(P, decay)["theta"])


def test_recovers_burton_parameters():
    P = make_panel(np.random.default_rng(1), alpha=[-4.0], tau=[8.0])
    th = fitted(P)
    assert abs(th["alpha_VBs"] / -4.0 - 1) < 0.02
    assert abs(th["tau_h"] / 8.0 - 1) < 0.02
    assert abs(th["b"] / 8.0 - 1) < 0.05


def test_equal_groups_give_equal_parameters():
    P = make_panel(np.random.default_rng(2), alpha=[-4.0, -4.0], tau=[8.0, 8.0], groups=2)
    th = fitted(P)
    assert abs(th["alpha_VBs@G1"] / th["alpha_VBs@G0"] - 1) < 0.02
    assert abs(th["tau_h@G1"] / th["tau_h@G0"] - 1) < 0.02


def test_detects_tau_difference():
    P = make_panel(np.random.default_rng(3), alpha=[-4.0, -4.0], tau=[8.0, 12.0], groups=2)
    th = fitted(P)
    assert 1.45 < th["tau_h@G1"] / th["tau_h@G0"] < 1.55
