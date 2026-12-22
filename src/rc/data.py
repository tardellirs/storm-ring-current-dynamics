"""Design matrix in integral (weak) form and sparse term selection.

Integral form: for each block of length DELTA within each event,
    X(t+Delta) - X(t) = sum_k theta_k int_t^{t+Delta} f_k dt + gamma_event * Delta
The left-hand side is the observed change of the index; the f_k are the
library terms, integrated with a 5-min step. The noisy index is never
differentiated.

X = index minus pre-event level (median of the PRE_H hours before the
forcing). The pressure term enters as the block change of sqrt(P) (a change,
not an integral): it is the instantaneous response of the magnetopause
currents (Burton's b). The integral of sqrt(P) also enters, because the decay
acts on Dst* = Dst - b sqrt(P) and produces +(b/tau) sqrt(P).

Library (sign convention: X < 0 in a storm; injection has theta < 0):
  injection  VBs, EKL, dPhi, dPhiP (one at a time), VBs_sub, QA
  pressure   dsqrtP (change of sqrt(P) over the block), sqrtP (integral of sqrt(P))
  decay      X (= -1/tau), X*VBs (tau depends on VBs), X|X|^(3/2) (Consolini,
             absolute), X|X|^(3/2)/|Xmin|^(3/2) (Consolini, normalized by
             the minimum reached so far)
  const      equilibrium level (Burton's c)

NOTE: this equation-error estimator overestimates tau and attenuates alpha
in the presence of process noise, because the integral of X over the block
carries the same noise as dX (a simulation with tau = 8 h returns
9.3-11.6 h). It is used ONLY for term selection. Coefficients compared
across cycles and drivers come from rc.estimator (output error).

Usage: library module; see __main__ for a sanity check.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
# RC_PROC and RC_RESULTS select another analysis base and results folder (for example a base
# built with RC_VFILL_MIN=0, without interpolation of solar wind speed).
PROC = Path(os.environ.get("RC_PROC", ROOT / "data" / "proc"))
RESULTS = Path(os.environ.get("RC_RESULTS", ROOT / "results"))
DT_H = 5 / 60
PRE_H = 6

INJ = ["VBs", "VBs_avg", "EKL", "dPhi", "dPhiP", "QA"]


def load_5min(cols, y0=1981, y1=2026):
    fs = [PROC / f"omni_5min_{y}.parquet" for y in range(y0, y1 + 1)]
    return pd.concat([pd.read_parquet(f, columns=cols) for f in fs if f.exists()]).sort_index()


def design(ev: pd.DataFrame, d: pd.DataFrame, index_col: str, delta_h: float = 1.0,
           min_valid: float = 0.8) -> pd.DataFrame:
    """One row per block of delta_h hours. d: 5-min table containing index_col.

    The 5-min averages are left-labelled, so X[i] represents the instant
    t_i + 2.5 min. dX = X[i1] - X[i0] covers [t_i0 + 2.5, t_i1 + 2.5]; the
    integrals use the trapezoidal rule over the points i0..i1, which covers
    exactly the same interval.

    A term with fewer than min_valid valid samples in the block becomes NaN;
    the fitting code drops a block only if a term of ITS OWN model is NaN, so
    a demanding term (Q_A) does not reduce the sample of models that do not
    use it.
    """
    n = int(round(delta_h / DT_H))
    wt = np.ones(n + 1)
    wt[[0, -1]] = 0.5
    out = []
    for _, e in ev.iterrows():
        w = d.loc[e["w_start"]:e["w_end"]]
        if len(w) < 2 * n:
            continue
        pre = w.loc[:e["f_start"], index_col]
        if pre.notna().sum() < 12:
            continue
        base = pre.median()
        X = (w[index_col] - base).to_numpy(np.float64)
        sqP = w["sqrtP"].to_numpy(np.float64)
        xmin = np.fmin.accumulate(np.where(np.isnan(X), np.inf, X))
        xmin = np.minimum(xmin, -1.0)  # avoid division by ~0 before the decrease
        lib = {k: w[k].to_numpy(np.float64) for k in INJ}
        # Part of the injection due to Bz fluctuations shorter than 5 min (R1 test)
        lib["VBs_sub"] = lib["VBs"] - lib["VBs_avg"]
        # Integral of sqrt(P): with Dst = Dst* + b sqrt(P), the decay of Dst* yields +(b/tau) sqrt(P) in dDst/dt
        lib["sqrtP"] = sqP
        lib["X"] = X
        lib["XVBs"] = X * lib["VBs"]
        Xn = np.minimum(X, 0.0)  # Consolini terms apply in the storm phase only
        lib["X52"] = Xn * np.abs(Xn) ** 1.5
        lib["X52n"] = Xn * np.abs(Xn) ** 1.5 / np.abs(xmin) ** 1.5
        lib["const"] = np.ones_like(X)
        tt = w.index
        tmin = e["t_min"]
        nb = (len(w) - 1) // n
        for j in range(nb):
            i0, i1 = j * n, j * n + n
            if not (np.isfinite(X[i0]) and np.isfinite(X[i1]) and np.isfinite(sqP[i0]) and np.isfinite(sqP[i1])):
                continue
            phase = "main" if tt[i1] <= tmin else ("rec" if tt[i0] >= tmin else "peak")
            row = {"event": e["event"], "t0": tt[i0], "dX": X[i1] - X[i0],
                   "dsqrtP": sqP[i1] - sqP[i0], "X0": X[i0], "phase": phase}
            for k, v in lib.items():
                s_ = v[i0:i1 + 1]
                fin = np.isfinite(s_)
                fr = (wt * fin).sum() / wt.sum()
                row[k] = (np.nansum(wt * s_) / (wt * fin).sum()) * delta_h if fr >= min_valid else np.nan
            out.append(row)
    return pd.DataFrame(out)


def add_tmin(ev: pd.DataFrame, d: pd.DataFrame, index_col: str) -> pd.DataFrame:
    """Time of the index minimum within the window (separates main phase and recovery)."""
    ev = ev.copy()
    ev["t_min"] = [d.loc[a:b, index_col].idxmin() if d.loc[a:b, index_col].notna().any() else pd.NaT
                   for a, b in zip(ev["w_start"], ev["w_end"])]
    return ev


# ---------------- fitting ----------------

def ols(A, y, w=None):
    if w is not None:
        A, y = A * w[:, None], y * w
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef


def stlsq(A, y, thr, max_iter=20):
    """Sequentially thresholded least squares on standardized columns."""
    sd = A.std(0)
    sd[sd == 0] = 1
    Z = A / sd
    c = ols(Z, y)
    keep = np.ones(A.shape[1], bool)
    for _ in range(max_iter):
        small = np.abs(c) < thr
        if np.array_equal(~small, keep):
            break
        keep = ~small
        c = np.zeros(A.shape[1])
        if keep.any():
            c[keep] = ols(Z[:, keep], y)
    return c / sd


def demean_by_event(df, cols, ycol="dX"):
    """Remove the per-event intercept (gamma_event * Delta) by subtracting the group mean."""
    g = df.groupby("event")
    A = df[cols] - g[cols].transform("mean")
    y = df[ycol] - g[ycol].transform("mean")
    return A.to_numpy(), y.to_numpy()


def f107_series(col="F10.7_OBS_CENTER81"):
    """Daily F10.7 (sfu) from the CelesTrak space weather file; by default the 81-day centred mean
    of the observed flux. F10.7_OBS_LAST81 is the trailing 81-day mean."""
    return pd.read_csv(ROOT / "data" / "ext" / "SW-All.csv", usecols=["DATE", col],
                       parse_dates=["DATE"]).set_index("DATE")[col]


def f107(col="F10.7_OBS_CENTER81"):
    return f107_series(col)


if __name__ == "__main__":
    # Sanity check: SC23, SYM-H, Burton and O'Brien-McPherron models.
    ev = pd.read_parquet(PROC / "events_thr1.parquet")
    ev = ev[(ev.cycle == "SC23") & (ev.vbs_valid >= 0.8) & (ev.sym_h_valid >= 0.95)]
    d = load_5min(INJ + ["sqrtP", "SYM_H"], 1996, 2009)
    ev = add_tmin(ev, d, "SYM_H")
    D = design(ev, d, "SYM_H")
    print(f"SC23: {ev.shape[0]} events, {len(D)} 1-h blocks")
    for name, cols in [("Burton", ["VBs", "dsqrtP", "X", "const"]),
                       ("O'Brien-McPherron", ["VBs", "dsqrtP", "X", "XVBs", "const"])]:
        A = D[cols].to_numpy()
        c = ols(A, D["dX"].to_numpy())
        r = dict(zip(cols, c))
        msg = f"{name}: α = {r['VBs']:.2f} nT/h per mV/m, b = {r['dsqrtP']:.1f} nT/√nPa, τ = {-1/r['X']:.1f} h"
        if "XVBs" in r:
            # O'Brien-McPherron: tau = 2.40 exp(9.74/(4.69+VBs)); here 1/tau = -(theta_X + theta_XVBs*VBs)
            for v in (0, 2, 5):
                msg += f"; τ(VBs={v}) = {-1/(r['X'] + r['XVBs']*v):.1f} h"
        print(msg)
    print("References: Burton 1975 α ≈ -4.4 (with VBs-0.5), τ = 7.7 h, b = 15.8; "
          "O'Brien and McPherron 2000 α ≈ -4.4, τ(0) ≈ 19 h, τ(2) ≈ 10 h, τ(5) ≈ 6.7 h, b = 7.26")
