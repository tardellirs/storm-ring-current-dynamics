"""Sparse term selection (STLSQ) with event-level validation and bootstrap.

1. Integral design matrix (model.design) with the coupling lagged by LAG_MIN.
2. The per-event intercept is removed by subtracting the group mean.
3. STLSQ threshold path; for each threshold, RMSE in GroupKFold (5 folds,
   grouped by event). The threshold with minimum RMSE is chosen; parsimony
   comes from the inclusion criterion (>= 0.8) and from the out-of-event gain
   (> 2%).
4. Event-level bootstrap (B replicates) at the chosen threshold: inclusion
   frequency of each term. Terms with frequency >= 0.8 form the final model.

Known limitations:
- In the cross-validation, the intercept of the test event is estimated from
  the event's own data (demeaning precedes the split). The "out-of-event"
  RMSE is therefore optimistic, equally for all models; it serves to rank
  models, not as an absolute performance.
- The coefficients here come from the equation-error estimator, which is
  biased (see rc.data). Do not compare tau or alpha across cycles or drivers
  with them; use rc.estimator.
- The "conditional" CI uses only the replicates that selected the term
  (post-selection inference); the "unconditional" CI counts zeros in the
  replicates that did not select it.
- Each model uses the blocks in which ITS OWN terms are valid.

Usage: uv run python scripts/term_selection.py INDEX CYCLES [B] [PHASE]
       e.g. uv run python scripts/term_selection.py SYM_H SC23 200 rec
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rc.data import INJ, PROC, add_tmin, design, load_5min, stlsq  # noqa: E402

LAG_MIN = 10
COUPLINGS = ["VBs", "EKL", "dPhi", "dPhiP"]
OTHER = ["VBs_sub", "QA", "dsqrtP", "sqrtP", "X", "XVBs", "X52", "X52n"]


def build(index_col: str, cycles: list[str], lag_min: int = LAG_MIN) -> pd.DataFrame:
    ev = pd.read_parquet(PROC / "events_thr1.parquet")
    valid = f"{index_col.lower()}_valid"
    ev = ev[ev.cycle.isin(cycles) & (ev.vbs_valid >= 0.8) & (ev[valid] >= 0.95)]
    # Start 1 day before the first window: the pre-window and the lag of an
    # event on 1 January need data from the previous year
    y0 = (ev.w_start.min() - pd.Timedelta("1D")).year
    y1 = ev.w_end.dt.year.max()
    d = load_5min(INJ + ["sqrtP", index_col], y0, y1)
    d[INJ] = d[INJ].shift(lag_min // 5)
    ev = add_tmin(ev, d, index_col)
    D = design(ev, d, index_col)
    return D.merge(ev[["event", "driver_final", "cycle"]], on="event")


def demean(D, cols):
    g = D.groupby("event")
    A = (D[cols] - g[cols].transform("mean")).to_numpy()
    y = (D["dX"] - g["dX"].transform("mean")).to_numpy()
    return A, y


def cv_path(D, cols, thrs, k=5):
    A, y = demean(D, cols)
    groups = D["event"].to_numpy()
    res = np.zeros((len(thrs), k))
    for f, (tr, te) in enumerate(GroupKFold(k).split(A, y, groups)):
        for i, t in enumerate(thrs):
            c = stlsq(A[tr], y[tr], t)
            res[i, f] = np.sqrt(np.mean((y[te] - A[te] @ c) ** 2))
    return res


def main(index_col, cycles, B=200, phase="all"):
    D = build(index_col, cycles)
    if phase != "all":
        D = D[D.phase == phase]
    print(f"{index_col} {cycles} phase={phase}: {D.event.nunique()} events, {len(D)} blocks")
    out = {}
    for cpl in COUPLINGS:
        print(f"\n=== coupling {cpl} ===")
        out[cpl] = run_one(D, [cpl] + OTHER, B)
    print("\ninclusion frequency per coupling:")
    print(pd.DataFrame({k: v[0] for k, v in out.items()}).round(2).to_string())
    print("\nCV RMSE increase when the term is dropped (%), per coupling:")
    print(pd.DataFrame({k: v[1] for k, v in out.items()}).round(2).to_string())


def run_one(D, LIB, B):
    D = D.dropna(subset=LIB)
    print(f"blocks with all terms valid: {len(D)} ({D.event.nunique()} events)")
    thrs = np.r_[0, np.geomspace(0.01, 3, 25)]
    res = cv_path(D, LIB, thrs)
    m = res.mean(1)
    i_min = m.argmin()
    # Threshold at the CV minimum
    t_sel = thrs[i_min]
    A, y = demean(D, LIB)
    c_all = stlsq(A, y, t_sel)
    print(f"chosen threshold {t_sel:.3f} (CV RMSE {m[i_min]:.3f} nT; without selection {m[0]:.3f})")
    print("terms in the full fit:", {k: round(v, 4) for k, v in zip(LIB, c_all) if v != 0})

    # Drop one term at a time: relative increase of the CV RMSE (OLS, no threshold).
    # With tens of thousands of blocks almost every term helps a little; the
    # relevance criterion is this increase.
    base_cv = cv_path(D, LIB, [0.0])[0].mean()
    drop = {}
    for k in LIB[1:]:
        cols = [c for c in LIB if c != k]
        drop[k] = 100 * (cv_path(D, cols, [0.0])[0].mean() / base_cv - 1)
    print("CV RMSE increase when the term is dropped (%):",
          {k: round(v, 2) for k, v in sorted(drop.items(), key=lambda x: -x[1])})

    rng = np.random.default_rng(0)
    ev_ids = D["event"].unique()
    idx = {e: np.where(D["event"].to_numpy() == e)[0] for e in ev_ids}
    sel = np.zeros((B, len(LIB)), bool)
    coefs = np.zeros((B, len(LIB)))
    for b in range(B):
        pick = rng.choice(ev_ids, len(ev_ids), replace=True)
        rows = np.concatenate([idx[e] for e in pick])
        Db = D.iloc[rows].copy()
        Db["event"] = np.repeat(np.arange(len(pick)), [len(idx[e]) for e in pick])
        Ab, yb = demean(Db, LIB)
        c = stlsq(Ab, yb, t_sel)
        sel[b] = c != 0
        coefs[b] = c
    freq = pd.Series(sel.mean(0), index=LIB).sort_values(ascending=False)
    print(f"\ninclusion frequency ({B} event-level replicates):")
    for k, f in freq.items():
        j = LIB.index(k)
        cs = coefs[sel[:, j], j]
        q = np.percentile(cs, [2.5, 97.5]) if len(cs) else [np.nan, np.nan]
        qu = np.percentile(coefs[:, j], [2.5, 97.5])
        print(f"  {k:8s} {f:.2f}   95% CI conditional [{q[0]:.4f}, {q[1]:.4f}]"
              f"   unconditional [{qu[0]:.4f}, {qu[1]:.4f}]")
    return freq, pd.Series(drop)


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2].split(","), int(a[3]) if len(a) > 3 else 200, a[4] if len(a) > 4 else "all")
