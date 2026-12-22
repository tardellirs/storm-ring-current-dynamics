"""SIR/HSS versus other classifier, for episodes without an R&C ICME/sheath.

It serves two purposes:
1. Fill in the label of 'unknown' episodes that R&C covers (2025 up to
   RC_END, or years in which IKI does not cover the episode).
2. Provide an alternative label, 'driver_clf', produced by the SAME
   instrument in all years (out-of-sample prediction, by blocks of years). It
   is used in robustness checks, so that a change of label source between
   cycles is not confounded with the cycle effect.

Training label: IKI 'sir_hss' (CIR or SWfast) versus IKI 'other', only on
episodes covered by IKI, from 1996 onwards, without R&C ICME/sheath and
without 'ambiguous'. 2024 is excluded from training and from the main test
because the 2024 IKI list appears to be preliminary (12% of the year is
'noData'); agreement on it is only reported.

Per-episode features: V before (minimum over the 48 h before), maximum V
(from onset to 24 h after), jump dV, slope of V, maximum N, maximum Pt (total
perpendicular pressure, Jian et al. 2006), T/T_expected ratio (Lopez 1987),
beta, sigma_c, maximum B and N before.

Writes the classifier test scores to results/events/classifier_thr<THR>.json.

Usage: uv run python scripts/prepare/sir_hss.py [THR]
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[2]
PROC = Path(os.environ.get("RC_PROC", ROOT / "data" / "proc"))
RESULTS = Path(os.environ.get("RC_RESULTS", ROOT / "results"))
MU0 = 4e-7 * np.pi


def load(cols):
    fs = sorted(PROC.glob("omni_5min_*.parquet"))
    return pd.concat([pd.read_parquet(f, columns=cols) for f in fs]).sort_index()


def features(ev: pd.DataFrame) -> pd.DataFrame:
    d = load(["V", "N", "B", "T", "beta", "sigma_c"])
    texp = np.where(d["V"] < 500, (0.031 * d["V"] - 5.1) ** 2 * 1e3, (0.51 * d["V"] - 142) * 1e3)
    d["Tratio"] = d["T"] / texp
    d["Pt"] = (d["B"] * 1e-9) ** 2 / (2 * MU0) * 1e9 + d["N"] * 1e6 * 1.38e-23 * d["T"] * 1e9
    h = d.resample("1h").mean()
    rows = []
    for _, e in ev.iterrows():
        a, b = e["f_start"], e["f_end"]
        pre = h.loc[a - pd.Timedelta("48h"):a]
        dur = h.loc[a:b]
        post = h.loc[a:b + pd.Timedelta("24h")]
        around = h.loc[a - pd.Timedelta("12h"):b + pd.Timedelta("12h")]
        v0, v1 = pre["V"].min(), post["V"].max()
        ok = dur["V"].notna()
        rows.append(dict(
            v_pre=v0, v_max=v1, dv=v1 - v0,
            v_slope=np.polyfit(np.arange(len(dur))[ok], dur["V"].values[ok], 1)[0] if ok.sum() >= 3 else np.nan,
            n_max=around["N"].max(), pt_max=around["Pt"].max(), b_max=around["B"].max(),
            tratio=dur["Tratio"].median(), beta=dur["beta"].median(),
            sigma_c=dur["sigma_c"].median(), n_pre=pre["N"].median(),
        ))
    return pd.DataFrame(rows, index=ev.index)


def make_clf():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                          class_weight="balanced", random_state=0)


def main(thr: float = 1.0):
    path = PROC / f"events_thr{thr:g}.parquet"
    ev = pd.read_parquet(path)
    ev = ev.drop(columns=[c for c in ev.columns if c.startswith("f_") and c not in ("f_start", "f_end")]
                 + [c for c in ("driver_final", "driver_src", "driver_clf", "p_sir_hss") if c in ev.columns])
    X = features(ev)
    yr = ev["f_start"].dt.year
    # Classifier scope: no R&C ICME/sheath, within R&C coverage
    scope = (yr >= 1996) & ~ev["driver_rc"].isin(["icme", "sheath"]) & ~ev["after_rc_end"]
    labelled = scope & ev["driver"].isin(["sir_hss", "other"])
    lab = (ev["driver"] == "sir_hss").astype(int)

    tr = labelled & (yr <= 2014)
    te = labelled & (yr >= 2015) & (yr <= 2023)
    clf = make_clf().fit(X[tr], lab[tr])
    p = clf.predict(X[te])
    print(f"train 1996-2014: n={tr.sum()} (SIR/HSS fraction {lab[tr].mean():.2f})")
    print(f"test   2015-2023: n={te.sum()}  balanced accuracy {balanced_accuracy_score(lab[te], p):.3f}")
    print("confusion matrix (rows = IKI other/sir_hss):\n", confusion_matrix(lab[te], p))
    t24 = labelled & (yr == 2024)
    if t24.any():
        print(f"2024 (IKI possibly preliminary): n={t24.sum()}, balanced accuracy "
              f"{balanced_accuracy_score(lab[t24], clf.predict(X[t24])):.3f}")
    score = {"train_1996_2014": {"n": int(tr.sum()), "sir_hss_fraction": float(lab[tr].mean())},
             "test_2015_2023": {"n": int(te.sum()), "balanced_accuracy": float(balanced_accuracy_score(lab[te], p)),
                                "confusion_matrix_rows_iki_other_sir_hss": confusion_matrix(lab[te], p).tolist()}}
    if t24.any():
        score["test_2024"] = {"n": int(t24.sum()),
                              "balanced_accuracy": float(balanced_accuracy_score(lab[t24], clf.predict(X[t24])))}
    (RESULTS / "events").mkdir(parents=True, exist_ok=True)
    (RESULTS / "events" / f"classifier_thr{thr:g}.json").write_text(json.dumps(score, indent=1))

    # Out-of-sample prediction for all years, in blocks of 3 years
    train_pool = labelled & (yr <= 2023)
    p_oof = pd.Series(np.nan, index=ev.index)
    for y0 in range(1996, 2027, 3):
        blk = scope & (yr >= y0) & (yr < y0 + 3)
        if not blk.any():
            continue
        fit_rows = train_pool & ~((yr >= y0) & (yr < y0 + 3))
        p_oof[blk] = make_clf().fit(X[fit_rows], lab[fit_rows]).predict_proba(X[blk])[:, 1]
    ev["p_sir_hss"] = p_oof
    ev["driver_clf"] = ev["driver"]
    ev.loc[scope, "driver_clf"] = np.where(p_oof[scope] >= 0.5, "sir_hss", "other")

    # Fill only the 'unknown' episodes within scope (R&C covers them and marks no ICME/sheath)
    fill = scope & (ev["driver"] == "unknown")
    ev["driver_final"] = ev["driver"]
    ev.loc[fill, "driver_final"] = ev.loc[fill, "driver_clf"]
    ev["driver_src"] = np.select(
        [ev["driver_rc"].isin(["icme", "sheath"]) & (yr >= 1996), fill,
         ev["driver"].isin(["sir_hss", "other", "ambiguous"]) | ((yr < 1996) & (ev["driver"] != "unknown"))],
        ["rc", "clf", "iki"], default="none")
    for c in X.columns:
        ev[f"f_{c}"] = X[c]
    ev.to_parquet(path)
    print(f"\nfilled by the classifier: {fill.sum()} ->",
          ev.loc[fill, "driver_final"].value_counts().to_dict())
    print("driver_clf x IKI out-of-sample agreement (1996-2023):",
          round((ev.loc[labelled & (yr <= 2023), "driver_clf"] == ev.loc[labelled & (yr <= 2023), "driver"]).mean(), 3))
    print("remaining 'unknown':", (ev["driver_final"] == "unknown").sum(),
          "| after the end of R&C:", int(ev["after_rc_end"].sum()))


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)
