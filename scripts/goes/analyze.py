"""Northward field at geosynchronous orbit (GOES Hp) and solar activity: highest minus lowest F10.7 tercile.

Primary contrast:
  y_e = mean over the satellites of event e of [ mean dHp_q over 5-min samples at 18-06 MLT within
        f_end + 10 h .. f_end + 48 h (cut at w_end, >= 6 h of samples) - mean dHp_q over [w_start, f_start] ]
  dHp_q = Hp - per-satellite quiet-day reference (extract.py).
  C = F3 - F1 of y, forcing-propensity weighted (logistic model on log peak and log integrated VBs, as in the in
      situ analysis), all GOES 8-18; 95% CI from an event bootstrap within terciles (B = 500).
  Sign: C < 0 -> deeper or longer-lasting night-side depression at high F10.7 (currents at or beyond
        geosynchronous orbit); C > 0 -> field higher at high F10.7.
Variants: MLT sectors, windows, late increment (24-48 h minus 10-24 h), baseline from the previous day, estimators,
matching on the pre-event field and SMR, GOES generations, cycles; SMR over the same samples and the event-by-event
relation of the field to SMR.

Inputs: data/goes/event_satellite.parquet, events.parquet, epoch_hourly.parquet (extract.py).
Outputs: results/goes/summary.json and results/goes/epoch_summary.csv (hourly epoch means by sector and tercile).
Usage: uv run python scripts/goes/analyze.py [--B 500]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rc import geo as G  # noqa: E402
from rc.data import RESULTS  # noqa: E402

GD = ROOT / "data" / "goes"
OUT = RESULTS / "goes"
SECS = ["ND", "DU", "NI", "DA", "NO", "DD", "ALL"]


def stat(y, is3, X=None, mode="ipw"):
    if mode == "mean" or X is None:
        return y[is3].mean() - y[~is3].mean()
    if mode == "median":
        return np.median(y[is3]) - np.median(y[~is3])
    if mode == "ipw":
        w = G.ipw_w(X, is3)
        return np.sum(w[is3] * y[is3]) / w[is3].sum() - np.sum(w[~is3] * y[~is3]) / w[~is3].sum()
    if mode == "ols":  # y ~ 1 + F3 + X ; coefficient of F3
        A = np.column_stack([np.ones(len(y)), is3.astype(float), (X - X.mean(0))])
        return np.linalg.lstsq(A, y, rcond=None)[0][1]
    raise ValueError(mode)


def contrast(y, is3, X=None, mode="ipw", B=500, seed=0):
    ok = np.isfinite(y) & (np.isfinite(X).all(1) if X is not None else True)
    y, is3 = y[ok], is3[ok]
    X = X[ok] if X is not None else None
    n1, n3 = int((~is3).sum()), int(is3.sum())
    if n1 < 10 or n3 < 10:
        return {"n": [n1, n3]}
    est = float(stat(y, is3, X, mode))
    rng = np.random.default_rng(seed)
    i1, i3 = np.where(~is3)[0], np.where(is3)[0]
    bs = []
    for _ in range(B):
        j = np.concatenate([rng.choice(i1, n1), rng.choice(i3, n3)])
        bs.append(stat(y[j], is3[j], X[j] if X is not None else None, mode))
    bs = np.array(bs)
    se = float(np.std(bs))
    return {"n": [n1, n3], "F1_mean": float(y[~is3].mean()), "F3_mean": float(y[is3].mean()),
            "F1_median": float(np.median(y[~is3])), "F3_median": float(np.median(y[is3])),
            "sd_event": float(np.std(y)), "est": est, "ci": np.quantile(bs, [.025, .975]).tolist(),
            "se": se, "mde80": 2.8 * se}


def nn_match(y, is3, Z, cal):
    """1:1 nearest-neighbour matching (with replacement) of F3 to F1 on standardized Z, caliper cal (SD)."""
    ok = np.isfinite(y) & np.isfinite(Z).all(1)
    y, is3, Z = y[ok], is3[ok], Z[ok]
    Zs = (Z - Z.mean(0)) / Z.std(0)
    d = np.sqrt(((Zs[is3][:, None, :] - Zs[~is3][None, :, :]) ** 2).sum(-1))
    j = np.argmin(d, 1)
    m = d[np.arange(len(j)), j] <= cal
    return y[is3][m], y[~is3][j[m]], int(m.sum())


def match_contrast(y, is3, Z, cal=0.2, B=500, seed=1):
    a, b, n = nn_match(y, is3, Z, cal)
    if n < 10:
        return {"n_pairs": n}
    rng = np.random.default_rng(seed)
    dd = a - b
    bs = [rng.choice(dd, n).mean() for _ in range(B)]
    return {"n_pairs": n, "est": float(dd.mean()), "ci": np.quantile(bs, [.025, .975]).tolist()}


def event_table(R, ev, gens=("L", "R")):
    R = R[R.gen.isin(gens)].copy()
    cols = {}
    for tag in ("q", "p"):
        if f"{tag}_pre" not in R:
            continue
        for s in SECS:
            for w in ("10_48", "10_24", "24_48"):
                c = f"{tag}_L_{s}_{w}"
                R[f"{tag}_y_{s}_{w}"] = R[c] - R[f"{tag}_pre"]
                R[f"{tag}_z_{s}_{w}"] = R[c]                     # late - quiet (no pre subtraction)
        R[f"{tag}_ypk"] = R[f"{tag}_peak"] - R[f"{tag}_pre"]
    for s in SECS:
        R[f"rise_{s}"] = R[f"q_L_{s}_24_48"] - R[f"q_L_{s}_10_24"]
        if f"smr_{s}_24_48" in R and f"smr_{s}_10_24" in R:
            R[f"smr_rise_{s}"] = R[f"smr_{s}_24_48"] - R[f"smr_{s}_10_24"]
        # SMR at the same samples, minus pre-event level (smr is already relative to smr_base)
        R[f"smr_y_{s}_10_48"] = R.get(f"smr_{s}_10_48")
        R[f"dsP_{s}"] = R.get(f"sP_{s}_10_48") - R["sP_pre"]
    for s in SECS:
        nn = R.get(f"n_{s}_10_48")
        if nn is not None:  # primary rule: >= 6 h of samples in the 10-48 h window
            R[f"q_y3_{s}_10_48"] = R[f"q_y_{s}_10_48"]
            for tag in ("q", "p"):
                if f"{tag}_y_{s}_10_48" in R:
                    R.loc[nn < 72, [f"{tag}_y_{s}_10_48", f"{tag}_z_{s}_10_48"]] = np.nan
        if f"u_L_{s}_10_48" in R:
            R[f"u_y_{s}_10_48"] = R[f"u_L_{s}_10_48"] - R["q_pre"]
    num = [c for c in R.columns if c.startswith(("q_", "p_", "u_", "rise_", "smr_", "dsP_", "sP_", "n_"))]
    E = R.groupby("event")[num].mean()
    E["nsat"] = R.groupby("event").sat.nunique()
    E = ev.set_index("event").join(E, how="inner")
    return E


def run(B):
    R = pd.read_parquet(GD / "event_satellite.parquet")
    ev = pd.read_parquet(GD / "events.parquet")
    res = {"B": B}
    E = event_table(R, ev)
    E13 = E[E.fq.isin(["F1", "F3"])].copy()
    is3 = (E13.fq == "F3").to_numpy()
    Xf = np.column_stack([np.log(E13.vbs_max), np.log(E13.vbs_int.clip(lower=1e-3))])
    prim = "q_y_ND_10_48"

    # ---------------- coverage
    cov = {}
    for g, Eg in E.groupby("fq"):
        n_ev = int((ev.fq == g).sum())
        cov[g] = {"events": n_ev, "with_goes_row": int(len(Eg)),
                  "primary_valid": int(np.isfinite(Eg[prim]).sum()),
                  "frac_primary": float(np.isfinite(Eg[prim]).sum() / n_ev),
                  "nsat_mean": float(Eg.nsat.mean()),
                  "night_hours_median": float(np.nanmedian(Eg["n_ND_10_48"]) / 12) if "n_ND_10_48" in Eg else None}
    res["coverage"] = cov
    res["coverage_by_gen"] = {gen: {g: int(np.isfinite(event_table(R, ev, (gen,)).query("fq == @g")[prim]).sum())
                                    for g in ("F1", "F2", "F3")} for gen in ("L", "R")}

    # ---------------- quality metrics
    ok = np.isfinite(E.q_ypk) & np.isfinite(E.smr_peak)
    qc = {"sd_event_primary": float(np.nanstd(E[prim])),
          "sd_event_pre": float(np.nanstd(E.q_pre)),
          "peak_corr_geo_smr": float(np.corrcoef(E.q_ypk[ok], E.smr_peak[ok])[0, 1]) if ok.sum() > 5 else None,
          "peak_slope_geo_on_smr": float(np.polyfit(E.smr_peak[ok], E.q_ypk[ok], 1)[0]) if ok.sum() > 5 else None,
          "peak_median_geo_all": float(np.nanmedian(E.q_ypk)),
          "peak_median_geo_night": float(np.nanmedian(E.get("q_y_NI_10_24", pd.Series(np.nan)))),
          "nq_median": float(R.nq.median()), "frac_nq_ge3": float((R.nq >= 3).mean())}
    # depression at peak for the deeper events
    deep = E.smr_peak < -30
    qc["peak_median_geo_all_smr_lt_-30"] = float(np.nanmedian(E.q_ypk[deep])) if deep.sum() else None
    qc["n_smr_lt_-30"] = int(deep.sum())
    res["qc"] = qc

    def C(col, mode_="ipw", sub=None, X=Xf, E_=None):
        E_ = E13 if E_ is None else E_
        m = np.ones(len(E_), bool) if sub is None else np.asarray(sub, bool)
        i3 = (E_.fq == "F3").to_numpy()[m]
        XX = None if X is None else np.column_stack([np.log(E_.vbs_max), np.log(E_.vbs_int.clip(lower=1e-3))])[m]
        return contrast(E_[col].to_numpy(float)[m], i3, XX, mode_, B)

    # ---------------- primary
    res["primary"] = C(prim)
    # ---------------- sectors / windows / baselines / estimators
    V = {}
    for s in SECS:
        for w in ("10_48", "10_24", "24_48"):
            V[f"q_y_{s}_{w}"] = C(f"q_y_{s}_{w}")
            V[f"q_z_{s}_{w}"] = C(f"q_z_{s}_{w}")       # late - quiet
        V[f"p_y_{s}_10_48"] = C(f"p_y_{s}_10_48")      # previous-24-h baseline
        V[f"rise_{s}"] = C(f"rise_{s}")                 # GEO late rise (24-48 minus 10-24)
    for s in ("ND", "ALL", "NI", "DU", "DA", "NO"):
        V[f"untruncated_{s}"] = C(f"u_y_{s}_10_48")
        V[f"minh3_{s}"] = C(f"q_y3_{s}_10_48")
    V["primary_unweighted"] = C(prim, "mean")
    V["primary_median"] = C(prim, "median")
    V["pre_q"] = C("q_pre")
    V["peak_q"] = C("q_ypk")
    clean = ((E13.w_end - E13.f_end) >= pd.Timedelta("48h")).to_numpy()
    V["primary_clean48"] = C(prim, sub=clean)
    for gen in ("L", "R"):
        Eg = event_table(R, ev, (gen,))
        Eg = Eg[Eg.fq.isin(["F1", "F3"])]
        V[f"primary_gen{gen}"] = C(prim, E_=Eg)
    for cyc in ("SC23", "SC24", "SC25"):
        V[f"primary_{cyc}"] = C(prim, sub=(E13.cycle == cyc).to_numpy())
    # pressure / forcing regression adjustment
    Xp = np.column_stack([np.log(E13.vbs_max), np.log(E13.vbs_int.clip(lower=1e-3)), E13["dsP_ND"], E13["sP_pre"]])
    y = E13[prim].to_numpy(float)
    V["primary_ols_forcing_pressure"] = contrast(y, is3, Xp, "ols", B)
    # matched pre-event variants
    V["match_geo_pre"] = match_contrast(y, is3, np.column_stack([E13.q_pre]), 0.1, B)
    V["match_geo_pre_smr_base_forcing"] = match_contrast(
        y, is3, np.column_stack([E13.q_pre, E13.smr_base, np.log(E13.vbs_max)]), 0.25, B)
    V["match_smr_base_forcing_pressure"] = match_contrast(
        y, is3, np.column_stack([E13.smr_base, np.log(E13.vbs_max), E13.sP_pre, E13.dsP_ND]), 0.25, B)
    Xpre = np.column_stack([np.log(E13.vbs_max), np.log(E13.vbs_int.clip(lower=1e-3)), E13.q_pre, E13.smr_base])
    V["primary_ipw_forcing_pre"] = contrast(y, is3, Xpre, "ipw", B)
    # late - quiet with pre matched
    V["z_ND_match_geo_pre"] = match_contrast(E13["q_z_ND_10_48"].to_numpy(float), is3, np.column_stack([E13.q_pre]), 0.1, B)
    # dusk minus dawn and midnight minus noon within the same events
    E13["du_minus_da"] = E13["q_y_DU_10_48"] - E13["q_y_DA_10_48"]
    V["dusk_minus_dawn_same_event"] = C("du_minus_da")
    E13["ni_minus_no"] = E13["q_y_NI_10_48"] - E13["q_y_NO_10_48"]
    V["night_minus_noon_same_event"] = C("ni_minus_no")
    res["variants"] = V

    # ---------------- relation to SMR on the same events/samples
    S = {}
    S["smr_same_samples_ND_10_48"] = C("smr_y_ND_10_48")
    S["smr_same_samples_ALL_10_48"] = C("smr_y_ALL_10_48")
    S["smr_peak"] = C("smr_peak")
    S["smr_rise_ND"] = C("smr_rise_ND")
    S["smr_rise_ALL"] = C("smr_rise_ALL")
    for s in ("ND", "ALL", "NI", "DU"):
        ok = np.isfinite(E13[f"q_y_{s}_10_48"]) & np.isfinite(E13[f"smr_y_{s}_10_48"])
        xs, ys = E13[f"smr_y_{s}_10_48"][ok].to_numpy(), E13[f"q_y_{s}_10_48"][ok].to_numpy()
        S[f"slope_geo_on_smr_late_{s}"] = float(np.polyfit(xs, ys, 1)[0])
        S[f"corr_geo_smr_late_{s}"] = float(np.corrcoef(xs, ys)[0, 1])
    okp = np.isfinite(E.q_ypk) & np.isfinite(E.smr_peak)
    S["slope_geo_on_smr_peak_all"] = float(np.polyfit(E.smr_peak[okp], E.q_ypk[okp], 1)[0])
    # event-level slopes per tercile
    for g in ("F1", "F3"):
        Eg = E13[(E13.fq == g) & np.isfinite(E13[prim]) & np.isfinite(E13.smr_y_ND_10_48)]
        S[f"slope_ND_{g}"] = float(np.polyfit(Eg.smr_y_ND_10_48, Eg[prim], 1)[0])
    # consistency: predicted GEO contrast = slope x SMR contrast (same samples)
    S["predicted_geo_contrast_from_smr"] = S["slope_geo_on_smr_late_ND"] * S["smr_same_samples_ND_10_48"]["est"]
    # residual contrast: GEO not explained by the SMR level at the same samples
    E13["resid_ND"] = E13[prim] - S["slope_geo_on_smr_late_ND"] * E13["smr_y_ND_10_48"]
    S["geo_resid_after_smr"] = C("resid_ND")
    res["smr_relation"] = S
    return res, E


def sea_table():
    S = pd.read_parquet(GD / "epoch_hourly.parquet")
    ev = pd.read_parquet(GD / "events.parquet")[["event", "fq"]]
    S = S.merge(ev, on="event")
    # event-level first (average satellites), then mean and SE over events
    g = S.groupby(["fq", "sec", "h", "event"])[["v", "smr", "smrs"]].mean().reset_index()
    a = g.groupby(["fq", "sec", "h"]).agg(v=("v", "mean"), v_se=("v", lambda x: x.std() / np.sqrt(len(x))),
                                          smr=("smr", "mean"), smrs=("smrs", "mean"), n=("v", "size")).reset_index()
    OUT.mkdir(parents=True, exist_ok=True)
    a.to_csv(OUT / "epoch_summary.csv", index=False)
    return a


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=500)
    a = ap.parse_args()
    res, _ = run(a.B)
    sea_table()
    (OUT / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res.get("coverage"), indent=1))
    print(json.dumps(res.get("qc"), indent=1))
    if "primary" in res:
        print("PRIMARY", json.dumps(res["primary"]))
