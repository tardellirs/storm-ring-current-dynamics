"""Select events by the FORCING (never by the index) and label the driver.

A forcing episode is a contiguous interval with VBs (1-h centered running
mean) >= THR mV/m. Intervals separated by less than MERGE_H = 3 hours are
merged, and episodes shorter than MIN_DUR_H hours are discarded.

Windows:
  w_start = max(f_start - PRE_H, end of the previous forcing)
  w_end   = min(f_end + POST_H, w_start of the next event)
The window therefore never cuts through its own forcing, the pre-window never
contains forcing from another episode (including discarded short ones), and
windows do not overlap. The pre-window can last from 3 to 6 h. The residual
ring current of a preceding event is handled in the fit (rc.estimator: X*(t0) != 0
decays towards u_e). 'prev_gap_h' and 'pre_vbs_max' flag isolated events for
robustness checks.

The event driver is the solar-wind type that contributes most of the
integrated VBs during the episode. Sources: Richardson and Cane (R&C) and
IKI. A single rule applies to all years:
  'icme', 'sheath'  from R&C only (covers 1996 to RC_END); before 1996, from IKI
  'ambiguous'       R&C marks nothing but IKI marks ejecta/MC/sheath;
                    excluded from the driver contrasts
  'sir_hss'         IKI CIR or SWfast (outside R&C ICME/sheath)
  'other'           IKI slow wind, HCS, Rare
  'unknown'         no IKI coverage (> 50% of the episode in 'noData' or
                    outside the catalog) or after RC_END; sir_hss.py fills it
                    with the classifier where R&C covers the period
'agree': R&C x IKI agreement where both cover the episode.

Usage: uv run python scripts/prepare/events.py [THR]   (default 1.0 mV/m)
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROC = Path(os.environ.get("RC_PROC", ROOT / "data" / "proc"))
CAT = ROOT / "data" / "catalogs"

MERGE_H, MIN_DUR_H, PRE_H, POST_H = 3, 2, 6, 72
RC_START = pd.Timestamp("1996-01-01")  # start of the Richardson and Cane list
CYCLES = [("SC22", "1986-09-01", "1996-08-01"), ("SC23", "1996-08-01", "2008-12-01"),
          ("SC24", "2008-12-01", "2019-12-01"), ("SC25", "2019-12-01", "2031-01-01")]


def load_5min(y0=1981, y1=2026, cols=None) -> pd.DataFrame:
    fs = [PROC / f"omni_5min_{y}.parquet" for y in range(y0, y1 + 1)]
    return pd.concat([pd.read_parquet(f, columns=cols) for f in fs if f.exists()]).sort_index()


def cycle_of(t: pd.Series) -> pd.Series:
    out = pd.Series("pre", index=t.index, dtype=object)
    for name, a, b in CYCLES:
        out[(t >= a) & (t < b)] = name
    return out


def label_series(index: pd.DatetimeIndex) -> pd.DataFrame:
    """R&C and IKI labels for each instant of the index (binary search)."""

    def paint(intervals: pd.DataFrame, default: str) -> np.ndarray:
        arr = np.full(len(index), default, dtype=object)
        i0 = index.searchsorted(intervals["start"].values)
        i1 = index.searchsorted(intervals["end"].values)
        for a, b, lab in zip(i0, i1, intervals["label"].values):
            arr[a:b] = lab
        return arr

    rc = pd.read_parquet(CAT / "drivers_rc.parquet").sort_values("start")
    iki = pd.read_parquet(CAT / "iki_intervals.parquet")
    # Shocks are instantaneous; 'noData' means absence of catalog, not a wind type
    iki = iki[~iki["label"].isin(["IS", "ISa", "noData"])].sort_values("start")
    return pd.DataFrame({"rc": paint(rc, "none"), "iki": paint(iki, "nocat")}, index=index)


def classify(rc: str, iki: str) -> tuple[str, str]:
    c_rc = {"icme": "icme", "sheath": "sheath"}.get(rc, "none")
    c_iki = {"EJE": "icme", "MC": "icme", "SHE": "sheath", "CIR": "sir_hss",
             "SWfast": "sir_hss"}.get(iki, "other")
    return c_rc, c_iki


def main(thr: float = 1.0) -> None:
    cols = ["VBs", "SYM_H", "V", "N", "Bz", "imf_sc", "sw_sc"]
    _have = pd.read_parquet(PROC / "omni_5min_2015.parquet").columns
    idx_cols = ["SYM_H"] + [c for c in ("SMR", "Dst") if c in _have]
    d = load_5min(cols=cols + idx_cols[1:])
    rc_end = pd.read_parquet(CAT / "rc_icme.parquet")["icme_end"].max()
    vbs1h = d["VBs"].rolling("60min", center=True, min_periods=6).mean()
    on = (vbs1h >= thr).astype(int)
    edges = on.diff().fillna(on.iloc[0])
    starts = list(on.index[edges == 1])
    ends = list(on.index[edges == -1])
    if len(ends) < len(starts):
        ends.append(on.index[-1])
    # Merge episodes separated by less than MERGE_H hours
    merged = []
    for a_, b_ in zip(starts, ends):
        if merged and (a_ - merged[-1][1]) < pd.Timedelta(f"{MERGE_H}h"):
            merged[-1][1] = b_
        else:
            merged.append([a_, b_])
    allep = pd.DataFrame(merged, columns=["f_start", "f_end"])
    # End of the previous forcing, also counting the discarded short episodes
    allep["prev_end_any"] = allep["f_end"].shift(1)
    ep = allep[(allep["f_end"] - allep["f_start"]) >= pd.Timedelta(f"{MIN_DUR_H}h")].reset_index(drop=True)

    far_past = pd.Timestamp("1900-01-01")
    ep["w_start"] = np.maximum(ep["f_start"] - pd.Timedelta(f"{PRE_H}h"),
                               ep["prev_end_any"].fillna(far_past))
    nxt = ep["w_start"].shift(-1).fillna(pd.Timestamp("2100-01-01"))
    ep["w_end"] = np.minimum(ep["f_end"] + pd.Timedelta(f"{POST_H}h"), nxt)
    ep["prev_gap_h"] = (ep["f_start"] - ep["prev_end_any"]).dt.total_seconds() / 3600
    assert (ep["w_end"] >= ep["f_end"]).all()
    assert (ep["w_start"].iloc[1:].values >= ep["w_end"].iloc[:-1].values).all()

    lab = label_series(d.index)
    rows = []
    for i, e in ep.iterrows():
        f = d.loc[e["f_start"]:e["f_end"]]
        w = d.loc[e["w_start"]:e["w_end"]]
        L = lab.loc[e["f_start"]:e["f_end"]]
        vb = f["VBs"].fillna(0)
        # Driver: class with the largest integrated VBs in the episode
        cls = [classify(a, b) for a, b in zip(L["rc"], L["iki"])]
        s_rc = pd.Series(vb.values, index=[c[0] for c in cls]).groupby(level=0).sum()
        s_iki = pd.Series(vb.values, index=[c[1] for c in cls]).groupby(level=0).sum()
        drv_rc = s_rc.idxmax() if s_rc.max() > 0 else "none"
        drv_iki = s_iki.idxmax() if s_iki.max() > 0 else "other"
        iki_cov = (L["iki"] != "nocat").mean()
        # Single rule (see module docstring)
        if e["f_end"] > rc_end:
            driver = "unknown"
        elif e["f_start"] < RC_START:
            # Before R&C (SC22): IKI only; used only for the SC22 sensitivity check
            driver = drv_iki if iki_cov > 0.5 else "unknown"
        elif drv_rc in ("icme", "sheath"):
            driver = drv_rc
        elif iki_cov <= 0.5:
            driver = "unknown"
        elif drv_iki in ("icme", "sheath"):
            driver = "ambiguous"
        else:
            driver = drv_iki
        # Agreement is testable only when both lists cover the episode:
        # if R&C says ICME/sheath, IKI must say the same; if R&C says
        # nothing, IKI must not say ICME/sheath.
        if iki_cov <= 0.5:
            agree = np.nan
        elif drv_rc in ("icme", "sheath"):
            agree = drv_rc == drv_iki
        else:
            agree = drv_iki not in ("icme", "sheath")
        rows.append(dict(
            event=i, f_start=e["f_start"], f_end=e["f_end"], w_start=e["w_start"], w_end=e["w_end"],
            dur_h=(e["f_end"] - e["f_start"]).total_seconds() / 3600,
            vbs_max=vbs1h.loc[e["f_start"]:e["f_end"]].max(),
            vbs_int=vb.sum() * 5 / 60,  # mV/m * h
            vbs_valid=f["VBs"].notna().mean(),
            **{f"{c.lower()}_valid": w[c].notna().mean() for c in idx_cols},
            **{f"{c.lower()}_min": w[c].min() for c in idx_cols},
            **{f"{c.lower()}_base": w.loc[:e["f_start"], c].median() for c in idx_cols},
            pre_vbs_max=vbs1h.loc[e["w_start"]:e["f_start"]].max(), prev_gap_h=e["prev_gap_h"],
            driver=driver, driver_rc=drv_rc, driver_iki=drv_iki,
            agree=agree, iki_cov=iki_cov, after_rc_end=bool(e["f_end"] > rc_end),
            sc=f["sw_sc"].mode().iloc[0] if f["sw_sc"].notna().any() else np.nan,
        ))
    ev = pd.DataFrame(rows)
    ev["cycle"] = cycle_of(ev["f_start"]).values
    out = PROC / f"events_thr{thr:g}.parquet"
    ev.to_parquet(out)
    print(f"{len(ev)} events (threshold {thr} mV/m) -> {out.name}")
    good = ev[(ev.vbs_valid >= 0.8) & (ev.sym_h_valid >= 0.95)]
    print(f"with good data (VBs >= 80%, SYM-H >= 95%): {len(good)}")
    print(pd.crosstab(good["cycle"], good["driver"], margins=True).to_string())
    a = good.dropna(subset=["agree"])
    print("\nR&C x IKI agreement:", round(a["agree"].astype(bool).mean(), 2),
          "| only where R&C marks ICME/sheath:",
          round(a.loc[a.driver_rc.isin(["icme", "sheath"]), "agree"].astype(bool).mean(), 2))


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)
