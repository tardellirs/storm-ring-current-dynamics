"""Sensitivity to the interpolation of solar wind speed.

Run on an analysis base built without the interpolation (RC_VFILL_MIN=0, see the Makefile target
nofill): same_events fits the same events with VBs from that base and with VBs rebuilt from 1-min
OMNI with V interpolated across gaps of up to 3 h.

Usage: RC_PROC=data/proc_nofill RC_RESULTS=results/no_v_interpolation uv run python scripts/sensitivity_vfill.py same_events
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rc import analysis as A  # noqa: E402
from rc import events as EV  # noqa: E402
from rc.data import RESULTS  # noqa: E402
from rc.analysis import cycle_fit, data, dump, say, show  # noqa: E402
from rc.data import ROOT  # noqa: E402
from rc.events import evc_common  # noqa: E402

OUT = RESULTS / "sensitivity"
A.OUT = OUT
WORKERS = 15


# ------------------------------------------------------------------ same events
def vbs_filled(years, limit_min=180):
    """VBs rebuilt from 1-min OMNI with V interpolated across gaps of up to limit_min minutes
    (V varies slowly; most SC24 VBs gaps are plasma gaps with the IMF present). 5-min mean of
    the 1-min values when at least 3 of 5 are valid, left-labelled, as in build_5min.py."""
    parts = []
    for y in years:
        f = ROOT / "data" / "omni" / f"omni_1min_{y}.parquet"
        if f.exists():
            parts.append(pd.read_parquet(f, columns=["V", "Bz"]))
    m = pd.concat(parts).sort_index()
    V = m.V.astype(float).interpolate(limit=limit_min, limit_area="inside")
    vbs = V * np.clip(-m.Bz.astype(float), 0, None) * 1e-3
    r = vbs.resample("5min", label="left", closed="left")
    out = r.mean().where(r.count() >= 3)
    return out


def cmd_same_events(a):
    ev = evc_common(a.index)
    d = data(ev, [a.index])
    years = range(ev.w_start.dt.year.min() - 1, ev.w_end.dt.year.max() + 1)
    vf = vbs_filled(years).reindex(d.index)
    d2 = d.copy()
    miss = d2.VBs.isna()
    d2["VBs"] = d2["VBs"].astype("float64").where(~miss, vf.astype("float64"))
    summ = {"missing": {}}
    for c, g in ev.groupby("cycle"):
        idx = np.concatenate([d.index.get_indexer(pd.date_range(x, y, freq="5min")) for x, y in zip(g.w_start, g.w_end)])
        idx = idx[idx >= 0]
        summ["missing"][c] = {"before": float(d.VBs.iloc[idx].isna().mean()), "after": float(d2.VBs.iloc[idx].isna().mean())}
    say(f"vfill {a.index}: VBs missing in event windows {summ['missing']}")
    dump(f"same_events_{a.index}", summ)
    for tag, dd in (("orig", d), ("filled", d2)):
        summ[tag] = {}
        for dec in ("burton", "obm"):
            B = a.B if dec == "burton" else a.B // 2
            res = cycle_fit(f"vfill_{tag}_{dec}", ev, dd, a.index, ["VBs"], dec, B, 280_000)
            summ[tag][dec] = res
            show(f"vfill {tag} VBs {dec}", res)
            dump(f"same_events_{a.index}", summ)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=sorted(n[4:] for n in list(globals()) if n.startswith("cmd_")))
    ap.add_argument("--B", type=int, default=500, help="bootstrap replicates")
    ap.add_argument("--R", type=int, default=100, help="synthetic realizations")
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--index", default="SMR", help="SMR, SYM_H or Dst")
    ap.add_argument("--frac", type=float, default=1.0, help="random fraction of the events (quick tests)")
    a = ap.parse_args()
    WORKERS = A.WORKERS = a.workers
    EV.FRAC = a.frac
    OUT.mkdir(parents=True, exist_ok=True)
    say(f"\n===== {time.strftime('%Y-%m-%d %H:%M')} {a.cmd} B={a.B} R={a.R} index={a.index}")
    t0 = time.time()
    globals()[f"cmd_{a.cmd}"](a)
    say(f"done {a.cmd} ({(time.time() - t0) / 60:.1f} min)")
