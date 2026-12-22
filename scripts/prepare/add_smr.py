"""Add the SuperMAG indices to the 5-min table (5-min means of the 1-min data).

New columns in data/proc/omni_5min_YYYY.parquet:
  SMR, SMR00, SMR06, SMR12, SMR18 (local-time sectors), SMRnum, SME, SML.
Same rule as the base table: a mean requires at least 3 valid minutes out of
5; labels are left-aligned.
After running, re-run events.py and sir_hss.py (they create smr_valid,
smr_min and smr_base).

Usage: uv run python scripts/prepare/add_smr.py 1981 2026
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
IDX = ROOT / "data" / "indices"
PROC = Path(os.environ.get("RC_PROC", ROOT / "data" / "proc"))
REN = {"smr": "SMR", "smr00": "SMR00", "smr06": "SMR06", "smr12": "SMR12", "smr18": "SMR18",
       "smrnum": "SMRnum", "sme": "SME", "sml": "SML"}


def main(y0, y1):
    for y in range(y0, y1 + 1):
        f_idx, f_proc = IDX / f"supermag_1min_{y}.parquet", PROC / f"omni_5min_{y}.parquet"
        if not (f_idx.exists() and f_proc.exists()):
            print(f"{y}: missing files, skipping")
            continue
        s = pd.read_parquet(f_idx).rename(columns=REN)
        s = s[[c for c in REN.values() if c in s.columns]].astype(np.float64)
        r = s.resample("5min", label="left", closed="left")
        m = r.mean().where(r.count() >= 3)
        base = pd.read_parquet(f_proc).drop(columns=list(REN.values()), errors="ignore")
        base = base.join(m.astype(np.float32), how="left")
        base.to_parquet(f_proc, compression="zstd")
        ok = base[["SMR", "SYM_H"]].dropna()
        print(f"{y}: SMR valid {base['SMR'].notna().mean():.3f}; corr with SYM-H {ok.corr().iloc[0, 1]:.3f}; "
              f"mean SMR-SYM-H {(ok.SMR - ok.SYM_H).mean():+.1f} nT", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
