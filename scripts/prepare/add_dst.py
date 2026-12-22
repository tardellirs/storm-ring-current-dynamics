"""Download the hourly Dst (Kyoto, via SPDF OMNI2) and add it to the 5-min table.

Used only for robustness checks: Dst carries the secular baseline correction
criticized by Temerin and Li (2015). The value of hour h (mean of h:00 to
h:59) is placed at h:30 and linearly interpolated onto the 5-min grid, only
between consecutive valid hours.

Writes data/indices/dst_hourly.parquet and the Dst column of
data/proc/omni_5min_YYYY.parquet. Afterwards, re-run events.py and
sir_hss.py (they create dst_valid, dst_min and dst_base).

Usage: uv run python scripts/prepare/add_dst.py 1981 2026
"""

import io
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
IDX = ROOT / "data" / "indices"
PROC = Path(os.environ.get("RC_PROC", ROOT / "data" / "proc"))
URL = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_{y}.dat"


def fetch(y):
    raw = urllib.request.urlopen(URL.format(y=y), timeout=120).read().decode()
    a = np.loadtxt(io.StringIO(raw), usecols=(0, 1, 2, 40))
    t = (pd.to_datetime(a[:, 0].astype(int).astype(str), format="%Y")
         + pd.to_timedelta(a[:, 1] - 1, unit="D") + pd.to_timedelta(a[:, 2], unit="h"))
    dst = np.where(np.abs(a[:, 3]) >= 99999, np.nan, a[:, 3])
    return pd.Series(dst, index=t, name="Dst")


def main(y0, y1):
    IDX.mkdir(parents=True, exist_ok=True)
    s = pd.concat([fetch(y) for y in range(y0, y1 + 1)]).sort_index()
    s = s[~s.index.duplicated()]
    s.to_frame().to_parquet(IDX / "dst_hourly.parquet")
    print(f"Dst: {len(s)} hours, valid {s.notna().mean():.3f}, {s.index[0]} to {s.index[-1]}")
    c = s.copy()
    c.index = c.index + pd.Timedelta("30min")
    for y in range(y0, y1 + 1):
        f = PROC / f"omni_5min_{y}.parquet"
        if not f.exists():
            continue
        base = pd.read_parquet(f).drop(columns=["Dst"], errors="ignore")
        seg = c[(c.index >= base.index[0] - pd.Timedelta("2h")) & (c.index <= base.index[-1] + pd.Timedelta("2h"))]
        grid = seg.index.union(base.index)
        # limit=11: fill only between consecutive hours (12 steps of 5 min)
        v = seg.reindex(grid).interpolate("time", limit=11, limit_area="inside").reindex(base.index)
        base["Dst"] = v.astype(np.float32)
        base.to_parquet(f, compression="zstd")
        ok = base[["Dst", "SYM_H"]].dropna()
        print(f"{y}: Dst valid {base['Dst'].notna().mean():.3f}; corr with SYM-H {ok.corr().iloc[0, 1]:.3f}; "
              f"mean Dst-SYM-H {(ok.Dst - ok.SYM_H).mean():+.1f} nT", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
