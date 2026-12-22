"""Build the 5-min table of derived quantities from the 1-min OMNI data.

Design choices:
- Coupling functions are computed at 1 min and only then averaged to 5 min.
  For VBs there are two versions: 'VBs' (rectify at 1 min, then average) and
  'VBs_avg' (average V and Bz over 5 min, then rectify). Their difference
  measures the injection by Bz fluctuations shorter than 5 min, a cheap test
  of the Alfvenic term of Saiz and Cid (2025).
- Alfvenic term: Q_A = sqrt(N) * dv2 * B, where dv2 is the sum of the
  variances of Vx, Vy and Vz in a 60-min running window (following Saiz and
  Cid, who use the mean-square velocity fluctuation). Alfvenicity sigma_c is
  the normalized correlation between dv and db/sqrt(mu0 rho) in the same
  window (Grappin et al. 1982). The window is CAUSAL (the preceding 60 min):
  a centered window would make Q_A(t) depend on the wind up to t+60 min, so
  Q_A would "predict" future VBs.
- VBs_avg uses only the minutes in which V and Bz are both valid, the same
  ones that enter VBs, so that VBs_sub = VBs - VBs_avg does not mix samples.
- A 5-min average requires at least 3 valid minutes out of 5.
- Solar wind speed V is interpolated linearly across gaps of up to 3 h (180 min) before
  the coupling functions are computed. Most solar wind gaps, and most of the excess of gaps in
  Cycle 24 (when OMNI relies mostly on Wind), are plasma gaps with the IMF present, and V varies
  slowly; Bz, N and P are not filled. RC_VFILL_MIN=0 in the environment builds a base
  without this interpolation (sensitivity test).
- Each year is processed with 1 day of margin from the neighboring years, so
  that rolling windows are not truncated at the turn of the year.

Units: V km/s, B nT, N cm^-3, P nPa, VBs and E_KL in mV/m,
dPhi/dt in the units of Newell et al. (2007) divided by 1e3.

Usage:  uv run python scripts/prepare/build_5min.py 1981 2026
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OMNI = ROOT / "data" / "omni"
OUT = Path(os.environ.get("RC_PROC", ROOT / "data" / "proc"))

VFILL_MIN = int(os.environ.get("RC_VFILL_MIN", 180))  # max gap (min) over which V is interpolated
MU0 = 4e-7 * np.pi
MP = 1.6726e-27


def load_padded(year: int) -> pd.DataFrame:
    parts = []
    for y in (year - 1, year, year + 1):
        f = OMNI / f"omni_1min_{y}.parquet"
        if f.exists():
            d = pd.read_parquet(f)
            if y == year - 1:
                d = d.loc[d.index >= pd.Timestamp(f"{year}-01-01") - pd.Timedelta("1D")]
            elif y == year + 1:
                d = d.loc[d.index < pd.Timestamp(f"{year+1}-01-01") + pd.Timedelta("1D")]
            parts.append(d)
    return pd.concat(parts).sort_index()


def derive_1min(d: pd.DataFrame) -> pd.DataFrame:
    if VFILL_MIN:
        d = d.copy()
        d["V"] = d["V"].interpolate(limit=VFILL_MIN, limit_area="inside")
    V, Bz, By, B, N, P = (d[c].astype(np.float64) for c in ["V", "Bz", "By", "B", "N", "P"])
    BT = np.hypot(By, Bz)
    theta = np.arctan2(By, Bz)  # IMF clock angle
    s2 = np.sin(theta / 2) ** 2
    out = pd.DataFrame(index=d.index)
    out["VBs"] = V * np.clip(-Bz, 0, None) * 1e-3                    # mV/m
    out["Ey"] = -V * Bz * 1e-3                                       # mV/m, signed
    out["EKL"] = V * BT * s2 * 1e-3                                  # Kan e Lee (1979)
    out["dPhi"] = (V ** (4 / 3)) * (BT ** (2 / 3)) * (s2 ** (4 / 3)) * 1e-3  # Newell (2007)
    out["dPhiP"] = out["dPhi"] * np.sqrt(P)                          # Newell-P
    out["sqrtP"] = np.sqrt(P)
    # Fluctuations in a causal 60-min window (past samples only)
    w = dict(window=60, center=False, min_periods=40)
    vx, vy, vz = (d[c].astype(np.float64) for c in ["Vx", "Vy", "Vz"])
    bx, by, bz = (d[c].astype(np.float64) for c in ["Bx", "By_gse", "Bz_gse"])
    dv = [x - x.rolling(**w).mean() for x in (vx, vy, vz)]
    dv2 = sum(x.pow(2).rolling(**w).mean() for x in dv)              # (km/s)^2
    # b in Alfven-speed units: B/sqrt(mu0 rho), in km/s
    rho = N * 1e6 * MP
    scale = 1e-9 / np.sqrt(MU0 * rho) / 1e3
    db = [(x - x.rolling(**w).mean()) * scale for x in (bx, by, bz)]
    db2 = sum(x.pow(2).rolling(**w).mean() for x in db)
    cross = sum((a * b).rolling(**w).mean() for a, b in zip(dv, db))
    out["dv2"] = dv2
    # The sign depends on the field polarity (Bx); only the magnitude matters
    out["sigma_c"] = (2 * cross / (dv2 + db2)).abs()
    out["QA"] = np.sqrt(N) * dv2 * B * 1e-3                          # Saiz and Cid (2025), without the constant
    for c in ["V", "N", "B", "Bz", "By", "P", "T", "beta", "MA", "Mms", "AE", "AL", "SYM_H", "ASY_H",
              "imf_sc", "sw_sc", "pct_interp"]:
        out[c] = d[c].astype(np.float64)
    # V and Bz restricted to the minutes where both exist (for VBs_avg)
    both = V.notna() & Bz.notna()
    out["_Vj"] = V.where(both)
    out["_Bzj"] = Bz.where(both)
    return out


def to_5min(x: pd.DataFrame) -> pd.DataFrame:
    r = x.resample("5min", label="left", closed="left")
    m = r.mean()
    n = r.count()
    m = m.where(n >= 3)
    # "Average, then rectify" version for the sub-5-min fluctuation test
    m["VBs_avg"] = m["_Vj"] * np.clip(-m["_Bzj"], 0, None) * 1e-3
    m = m.drop(columns=["_Vj", "_Bzj"])
    # Dominant spacecraft in the window (mode); used to detect monitor changes
    for c in ["imf_sc", "sw_sc"]:
        m[c] = r[c].agg(lambda s: s.mode().iloc[0] if s.notna().any() else np.nan)
    return m


def main(y0: int, y1: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for year in range(y0, y1 + 1):
        dest = OUT / f"omni_5min_{year}.parquet"
        if not (OMNI / f"omni_1min_{year}.parquet").exists():
            print(f"{year}: no 1-min OMNI file, skipping", flush=True)
            continue
        d = load_padded(year)
        m = to_5min(derive_1min(d))
        m = m.loc[(m.index >= f"{year}-01-01") & (m.index < f"{year+1}-01-01")].astype(np.float32)
        m.index.name = "time"
        m.to_parquet(dest, compression="zstd")
        print(f"{year}: {len(m)} rows; VBs valid {m['VBs'].notna().mean():.2f}; "
              f"SYM-H valid {m['SYM_H'].notna().mean():.2f}; {dest.stat().st_size/1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
