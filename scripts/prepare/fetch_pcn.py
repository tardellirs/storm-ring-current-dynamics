"""Hourly PC(N) index and AU/AL from OMNI2 (SPDF), read by scripts/mechanism.py polar_cap and
scripts/solar_activity.py activity_balance.
Writes data/indices/pcn_hourly.parquet (columns PCN, AL2, AU2; hour h stored at h:30).
Usage: uv run python scripts/prepare/fetch_pcn.py 1996 2026"""
import io
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
URL = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_{y}.dat"


def fetch(y):
    raw = urllib.request.urlopen(URL.format(y=y), timeout=120).read().decode()
    a = np.loadtxt(io.StringIO(raw), usecols=(0, 1, 2, 51, 52, 53))   # words 52-54: PC(N), AL, AU
    t = (pd.to_datetime(a[:, 0].astype(int).astype(str), format="%Y") + pd.to_timedelta(a[:, 1] - 1, unit="D")
         + pd.to_timedelta(a[:, 2], unit="h") + pd.Timedelta("30min"))
    pcn = np.where(a[:, 3] >= 999, np.nan, a[:, 3])
    al = np.where(np.abs(a[:, 4]) >= 99999, np.nan, a[:, 4]); au = np.where(np.abs(a[:, 5]) >= 99999, np.nan, a[:, 5])
    return pd.DataFrame({"PCN": pcn, "AL2": al, "AU2": au}, index=t)


if __name__ == "__main__":
    y0, y1 = int(sys.argv[1]), int(sys.argv[2])
    df = pd.concat([fetch(y) for y in range(y0, y1 + 1)]).sort_index()
    df = df[~df.index.duplicated()]
    df.to_parquet(ROOT / "data" / "indices" / "pcn_hourly.parquet")
    print(df.notna().mean().round(3).to_dict(), df.index[0], df.index[-1])
    print(df.resample("YS").count().PCN.to_dict())
