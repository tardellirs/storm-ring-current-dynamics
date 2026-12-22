"""Download the high-resolution (1-min) OMNI data from SPDF, year by year, by streaming.

Each annual ASCII file (~150 MB) is written to a temporary file that is
deleted right after it is read; only the useful columns are kept, as float32,
in a zstd-compressed parquet file (~17 MB per year). Fill values become NaN.

Usage:  uv run python scripts/prepare/fetch_omni.py 1981 2026
"""

import tempfile
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

URL = "https://spdf.gsfc.nasa.gov/pub/data/omni/high_res_omni/omni_min{year}.asc"
OUT = Path(__file__).resolve().parents[2] / "data" / "omni"

# The 46 fields, in the order of hroformat.txt
NAMES = [
    "year", "doy", "hour", "minute", "imf_sc", "sw_sc", "n_imf", "n_sw",
    "pct_interp", "timeshift", "rms_timeshift", "rms_pfn", "dbot1",
    "B", "Bx", "By_gse", "Bz_gse", "By", "Bz", "rms_B", "rms_Bvec",
    "V", "Vx", "Vy", "Vz", "N", "T", "P", "E", "beta", "MA",
    "x_sc", "y_sc", "z_sc", "bsn_x", "bsn_y", "bsn_z",
    "AE", "AL", "AU", "SYM_D", "SYM_H", "ASY_D", "ASY_H", "PCN", "Mms",
]

KEEP = [
    "imf_sc", "sw_sc", "pct_interp",
    "B", "Bx", "By_gse", "Bz_gse", "By", "Bz", "rms_Bvec",
    "V", "Vx", "Vy", "Vz", "N", "T", "P", "E", "beta", "MA", "Mms",
    "AE", "AL", "SYM_H", "ASY_H",
]

# Fill value per column (all 9...9 at the field width)
FILL = {
    "imf_sc": 99, "sw_sc": 99, "pct_interp": 999,
    "B": 9999.99, "Bx": 9999.99, "By_gse": 9999.99, "Bz_gse": 9999.99,
    "By": 9999.99, "Bz": 9999.99, "rms_Bvec": 9999.99,
    "V": 99999.9, "Vx": 99999.9, "Vy": 99999.9, "Vz": 99999.9,
    "N": 999.99, "T": 9999999.0, "P": 99.99, "E": 999.99, "beta": 999.99,
    "MA": 999.9, "Mms": 99.9,
    "AE": 99999, "AL": 99999, "SYM_H": 99999, "ASY_H": 99999,
}


def fetch_year(year: int) -> pd.DataFrame:
    usecols = [NAMES.index(c) for c in ["year", "doy", "hour", "minute"] + KEEP]
    with tempfile.NamedTemporaryFile(suffix=".asc") as tmp:
        for attempt in range(5):
            try:
                with requests.get(URL.format(year=year), stream=True, timeout=300) as r:
                    r.raise_for_status()
                    tmp.seek(0)
                    tmp.truncate()
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        tmp.write(chunk)
                tmp.flush()
                break
            except requests.RequestException as e:
                print(f"{year}: attempt {attempt+1} failed ({e}); retrying", flush=True)
                time.sleep(10 * (attempt + 1))
        else:
            raise RuntimeError(f"failed to download {year}")
        df = pd.read_csv(
            tmp.name, sep=r"\s+", header=None, names=NAMES, usecols=usecols,
            dtype=np.float64, engine="c",
        )
    t = (pd.to_datetime(df["year"].astype(int).astype(str), format="%Y")
         + pd.to_timedelta(df["doy"] - 1, unit="D")
         + pd.to_timedelta(df["hour"], unit="h")
         + pd.to_timedelta(df["minute"], unit="min"))
    out = pd.DataFrame(index=pd.DatetimeIndex(t, name="time"))
    for c in KEEP:
        v = df[c].to_numpy()
        v = np.where(np.abs(v) >= FILL[c] * 0.999, np.nan, v)
        out[c] = v.astype(np.float32)
    return out


def main(y0: int, y1: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for year in range(y0, y1 + 1):
        dest = OUT / f"omni_1min_{year}.parquet"
        if dest.exists():
            print(f"{year}: already exists, skipping", flush=True)
            continue
        t0 = time.time()
        df = fetch_year(year)
        df.to_parquet(dest, compression="zstd")
        cov = df[["Bz", "V", "N", "SYM_H"]].notna().mean().round(3).to_dict()
        print(f"{year}: {len(df)} rows, {dest.stat().st_size/1e6:.1f} MB, "
              f"{time.time()-t0:.0f} s, coverage {cov}", flush=True)
        del df


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
