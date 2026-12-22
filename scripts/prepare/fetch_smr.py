"""Download SMR (Newell and Gjerloev 2012) and SME/SML from SuperMAG at 1-min resolution.

API: https://supermag.jhuapl.edu/services/indices.php (requires a registered
SuperMAG user name, passed as 'logon'; no password). The maximum window per
request is 20 to 25 days, so the data are downloaded in 15-day chunks, one
at a time.

Fields: smr, smrnum (number of stations), smr00/06/12/18 (SMR by local-time
sector, centered at 00, 06, 12 and 18 MLT; measures the partial-ring
asymmetry), smrnum00..18, SME, SML, SMEnum. The default SuperMAG baseline is
used (Gjerloev 2012). One parquet file per year in data/indices/.

Usage:  uv run python scripts/prepare/fetch_smr.py LOGON 1981 2026
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "indices"
URL = "https://supermag.jhuapl.edu/services/indices.php"
KEYS = "smr,smrnum,smrlt,ltnum,sme,sml"  # smrlt -> smr00/06/12/18; ltnum -> smrnum00..18
CHUNK = pd.Timedelta("15D")


def get_chunk(logon: str, t0: pd.Timestamp, t1: pd.Timestamp) -> pd.DataFrame:
    ext = int((t1 - t0).total_seconds())
    q = (f"{URL}?python&nohead&start={t0:%Y-%m-%dT%H:%M}&logon={logon}"
         f"&extent={ext:012d}&indices={KEYS}")
    for k in range(6):
        try:
            r = requests.get(q, timeout=300)
            r.raise_for_status()
            txt = r.text.strip()
            if txt.startswith("ERROR"):
                raise RuntimeError(txt)
            if not txt.startswith("["):
                # "OK" or empty: no data in this chunk
                return pd.DataFrame()
            return pd.DataFrame(json.loads(txt))
        except Exception as e:  # noqa: BLE001
            print(f"  {t0:%Y-%m-%d}: attempt {k+1} failed ({e})", flush=True)
            time.sleep(10 * (k + 1))
    raise RuntimeError(f"request failed for chunk starting {t0}")


def fetch_year(logon: str, year: int) -> pd.DataFrame:
    t0, tend = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year+1}-01-01")
    # Do not request future data: the current year ends yesterday
    tend = min(tend, pd.Timestamp.now().normalize() - pd.Timedelta("1D"))
    parts = []
    while t0 < tend:
        t1 = min(t0 + CHUNK, tend)
        parts.append(get_chunk(logon, t0, t1))
        t0 = t1
        time.sleep(0.5)
    d = pd.concat([p for p in parts if len(p)], ignore_index=True)
    if d.empty:
        return d
    d.columns = [c.lower() for c in d.columns]
    d.index = pd.to_datetime(d.pop("tval"), unit="s")
    d.index.name = "time"
    d = d[~d.index.duplicated()].sort_index()
    # SuperMAG fill values (999999) become NaN
    d = d.apply(pd.to_numeric, errors="coerce").astype(np.float32)
    d = d.mask(d.abs() >= 999998)
    return d


def main(logon: str, y0: int, y1: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for year in range(y0, y1 + 1):
        dest = OUT / f"supermag_1min_{year}.parquet"
        if dest.exists():
            print(f"{year}: already exists", flush=True)
            continue
        t = time.time()
        d = fetch_year(logon, year)
        if d.empty:
            print(f"{year}: no data", flush=True)
            continue
        d.to_parquet(dest, compression="zstd")
        print(f"{year}: {len(d)} rows, {dest.stat().st_size/1e6:.1f} MB, {time.time()-t:.0f} s, "
              f"SMR valid {d['smr'].notna().mean():.3f}, stations (median) {d['smrnum'].median():.0f}",
              flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
