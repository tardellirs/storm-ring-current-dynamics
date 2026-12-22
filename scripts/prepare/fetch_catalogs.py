"""Download the solar wind driver catalogs read by catalogs.py.

- Richardson and Cane list of near-Earth interplanetary CMEs (1996 onward), as the HTML
  table published by the ACE Science Center:
  https://izw1.caltech.edu/ACE/ASC/DATA/level3/icmetable2.htm  (doi:10.7910/DVN/C2MHTH)
  The list is revised over time; the paper used the July 2026 revision. A snapshot of the
  derived intervals is in the Zenodo data package (see docs/data.md).
- IKI catalog of large-scale solar wind types (Yermolaev et al., 2009), hourly interval
  files per year: http://www.iki.rssi.ru/pub/omni/catalog/{year}/{year}int.txt
- CelesTrak space weather file (daily F10.7, including the 81-day centred and trailing means):
  https://celestrak.org/SpaceData/SW-All.csv. The file is updated daily; the paper used the
  copy of 18 December 2026, archived in the data package.

Writes data/catalogs/rc_icme_table.htm, data/catalogs/iki/{year}int.txt and
data/ext/SW-All.csv. Existing files are kept.

Usage: uv run python scripts/prepare/fetch_catalogs.py 1976 2024
"""

import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
CAT = ROOT / "data" / "catalogs"
RC_URL = "https://izw1.caltech.edu/ACE/ASC/DATA/level3/icmetable2.htm"
IKI_URL = "http://www.iki.rssi.ru/pub/omni/catalog/{year}/{year}int.txt"
SW_URL = "https://celestrak.org/SpaceData/SW-All.csv"


def get(url: str, dest: Path, tries: int = 4) -> None:
    if dest.exists():
        print(f"{dest.name}: already exists")
        return
    for k in range(tries):
        try:
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            dest.write_bytes(r.content)
            print(f"{dest.name}: {len(r.content) / 1e3:.0f} kB")
            return
        except requests.RequestException as e:
            print(f"{dest.name}: attempt {k + 1} failed ({e}); retrying", flush=True)
            time.sleep(10 * (k + 1))
    raise RuntimeError(f"failed to download {url}")


def main(y0: int, y1: int) -> None:
    (CAT / "iki").mkdir(parents=True, exist_ok=True)
    get(RC_URL, CAT / "rc_icme_table.htm")
    for year in range(y0, y1 + 1):
        get(IKI_URL.format(year=year), CAT / "iki" / f"{year}int.txt")
    (ROOT / "data" / "ext").mkdir(parents=True, exist_ok=True)
    get(SW_URL, ROOT / "data" / "ext" / "SW-All.csv")


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
