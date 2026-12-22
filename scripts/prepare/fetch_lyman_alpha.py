"""Composite solar Lyman-alpha irradiance (Machol et al., 2019) from LASP LISIRD, read by scripts/activity_clock.py.
Writes data/ext/lyman_alpha/composite_lyman_alpha.csv as served (time in days since 1947-01-01T12:00, W/m^2).
Usage: uv run python scripts/prepare/fetch_lyman_alpha.py"""
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
URL = "https://lasp.colorado.edu/lisird/latis/dap/composite_lyman_alpha.csv"

if __name__ == "__main__":
    out = ROOT / "data" / "ext" / "lyman_alpha" / "composite_lyman_alpha.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = urllib.request.urlopen(URL, timeout=300).read()
    out.write_bytes(raw)
    print(f"{out}: {len(raw.splitlines()) - 1} days")
