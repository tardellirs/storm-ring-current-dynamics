"""Assemble the data package archived on Zenodo (see docs/data.md).

Copies the 5-min solar wind base without the geomagnetic index columns (which are not
redistributed), the event tables and the converted driver catalogs, writes a README with
column descriptions and a SHA-256 manifest.

Usage: uv run python tools/build_data_package.py OUT_DIR
"""

import hashlib
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

# Columns of the 5-min base that come from geomagnetic indices (Kyoto WDC, SuperMAG)
INDEX_COLS = {"AE", "AL", "SYM_H", "ASY_H", "SMR", "SMR00", "SMR06", "SMR12", "SMR18", "SMRnum",
              "SME", "SML", "Dst"}

SW_DOC = {
    "VBs": "rectified dawn-dusk electric field V*max(-Bz,0), rectified at 1 min then averaged (mV/m)",
    "VBs_avg": "V and Bz averaged to 5 min first, then rectified (mV/m)",
    "Ey": "dawn-dusk electric field -V*Bz (mV/m)",
    "EKL": "Kan and Lee (1979) field V*B_T*sin^2(theta/2) (mV/m)",
    "dPhi": "Newell et al. (2007) coupling V^(4/3) B_T^(2/3) sin^(8/3)(theta/2), divided by 1e3",
    "dPhiP": "Newell-P: dPhi * sqrt(P)",
    "sqrtP": "square root of the dynamic pressure (nPa^0.5)",
    "dv2": "sum of the variances of Vx, Vy, Vz over a causal 60-min window (km^2/s^2)",
    "sigma_c": "absolute normalized cross-helicity over a causal 60-min window",
    "QA": "Alfvenic term sqrt(N)*dv2*B of Saiz and Cid (2025), without their constant, divided by 1e3",
    "V": "flow speed (km/s)", "N": "proton density (cm^-3)", "B": "field magnitude (nT)",
    "Bz": "IMF Bz, GSM (nT)", "By": "IMF By, GSM (nT)", "P": "dynamic pressure (nPa)",
    "T": "proton temperature (K)", "beta": "plasma beta", "MA": "Alfven Mach number",
    "Mms": "magnetosonic Mach number", "imf_sc": "OMNI spacecraft ID for the IMF",
    "sw_sc": "OMNI spacecraft ID for the plasma", "pct_interp": "OMNI percent interpolation",
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(out: Path) -> None:
    (out / "solar_wind_5min").mkdir(parents=True, exist_ok=True)
    (out / "events").mkdir(exist_ok=True)
    (out / "catalogs").mkdir(exist_ok=True)
    cols = None
    for f in sorted((DATA / "proc").glob("omni_5min_*.parquet")):
        d = pd.read_parquet(f)
        d = d[[c for c in d.columns if c not in INDEX_COLS]]
        cols = list(d.columns)
        d.to_parquet(out / "solar_wind_5min" / f.name, compression="zstd")
    for f in sorted((DATA / "proc").glob("events_thr*.parquet")):
        pd.read_parquet(f).to_parquet(out / "events" / f.name, compression="zstd")
    for name in ("rc_icme.parquet", "drivers_rc.parquet", "iki_intervals.parquet"):
        pd.read_parquet(DATA / "catalogs" / name).to_parquet(out / "catalogs" / name, compression="zstd")
    (out / "solar_activity").mkdir(exist_ok=True)
    shutil.copyfile(DATA / "ext" / "SW-All.csv", out / "solar_activity" / "SW-All.csv")
    ev_cols = list(pd.read_parquet(out / "events" / "events_thr1.parquet").columns)

    readme = ["# Data package for \"Ring Current Indices Recover for Longer at High Solar Activity\"", "",
              "Built by `tools/build_data_package.py` from the repository storm-ring-current-dynamics. "
              "Sources, versions and terms are in the repository's `docs/data.md`. "
              "Geomagnetic indices are not included; per-event index summaries are in the event tables.", "",
              "## solar_wind_5min/omni_5min_YYYY.parquet", "",
              "5-min values (left-labelled, UTC), the mean of 1-min OMNI values when at least 3 of 5 are valid.", ""]
    readme += [f"- `{c}`: {SW_DOC.get(c, '')}" for c in cols]
    readme += ["", "## events/events_thr{0.5,1,2}.parquet", "",
               "Events selected by solar wind forcing: an episode starts when the 1-h centred mean of VBs "
               "reaches the threshold (mV/m) and lasts at least 2 h; see scripts/prepare/events.py and scripts/prepare/sir_hss.py "
               "for every column. Columns:", "", ", ".join(f"`{c}`" for c in ev_cols), "",
               "## catalogs/", "",
               "- `rc_icme.parquet`: Richardson and Cane ICME list (July 2026 revision) as intervals",
               "- `drivers_rc.parquet`: sheath and ICME intervals derived from it",
               "- `iki_intervals.parquet`: IKI large-scale solar wind types (Yermolaev et al., 2009) as intervals", "",
               "## solar_activity/SW-All.csv", "",
               "CelesTrak space weather file (copy of 18 December 2026) with the daily F10.7 flux; "
               "the analyses use its 81-day centred mean (rc.data.f107_series).", ""]
    (out / "README.md").write_text("\n".join(readme))
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (out / "SHA256SUMS").write_text("".join(f"{sha256(p)}  {p.relative_to(out)}\n" for p in files))
    print(f"{len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.0f} MB in {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
