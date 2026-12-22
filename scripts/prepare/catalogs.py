"""Convert the solar-wind driver catalogs to intervals in a common format.

Outputs (data/catalogs/):
  rc_icme.parquet        Richardson & Cane (1996-2026): one row per ICME, with
                         the disturbance onset (shock/wave), the ICME start
                         and end, and the magnetic-cloud flag.
  iki_intervals.parquet  IKI catalog (Yermolaev et al. 2009), 1976-2024:
                         hourly intervals of solar-wind types.
  drivers_rc.parquet     Intervals labelled from R&C:
                         'sheath' = disturbance -> ICME start (when > 1 h),
                         'icme'   = ICME start -> ICME end.

IKI labels kept: SHE (sheath), EJE (ejecta), MC (magnetic cloud), CIR,
SWfast (fast stream), SWslow, HCS, Rare, IS/ISa (shocks), noData.
Labels with '?' (uncertain) are stored with the flag uncertain=True.
"""

from io import StringIO
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CAT = ROOT / "data" / "catalogs"


def _rc_time(s):
    """'1996/05/27 1500' -> Timestamp; tolerates suffixes and empty fields."""
    if not isinstance(s, str):
        return pd.NaT
    s = s.strip().split("(")[0].strip()
    parts = s.split()
    if len(parts) < 2:
        return pd.NaT
    d, hm = parts[0], parts[1][:4]
    try:
        return pd.Timestamp(f"{d.replace('/', '-')} {hm[:2]}:{hm[2:4]}")
    except ValueError:
        return pd.NaT


def parse_rc() -> pd.DataFrame:
    html = (CAT / "rc_icme_table.htm").read_text(encoding="latin-1")
    t = pd.read_html(StringIO(html))[0]
    # The table has repeated headers (start/end), so columns are selected by position:
    # 0 disturbance, 1 ICME start, 2 ICME end, 9 quality, 11 V_ICME,
    # 13 B, 14 MC flag (0, 1, 2), 15 minimum Dst.
    out = pd.DataFrame({
        "disturbance": t.iloc[:, 0].map(_rc_time),
        "icme_start": t.iloc[:, 1].map(_rc_time),
        "icme_end": t.iloc[:, 2].map(_rc_time),
    })
    num = lambda i: pd.to_numeric(t.iloc[:, i].astype(str).str.extract(r"(-?\d+\.?\d*)")[0],
                                  errors="coerce")
    out["quality"] = num(9)
    out["v_icme"] = num(11)
    out["b_icme"] = num(13)
    out["mc_flag"] = num(14)
    out["dst_rc"] = num(15)
    out = out.dropna(subset=["icme_start", "icme_end"]).reset_index(drop=True)
    # An end before the start is a typographical error in the source; drop and report
    bad = out["icme_end"] <= out["icme_start"]
    if bad.any():
        print(f"R&C: {bad.sum()} ICMEs with end <= start discarded")
    return out[~bad].reset_index(drop=True)


def rc_to_intervals(rc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in rc.iterrows():
        d = r["disturbance"]
        if pd.notna(d) and (r["icme_start"] - d) > pd.Timedelta("1h"):
            rows.append(("sheath", d, r["icme_start"], r["mc_flag"]))
        rows.append(("icme", r["icme_start"], r["icme_end"], r["mc_flag"]))
    return pd.DataFrame(rows, columns=["label", "start", "end", "mc_flag"])


def parse_iki() -> pd.DataFrame:
    frames = []
    for f in sorted((CAT / "iki").glob("*int.txt")):
        rows = []
        for line in f.read_text(errors="replace").splitlines():
            p = line.split()
            if len(p) < 14 or not p[0][0].isalpha():
                continue
            lab = p[0]
            y0, doy0, h0 = int(p[1]), int(p[2]), int(p[5])
            y1, doy1, h1 = int(p[7]), int(p[8]), int(p[11])
            start = pd.Timestamp(year=y0, month=1, day=1) + pd.Timedelta(days=doy0 - 1, hours=h0)
            # The end is the last hour included; the interval extends to the end of that hour
            end = pd.Timestamp(year=y1, month=1, day=1) + pd.Timedelta(days=doy1 - 1, hours=h1 + 1)
            rows.append((lab.rstrip("?"), lab.endswith("?"), start, end))
        frames.append(pd.DataFrame(rows, columns=["label", "uncertain", "start", "end"]))
    iki = pd.concat(frames, ignore_index=True).sort_values("start").reset_index(drop=True)
    return iki


def main():
    rc = parse_rc()
    rc.to_parquet(CAT / "rc_icme.parquet")
    rc_to_intervals(rc).to_parquet(CAT / "drivers_rc.parquet")
    iki = parse_iki()
    iki.to_parquet(CAT / "iki_intervals.parquet")
    print(f"R&C: {len(rc)} ICMEs, {rc['icme_start'].min()} to {rc['icme_end'].max()}; "
          f"MC (flag 2): {(rc['mc_flag'] == 2).sum()}")
    print(f"IKI: {len(iki)} intervals, {iki['start'].min()} to {iki['end'].max()}")
    dur = (iki["end"] - iki["start"]).dt.total_seconds() / 3600
    print(iki.assign(h=dur).groupby("label")["h"].agg(["count", "median"]).round(1).to_string())


if __name__ == "__main__":
    main()
