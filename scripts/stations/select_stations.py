"""Stratified subset of SuperMAG stations for the station test.

Candidates: stations with |magnetic latitude| <= 55 deg in meta/geometry.parquet (fetch.py geometry).
Category from the median over years: EQ |dip latitude| < 10; LOW 10 <= |mlat| < 30; MID 30 <= |mlat| <= 55.
Within each category, round-robin over cells (hemisphere x 90-deg sector of geographic longitude), taking in
each round the station with the longest record (months with data, 1996-2026) not yet chosen. The yearly-
baseline subset is the list --yearly (default: the 10 stations of the paper, four EQ, three LOW and three MID,
all among the selected stations); --yearly rank takes instead the first --yr-eq, --yr-low and --yr-mid
stations of each category in the order above.

Also cleans the geometry: a magnetic latitude of exactly 0 (or |mlat| > 90) is a SuperMAG missing value and is
filled from the station's other years, else from a centred dipole; a missing dip latitude is filled likewise,
else set to the magnetic latitude (it is used only for the EQ category).

Writes meta/geometry_clean.parquet and meta/selected.parquet (iaga, cat, rank, yearly, ...) and prints the
download budget in station-days (needs meta/plan_days.parquet from plan.py).
Defaults reproduce the 45 stations (12 EQ, 15 LOW, 18 MID) and the 10 yearly-baseline stations of the paper.
Usage: uv run python scripts/stations/select_stations.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rc import geo  # noqa: E402

META = ROOT / "data" / "supermag_stations" / "meta"
YEARLY = "KOU,GUA,MBO,KTB,KNY,SJG,KDU,MMB,BOU,LRM"  # yearly-baseline stations of the paper


def clean_geometry():
    G = pd.read_parquet(META / "geometry.parquet")
    G = G[G.glat.notna()].copy()
    bad = (G.mlat == 0) | (G.mlat.abs() > 90)
    G["mlat_src"] = np.where(bad | G.mlat.isna(), "fill", "supermag")
    G.loc[bad, "mlat"] = np.nan
    G["mlat"] = G.groupby("iaga").mlat.transform(lambda x: x.fillna(x.median()))
    m = G.mlat.isna()
    if m.any():
        plat, plon = geo.pole(G.loc[m, "year"].to_numpy(float))
        la, lo = np.radians(G.loc[m, "glat"].to_numpy(float)), np.radians(G.loc[m, "glon"].to_numpy(float))
        G.loc[m, "mlat"] = np.degrees(np.arcsin(np.sin(la) * np.sin(plat) + np.cos(la) * np.cos(plat) * np.cos(lo - plon)))
        G.loc[m, "mlat_src"] = "dipole"
    G["dip_lat"] = G.groupby("iaga").dip_lat.transform(lambda x: x.fillna(x.median()))
    G["dip_lat"] = G.dip_lat.fillna(G.mlat)
    G.to_parquet(META / "geometry_clean.parquet")
    print(f"geometry_clean: {len(G)} station-years; mlat source {G.mlat_src.value_counts().to_dict()}")
    return G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eq", type=int, default=12); ap.add_argument("--low", type=int, default=15)
    ap.add_argument("--mid", type=int, default=18)
    ap.add_argument("--yr-eq", type=int, default=4); ap.add_argument("--yr-low", type=int, default=3)
    ap.add_argument("--yr-mid", type=int, default=3)
    ap.add_argument("--yearly", default=YEARLY, help="comma-separated IAGA codes, or 'rank'")
    ap.add_argument("--rate", type=float, default=2.3, help="station-days per second per connection")
    ap.add_argument("--conn", type=int, default=4)
    a = ap.parse_args()
    G = clean_geometry()
    G = G[G.mlat.notna() & (G.year >= 1996)]
    st = G.groupby("iaga").agg(mlat=("mlat", "median"), dip=("dip_lat", "median"), glon=("glon", "median"),
                               glat=("glat", "median"), months=("n_months", "sum"), y0=("year", "min"),
                               y1=("year", "max"), nyears=("year", "nunique"))
    st = st[st.mlat.abs() <= 55]
    st["cat"] = np.where(st.dip.abs() < 10, "EQ", np.where(st.mlat.abs() < 30, "LOW", "MID"))
    st["hemi"] = np.where(st.mlat >= 0, "N", "S")
    st["lonsec"] = (((st.glon + 45) % 360) // 90).astype(int)
    P = pd.read_parquet(META / "plan_days.parquet")
    ev_days = P[P.need_event].day.dt.year.value_counts()
    all_days = P.day.dt.year.value_counts()
    rows = []
    for cat, n in (("EQ", a.eq), ("LOW", a.low), ("MID", a.mid)):
        c = st[st.cat == cat].sort_values("months", ascending=False)
        cells = {k: list(v.index) for k, v in c.groupby(["hemi", "lonsec"])}
        order = sorted(cells, key=lambda k: -c.loc[cells[k][0], "months"])
        chosen = []
        while len(chosen) < min(n, len(c)):
            for k in order:
                if cells[k] and len(chosen) < n:
                    chosen.append(cells[k].pop(0))
        for r, s in enumerate(chosen):
            rows.append({"iaga": s, "cat": cat, "rank": r})
    S = pd.DataFrame(rows).set_index("iaga").join(st.drop(columns="cat"))
    if a.yearly == "rank":
        nyr = {"EQ": a.yr_eq, "LOW": a.yr_low, "MID": a.yr_mid}
        S["yearly"] = [r["rank"] < nyr[r["cat"]] for _, r in S.iterrows()]
    else:
        S["yearly"] = S.index.isin(a.yearly.split(","))
    S.reset_index().to_parquet(META / "selected.parquet")
    GY = G[G.iaga.isin(S.index)]
    d_def = sum(ev_days.get(y, 0) * min(1, m / 12) for y, m in zip(GY.year, GY.n_months))
    GYy = GY[GY.iaga.isin(S[S.yearly].index)]
    d_yr = sum(all_days.get(y, 0) * min(1, m / 12) for y, m in zip(GYy.year, GYy.n_months))
    print(S[["cat", "mlat", "dip", "glon", "months", "y0", "y1", "yearly"]].round(1).to_string())
    print(f"all candidates by category: {st.cat.value_counts().to_dict()}")
    print(f"selected: {S.cat.value_counts().to_dict()}, hemispheres {S.hemi.value_counts().to_dict()}, yearly {int(S.yearly.sum())}")
    h = lambda x: x / (a.rate * a.conn) / 3600  # noqa: E731
    print(f"station-days default {d_def:.0f} (~{h(d_def):.1f} h), yearly {d_yr:.0f} (~{h(d_yr):.1f} h) at {a.conn} connections")


if __name__ == "__main__":
    main()
