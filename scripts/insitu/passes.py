"""Per-pass ion energy content at L = 3-6 by species, from the Van Allen Probes (HOPE + RBSPICE) and Arase
(LEP-i + MEP-i), for whole missions, month by month.

Definitions:
  * energy density u = P_perp + P_par/2 (RBSPICE PAP partial pressures), u = 3/2 n k (T_par + 2 T_perp)/3
    (HOPE L3 moments), u = 3/2 P with P = (4 pi / 3) int p j dE (Arase omni fluxes, isotropy assumed);
    RBSP local energy densities are mapped to the magnetic equator with the bi-Maxwellian rule;
  * species bands: H+ = HOPE (> 30 eV) + RBSPICE TOFxE H (50-660 keV); O+ = HOPE (> 30 eV) + RBSPICE
    TOFxPH O (49-177 keV); He+ = HOPE only. Arase: LEP-i below 10 keV/q, MEP-i from 10 keV/q to MEPI_EMAX.
    The MEP-i energy table changes in April 2017 (top 110 to 184 keV/q), so the analysis integrates MEP-i over
    the fixed range 10-110 keV/q at all dates (--mepi-emax 110), using the table of each file;
  * a pass is a monotonic leg (inbound or outbound) through L = 3-6 with no gap > 30 min; samples with
    |MLAT| > MLAT_MAX are dropped; u is averaged in L bins of 0.5 (3.0-6.0), at least 5 of 6 bins
    filled (missing bins interpolated in log u);
  * pass energy E = sum_L u(L) dV(L), dV = 2 pi (32/35) L^2 dL R_E^3 (dipole shell, u uniform along the
    field line, azimuthal symmetry); Dessler-Parker-Sckopke equivalent dB = -E / 4.0e13 J per nT
    (B0 = 31,000 nT).

Output: OUTDIR/<mission>_<YYYYMM>.parquet, one row per pass (1-day margins, so passes crossing month ends are
kept once). Resumable: existing monthly files are skipped.

Usage: uv run python scripts/insitu/passes.py OUTDIR [--nproc 1] [--missions rbspa,rbspb,arase]
                                              [--mepi-emax 110] [--arase-mlat-max 15]
"""
import argparse
import multiprocessing as mp
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cdflib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RAW  # noqa: E402

RE = 6.371e6
E_PER_NT = 4.0e13  # J per nT of DPS depression
KEV = 1.602176634e-16
MP = 1.67262192e-27
MASS = {"H": MP, "He": 4 * MP, "O": 16 * MP}
LBINS = np.arange(3.0, 6.01, 0.5)
MLAT_MAX = 20.0          # |MLAT| limit of the samples (deg)
ARASE_MLAT_MAX = 15.0    # Arase limit (omni fluxes: no anisotropy to map to the equator); --arase-mlat-max
MEPI_EMAX = np.inf       # top of the MEP-i band (keV/q); the analysis uses 110 (--mepi-emax), see the docstring
MAP_EQ = True            # map local energy density to the equator with the bi-Maxwellian rule (B/B_eq)^A, A = P_perp/P_par - 1


def b_ratio(mlat_deg):
    """Dipole |B| at magnetic latitude over its equatorial value on the same field line."""
    lam = np.radians(np.asarray(mlat_deg, float))
    return np.sqrt(1 + 3 * np.sin(lam) ** 2) / np.cos(lam) ** 6


def to_eq(u, aniso, mlat):
    if not MAP_EQ:
        return u
    a = np.clip(np.nan_to_num(aniso, nan=0.0), 0.0, 3.0)
    return u * b_ratio(mlat) ** a


EV_NPA = 1.602176634e-4  # n[cm^-3] * T[eV] -> nPa
DV = 2 * np.pi * (32 / 35) * ((LBINS[:-1] + 0.25) ** 2) * 0.5 * RE ** 3  # m^3 per 0.5-L shell


def _read(ds, day, vars_, tvar="Epoch"):
    f = RAW / ds / f"{ds}_{day:%Y%m%d}.cdf"
    if not f.exists():
        return None
    c = cdflib.CDF(str(f))
    try:
        t = pd.to_datetime(cdflib.cdfepoch.to_datetime(c.varget(tvar)))
    except Exception:  # noqa: BLE001
        return None
    out = {"t": t}
    for v in vars_:
        a = np.asarray(c.varget(v), float)
        a[np.abs(a) > 1e30] = np.nan
        out[v] = a
    return out


def _series(d, cols):
    return pd.DataFrame({k: (d[k] if d[k].ndim == 1 else list(d[k])) for k in cols}, index=d["t"]).sort_index()


def rbsp_day(probe, day):
    p = "RBSP-A" if probe == "a" else "RBSP-B"
    hope = _read(f"RBSP{probe.upper()}_REL04_ECT-HOPE-MOM-L3", day,
                 ["Dens_p_30", "Dens_o_30", "Dens_he_30", "Tperp_p_30", "Tpar_p_30", "Tperp_o_30",
                  "Tpar_o_30", "Tperp_he_30", "Tpar_he_30", "p_Dens_flag", "o_Dens_flag", "L", "MLT", "Position"],
                 tvar="Epoch_Ion")
    eh = _read(f"{p}-RBSPICE_LEV-3-PAP_TOFXEH", day, ["FPDU_PerpPressure", "FPDU_ParaPressure", "L", "MLT", "Position_SM"])
    po = _read(f"{p}-RBSPICE_LEV-3-PAP_TOFXPHOHELT", day, ["FODU_PerpPressure", "FODU_ParaPressure"])
    if hope is None or eh is None or po is None:
        return None
    h = pd.DataFrame(index=hope["t"])
    for s, k in (("H", "p"), ("O", "o"), ("He", "he")):
        n, tpe, tpa = hope[f"Dens_{k}_30"], hope[f"Tperp_{k}_30"], hope[f"Tpar_{k}_30"]
        u = 1.5 * n * (tpa + 2 * tpe) / 3 * EV_NPA
        if f"{k}_Dens_flag" in hope:
            u = np.where(hope[f"{k}_Dens_flag"] == 0, u, np.nan)
        h[f"u_{s}_lo"] = u
        h[f"A_{s}_lo"] = tpe / tpa - 1
    h = h[~h.index.duplicated()].sort_index()
    # RBSPICE samples on its own time grid; HOPE moments interpolated to it (nearest within 60 s)
    r = pd.DataFrame({"u_H_hi": eh["FPDU_PerpPressure"] + eh["FPDU_ParaPressure"] / 2, "L": eh["L"],
                      "MLT": eh["MLT"]}, index=eh["t"])
    xyz = eh["Position_SM"]
    r["MLAT"] = np.degrees(np.arcsin(xyz[:, 2] / np.linalg.norm(xyz, axis=1)))
    r["A_H_hi"] = eh["FPDU_PerpPressure"] / eh["FPDU_ParaPressure"] - 1
    r = r[~r.index.duplicated()].sort_index()
    o = pd.DataFrame({"u_O_hi": po["FODU_PerpPressure"] + po["FODU_ParaPressure"] / 2,
                      "A_O_hi": po["FODU_PerpPressure"] / po["FODU_ParaPressure"] - 1}, index=po["t"])
    o = o[~o.index.duplicated()].sort_index()
    r = r.join(o.reindex(r.index, method="nearest", tolerance=pd.Timedelta("60s")))
    r = r.join(h.reindex(r.index, method="nearest", tolerance=pd.Timedelta("60s")))
    for c in ("H_hi", "O_hi", "H_lo", "O_lo", "He_lo"):
        r[f"u_{c}"] = to_eq(r[f"u_{c}"], r[f"A_{c}"], r.MLAT)
    r["u_H"] = r.u_H_lo + r.u_H_hi
    r["u_O"] = r.u_O_lo + r.u_O_hi
    r["u_He"] = r.u_He_lo
    return r


def _omni_pressure(j, E, m):
    """Isotropic pressure (nPa) from omni differential flux j[t, E] (1/(cm2 s sr keV)) on channels E (keV)."""
    E = np.asarray(E, float)
    lo = np.sqrt(E * np.r_[E[1:], E[-1] ** 2 / E[-2]])  # log-midpoints (channels sorted ascending)
    hi = np.sqrt(E * np.r_[E[0] ** 2 / E[1], E[:-1]])
    edges_lo, edges_hi = np.minimum(lo, hi), np.maximum(lo, hi)
    dE = (edges_hi - edges_lo) * KEV
    p = np.sqrt(2 * m * E * KEV)
    jsi = j * 1e4 / KEV  # 1/(m2 s sr J)
    return 4 * np.pi / 3 * np.nansum(jsi * p * dE, axis=1) * 1e9


def arase_day(day):
    mep = _read("ERG_MEPI_L2_OMNIFLUX", day, ["FPDO", "FODO", "FHEDO", "FIDO_Energy"], tvar="epoch")
    lep = _read("ERG_LEPI_L2_OMNIFLUX", day, ["FPDO", "FODO", "FHEDO", "FPDO_Energy"])
    orb = _read("ERG_ORB_L2", day, ["pos_rmlatmlt", "pos_eq"], tvar="epoch")
    if mep is None or orb is None:
        return None
    Em = mep["FIDO_Energy"]
    keep_m = np.zeros(len(Em), bool)
    _, first = np.unique(Em, return_index=True)  # drop duplicated top channel
    keep_m[first] = True
    keep_m &= (Em >= 10) & (Em <= MEPI_EMAX)
    order = np.argsort(Em[keep_m])
    r = pd.DataFrame(index=mep["t"])
    for s, v in (("H", "FPDO"), ("O", "FODO"), ("He", "FHEDO")):
        r[f"u_{s}_hi"] = 1.5 * _omni_pressure(mep[v][:, keep_m][:, order], Em[keep_m][order], MASS[s])
    r = r[~r.index.duplicated()].sort_index()
    if lep is not None:
        El = lep["FPDO_Energy"]
        kl = (El > 0) & (El < 10)
        _, first = np.unique(El, return_index=True)
        kk = np.zeros(len(El), bool)
        kk[first] = True
        kl &= kk
        ol = np.argsort(El[kl])
        lo = pd.DataFrame(index=lep["t"])
        for s, v in (("H", "FPDO"), ("O", "FODO"), ("He", "FHEDO")):
            lo[f"u_{s}_lo"] = 1.5 * _omni_pressure(lep[v][:, kl][:, ol], El[kl][ol], MASS[s])
        lo = lo[~lo.index.duplicated()].sort_index()
        r = r.join(lo.reindex(r.index, method="nearest", tolerance=pd.Timedelta("60s")))
    else:
        for s in ("H", "O", "He"):
            r[f"u_{s}_lo"] = np.nan
    ps = pd.DataFrame({"L": orb["pos_eq"][:, 0], "MLAT": orb["pos_rmlatmlt"][:, 1],
                       "MLT": orb["pos_rmlatmlt"][:, 2]}, index=orb["t"])
    ps = ps[~ps.index.duplicated()].sort_index()
    r = r.join(ps.reindex(r.index, method="nearest", tolerance=pd.Timedelta("60s")))
    for s in ("H", "O", "He"):
        r[f"u_{s}"] = r[f"u_{s}_lo"] + r[f"u_{s}_hi"]
    return r


def passes(r, mission):
    mlat_max = MLAT_MAX if mission.startswith("rbsp") else min(MLAT_MAX, ARASE_MLAT_MAX)
    r = r[r.L.between(3.0, 6.0) & (r.MLAT.abs() <= mlat_max)].dropna(subset=["L"])
    if r.empty:
        return pd.DataFrame()
    dt = r.index.to_series().diff() > pd.Timedelta("30min")
    dL = np.sign(r.L.diff().rolling(5, center=True, min_periods=1).mean()).fillna(0)
    turn = dL.ne(dL.shift()) & dL.ne(0) & dL.shift().ne(0)
    pid = (dt | turn).cumsum()
    rows = []
    for k, g in r.groupby(pid):
        if g.L.max() - g.L.min() < 2.0:
            continue
        b = pd.cut(g.L, LBINS, labels=False)
        row = {"mission": mission, "t": g.index[0] + (g.index[-1] - g.index[0]) / 2,
               "t0": g.index[0], "t1": g.index[-1], "MLT": float(np.degrees(np.angle(np.mean(np.exp(1j * g.MLT / 12 * np.pi)))) / 15 % 24),
               "MLAT_abs_med": float(g.MLAT.abs().median()), "leg": "out" if g.L.iloc[-1] > g.L.iloc[0] else "in",
               "n": len(g)}
        for s in ("H", "O", "He"):
            u = g.groupby(b)[f"u_{s}"].median().reindex(range(len(LBINS) - 1))
            row[f"nbin_{s}"] = int(u.notna().sum())
            if row[f"nbin_{s}"] >= 5 and (u.dropna() > 0).all():
                lu = np.log(u.astype(float)).interpolate(limit_direction="both")
                E = float(np.sum(np.exp(lu) * 1e-9 * DV))  # J
            else:
                E = np.nan
            row[f"E_{s}"] = E
            row[f"dB_{s}"] = -E / E_PER_NT if np.isfinite(E) else np.nan
            for part in ("lo", "hi"):
                c = f"u_{s}_{part}"
                if c in g:
                    v = g.groupby(b)[c].median().reindex(range(len(LBINS) - 1))
                    row[f"E_{s}_{part}"] = float(np.nansum(v * 1e-9 * DV)) if v.notna().sum() >= 5 else np.nan
        row["dB_ion"] = row["dB_H"] + row["dB_O"] + (row["dB_He"] if np.isfinite(row["dB_He"]) else 0.0)
        row["fO"] = row["E_O"] / (row["E_H"] + row["E_O"] + (row["E_He"] if np.isfinite(row["E_He"]) else 0))
        rows.append(row)
    return pd.DataFrame(rows)


def build(mission, d0, d1):
    out = []
    for day in pd.date_range(d0, d1, freq="D"):
        if mission in ("rbspa", "rbspb"):
            r = rbsp_day(mission[-1], day)
        else:
            r = arase_day(day)
        if r is not None:
            out.append(r)
    if not out:
        return pd.DataFrame()
    r = pd.concat(out).sort_index()
    return passes(r, mission)


SPANS = {"rbspa": ("2012-10-01", "2019-10-31"), "rbspb": ("2012-10-01", "2019-10-31"), "arase": ("2017-03-01", "2025-09-30")}


def one(args):
    m, mon, out = args
    warnings.filterwarnings("ignore")
    f = out / f"{m}_{mon:%Y%m}.parquet"
    if f.exists():
        return f.name, -1
    a, b = mon - pd.Timedelta("1D"), mon + pd.offsets.MonthEnd(0) + pd.Timedelta("1D")
    p = build(m, a, b)
    if len(p):
        p = p[(p.t >= mon) & (p.t < mon + pd.offsets.MonthBegin(1))]
    p.to_parquet(f)
    return f.name, len(p)


def main():
    global MEPI_EMAX, ARASE_MLAT_MAX
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--nproc", type=int, default=1)
    ap.add_argument("--missions", default=",".join(SPANS))
    ap.add_argument("--mepi-emax", type=float, default=np.inf)
    ap.add_argument("--arase-mlat-max", type=float, default=15.0)
    ap.add_argument("--months", default=None, help="restrict to YYYY-MM[,YYYY-MM...] (checks)")
    a = ap.parse_args()
    MEPI_EMAX, ARASE_MLAT_MAX = a.mepi_emax, a.arase_mlat_max
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(m, mon, out) for m in a.missions.split(",") for mon in pd.date_range(*SPANS[m], freq="MS")]
    if a.months:
        keep = {pd.Timestamp(x) for x in a.months.split(",")}
        jobs = [j for j in jobs if j[1] in keep]
    with ProcessPoolExecutor(a.nproc, mp_context=mp.get_context("fork")) as ex:
        for name, n in ex.map(one, jobs):
            print(name, n, flush=True)


if __name__ == "__main__":
    main()
