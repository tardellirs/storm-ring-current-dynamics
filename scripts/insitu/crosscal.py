"""Cross-calibration of Arase against the Van Allen Probes on their 2017-2019 conjunctions.

Conjunction: 5-min means of Arase and RBSP-A/B within 30 min, |dL| <= 0.25, |dMLT| <= 1 h, L = 3-6, both
|MLAT| <= 15 deg. (i) Common band 50-110 keV: H+ and O+ energy density from RBSPICE omni fluxes (normalised to the
PAP pressures of the same instrument, which fixes the omni-flux solid-angle convention) against Arase MEP-i
channels centred in [50, 110] keV/q, both local. (ii) Band-completion factor c_s = median(u_s RBSP total, mapped
to the equator as in the passes) / (u_s Arase total, LEP-i + MEP-i 10-110 keV/q); the Arase energies are
multiplied by c_s in the analysis. Day-block bootstrap CIs.

Output: results/insitu/crosscal<suffix>.json; the conjunction pairs go to data/insitu/crosscal_pairs<suffix>.parquet.
Usage: uv run python scripts/insitu/crosscal.py [--nproc 1] [--mepi-emax 110] [--suffix ""]
"""
import argparse
import json
import multiprocessing as mp
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import passes as B  # noqa: E402
from common import DATA, OUT  # noqa: E402

LO, HI = 50.0, 110.0


def _band(j, E, m, lo, hi):
    E = np.asarray(E, float)
    k = (E >= lo) & (E <= hi)
    if k.sum() < 2:
        return np.full(len(j), np.nan)
    o = np.argsort(E[k])
    return 1.5 * B._omni_pressure(j[:, k][:, o], E[k][o], m)


def rbsp_samples(probe, day):
    B.MAP_EQ = True
    r = B.rbsp_day(probe, day)
    if r is None:
        return None
    B.MAP_EQ = False
    loc = B.rbsp_day(probe, day)
    B.MAP_EQ = True
    p = "RBSP-A" if probe == "a" else "RBSP-B"
    eh = B._read(f"{p}-RBSPICE_LEV-3-PAP_TOFXEH", day, ["FPDU_OmniFlux", "FPDU_Energy", "FPDU_PerpPressure", "FPDU_ParaPressure"])
    po = B._read(f"{p}-RBSPICE_LEV-3-PAP_TOFXPHOHELT", day, ["FODU_OmniFlux", "FODU_Energy", "FODU_PerpPressure", "FODU_ParaPressure"])
    out = pd.DataFrame(index=r.index)
    out["L"], out["MLT"], out["MLAT"] = r.L, r.MLT, r.MLAT
    for s in ("H", "O", "He"):
        out[f"u_{s}_eq"] = r[f"u_{s}"]
        out[f"u_{s}_loc"] = loc[f"u_{s}"]
    for d, var, m, s in ((eh, "FPDU", B.MP, "H"), (po, "FODU", 16 * B.MP, "O")):
        E = d[f"{var}_Energy"] * 1e3  # MeV -> keV
        j = d[f"{var}_OmniFlux"] / 1e3  # per MeV -> per keV (solid-angle convention fixed below)
        full = _band(j, E, m, 0, 1e9)
        pap = d[f"{var}_PerpPressure"] + d[f"{var}_ParaPressure"] / 2
        band = _band(j, E, m, LO, HI)
        x = pd.DataFrame({"full": full, "pap": pap, "band": band}, index=d["t"])
        x = x[~x.index.duplicated()].sort_index().reindex(out.index, method="nearest", tolerance=pd.Timedelta("60s"))
        out[f"omni_full_{s}"], out[f"pap_{s}"], out[f"band_raw_{s}"] = x.full, x.pap, x.band
    return out


def arase_samples(day):
    r = B.arase_day(day)
    if r is None:
        return None
    mep = B._read("ERG_MEPI_L2_OMNIFLUX", day, ["FPDO", "FODO", "FIDO_Energy"], tvar="epoch")
    Em = mep["FIDO_Energy"]
    keep = np.zeros(len(Em), bool)
    keep[np.unique(Em, return_index=True)[1]] = True
    x = pd.DataFrame({"band_H": _band(mep["FPDO"][:, keep], Em[keep], B.MP, LO, HI),
                      "band_O": _band(mep["FODO"][:, keep], Em[keep], 16 * B.MP, LO, HI)}, index=mep["t"])
    x = x[~x.index.duplicated()].sort_index()
    out = r[["L", "MLT", "MLAT", "u_H", "u_O", "u_He"]].join(x.reindex(r.index, method="nearest", tolerance=pd.Timedelta("60s")))
    out["Emax_table"] = float(np.max(Em))
    return out


def _5min(df):
    df = df[df.L.between(3, 6) & (df.MLAT.abs() <= 15)]
    if df.empty:
        return df
    mlt = df.MLT.to_numpy()
    g = df.resample("5min")
    m = g.mean()
    m["MLT"] = g.MLT.apply(lambda s: float(np.degrees(np.angle(np.mean(np.exp(1j * s.to_numpy() / 12 * np.pi)))) / 15 % 24) if len(s) else np.nan)
    return m.dropna(subset=["L"])


def day_pairs(day):
    warnings.filterwarnings("ignore")
    a = arase_samples(day)
    if a is None:
        return None
    a = _5min(a)
    rows = []
    for probe in ("a", "b"):
        r = rbsp_samples(probe, day)
        if r is None:
            continue
        r = _5min(r)
        if r.empty or a.empty:
            continue
        ta, tr = a.index.values.astype("datetime64[s]").astype(float), r.index.values.astype("datetime64[s]").astype(float)
        dt = np.abs(ta[:, None] - tr[None, :]) <= 1800
        dL = np.abs(a.L.to_numpy()[:, None] - r.L.to_numpy()[None, :])
        dm = np.abs(((a.MLT.to_numpy()[:, None] - r.MLT.to_numpy()[None, :]) + 12) % 24 - 12)
        ok = dt & (dL <= 0.25) & (dm <= 1.0)
        for i in np.where(ok.any(1))[0]:
            jc = np.where(ok[i])[0]
            j = jc[np.argmin(dL[i, jc])]
            row = {"day": day, "probe": probe, "t_arase": a.index[i], "t_rbsp": r.index[j], "L": a.L.iloc[i],
                   "MLT": a.MLT.iloc[i], "mlat_a": a.MLAT.iloc[i], "mlat_r": r.MLAT.iloc[j], "Emax_table": a.Emax_table.iloc[i]}
            for s in ("H", "O", "He"):
                row[f"a_u_{s}"] = a[f"u_{s}"].iloc[i]
                row[f"r_u_{s}_eq"] = r[f"u_{s}_eq"].iloc[j]
                row[f"r_u_{s}_loc"] = r[f"u_{s}_loc"].iloc[j]
            for s in ("H", "O"):
                row[f"a_band_{s}"] = a[f"band_{s}"].iloc[i]
                row[f"r_band_raw_{s}"] = r[f"band_raw_{s}"].iloc[j]
                row[f"r_omni_full_{s}"] = r[f"omni_full_{s}"].iloc[j]
                row[f"r_pap_{s}"] = r[f"pap_{s}"].iloc[j]
            rows.append(row)
    return pd.DataFrame(rows)


def _ci(x, days, B_=2000, seed=11):
    x, days = np.asarray(x, float), np.asarray(days)
    ok = np.isfinite(x) & (x > 0)
    x, days = np.log(x[ok]), days[ok]
    if len(x) < 5:
        return {"n": int(len(x))}
    ud = np.unique(days)
    idx = {d: np.where(days == d)[0] for d in ud}
    rng = np.random.default_rng(seed)
    bs = [np.median(np.concatenate([x[idx[d]] for d in rng.choice(ud, len(ud))])) for _ in range(B_)]
    return {"n": int(len(x)), "n_days": int(len(ud)), "median": float(np.exp(np.median(x))),
            "ci95": np.exp(np.quantile(bs, [0.025, 0.975])).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nproc", type=int, default=1)
    ap.add_argument("--mepi-emax", type=float, default=110.0)
    ap.add_argument("--suffix", default="", help="output suffix, e.g. _full184 with --mepi-emax inf")
    a = ap.parse_args()
    B.MEPI_EMAX = a.mepi_emax
    nproc = a.nproc
    days = sorted({pd.Timestamp(f.stem.split("_")[-1]) for f in (B.RAW / "ERG_MEPI_L2_OMNIFLUX").glob("*.cdf")})
    days = [d for d in days if d <= pd.Timestamp("2019-10-14")]
    with ProcessPoolExecutor(nproc, mp_context=mp.get_context("fork")) as ex:
        parts = [p for p in ex.map(day_pairs, days, chunksize=4) if p is not None and len(p)]
    c = pd.concat(parts, ignore_index=True)
    suf = a.suffix
    OUT.mkdir(parents=True, exist_ok=True)
    c.to_parquet(DATA / f"crosscal_pairs{suf}.parquet")
    # omni-flux normalisation: PAP pressure / omni-flux pressure over the same instrument range (RBSP only)
    norm = {s: float(np.nanmedian(c[f"r_pap_{s}"] / c[f"r_omni_full_{s}"])) for s in ("H", "O")}
    res = {"n_pairs": int(len(c)), "n_days": int(c.day.nunique()), "omni_norm_pap_over_omni": norm,
           "band_keV": [LO, HI], "arase_Emax_tables": c.Emax_table.value_counts().to_dict()}
    for s in ("H", "O"):
        c[f"r_band_{s}"] = c[f"r_band_raw_{s}"] * norm[s]
        res[f"common_band_ratio_rbsp_over_arase_{s}"] = _ci(c[f"r_band_{s}"] / c[f"a_band_{s}"], c.day)
    for s in ("H", "O", "He"):
        res[f"c_{s}"] = _ci(c[f"r_u_{s}_eq"] / c[f"a_u_{s}"], c.day)
        res[f"c_{s}_local"] = _ci(c[f"r_u_{s}_loc"] / c[f"a_u_{s}"], c.day)
    for tab, g in c.groupby("Emax_table"):
        res[f"c_H_table{tab:.0f}"] = _ci(g.r_u_H_eq / g.a_u_H, g.day)
        res[f"common_band_H_table{tab:.0f}"] = _ci(g.r_band_H / g.a_band_H, g.day)
    (OUT / f"crosscal{suf}.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
