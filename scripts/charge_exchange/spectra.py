"""Measured slow-phase ion energy spectra by species, L bin and F10.7 tercile (RBSP and Arase compact CDFs).

For every analysis event of the lowest (F1) and highest (F3) F10.7 tercile with at least 24 h of post-forcing
window, samples in [f_end + 10 h, f_end + min(48 h, post window)] at L = 3-6 and |MLAT| <= 15 deg are converted to
the energy content per unit ln E of H+ and O+ on a common energy grid and averaged (mean) per event and L bin
(3-4, 4-5, 5-6). The same is done on the 5 quiet days of the event month (reference), so that the storm excess
(slow phase minus quiet) can be formed.

Energy content per ln E from an omnidirectional differential flux j (1/(cm2 s sr keV)):
    e(E) = 4 pi j E^2 / v   (J m^-3 per unit ln E; reported in nPa-equivalent, x 1e9)
RBSP:  H+ = HOPE moments (> 30 eV, represented by a Maxwellian of the HOPE temperature, truncated at the lowest
       RBSPICE channel edge and normalised to the HOPE energy density) + RBSPICE TOFxE H channels (~45-600 keV);
       O+ = HOPE O+ moments (same rule) + RBSPICE TOFxPH O channels (~50-180 keV). RBSPICE omni fluxes divided by
       1e3 (per keV), the convention that reproduces the PAP pressures (scripts/insitu/crosscal.py).
Arase: LEP-i channels below 10 keV/q and MEP-i channels from 10 keV/q to the top of the file's table (110 or
       184 keV/q). H+ above the table top is not measured (completeness factor c_H ~ 2, scripts/insitu/crosscal.py).

Usage: uv run python scripts/charge_exchange/spectra.py
Out:   data/insitu/spectra/spectra_events.npz (per event x mission x L bin, slow phase and quiet reference)
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "insitu"))
import passes as B  # noqa: E402
from common import DATA, events, quiet_days  # noqa: E402

OUT = DATA / "spectra"
EG = np.logspace(np.log10(0.1), np.log10(1000.0), 141)   # keV, model energy grid
LB = np.array([3.0, 4.0, 5.0, 6.0])
MLAT_MAX = 15.0
KEV = B.KEV
MASS = {"H": B.MP, "O": 16 * B.MP}
SPANS = {"RBSP": (pd.Timestamp("2012-10-25"), pd.Timestamp("2019-10-15")),
         "Arase": (pd.Timestamp("2017-03-24"), pd.Timestamp("2025-09-01"))}


def content(j, E, m):
    """Energy content per unit ln E (nPa-equivalent) from omni flux j[t, ch] (1/(cm2 s sr keV)) at energies E (keV)."""
    E = np.asarray(E, float)
    v = np.sqrt(2 * E * KEV / m)
    jsi = j * 1e4 / KEV
    return 4 * np.pi * jsi * (E * KEV) ** 2 / v * 1e9


def to_grid(e, E, lo=None, hi=None):
    """Log-log interpolation of channel values e[t, ch] (channels at E) onto EG; zero outside [lo, hi].
    Rows with a non-finite channel are interpolated over their finite channels (NaN if fewer than 2)."""
    o = np.argsort(E)
    E, e = np.asarray(E, float)[o], np.asarray(e, float)[:, o]
    lo = E[0] if lo is None else lo
    hi = E[-1] if hi is None else hi
    out = np.zeros((e.shape[0], len(EG)))
    k = (EG >= lo) & (EG <= hi)
    x = np.log(np.clip(EG[k], E[0], E[-1]))
    lx = np.log(E)
    i1 = np.clip(np.searchsorted(lx, x), 1, len(E) - 1); i0 = i1 - 1
    w = (x - lx[i0]) / (lx[i1] - lx[i0])
    le = np.log(np.clip(e, 1e-30, None))
    good = np.isfinite(e).all(1)
    out[np.ix_(good, k)] = np.exp(le[good][:, i0] * (1 - w) + le[good][:, i1] * w)
    for i in np.where(~good)[0]:
        ok = np.isfinite(e[i])
        if ok.sum() >= 2:
            out[i, k] = np.exp(np.interp(x, lx[ok], le[i, ok]))
        else:
            out[i] = np.nan
    return out


def maxwell_grid(u, T_eV, Ecut):
    """Energy content per ln E of a Maxwellian (temperature T, energy density u) on EG, truncated above Ecut keV."""
    from scipy.special import gamma
    x = EG[None, :] * 1e3 / np.asarray(T_eV, float)[:, None]
    f = x ** 2.5 * np.exp(-x) / gamma(2.5)
    f[:, EG > Ecut] = 0.0
    dl = np.gradient(np.log(EG))
    nrm = (f * dl).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return f * (np.asarray(u, float) / nrm)[:, None]


def rbsp_day(probe, day):
    p = "RBSP-A" if probe == "a" else "RBSP-B"
    eh = B._read(f"{p}-RBSPICE_LEV-3-PAP_TOFXEH", day, ["FPDU_OmniFlux", "FPDU_Energy", "L", "Position_SM"])
    po = B._read(f"{p}-RBSPICE_LEV-3-PAP_TOFXPHOHELT", day, ["FODU_OmniFlux", "FODU_Energy"])
    hope = B._read(f"RBSP{probe.upper()}_REL04_ECT-HOPE-MOM-L3", day,
                   ["Dens_p_30", "Dens_o_30", "Tperp_p_30", "Tpar_p_30", "Tperp_o_30", "Tpar_o_30",
                    "p_Dens_flag", "o_Dens_flag"], tvar="Epoch_Ion")
    if eh is None or po is None or hope is None:
        return None
    t = eh["t"]
    xyz = eh["Position_SM"]
    mlat = np.degrees(np.arcsin(xyz[:, 2] / np.linalg.norm(xyz, axis=1)))
    sel = (eh["L"] >= 3) & (eh["L"] < 6) & (np.abs(mlat) <= MLAT_MAX)
    if sel.sum() == 0:
        return None
    t, Lv = t[sel], eh["L"][sel]
    EH = eh["FPDU_Energy"] * 1e3
    eH = to_grid(content(eh["FPDU_OmniFlux"][sel] / 1e3, EH, MASS["H"]), EH)
    # O channels on their own time grid -> nearest within 60 s
    EO = po["FODU_Energy"] * 1e3
    o = pd.DataFrame(po["FODU_OmniFlux"] / 1e3, index=po["t"])
    o = o[~o.index.duplicated()].sort_index().reindex(t, method="nearest", tolerance=pd.Timedelta("60s"))
    eO = to_grid(content(o.to_numpy(), EO, MASS["O"]), EO)
    hp = pd.DataFrame({k: hope[k] for k in ("Dens_p_30", "Dens_o_30", "Tperp_p_30", "Tpar_p_30", "Tperp_o_30",
                                            "Tpar_o_30", "p_Dens_flag", "o_Dens_flag")}, index=hope["t"])
    hp = hp[~hp.index.duplicated()].sort_index().reindex(t, method="nearest", tolerance=pd.Timedelta("60s"))
    for s, k, Ecut, eg in (("H", "p", np.min(EH), None), ("O", "o", np.min(EO), None)):
        T = (hp[f"Tpar_{k}_30"] + 2 * hp[f"Tperp_{k}_30"]).to_numpy() / 3
        u = 1.5 * hp[f"Dens_{k}_30"].to_numpy() * T * B.EV_NPA
        u = np.where(hp[f"{k}_Dens_flag"].to_numpy() == 0, u, np.nan)
        lo = maxwell_grid(u, T, Ecut * 0.9)
        if s == "H":
            eH = eH + np.nan_to_num(lo) + np.where(np.isfinite(lo).all(1, keepdims=True), 0, np.nan)
        else:
            eO = eO + np.nan_to_num(lo) + np.where(np.isfinite(lo).all(1, keepdims=True), 0, np.nan)
    return pd.DatetimeIndex(t), Lv, eH, eO


def arase_day(day):
    mep = B._read("ERG_MEPI_L2_OMNIFLUX", day, ["FPDO", "FODO", "FIDO_Energy"], tvar="epoch")
    lep = B._read("ERG_LEPI_L2_OMNIFLUX", day, ["FPDO", "FODO", "FPDO_Energy"])
    orb = B._read("ERG_ORB_L2", day, ["pos_rmlatmlt", "pos_eq"], tvar="epoch")
    if mep is None or orb is None or lep is None:
        return None
    ps = pd.DataFrame({"L": orb["pos_eq"][:, 0], "MLAT": orb["pos_rmlatmlt"][:, 1]}, index=orb["t"])
    ps = ps[~ps.index.duplicated()].sort_index().reindex(mep["t"], method="nearest", tolerance=pd.Timedelta("60s"))
    sel = (ps.L.to_numpy() >= 3) & (ps.L.to_numpy() < 6) & (ps.MLAT.abs().to_numpy() <= MLAT_MAX)
    if sel.sum() == 0:
        return None
    t = mep["t"][sel]
    Em = mep["FIDO_Energy"]
    keep = np.zeros(len(Em), bool)
    keep[np.unique(Em, return_index=True)[1]] = True
    keep &= Em >= 10
    El = lep["FPDO_Energy"]
    kl = np.zeros(len(El), bool)
    kl[np.unique(El, return_index=True)[1]] = True
    kl &= (El > 0) & (El < 10)
    out = []
    for v in ("FPDO", "FODO"):
        m = MASS["H"] if v == "FPDO" else MASS["O"]
        hi = to_grid(content(mep[v][sel][:, keep], Em[keep], m), Em[keep], lo=9.6, hi=float(Em[keep].max()))
        lo_df = pd.DataFrame(lep[v][:, kl], index=lep["t"])
        lo_df = lo_df[~lo_df.index.duplicated()].sort_index().reindex(t, method="nearest", tolerance=pd.Timedelta("60s"))
        lo = to_grid(content(lo_df.to_numpy(), El[kl], m), El[kl], hi=9.6)
        out.append(hi + lo)
    return pd.DatetimeIndex(t), ps.L.to_numpy()[sel], out[0], out[1]


def day_samples(mission, day):
    warnings.filterwarnings("ignore")
    res = []
    if mission == "RBSP":
        for pr in ("a", "b"):
            r = rbsp_day(pr, day)
            if r is not None:
                res.append(r)
    else:
        r = arase_day(day)
        if r is not None:
            res.append(r)
    if not res:
        return None
    t = np.concatenate([r[0].values for r in res]); L = np.concatenate([r[1] for r in res])
    eH = np.vstack([r[2] for r in res]); eO = np.vstack([r[3] for r in res])
    return pd.DatetimeIndex(t), L, eH, eO


def lbin_sums(L, eH, eO, m=None):
    """Sums (3 L bins, 2 species, EG) and sample counts (3,) of the finite samples (mask m)."""
    S = np.zeros((3, 2, len(EG))); n = np.zeros(3, int)
    b = np.digitize(L, LB[1:-1])
    ok = np.isfinite(eH).all(1) & np.isfinite(eO).all(1)
    if m is not None:
        ok &= m
    for k in range(3):
        mm = ok & (b == k)
        n[k] = int(mm.sum())
        if n[k]:
            S[k, 0] = eH[mm].sum(0); S[k, 1] = eO[mm].sum(0)
    return S, n


def mean_of(S, n, nmin=5):
    out = np.full_like(S, np.nan)
    for k in range(3):
        if n[k] >= nmin:
            out[k] = S[k] / n[k]
    return out


def main():
    """Day-by-day accumulation (sums and counts) per event and per quiet month; samples are not kept."""
    OUT.mkdir(parents=True, exist_ok=True)
    ev = events()
    ev = ev[ev.fq.isin(["F1", "F3"]) & (ev.post_h >= 24)].copy()
    ev["s0"] = ev.f_end + pd.Timedelta("10h")
    ev["s1"] = ev.f_end + pd.to_timedelta(np.minimum(ev.post_h, 48.0), unit="h")
    qd = pd.DatetimeIndex(quiet_days().index)
    rows, spec, qspec = [], [], []
    for mission, (a, b) in SPANS.items():
        e = ev[(ev.s0 >= a) & (ev.s1 <= b)].reset_index(drop=True)
        byday = {}
        for i, (s0, s1) in enumerate(zip(e.s0, e.s1)):
            for dd in pd.date_range(s0.normalize(), s1.normalize()):
                byday.setdefault(dd, []).append(i)
        months = sorted({(x.year, x.month) for x in e.s0})
        qdays = [x for x in qd if (x.year, x.month) in months]
        alld = sorted(set(byday) | set(qdays))
        print(f"{mission}: {len(e)} events (F1 {int((e.fq == 'F1').sum())}, F3 {int((e.fq == 'F3').sum())}); "
              f"{len(byday)} event days, {len(qdays)} quiet days", flush=True)
        ES = np.zeros((len(e), 3, 2, len(EG))); EN = np.zeros((len(e), 3), int)
        QS = {ym: np.zeros((3, 2, len(EG))) for ym in months}; QN = {ym: np.zeros(3, int) for ym in months}
        qset = set(qdays)
        for c, day in enumerate(alld):
            r = day_samples(mission, day)
            if c % 100 == 0:
                print(f"  {mission} day {c}/{len(alld)}", flush=True)
            if r is None:
                continue
            t, L, eH, eO = r
            tt = t.values
            for i in byday.get(day, []):
                m = (tt >= e.s0[i].to_datetime64()) & (tt <= e.s1[i].to_datetime64())
                if m.any():
                    S_, n_ = lbin_sums(L, eH, eO, m)
                    ES[i] += S_; EN[i] += n_
            if day in qset:
                S_, n_ = lbin_sums(L, eH, eO)
                QS[(day.year, day.month)] += S_; QN[(day.year, day.month)] += n_
        for i, x in e.iterrows():
            if (EN[i] >= 5).sum() == 0:
                continue
            ym = (x.s0.year, x.s0.month)
            rows.append({"event": int(x.event), "mission": mission, "fq": x.fq, "F107": float(x.F107),
                         "f_end": x.f_end, "post_h": float(x.post_h), "depth": float(x.depth),
                         "n_L3": int(EN[i, 0]), "n_L4": int(EN[i, 1]), "n_L5": int(EN[i, 2]),
                         "nq_L3": int(QN[ym][0]), "nq_L4": int(QN[ym][1]), "nq_L5": int(QN[ym][2])})
            spec.append(mean_of(ES[i], EN[i])); qspec.append(mean_of(QS[ym], QN[ym], 20))
        print(f"{mission}: {sum(r_['mission'] == mission for r_ in rows)} events with spectra", flush=True)
    meta = pd.DataFrame(rows)
    np.savez_compressed(OUT / "spectra_events.npz", EG=EG, LB=LB, spec=np.array(spec), qspec=np.array(qspec),
                        meta=meta.to_json(orient="records", date_format="iso"))
    print(meta.groupby(["mission", "fq"]).size())


if __name__ == "__main__":
    main()
