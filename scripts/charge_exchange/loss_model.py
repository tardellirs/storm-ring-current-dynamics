"""Charge-exchange and Coulomb loss model of the ring current ions, and its estimate with assumed spectra.

Library (used by measured.py): charge-exchange cross sections with H (polynomial fits of the RAM ring current
model; Jordanova et al., 1996) and the H+ fit of Swaczyna et al. (2025) as a check; geocoronal hydrogen density
of Rairden et al. (1986) and Ostgaard et al. (2003), bounce-averaged in a dipole; saturated plasmasphere of
Carpenter and Anderson (1992); Coulomb energy loss on a Maxwellian electron-proton plasma (NRL Plasma Formulary);
free-level and fixed-level exponential fits of a synthetic index.

Run as a script, it also estimates the low/high-activity ratio of the slow decay time with log-normal spectra,
an assumed O+ fraction and an assumed hydrogen-density ratio (Monte Carlo), and writes the cross-section checks
(ratio to Swaczyna et al., lifetimes at L = 4, the O+/H+ crossover energy) to results/charge_exchange/model.json.

Usage: uv run python scripts/charge_exchange/loss_model.py [--n 3000] [--seed 1]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import quad

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rc.data import RESULTS  # noqa: E402

OUT = RESULTS / "charge_exchange"

# ---------------------------------------------------------------- constants (SI)
MP = 1.67262192e-27
ME = 9.1093837e-31
QE = 1.602176634e-19
KEV = 1e3 * QE
RE = 6.371e6

# Observed (SMR): tercile recovery times, two-component and post-forcing fits
OBS = {
    "tau_ratio_F1_F3": [0.77, 0.71, 0.83],
    "tau_F1_h": 7.14, "tau_F3_h": 9.30,
    "two_comp_tau_s_h": {"F1": 8.0, "F3": 12.0},
    "two_comp_fast": {"tau_f_h": [1.5, 2.0], "share": [0.097, 0.110]},
    "post_forcing_tau_h": {"F1": 8.20, "F3": 11.40, "ratio": [0.72, 0.65, 0.80]},
}
# Activity of the event sample per tercile (event table and data/ext/SW-All.csv)
F_LOW, F_HIGH = 76.0, 167.5          # mean F10.7 (81-day centred), lowest / highest tercile
KP_REC_LOW, KP_REC_HIGH = 1.86, 2.27  # mean Kp over 0-48 h after forcing
ISN13_LOW, ISN13_HIGH = 18.5, 138.1   # 13-month mean sunspot number (SILSO v2)
KP_MAX = 3.3                          # median Kp max during forcing (both terciles)


# ---------------------------------------------------------------- cross sections
def sigma_ram(E_keV, species):
    """Charge-exchange cross section with H (m^2): polynomial fits in log10(E/keV)
    used by RAM / RAM-SCB (lanl/RAM-SCB, src/ModRamLoss.f90)."""
    x = np.log10(np.maximum(E_keV, 1e-2))
    if species == "H":
        y = -18.767 - 0.11017 * x - 3.8173e-2 * x**2 - 0.1232 * x**3 - 5.0488e-2 * x**4
    elif species == "O":
        y = -18.987 - 0.10613 * x - 5.4841e-3 * x**2 - 1.6262e-2 * x**3 - 7.0554e-3 * x**4
    else:
        raise ValueError(species)
    return 10.0**y


def sigma_H_swaczyna(E_keV_per_u):
    """H+ + H charge exchange (m^2), Swaczyna et al. (2025, ApJS 277, 17), Eq. A1
    (Janev & Smith form fitted to Schultz et al. 2023 and Barnett 1990)."""
    A = [4.8569, 21.906, 31.487, 0.12018, 4.1402e-6, 3.7524, 8.8476e-12, 6.1091]
    E = np.asarray(E_keV_per_u, float)
    s_cm2 = 1e-16 * A[0] * np.log(A[1] / E + A[2]) / (1 + A[3] * E + A[4] * E**A[5] + A[6] * E**A[7])
    return s_cm2 * 1e-4


MASS = {"H": MP, "O": 16 * MP}


def speed(E_keV, species):
    return np.sqrt(2 * E_keV * KEV / MASS[species])  # non-relativistic, fine < 1 MeV


# ---------------------------------------------------------------- geocorona (m^-3)
def nH_rairden(r):
    """Rairden et al. (1986) fit as implemented in RAM-SCB (ModRamScb.f90), r in RE."""
    return 10.0 ** (13.326 - 3.6908 * r + 1.1362 * r**2 - 0.16984 * r**3 + 0.009553 * r**4)


def nH_ostgaard(r):
    """Østgaard et al. (2003), Table 2, solar zenith angle 90 deg (cm^-3 -> m^-3)."""
    return (10000 * np.exp(-r / 1.02) + 70 * np.exp(-r / 8.2)) * 1e6


H_MODELS = {"rairden": nH_rairden, "ostgaard": nH_ostgaard}


def bounce_avg_density(nfun, L, a0_deg):
    """Dipole bounce-averaged density along the guiding-centre path."""
    if a0_deg >= 89.9:
        return float(nfun(L))
    s2 = np.sin(np.radians(a0_deg)) ** 2

    def bratio(lam):
        sl = np.sin(lam)
        return np.sqrt(1 + 3 * sl**2) / np.cos(lam) ** 6

    # mirror latitude: B(lam_m)/B_eq = 1/sin^2 a0
    lo, hi = 0.0, np.radians(89.0)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if bratio(mid) * s2 < 1:
            lo = mid
        else:
            hi = mid
    lam_m = 0.5 * (lo + hi)

    def w(lam):
        arg = 1 - bratio(lam) * s2
        return np.cos(lam) * np.sqrt(1 + 3 * np.sin(lam) ** 2) / np.sqrt(max(arg, 1e-12))

    num = quad(lambda l: nfun(L * np.cos(l) ** 2) * w(l), 0, lam_m, limit=200)[0]
    den = quad(w, 0, lam_m, limit=200)[0]
    return num / den


# ---------------------------------------------------------------- plasmasphere / Coulomb
def ne_ca92(L, R13, doy=80):
    """Carpenter & Anderson (1992) saturated plasmasphere (Eq. 5 solar-cycle term), m^-3.
    R13 is the 13-month mean sunspot number on the scale of the paper (SILSO v1)."""
    d = doy
    seas = 0.15 * (np.cos(2 * np.pi * (d + 9) / 365) - 0.5 * np.cos(4 * np.pi * (d + 9) / 365))
    logn = (-0.3145 * L + 3.9043) + (seas + 0.00127 * R13 - 0.0635) * np.exp(-(L - 2) / 1.5)
    return 10.0**logn * 1e6


def coulomb_energy_rate(E_keV, species, ne, T_eV=1.0, lnL=20.0):
    """Energy-loss rate (s^-1) of a fast ion on a Maxwellian e- + H+ plasma,
    NRL Plasma Formulary: nu_eps = 2[(m_a/m_b) psi(x) - psi'(x)] nu0, cgs units."""
    from scipy.special import erf
    e_cgs = 4.80320e-10
    ma = MASS[species] * 1e3
    v = speed(E_keV, species) * 1e2
    n = ne * 1e-6
    rate = 0.0
    for mb in (ME * 1e3, MP * 1e3):
        x = mb * v**2 / (2 * T_eV * 1.602176634e-12)
        psi = erf(np.sqrt(x)) - 2 * np.sqrt(x / np.pi) * np.exp(-x)
        dpsi = 2 * np.sqrt(x / np.pi) * np.exp(-x)
        nu0 = 4 * np.pi * e_cgs**4 * lnL * n / (ma**2 * v**3)
        rate = rate + 2 * ((ma / mb) * psi - dpsi) * nu0
    return rate


# ---------------------------------------------------------------- grids
E = np.logspace(0, np.log10(400), 90)          # keV
dlnE = np.gradient(np.log(E))
LG = np.arange(3.0, 5.76, 0.25)
A0 = np.array([15, 25, 35, 45, 55, 65, 75, 85, 90.0])
T_SLOW = np.arange(0, 38.01, 0.5)              # h after slow-phase start (10 -> 48 h)


def nbar_tables():
    tab = {}
    for name, f in H_MODELS.items():
        tab[name] = np.array([[bounce_avg_density(f, L, a) for a in A0] for L in LG])
    return tab


def lognorm_spec(Epk, w):
    """Energy-content distribution per ln E, peaked at Epk (keV)."""
    g = np.exp(-0.5 * (np.log(E / Epk) / w) ** 2)
    return g / np.sum(g * dlnE)


def decay_curve(p, level, nbar, t_h=None):
    """Energy content W(t)/W(0) over the slow phase for one parameter draw.
    level: 'low' or 'high' activity. Returns (W(t), tau_inst_h, extras)."""
    hi = level == "high"
    # --- geocorona: models are solar-maximum profiles; low activity = /R_H
    nH = nbar[p["hmodel"]] * (1.0 if hi else 1.0 / p["R_H"])            # (L, a0)
    # --- composition: O+/H+ energy ratio at high activity from f_O,hi; low scaled by Young-type factor
    rO_hi = p["fO_hi"] / (1 - p["fO_hi"])
    rO = rO_hi if hi else rO_hi / p["R_O"]
    fO = rO / (1 + rO)
    # --- spectra: optional cooling at high F10.7 (Kistler & Mouikis 2016)
    sE = p["sE"] if hi else 1.0
    gH = lognorm_spec(p["EH"] * sE, p["wH"])
    gO = lognorm_spec(p["EO"] * sE, p["wO"])
    # --- radial and pitch-angle weights
    hL = np.exp(-0.5 * ((LG - p["L0"]) / 0.5) ** 2); hL /= hL.sum()
    a = np.radians(A0)
    pa = np.sin(a) ** p["k"] * np.sin(a) * np.gradient(a); pa /= pa.sum()
    # --- Coulomb inside the plasmapause
    R13 = (ISN13_HIGH if hi else ISN13_LOW) * 0.6   # SILSO v2 -> v1 scale
    ne = np.where(LG < p["Lpp"], ne_ca92(LG, R13), 0.0)                 # (L,)
    W0, lam = [], []
    for sp, f, g in (("H", 1 - fO, gH), ("O", fO, gO)):
        sv = sigma_ram(E, sp) * p["sig_" + sp] * speed(E, sp)            # (E,)
        cx = sv[:, None, None] * nH[None, :, :]                          # (E, L, a0)
        cou = np.stack([coulomb_energy_rate(E, sp, n) if n > 0 else np.zeros_like(E) for n in ne], 1)
        rate = cx + p["coul_on"] * cou[:, :, None]
        w = f * (g * dlnE)[:, None, None] * hL[None, :, None] * pa[None, None, :]
        W0.append(w); lam.append(rate)
    W0 = np.concatenate([x.ravel() for x in W0]); lam = np.concatenate([x.ravel() for x in lam])
    t = (T_SLOW if t_h is None else t_h) * 3600
    Wt = (W0[None, :] * np.exp(-lam[None, :] * t[:, None])).sum(1)
    tau_inst = 1 / np.sum(W0 * lam) / 3600
    # CX-only instantaneous rate (diagnostic)
    return Wt / Wt[0], tau_inst, fO


def efold(Wn):
    """e-folding time (h) from a least-squares fit of ln W over 10-48 h."""
    return -1 / np.polyfit(T_SLOW, np.log(Wn), 1)[0]


def draw(rng, mode="all"):
    """One parameter draw. mode selects which activity contrasts are switched on."""
    p = {
        "hmodel": rng.choice(["rairden", "ostgaard"]),
        "R_H": rng.uniform(1.0, 1.7),
        "fO_hi": rng.uniform(0.08, 0.30),
        "R_O": np.exp(rng.uniform(0.005, 0.012) * (F_HIGH - F_LOW) + 0.17 * (KP_REC_HIGH - KP_REC_LOW)),
        "EH": np.exp(rng.uniform(np.log(20), np.log(80))),
        "EO": np.exp(rng.uniform(np.log(10), np.log(50))),
        "wH": rng.uniform(0.6, 1.0), "wO": rng.uniform(0.6, 1.0),
        "sE": rng.uniform(0.8, 1.0),
        "L0": rng.uniform(3.5, 4.5),
        "k": rng.uniform(0.5, 2.0),
        "sig_H": rng.uniform(0.8, 1.2), "sig_O": rng.uniform(0.7, 1.3),
        "Lpp": rng.uniform(3.5, 4.8),
        "coul_on": 1.0,
    }
    if mode in ("geo", "none"):
        p["R_O"] = 1.0
    if mode in ("oplus", "none"):
        p["R_H"] = 1.0
    if mode != "all":
        p["sE"] = 1.0
    return p


def run_mc(n, seed, nbar, mode="all"):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        p = draw(rng, mode)
        Wl, til, fOl = decay_curve(p, "low", nbar)
        Wh, tih, fOh = decay_curve(p, "high", nbar)
        tl, th = efold(Wl), efold(Wh)
        # observable-equivalent: add a common, activity-independent loss calibrated so that
        # the high-activity slow-phase e-fold equals the observed slow tau (12 h)
        lam_cx_h = 1 / th
        lam_other = max(1 / OBS["two_comp_tau_s_h"]["F3"] - lam_cx_h, 0.0)
        tlo_obs = 1 / (1 / tl + lam_other) if lam_other > 0 else tl
        thi_obs = 1 / (1 / th + lam_other) if lam_other > 0 else th
        em = emulate_index(p, nbar) if mode == "all" else {"ratio_free": np.nan, "ratio_fixed": np.nan,
                                                            "dy48": np.nan, "lam_o_per_h": np.nan}
        rows.append({**em, **{k: (float(v) if not isinstance(v, str) else v) for k, v in p.items()},
                     "tau_inst_low": til, "tau_inst_high": tih,
                     "tau_fit_low": tl, "tau_fit_high": th,
                     "ratio_inst": til / tih, "ratio_fit": tl / th,
                     "ratio_diluted": tlo_obs / thi_obs, "cx_share_high": min(1.0, (1 / th) / (1 / 12.0)),
                     "fO_low": fOl, "fO_high": fOh,
                     "rem48_low": Wl[-1], "rem48_high": Wh[-1]})
    return rows


T_FULL = np.arange(0, 48.01, 0.5)


def fit_burton_free(t, y, free=True):
    """Fit y = u + A exp(-t/tau) (u free) or A exp(-t/tau) (u = 0); returns tau (h)."""
    from scipy.optimize import curve_fit
    if free:
        f = lambda t, u, A, tau: u + A * np.exp(-t / tau)
        p0 = (0.0, 1.0, 10.0); bnd = ([-1, 0, 0.5], [1, 2, 500])
    else:
        f = lambda t, A, tau: A * np.exp(-t / tau)
        p0 = (1.0, 10.0); bnd = ([0, 0.5], [2, 500])
    return float(curve_fit(f, t, y, p0=p0, bounds=bnd, maxfev=20000)[0][-1])


def emulate_index(p, nbar, share_f=0.10, tau_f=2.0, tau_s_hi=12.0):
    """Synthetic normalised recovery after forcing: an equal fast part plus a slow part
    decaying by CX + Coulomb + a common activity-independent loss. The common loss is
    set so that the high-activity slow part has an e-fold of tau_s_hi over 0-48 h."""
    out = {}
    W = {lv: decay_curve(p, lv, nbar, T_FULL)[0] for lv in ("low", "high")}
    th = -1 / np.polyfit(T_FULL, np.log(W["high"]), 1)[0]
    lam_o = max(1 / tau_s_hi - 1 / th, 0.0)
    for lv in ("low", "high"):
        y = share_f * np.exp(-T_FULL / tau_f) + (1 - share_f) * W[lv] * np.exp(-lam_o * T_FULL)
        out[lv] = {"free": fit_burton_free(T_FULL, y, True), "fixed": fit_burton_free(T_FULL, y, False),
                   "y48": float(y[-1])}
    return {"ratio_free": out["low"]["free"] / out["high"]["free"],
            "ratio_fixed": out["low"]["fixed"] / out["high"]["fixed"],
            "dy48": out["low"]["y48"] - out["high"]["y48"], "lam_o_per_h": lam_o}


def scenarios(nbar):
    """Deterministic central case and one-at-a-time variations."""
    base = {"hmodel": "rairden", "R_H": 1.35, "fO_hi": 0.2, "R_O": float(np.exp(0.01 * (F_HIGH - F_LOW)
            + 0.17 * (KP_REC_HIGH - KP_REC_LOW))), "EH": 40.0, "EO": 25.0, "wH": 0.8, "wO": 0.8, "sE": 1.0,
            "L0": 4.0, "k": 1.0, "sig_H": 1.0, "sig_O": 1.0, "Lpp": 4.1, "coul_on": 1.0}
    var = {"central": {}, "R_H=0.8 (more H at solar min.)": {"R_H": 0.8}, "R_H=1.0": {"R_H": 1.0},
           "R_H=1.7": {"R_H": 1.7}, "O+ fraction equal (R_O=1)": {"R_O": 1.0},
           "fO_hi=0.35": {"fO_hi": 0.35}, "fO_hi=0.08": {"fO_hi": 0.08},
           "EH=20 keV": {"EH": 20.0}, "EH=80 keV": {"EH": 80.0}, "EO=50 keV": {"EO": 50.0},
           "cooler at high activity (sE=0.8)": {"sE": 0.8}, "no Coulomb": {"coul_on": 0.0},
           "Ostgaard profile": {"hmodel": "ostgaard"}}
    out = {}
    for name, d in var.items():
        p = {**base, **d}
        Wl, til, fOl = decay_curve(p, "low", nbar); Wh, tih, fOh = decay_curve(p, "high", nbar)
        em = emulate_index(p, nbar)
        out[name] = {"tau_fit_low": efold(Wl), "tau_fit_high": efold(Wh), "ratio_fit": efold(Wl) / efold(Wh),
                     "ratio_inst": til / tih, "fO_low": fOl, "fO_high": fOh, **em}
    return base, out


def q(x, qs=(0.05, 0.16, 0.5, 0.84, 0.95)):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if x.size == 0:
        return None
    return {f"p{int(100 * k)}": float(np.quantile(x, k)) for k in qs}


def sensitivity(rows, keys):
    """Spearman rank correlation of each input with log ratio_fit."""
    from scipy.stats import spearmanr
    y = np.log([r["ratio_fit"] for r in rows])
    out = {}
    for k in keys:
        x = [r[k] if not isinstance(r[k], str) else float(r[k] == "rairden") for r in rows]
        out[k] = float(spearmanr(x, y).statistic)
    return out


def checks():
    """Cross-section cross-check and reference lifetimes at L = 4."""
    Es = np.array([1, 3, 10, 20, 30, 50, 100, 200.0])
    s_ram = sigma_ram(Es, "H"); s_sw = sigma_H_swaczyna(Es)
    nb = {m: nH_rairden(4.0) if m == "rairden" else nH_ostgaard(4.0) for m in H_MODELS}
    life = {}
    for sp in ("H", "O"):
        life[sp] = {f"{e:g}keV": float(1 / (sigma_ram(e, sp) * speed(e, sp) * nb["rairden"]) / 3600) for e in Es}
    # crossover energy where the O+ and H+ CX lifetimes are equal
    Ef = np.logspace(0, 2.6, 2000)
    rH = sigma_ram(Ef, "H") * speed(Ef, "H"); rO = sigma_ram(Ef, "O") * speed(Ef, "O")
    cross = float(Ef[np.argmin(np.abs(np.log(rH / rO)))])
    ne4 = {"low": float(ne_ca92(4.0, ISN13_LOW * 0.6) * 1e-6), "high": float(ne_ca92(4.0, ISN13_HIGH * 0.6) * 1e-6)}
    coul = {sp: {f"{e:g}keV": float(1 / coulomb_energy_rate(e, sp, ne_ca92(4.0, 50)) / 3600) for e in Es}
            for sp in ("H", "O")}
    return {"E_keV": Es.tolist(), "sigmaH_RAM_over_Swaczyna": (s_ram / s_sw).round(3).tolist(),
            "nH_L4_cm3": {m: float(v * 1e-6) for m, v in nb.items()},
            "cx_lifetime_h_L4_equatorial_rairden": life, "cx_crossover_keV": cross,
            "ne_L4_cm3_CA92": ne4, "coulomb_lifetime_h_L4_R50": coul,
            "plasmapause_Lppi_CA92_KpMax": 5.6 - 0.46 * KP_MAX}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    nbar = nbar_tables()
    res = {"inputs": {"F_low": F_LOW, "F_high": F_HIGH, "Kp_rec": [KP_REC_LOW, KP_REC_HIGH],
                      "ISN13": [ISN13_LOW, ISN13_HIGH], "Kp_max": KP_MAX, "observed": OBS},
           "checks": checks(),
           "nbar_over_equatorial_L4": {m: (nbar[m][LG.tolist().index(4.0)] /
                                          nbar[m][LG.tolist().index(4.0), -1]).round(3).tolist() for m in nbar},
           "pitch_angles_deg": A0.tolist()}
    runs = {}
    for mode, seed in (("all", a.seed), ("geo", a.seed + 1), ("oplus", a.seed + 2)):
        rows = run_mc(a.n, seed, nbar, mode)
        runs[mode] = rows
        res[f"mc_{mode}"] = {k: q([r[k] for r in rows]) for k in
                             ("ratio_fit", "ratio_inst", "ratio_diluted", "tau_fit_low", "tau_fit_high",
                              "tau_inst_low", "tau_inst_high", "cx_share_high", "fO_low", "fO_high",
                              "rem48_low", "rem48_high", "ratio_free", "ratio_fixed", "dy48")}
        res[f"mc_{mode}"]["frac_ratio_lt_1"] = float(np.mean([r["ratio_fit"] < 1 for r in rows]))
        res[f"mc_{mode}"]["frac_ratio_le_0.83"] = float(np.mean([r["ratio_fit"] <= 0.83 for r in rows]))
    res["sensitivity_spearman_logratio"] = sensitivity(
        runs["all"], ["hmodel", "R_H", "fO_hi", "R_O", "EH", "EO", "wH", "wO", "sE", "L0", "k",
                      "sig_H", "sig_O", "Lpp"])
    # share of log-ratio variance: geocorona-only vs O+-only runs
    vg = np.var(np.log([r["ratio_fit"] for r in runs["geo"]]))
    vo = np.var(np.log([r["ratio_fit"] for r in runs["oplus"]]))
    mg = np.median(np.log([r["ratio_fit"] for r in runs["geo"]]))
    mo = np.median(np.log([r["ratio_fit"] for r in runs["oplus"]]))
    res["decomposition"] = {"median_log_ratio_geo_only": float(mg), "median_log_ratio_oplus_only": float(mo),
                            "var_log_ratio_geo_only": float(vg), "var_log_ratio_oplus_only": float(vo),
                            "share_of_median_effect_geo": float(mg / (mg + mo)) if (mg + mo) else None}
    res["scenario_base"], res["scenarios"] = scenarios(nbar)
    for k, v in res["scenarios"].items():
        print(f"{k:38s} fit {v['ratio_fit']:.3f} inst {v['ratio_inst']:.3f} free {v['ratio_free']:.3f} "
              f"fixed {v['ratio_fixed']:.3f} tau_hi {v['tau_fit_high']:.1f} fO {v['fO_low']:.2f}/{v['fO_high']:.2f}")
    (OUT / "model.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("checks", "decomposition", "sensitivity_spearman_logratio")}, indent=1))
    for m in ("all", "geo", "oplus"):
        r = res[f"mc_{m}"]
        print(m, "ratio_fit", {k: round(v, 3) for k, v in r["ratio_fit"].items()},
              "diluted", {k: round(v, 3) for k, v in r["ratio_diluted"].items()},
              "tau_hi", round(r["tau_fit_high"]["p50"], 1), "tau_lo", round(r["tau_fit_low"]["p50"], 1),
              "inst_hi", round(r["tau_inst_high"]["p50"], 1), "cx_share", round(r["cx_share_high"]["p50"], 2))


if __name__ == "__main__":
    main()
