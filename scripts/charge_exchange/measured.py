"""Charge-exchange and Coulomb decay of the slow-phase ring current with the measured ion spectra.

Uses the recovery-phase (10-48 h after forcing) energy content per unit ln E of H+ and O+ measured by the Van
Allen Probes (HOPE + RBSPICE) and Arase (LEP-i + MEP-i) in L = 3-4, 4-5, 5-6 for the lowest and highest F10.7
terciles (spectra.py) in the loss model of loss_model.py. Two spectral definitions: the total slow-phase content and the storm excess
(slow phase minus the quiet days of the same month, negative channels set to zero).

Still assumed (sampled by Monte Carlo): the geocoronal profile and its solar-cycle factor R_H,
cross-section factors, pitch-angle anisotropy, plasmapause. Event bootstrap of the spectra inside each tercile.

Outputs per mission and spectral definition:
  * tau_fit(F1)/tau_fit(F3): e-folding of the energy content over 10-48 h (CX + Coulomb only);
  * the same diluted by an activity-independent loss that sets the high-activity slow e-fold to 12 h;
  * the free-level Burton fit of the synthetic index 0.1 exp(-t/2 h) + 0.9 W(t) exp(-lambda_o t);
  * the late residual: difference of the remaining fraction at 48 h, times the measured excess (nT-eq, DPS).
  Scenarios: full; R_H = 1 (spectra and composition only); spectra of F3 in both terciles (R_H only).

Usage: uv run python scripts/charge_exchange/measured.py [--n 500]
Out:   results/charge_exchange/measured_spectra.json
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loss_model as C  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = C.RESULTS / "charge_exchange"
SPEC = ROOT / "data" / "insitu" / "spectra" / "spectra_events.npz"
LC = np.array([3.5, 4.5, 5.5])
RE = 6.371e6
DV = 2 * np.pi * (32 / 35) * LC ** 2 * 1.0 * RE ** 3      # m^3 per unit-L shell (dipole, as build_passes)
E_PER_NT = 4.0e13
A0 = C.A0
T_SLOW = C.T_SLOW
T_FULL = C.T_FULL


def load():
    z = np.load(SPEC, allow_pickle=True)
    meta = pd.read_json(io.StringIO(str(z["meta"])), orient="records")
    return z["EG"], z["spec"], z["qspec"], meta


def tercile_spectra(spec, qspec, meta, mission, fq, idx=None, kind="total"):
    """Mean (over events) energy content per ln E, shape (3 L, 2 species, E), nPa-equivalent."""
    m = np.where((meta.mission == mission) & (meta.fq == fq))[0]
    if idx is not None:
        m = m[idx]
    S = spec[m]
    if kind == "excess":
        S = np.clip(S - qspec[m], 0, None)
        # events without a quiet reference drop out
        S = np.where(np.isfinite(qspec[m]), S, np.nan)
    return np.nanmean(S, 0)


def content_nT(W, dl):
    """DPS-equivalent depression (nT) of the L = 3-6 content W (3 L, 2 species, E) in nPa-equivalent per ln E."""
    u = np.nansum(W * dl, -1) * 1e-9                       # J m^-3 per L bin and species
    return -(u * DV[:, None]).sum() / E_PER_NT


def nbar_LC():
    return {name: np.array([[C.bounce_avg_density(f, L, a) for a in A0] for L in LC]) for name, f in C.H_MODELS.items()}


def decay(Wspec, EG, p, level, nbar, t_h):
    """Normalised energy content W(t)/W(0) for measured spectra Wspec (3 L, 2 sp, E)."""
    hi = level == "high"
    nH = nbar[p["hmodel"]] * (1.0 if hi else 1.0 / p["R_H"])         # (L, a0)
    a = np.radians(A0)
    pa = np.sin(a) ** p["k"] * np.sin(a) * np.gradient(a); pa /= pa.sum()
    dl = np.gradient(np.log(EG))
    R13 = (C.ISN13_HIGH if hi else C.ISN13_LOW) * 0.6
    ne = np.where(LC < p["Lpp"], C.ne_ca92(LC, R13), 0.0)
    W0, lam = [], []
    for s_i, sp in enumerate(("H", "O")):
        sv = C.sigma_ram(EG, sp) * p["sig_" + sp] * C.speed(EG, sp)          # (E,)
        cx = sv[:, None, None] * nH[None, :, :]                              # (E, L, a0)
        cou = np.stack([C.coulomb_energy_rate(EG, sp, n) if n > 0 else np.zeros_like(EG) for n in ne], 1)
        rate = cx + p["coul_on"] * cou[:, :, None]
        w = (np.nan_to_num(Wspec[:, s_i, :]).T * dl[:, None] * DV[None, :])[:, :, None] * pa[None, None, :]
        W0.append(w.ravel()); lam.append(rate.ravel())
    W0 = np.concatenate(W0); lam = np.concatenate(lam)
    t = t_h * 3600
    Wt = (W0[None, :] * np.exp(-lam[None, :] * t[:, None])).sum(1)
    return Wt / Wt[0], 1 / np.sum(W0 * lam / W0.sum()) / 3600


def emulate(Wl, Wh, share_f=0.10, tau_f=2.0, tau_s_hi=12.0):
    th = -1 / np.polyfit(T_FULL, np.log(Wh), 1)[0]
    lam_o = max(1 / tau_s_hi - 1 / th, 0.0)
    out = {}
    for lv, W in (("low", Wl), ("high", Wh)):
        y = share_f * np.exp(-T_FULL / tau_f) + (1 - share_f) * W * np.exp(-lam_o * T_FULL)
        out[lv] = (C.fit_burton_free(T_FULL, y, True), C.fit_burton_free(T_FULL, y, False), y[-1])
    return {"ratio_free": out["low"][0] / out["high"][0], "ratio_fixed": out["low"][1] / out["high"][1],
            "dy48": out["low"][2] - out["high"][2], "tau_free_high": out["high"][0]}


def draw(rng):
    return {"hmodel": rng.choice(["rairden", "ostgaard"]), "R_H": rng.uniform(1.0, 1.7), "k": rng.uniform(0.5, 2.0),
            "sig_H": rng.uniform(0.8, 1.2), "sig_O": rng.uniform(0.7, 1.3), "Lpp": rng.uniform(3.5, 4.8), "coul_on": 1.0}


def q(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return {f"p{k}": float(np.quantile(x, k / 100)) for k in (5, 16, 50, 84, 95)} if x.size else None


def descr(EG, W):
    """Energy-weighted mean energy, median energy and O+ fraction of a (3 L, 2 sp, E) content."""
    dl = np.gradient(np.log(EG))
    out = {}
    for s_i, sp in enumerate(("H", "O")):
        w = (np.nan_to_num(W[:, s_i, :]) * dl[None, :] * DV[:, None]).sum(0)
        out[f"Ebar_{sp}_keV"] = float((w * EG).sum() / w.sum())
        c = np.cumsum(w) / w.sum()
        out[f"Emed_{sp}_keV"] = float(EG[np.searchsorted(c, 0.5)])
        out[f"frac_{sp}_above_100keV"] = float(w[EG > 100].sum() / w.sum())
    tot = [(np.nan_to_num(W[:, s, :]) * dl[None, :] * DV[:, None]).sum() for s in (0, 1)]
    out["f_O"] = float(tot[1] / (tot[0] + tot[1]))
    out["dB_nT"] = content_nT(W, dl)
    return out


def run(EG, spec, qspec, meta, mission, kind, n, seed, nbar):
    rng = np.random.default_rng(seed)
    n1 = int(((meta.mission == mission) & (meta.fq == "F1")).sum()); n3 = int(((meta.mission == mission) & (meta.fq == "F3")).sum())
    W1 = tercile_spectra(spec, qspec, meta, mission, "F1", kind=kind)
    W3 = tercile_spectra(spec, qspec, meta, mission, "F3", kind=kind)
    dl = np.gradient(np.log(EG))
    res = {"n_events": [n1, n3], "F1": descr(EG, W1), "F3": descr(EG, W3)}
    res["f_O_ratio_F3_F1"] = res["F3"]["f_O"] / res["F1"]["f_O"]
    rows = {sc: [] for sc in ("full", "RH1_spectra_only", "same_spectra_RH_only")}
    fO = []
    for i in range(n):
        b1 = rng.integers(0, n1, n1); b3 = rng.integers(0, n3, n3)
        w1 = tercile_spectra(spec, qspec, meta, mission, "F1", b1, kind)
        w3 = tercile_spectra(spec, qspec, meta, mission, "F3", b3, kind)
        fO.append(descr(EG, w3)["f_O"] / descr(EG, w1)["f_O"])
        p = draw(rng)
        for sc in rows:
            pp = dict(p)
            if sc == "RH1_spectra_only":
                pp["R_H"] = 1.0
            wl = w3 if sc == "same_spectra_RH_only" else w1
            Wl, til = decay(wl, EG, pp, "low", nbar, T_SLOW); Wh, tih = decay(w3, EG, pp, "high", nbar, T_SLOW)
            tl, th = C.efold(Wl), C.efold(Wh)
            lam_o = max(1 / 12.0 - 1 / th, 0.0)
            dil = (1 / (1 / tl + lam_o)) / (1 / (1 / th + lam_o))
            Wlf, _ = decay(wl, EG, pp, "low", nbar, T_FULL); Whf, _ = decay(w3, EG, pp, "high", nbar, T_FULL)
            em = emulate(Wlf, Whf)
            xl = content_nT(wl, dl); xh = content_nT(w3, dl)
            rows[sc].append({**{k: v for k, v in pp.items() if k != "hmodel"}, "ratio_fit": tl / th, "ratio_inst": til / tih,
                             "tau_fit_low": tl, "tau_fit_high": th, "tau_inst_high": tih, "ratio_diluted": dil, **em,
                             "rem48_low": Wl[-1], "rem48_high": Wh[-1], "drem48": Wl[-1] - Wh[-1],
                             "dB10_low_nT": xl, "dB10_high_nT": xh,
                             # late residual of the CX difference: (remaining fraction low - high) x mean |content| (nT)
                             "late_resid_nT": (Wl[-1] - Wh[-1]) * 0.5 * (abs(xl) + abs(xh)),
                             "late_level_diff_nT": Wl[-1] * abs(xl) - Wh[-1] * abs(xh)})
    res["f_O_ratio_boot"] = q(fO)
    for sc, r in rows.items():
        df = pd.DataFrame(r)
        res[sc] = {k: q(df[k]) for k in ("ratio_fit", "ratio_inst", "ratio_diluted", "ratio_free", "ratio_fixed", "dy48",
                                         "tau_fit_low", "tau_fit_high", "tau_inst_high", "rem48_low", "rem48_high",
                                         "drem48", "late_resid_nT", "late_level_diff_nT", "dB10_low_nT", "dB10_high_nT")}
        res[sc]["frac_ratio_fit_lt1"] = float((df.ratio_fit < 1).mean())
        res[sc]["frac_ratio_free_le_0.83"] = float((df.ratio_free <= 0.83).mean())
    return res, W1, W3


def curve_emulation():
    """Normalised post-forcing recovery with a remnant present at t = 0:
    y = 0.1 exp(-t/2 h) + 0.9 [(1 - r) exp(-t/tau_m) + r exp(-t/tau_r)], tau_r per activity level; free-level
    Burton fit over 0-48 h; ratio tau_fit(low)/tau_fit(high)."""
    rows = []
    for tm in (7.0, 8.0, 10.0):
        for r in (0.1, 0.2, 0.3, 0.5):
            for th in (12.0, 18.0, 24.0, 36.0, 48.0):
                yh = 0.1 * np.exp(-T_FULL / 2) + 0.9 * ((1 - r) * np.exp(-T_FULL / tm) + r * np.exp(-T_FULL / th))
                fh = C.fit_burton_free(T_FULL, yh, True)
                for tl in (6.0, 9.0, 12.0, 18.0, 24.0, 36.0, 48.0, 96.0, 240.0, 1e6):
                    yl = 0.1 * np.exp(-T_FULL / 2) + 0.9 * ((1 - r) * np.exp(-T_FULL / tm) + r * np.exp(-T_FULL / tl))
                    rows.append({"tau_m": tm, "r": r, "tau_r_high": th, "tau_r_low": tl, "contrast": tl / th,
                                 "ratio_free": C.fit_burton_free(T_FULL, yl, True) / fh})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    EG, spec, qspec, meta = load()
    nbar = nbar_LC()
    out = {"events": meta.groupby(["mission", "fq"]).size().to_dict().__repr__(), "curve_emulation": curve_emulation()}
    for mission in ("RBSP", "Arase"):
        for kind in ("total", "excess"):
            r, W1, W3 = run(EG, spec, qspec, meta, mission, kind, a.n, a.seed, nbar)
            out[f"{mission}_{kind}"] = r
            print(mission, kind, "n", r["n_events"], "fO", round(r["F1"]["f_O"], 3), round(r["F3"]["f_O"], 3),
                  "Ebar_H", round(r["F1"]["Ebar_H_keV"], 1), round(r["F3"]["Ebar_H_keV"], 1),
                  "dB", round(r["F1"]["dB_nT"], 2), round(r["F3"]["dB_nT"], 2), flush=True)
            for sc in ("full", "RH1_spectra_only", "same_spectra_RH_only"):
                x = r[sc]
                print(f"  {sc:22s} fit {x['ratio_fit']['p50']:.3f} [{x['ratio_fit']['p5']:.3f},{x['ratio_fit']['p95']:.3f}] "
                      f"free {x['ratio_free']['p50']:.3f} [{x['ratio_free']['p5']:.3f},{x['ratio_free']['p95']:.3f}] "
                      f"diluted {x['ratio_diluted']['p50']:.3f} drem48 {x['drem48']['p50']:.3f} late {x['late_resid_nT']['p50']:.2f} nT "
                      f"tau_hi {x['tau_fit_high']['p50']:.0f} h", flush=True)
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / "measured_spectra.json").write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
