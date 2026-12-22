"""Time scale of the activity dependence and prior geomagnetic activity: daily against 81-day F10.7, the
activity of the preceding days, and Lyman-alpha.

Usage: uv run python scripts/activity_clock.py CMD [options]

Subcommands (both write results/activity_clock/activity_clock.json, one entry per index):
  clock        for SMR, SYM-H and Dst: (1) log tau in cells (terciles of the 81-day centred F10.7 by thirds of the
               departure of the daily F10.7 from it) regressed on the cell medians, and per-event regressions of
               log tau and of the late level (24-48 h after forcing minus the pre-event level, or minus the median
               of the previous 7 days) on both; (2) the same with the mean SME and VBs over the 1, 3 and 7 days that
               end 6 h before forcing and the mean index over the previous 7 days, and the fraction of the F10.7
               dependence they absorb (paired bootstrap); (3) the part of Lyman-alpha not explained by F10.7
  clock_bins   cells with 5 and 7 bins of the daily departure (SMR, SYM-H)
Options: --B N (default 500)

Needs data/ext/lyman_alpha/composite_lyman_alpha.csv (scripts/prepare/fetch_lyman_alpha.py).
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rc import analysis as A  # noqa: E402
from rc import events as EV  # noqa: E402
from rc.analysis import (add_f, data, dump, event_cov, event_stats, fit_stats, fq_panel, late_level,  # noqa: E402
                         ols_boot, per_event_log_tau, say)
from rc.data import RESULTS, ROOT  # noqa: E402
from rc.events import evc_common  # noqa: E402

OUT = RESULTS / "activity_clock"
A.OUT = OUT
FOUT = "activity_clock"


def _lya():
    """LISIRD composite Lyman-alpha, daily, in mW/m^2; returns (daily, 81-day centred mean)."""
    f = ROOT / "data" / "ext" / "lyman_alpha" / "composite_lyman_alpha.csv"
    x = pd.read_csv(f)
    t = pd.Timestamp("1947-01-01") + pd.to_timedelta(np.floor(x.iloc[:, 0]).astype(int), unit="D")
    s = pd.Series(x.iloc[:, 1].to_numpy() * 1e3, index=t).groupby(level=0).mean()
    s = s.asfreq("1D")
    return s, s.rolling(81, center=True, min_periods=60).mean()


def clock_cov(evi, d, ix):
    """Per-event covariates: 81-day F10.7, departures of the daily F10.7 from it (day before, day of the event,
    mean of the 3 days before), Lyman-alpha (81-day mean, departure of the day before), and prior activity: mean
    SME and VBs over the 1, 3 and 7 days ending 6 h before forcing (>= 70% coverage), mean index over the 7 days."""
    sw = pd.read_csv(ROOT / "data" / "ext" / "SW-All.csv", usecols=["DATE", "F10.7_OBS", "F10.7_OBS_CENTER81"],
                     parse_dates=["DATE"]).set_index("DATE")
    dev = sw["F10.7_OBS"] - sw["F10.7_OBS_CENTER81"]
    ly, ly81 = _lya()
    lydev = ly - ly81
    D = evi.f_start.dt.normalize()
    one = pd.Timedelta("1D")
    C = pd.DataFrame(index=evi.index)
    C["F81"] = sw["F10.7_OBS_CENTER81"].reindex(D).to_numpy()
    C["dev_pre"] = dev.reindex(D - one).to_numpy()
    C["dev_on"] = dev.reindex(D).to_numpy()
    C["dev_3d"] = np.nanmean(np.stack([dev.reindex(D - k * one).to_numpy() for k in (1, 2, 3)]), 0)
    C["Lya81"] = ly81.reindex(D).to_numpy()
    C["Lya_dev"] = lydev.reindex(D - one).to_numpy()
    rows = []
    for fs in evi.f_start:
        e6 = fs - pd.Timedelta("6h")
        r = []
        for nd in (1, 3, 7):
            s = d.loc[e6 - pd.Timedelta(f"{nd}D"):e6 - pd.Timedelta("5min")]
            n = nd * 288
            r.append(s["SME"].mean() if s["SME"].count() >= 0.7 * n else np.nan)
            r.append(s["VBs"].mean() if s["VBs"].count() >= 0.7 * n else np.nan)
        r.append(d.loc[fs - pd.Timedelta("7D"):e6, ix].mean())
        rows.append(r)
    R = pd.DataFrame(rows, index=evi.index, columns=["SME1", "VBs1", "SME3", "VBs3", "SME7", "VBs7", "IX7"])
    return pd.concat([C, R], axis=1)


def _wls(y, X, w):
    A_ = np.column_stack([np.ones(len(y)), X]); W = np.sqrt(w)
    return np.linalg.lstsq(A_ * W[:, None], y * W, rcond=None)[0]


def cells(a_, b_, nb=3):
    """Labels of the cells: terciles of a_ by nb quantile bins of b_ inside each tercile ('' = excluded)."""
    ok = np.isfinite(a_) & np.isfinite(b_)
    lab = np.full(len(a_), "", object)
    ta = pd.qcut(pd.Series(a_[ok]), 3, labels=False).to_numpy()
    idx = np.where(ok)[0]
    for k in range(3):
        ii = idx[ta == k]
        tb = pd.qcut(pd.Series(b_[ii]), nb, labels=False).to_numpy()
        for m in range(nb):
            lab[ii[tb == m]] = f"A{k}B{m}"
    return lab


def cell_model(G, h, tt, lab, Fv, X, sF, sX, B, seed):
    """log tau per cell regressed (WLS, weights = events) on the cell medians of Fv (/sF) and X (/sX); also on each
    alone. Events resampled within cells. Returns point and CI of bF, bX, bF_alone, bX_alone, the fraction of bF
    absorbed by X and kappa = bX/bF."""
    grps = sorted(g for g in set(lab) if g)
    cid = [np.where(lab == g)[0] for g in grps]
    n = np.array([len(c) for c in cid], float)

    def one(sel):
        lt = np.array([np.log(fit_stats(G, h, tt, s)["tau"]) for s in sel])
        fc = np.array([np.median(Fv[s]) for s in sel]) / sF
        xc = np.array([np.median(X[s]) for s in sel]) / sX
        bj = _wls(lt, np.column_stack([fc, xc]), n)
        bf = _wls(lt, fc[:, None], n)[1]
        bx = _wls(lt, xc[:, None], n)[1]
        return np.array([bj[1], bj[2], bf, bx, 1 - bj[1] / bf, bj[2] / bj[1]]), lt, fc, xc
    p, lt, fc, xc = one(cid)
    rng = np.random.default_rng(seed)
    D_ = np.array([one([rng.choice(c, len(c)) for c in cid])[0] for _ in range(B)])
    names = ["bF_joint", "bX_joint", "bF_alone", "bX_alone", "absorption", "kappa"]
    out = {"n": dict(zip(grps, n.astype(int).tolist())),
           "cells": {g: {"tau_h": float(np.exp(lt[i])), "F": float(fc[i] * sF), "X": float(xc[i] * sX)} for i, g in enumerate(grps)}}
    for i, nm in enumerate(names):
        out[nm] = [float(p[i])] + np.nanquantile(D_[:, i], [.025, .975]).tolist()
        out[nm + "_se"] = float(np.nanstd(D_[:, i]))
    return out


def _lowpass_T(k):
    """Time constant (days) of a first-order low-pass filter that attenuates the 27-day modulation by k."""
    return float(27 / (2 * np.pi) * np.sqrt(1 / k ** 2 - 1)) if 0 < k < 1 else (0.0 if k >= 1 else float("inf"))


def _load():
    path = OUT / f"{FOUT}.json"
    return json.loads(path.read_text()) if path.exists() else {}


def cmd_clock_bins(a):
    """Finer bins of the daily departure (more contrast), SMR and SYM-H."""
    for ix in ("SMR", "SYM_H"):
        ev, _ = add_f(evc_common(ix))
        d = data(ev.assign(w_start=ev.w_start - pd.Timedelta("10D")), [ix, "SME"])
        P, evi = fq_panel(ev, d, ix)
        C = clock_cov(evi, d, ix)
        G, h, tt, _ = event_stats(P, False)
        F81 = C.F81.to_numpy()
        for dv in ("dev_pre", "dev_3d"):
            X = C[dv].to_numpy()
            for nb in (5, 7):
                r = cell_model(G, h, tt, cells(F81, X, nb), F81, X, 100.0, 100.0, a.B, 1_405_000 + nb + len(dv))
                r["T_days_from_kappa"] = _lowpass_T(r["kappa"][0])
                summ = _load()
                summ.setdefault(ix, {})[f"T1_cells_q{nb}_{dv}"] = r
                dump(FOUT, summ)
                say(f"{ix} cells {dv} nb={nb}: bF {np.round(r['bF_joint'], 3).tolist()} bX {np.round(r['bX_joint'], 3).tolist()} "
                    f"kappa {np.round(r['kappa'], 2).tolist()}")


def cmd_clock(a):
    """T1: daily against 81-day F10.7; T2: prior activity; T3: Lyman-alpha. Keys per index as in the paper map."""
    summ = _load()
    for ix in ("SMR", "SYM_H", "Dst"):
        primary = ix == "SMR"
        ev, _ = add_f(evc_common(ix))
        d = data(ev.assign(w_start=ev.w_start - pd.Timedelta("10D")), [ix, "SME", "P", "V"])
        P, evi = fq_panel(ev, d, ix)
        evi = event_cov(evi.reset_index(), d).set_index("event")
        C = clock_cov(evi, d, ix)
        late, late7 = late_level(evi, d, ix)
        G, h, tt, _ = event_stats(P, False)
        lt_e = per_event_log_tau(G, h, tt)
        F81 = C.F81.to_numpy()
        out = summ.get(ix, {})  # keeps the clock_bins entries
        out.update({"n_events": int(len(evi)), "n_late": int(np.isfinite(late).sum()),
                    "n_tau_event": int(np.isfinite(lt_e).sum())})
        say(f"{ix}: events {out['n_events']} | late (48 h free of forcing) {out['n_late']} | per-event tau inside bounds {out['n_tau_event']}")
        out["spread"] = {c: {"sd": float(np.nanstd(C[c])), "q": np.nanquantile(C[c], [.05, 1 / 3, .5, 2 / 3, .95]).tolist()}
                         for c in C.columns}
        out["corr"] = {f"{u}~{v}": float(pd.Series(C[u]).corr(pd.Series(C[v]))) for u, v in
                       (("F81", "dev_pre"), ("F81", "Lya81"), ("dev_pre", "Lya_dev"), ("dev_pre", "dev_on"), ("F81", "SME7"),
                        ("F81", "VBs7"), ("F81", "IX7"), ("F81", "SME1"), ("F81", "VBs1"))}
        ctrl = pd.DataFrame({"log_vbs_max": np.log(evi.vbs_max.to_numpy()), "log_P": np.log(evi.Pf.to_numpy()),
                             "V": evi.Vf.to_numpy() / 100, "vbs_post": evi.vbs_post.to_numpy()}, index=evi.index)

        def rep_cell(key, r):
            out[key] = r
            say(f"{ix} {key}: bF {np.round(r['bF_joint'], 3).tolist()} bX {np.round(r['bX_joint'], 3).tolist()} "
                f"absorbed {np.round(r['absorption'], 2).tolist()} kappa {np.round(r['kappa'], 2).tolist()}")
            summ[ix] = out; dump(FOUT, summ)
        # (1) daily departure against the 81-day mean
        devs = ("dev_pre", "dev_on", "dev_3d") if primary else ("dev_pre",)
        for dv in devs:
            X = C[dv].to_numpy()
            r = cell_model(G, h, tt, cells(F81, X), F81, X, 100.0, 100.0, a.B, 1_400_000 + len(dv))
            r["T_days_from_kappa"] = _lowpass_T(r["kappa"][0])
            rep_cell(f"T1_cells_{dv}", r)
            if primary:
                r = cell_model(G, h, tt, cells(X, F81), F81, X, 100.0, 100.0, a.B, 1_400_100 + len(dv))
                rep_cell(f"T1_cells_sym_{dv}", r)
            for yname, y, cc in (("logtau", lt_e, True), ("late", late, False), ("late_ref7", late7, False)):
                Xd = pd.DataFrame({"F81_100": F81 / 100, f"{dv}_100": X / 100}, index=evi.index)
                Xd = pd.concat([Xd, ctrl if cc else ctrl[["log_vbs_max", "log_P", "V"]]], axis=1)
                res, Dd, c = ols_boot(y, Xd, a.B, 1_400_200 + len(dv) + 7 * cc)
                kap = Dd[:, 1] / Dd[:, 0]
                res["kappa"] = [float(c[1] / c[0])] + np.quantile(kap, [.025, .975]).tolist()
                out[f"T1_event_{yname}_{dv}"] = res
                say(f"{ix} per event {yname} {dv}: n {res['n']} F81 {np.round(res['F81_100'], 3).tolist()} "
                    f"departure {np.round(res[f'{dv}_100'], 3).tolist()} kappa {np.round(res['kappa'], 2).tolist()}")
        summ[ix] = out; dump(FOUT, summ)
        # (2) prior activity
        pcs = ("SME1", "SME3", "SME7", "VBs1", "VBs3", "VBs7", "IX7") if primary else ("SME7", "VBs7", "IX7")
        for xc in pcs:
            X = C[xc].to_numpy(); sX = float(np.nanstd(X))
            r = cell_model(G, h, tt, cells(F81, X), F81, X, 100.0, sX, a.B, 1_401_000 + len(xc) + int(xc[-1]))
            rep_cell(f"T2_cells_{xc}", r)
            if primary:
                r = cell_model(G, h, tt, cells(X, F81), F81, X, 100.0, sX, a.B, 1_401_100 + len(xc) + int(xc[-1]))
                rep_cell(f"T2_cells_sym_{xc}", r)
        for yname, y, cc in (("logtau", lt_e, True), ("late", late, False), ("late_ref7", late7, False)):
            cX = ctrl if cc else ctrl[["log_vbs_max", "log_P", "V"]]
            base = pd.concat([pd.DataFrame({"F81_100": F81 / 100}, index=evi.index), cX], axis=1)
            sets = {"F_only": []} | {xc: [xc] for xc in pcs} | {"all": list(pcs)}
            res_all = {}
            okc = np.isfinite(C[list(pcs)].to_numpy()).all(1)  # common sample: every prior covariate finite
            yy = np.where(okc, y, np.nan)
            for sname, cols in sets.items():
                Z = (C[cols] - C[cols].mean()) / C[cols].std()
                res, Dd, c = ols_boot(yy, pd.concat([base, Z], axis=1), a.B, 1_402_000 + 13 * cc)  # same draws in every model
                res_all[sname] = res
            fa = res_all["F_only"]["F81_100"][0]
            for sname in sets:
                res_all[sname]["absorption_point"] = float(1 - res_all[sname]["F81_100"][0] / fa)
            res_all["note"] = "absorption = 1 - b_F(with X)/b_F(F only); same events and bootstrap draws"
            out[f"T2_event_{yname}"] = res_all
            say(f"{ix} prior activity, {yname}: absorbed (all) {res_all['all']['absorption_point']:+.2f}")
            summ[ix] = out; dump(FOUT, summ)
        # paired bootstrap of the absorbed fraction (all covariates and each one)
        for yname, y, cc in (("logtau", lt_e, True), ("late", late, False), ("late_ref7", late7, False)):
            cX = ctrl if cc else ctrl[["log_vbs_max", "log_P", "V"]]
            okc = np.isfinite(C[list(pcs)].to_numpy()).all(1) & np.isfinite(y) & np.isfinite(cX.to_numpy()).all(1)
            Zall = ((C[list(pcs)] - C[list(pcs)].mean()) / C[list(pcs)].std()).to_numpy()[okc]
            A0 = np.column_stack([np.ones(okc.sum()), F81[okc] / 100, cX.to_numpy()[okc]])
            yy = y[okc]
            rng = np.random.default_rng(1_403_000 + cc)
            ab = {k: [] for k in ("all",) + pcs}
            for _ in range(a.B):
                j = rng.integers(0, len(yy), len(yy))
                bF = np.linalg.lstsq(A0[j], yy[j], rcond=None)[0][1]
                ab["all"].append(1 - np.linalg.lstsq(np.column_stack([A0, Zall])[j], yy[j], rcond=None)[0][1] / bF)
                for i, xc in enumerate(pcs):
                    ab[xc].append(1 - np.linalg.lstsq(np.column_stack([A0, Zall[:, i]])[j], yy[j], rcond=None)[0][1] / bF)
            out[f"T2_event_{yname}_absorption_ci"] = {k: np.quantile(v, [.5, .025, .975]).tolist() for k, v in ab.items()}
            say(f"{ix} prior activity, {yname}: absorbed fraction (median, 95% CI) " +
                " ".join(f"{k} {np.round(v, 2).tolist()}" for k, v in out[f'T2_event_{yname}_absorption_ci'].items()))
        summ[ix] = out; dump(FOUT, summ)
        # (3) Lyman-alpha beyond F10.7
        T3 = {}
        for lv, lyc, fc, sc in (("81d", "Lya81", "F81", 100.0), ("daily", "Lya_dev", "dev_pre", 100.0)):
            L_ = C[lyc].to_numpy(); Fx = C[fc].to_numpy()
            ok = np.isfinite(L_) & np.isfinite(Fx)
            r_ = float(np.corrcoef(L_[ok], Fx[ok])[0, 1])
            T3[lv] = {"r": r_}
            if abs(r_) > 0.97:
                say(f"{ix} Lyman-alpha {lv}: r(Lya, F10.7) = {r_:.3f} > 0.97, not separable")
                continue
            A_ = np.column_stack([np.ones(ok.sum()), Fx[ok], Fx[ok] ** 2])
            cf = np.linalg.lstsq(A_, L_[ok], rcond=None)[0]
            res_ = np.full(len(L_), np.nan); res_[ok] = L_[ok] - A_ @ cf
            sR = float(np.nanstd(res_))
            T3[lv].update({"resid_sd_mWm2": sR, "resid_sd_over_total_sd": sR / float(np.nanstd(L_)),
                           "r2_quadratic": float(1 - np.nanvar(res_) / np.nanvar(L_[ok]))})
            r = cell_model(G, h, tt, cells(F81, res_), F81, res_, 100.0, sR, a.B, 1_404_000 + len(lv))
            T3[lv]["cells"] = r
            say(f"{ix} Lyman-alpha {lv}: r {r_:.3f}; cells bF {np.round(r['bF_joint'], 3).tolist()} "
                f"b(residual, per SD) {np.round(r['bX_joint'], 3).tolist()}")
            for yname, y, cc in (("logtau", lt_e, True), ("late", late, False)):
                cX = ctrl if cc else ctrl[["log_vbs_max", "log_P", "V"]]
                Xd = pd.concat([pd.DataFrame({"F81_100": F81 / 100, "dev_100": C.dev_pre.to_numpy() / 100,
                                              "Lya_res_sd": res_ / sR}, index=evi.index), cX], axis=1)
                res, Dd, c = ols_boot(y, Xd, a.B, 1_404_100 + len(lv) + cc)
                T3[lv][f"event_{yname}"] = res
        out["T3"] = T3
        summ[ix] = out
        dump(FOUT, summ)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=sorted(n[4:] for n in list(globals()) if n.startswith("cmd_")))
    ap.add_argument("--B", type=int, default=500, help="bootstrap replicates")
    ap.add_argument("--frac", type=float, default=1.0, help="random fraction of the events (quick tests)")
    a = ap.parse_args()
    EV.FRAC = a.frac
    OUT.mkdir(parents=True, exist_ok=True)
    say(f"\n===== {time.strftime('%Y-%m-%d %H:%M')} {a.cmd} B={a.B}")
    t0 = time.time()
    globals()[f"cmd_{a.cmd}"](a)
    say(f"done {a.cmd} ({(time.time() - t0) / 60:.1f} min)")
