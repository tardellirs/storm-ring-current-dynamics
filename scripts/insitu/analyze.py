"""Ion energy at L = 3-6 and solar activity: contrasts between the highest and the lowest F10.7 tercile.

Pass energies (passes.py) of each spacecraft are expressed as anomalies from the passes of the same spacecraft and
orbit leg on the five quiet days of the same month (common.quiet_days); Arase energies are multiplied by the
completion factors of crosscal.py, and a spacecraft whose quiet-day content drifts by more than 10% per year is
normalised year by year. Per event and mission:
  K1  log O+ fraction of the ion energy before the event (12 h), from forcing to 10 h after it, and 10-48 h after it
  K3  late increment: mean anomaly 24-48 h after forcing minus that at 10-24 h (events with >= 48 h after forcing)
  K4  pre-event anomaly (12 h before forcing)
  K5  K3 on events matched in pre-event anomaly; K2 decay rate of the anomaly 10-48 h after forcing (joint model)
  IDX the late increment of SMR and SYM-H on the same events.
Contrasts: propensity-weighted means (logistic model on log peak and log integrated VBs) per mission, combined by
inverse variance; 95% CIs from a bootstrap of 27-day blocks common to the missions.

Outputs (results/insitu/<tag>/): contrasts.json, verdict.json, sea.parquet (6-h epoch means); per-event tables
in data/insitu/outcomes/<tag>/.

Usage: uv run python scripts/insitu/analyze.py [--passes DIR] [--tag main] [--B 2000] [--ref quiet|pre]
       [--night] [--match11] [--ce-free] [--no-k2] [--no-trendnorm] [--cal crosscal.json] [--nproc 1]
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
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, OUT, events, quiet_days  # noqa: E402
from rc.data import load_5min  # noqa: E402

warnings.filterwarnings("ignore")
OUT0 = OUT
E_PER_NT = 4.0e13
SPECIES = ("ion", "H", "O", "He", "Hhi")
MISSIONS = {"rbspa": "RBSP", "rbspb": "RBSP", "arase": "Arase"}
T0_BLOCK = pd.Timestamp("2012-10-01")
KLO, KHI = np.log(1 / 500), np.log(1 / 2)


# ------------------------------------------------------------------ passes and anomalies
def load_passes(pdir, cal):
    p = pd.concat([pd.read_parquet(f) for f in sorted(Path(pdir).glob("*.parquet")) if f.stat().st_size > 0],
                  ignore_index=True)
    p = p[np.isfinite(p.E_H) & np.isfinite(p.E_O)].copy()
    p["E_He"] = p.E_He.fillna(0.0)
    p["E_Hhi"] = p.E_H_hi.where(p.mission != "arase")
    ar = p.mission == "arase"
    for s in ("H", "O", "He"):
        p.loc[ar, f"E_{s}"] *= cal[s]
    p["E_ion"] = p.E_H + p.E_O + p.E_He
    p["fO"] = p.E_O / p.E_ion
    for s in SPECIES:
        p[f"y_{s}"] = -p[f"E_{s}"] / E_PER_NT
    p["msn"] = p.mission.map(MISSIONS)
    p["sector"] = (p.MLT // 6).astype(int).clip(0, 3)
    return p.sort_values("t").reset_index(drop=True)


def instrument_trend(p, qd, apply=True):
    """Quiet-day trend of log(-y_ion) per spacecraft and leg; the spacecraft is normalised year by year (median of
    its quiet-day passes in each year) if the trend exceeds 10% per year."""
    q = p[p.t.dt.normalize().isin(qd)]
    out, p = {}, p.copy()
    for sc, g in q.groupby("mission"):
        yr = g.t.dt.year + g.t.dt.dayofyear / 365.25
        X = np.column_stack([np.ones(len(g)), yr - yr.mean(), (g.leg == "out").astype(float)])
        b = np.linalg.lstsq(X, np.log(-g.y_ion.to_numpy()), rcond=None)[0]
        tr = float(np.exp(b[1]) - 1)
        out[sc] = {"trend_per_yr": tr, "n_quiet_passes": int(len(g)), "normalised": bool(abs(tr) > 0.10)}
        if abs(tr) > 0.10 and apply:
            med = g.groupby(g.t.dt.year).y_ion.median() / g.y_ion.median()
            fac = p.loc[p.mission == sc, "t"].dt.year.map(med).fillna(1.0).to_numpy()
            for s in SPECIES:
                p.loc[p.mission == sc, f"y_{s}"] /= fac
            out[sc]["yearly_factor"] = med.round(3).to_dict()
    return p, out


def quiet_reference(p, qd):
    q = p[p.t.dt.normalize().isin(qd)].copy()
    q["ym"] = q.t.dt.to_period("M")
    g = q.groupby(["mission", "leg", "ym"])
    ref = g[[f"y_{s}" for s in SPECIES]].median()
    ref["nq"] = g.size()
    ref = ref[ref.nq >= 2]
    p = p.copy()
    p["ym"] = p.t.dt.to_period("M")
    j = p.join(ref, on=["mission", "leg", "ym"], rsuffix="_ref")
    for s in SPECIES:
        p[f"a_{s}"] = j[f"y_{s}"] - j[f"y_{s}_ref"]
    return p


# ------------------------------------------------------------------ per-event outcomes
def omni_index(years):
    return load_5min(["SMR", "SYM_H"], min(years), max(years))


def _m(g, col):
    v = g[col].to_numpy(float)
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else np.nan


def event_outcomes(p, ev, idx, night=False, ref="quiet"):
    if night:
        p = p[(p.MLT >= 18) | (p.MLT < 6)]
    p = p.set_index("t", drop=False)
    rows = []
    for r in ev.itertuples():
        a0, a1 = r.f_start - pd.Timedelta("72h"), r.f_end + pd.Timedelta("72h")
        w = p.loc[a0:a1]
        if w.empty:
            continue
        ti = r.Index
        for sc, g in w.groupby("mission"):
            g = g.copy()
            g["t_on"] = (g.t - r.f_start) / pd.Timedelta("1h")
            g["t_end"] = (g.t - r.f_end) / pd.Timedelta("1h")
            if ref == "pre":
                pre2 = g[(g.t_on >= -72) & (g.t_on < -24)]
                rr = pre2.groupby("leg")[[f"y_{s}" for s in SPECIES]].median()
                for s in SPECIES:
                    g[f"a_{s}"] = g[f"y_{s}"] - g.leg.map(rr[f"y_{s}"])
            pre = g[(g.t_on >= -12) & (g.t_on < 0)]
            pk = g[(g.t_on >= 0) & (g.t_end <= 10)]
            l1 = g[(g.t_end >= 10) & (g.t_end < 24)]
            l2 = g[(g.t_end >= 24) & (g.t_end <= 48)]
            lt = g[(g.t_end >= 10) & (g.t_end <= 48)]
            row = {"event": int(r.event), "ev_i": ti, "sc": sc, "msn": MISSIONS[sc], "fq": r.fq, "F107": r.F107,
                   "f_start": r.f_start, "f_end": r.f_end, "post_h": r.post_h, "prev_gap_h": r.prev_gap_h,
                   "vbs_max": r.vbs_max, "vbs_int": r.vbs_int, "n_pre": len(pre), "n_peak": len(pk), "n_l1": len(l1),
                   "n_l2": len(l2)}
            for s in SPECIES:
                row[f"Epre_{s}"] = _m(pre, f"a_{s}") if ref == "quiet" else np.nan
                row[f"dElate_{s}"] = _m(l2, f"a_{s}") - _m(l1, f"a_{s}")
            for nm, gg in (("pre", pre), ("peak", pk), ("late", lt)):
                row[f"logfO_{nm}"] = float(np.log(gg.fO).mean()) if len(gg) else np.nan
            mn = g[(g.t_on >= 0) & (g.t_end <= 24)].a_ion
            depth = r.smr_min - r.smr_base
            row["kappa"] = float(mn.min() / depth) if len(mn.dropna()) and depth < 0 else np.nan
            rows.append(row)
    e = pd.DataFrame(rows)
    # index late recovery for the same events (same definition as dE_late)
    for ix in ("SMR", "SYM_H"):
        v = {}
        for r in ev.itertuples():
            s = idx[ix]
            v[r.Index] = (s.loc[r.f_end + pd.Timedelta("24h"):r.f_end + pd.Timedelta("48h")].mean()
                          - s.loc[r.f_end + pd.Timedelta("10h"):r.f_end + pd.Timedelta("24h") - pd.Timedelta("1min")].mean())
        e[f"idxlate_{ix}"] = e.ev_i.map(v)
    return e


def per_mission(e):
    """Average spacecraft of the same mission (RBSP-A/B) per event."""
    num = [c for c in e.columns if c.startswith(("Epre_", "dElate_", "logfO_", "idxlate_", "n_", "kappa"))]
    keep = ["event", "ev_i", "msn", "fq", "F107", "f_start", "f_end", "post_h", "prev_gap_h", "vbs_max", "vbs_int"]
    g = e.groupby(["msn", "ev_i"])
    out = g[keep].first().reset_index(drop=True)
    m = g[num].mean().reset_index(drop=True)
    return pd.concat([out, m], axis=1)


# ------------------------------------------------------------------ weights and contrasts
def _logit(X, y, iters=50):
    X = np.column_stack([np.ones(len(X)), X])
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p_ = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        W = p_ * (1 - p_)
        b += np.linalg.solve(X.T @ (X * W[:, None]) + 1e-6 * np.eye(X.shape[1]), X.T @ (y - p_))
    return 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))


def ipw(vmax, vint, is3):
    X = np.column_stack([np.log(vmax), np.log(vint)])
    Z = (X - X.mean(0)) / X.std(0)
    ps = np.clip(_logit(Z, is3.astype(float)), 0.05, 0.95)
    return np.where(is3, 1 / ps, 1 / (1 - ps))


def contrast(y, is3, vmax, vint, mode="ipw"):
    ok = np.isfinite(y)
    y, is3, vmax, vint = y[ok], is3[ok], vmax[ok], vint[ok]
    if is3.sum() < 3 or (~is3).sum() < 3:
        return np.nan
    if mode == "ipw":
        w = ipw(vmax, vint, is3)
        return float(np.sum(w[is3] * y[is3]) / w[is3].sum() - np.sum(w[~is3] * y[~is3]) / w[~is3].sum())
    if mode == "match11":
        X = np.column_stack([np.log(vmax), np.log(vint)])
        Z = (X - X.mean(0)) / X.std(0)
        d = ((Z[is3][:, None, :] - Z[~is3][None, :, :]) ** 2).sum(-1)
        return float(np.mean(y[is3] - y[~is3][np.argmin(d, 1)]))
    return float(y[is3].mean() - y[~is3].mean())


def matched_epre(y, epre, is3, cal=0.5):
    ok = np.isfinite(y) & np.isfinite(epre)
    y, epre, is3 = y[ok], epre[ok], is3[ok]
    if is3.sum() < 3 or (~is3).sum() < 3:
        return np.nan, 0
    d = np.abs(epre[is3][:, None] - epre[~is3][None, :])
    j = np.argmin(d, 1)
    m = d[np.arange(len(j)), j] <= cal
    if m.sum() < 3:
        return np.nan, int(m.sum())
    return float(np.mean(y[is3][m] - y[~is3][j[m]])), int(m.sum())


# ------------------------------------------------------------------ K2 joint model
class K2Data:
    """Rows of passes 10-48 h after forcing end for one mission x tercile x species (anomaly y, time t, event id)."""

    def __init__(self, df, col):
        df = df[np.isfinite(df[col])]
        self.ev = df.ev_i.to_numpy()
        self.y = df[col].to_numpy(float)
        self.t = df.t_end.to_numpy(float)
        leg = np.where(df.leg.to_numpy() == "out", 1.0, -1.0)
        sec = df.sector.to_numpy()
        S = np.zeros((len(df), 3))
        for k in range(3):
            S[:, k] = (sec == k).astype(float) - (sec == 3).astype(float)
        self.F = np.column_stack([leg, S])
        self.rows = {e: np.where(self.ev == e)[0] for e in np.unique(self.ev)}


def k2_sse(logk, y, t, F, eid, ne, w, ce_free):
    x = np.exp(-np.exp(logk) * t)
    Z = np.column_stack([x, np.ones_like(x)]) if ce_free else x[:, None]
    q = Z.shape[1]
    # per-event blocks: Szz (ne,q,q), SzF (ne,q,p), Szy (ne,q)
    WZ = Z * w[:, None]
    Szz = np.zeros((ne, q, q))
    for a in range(q):
        for b in range(q):
            Szz[:, a, b] = np.bincount(eid, WZ[:, a] * Z[:, b], ne)
    p = F.shape[1]
    SzF = np.zeros((ne, q, p))
    for a in range(q):
        for b in range(p):
            SzF[:, a, b] = np.bincount(eid, WZ[:, a] * F[:, b], ne)
    Szy = np.stack([np.bincount(eid, WZ[:, a] * y, ne) for a in range(q)], 1)
    Szz += 1e-12 * np.eye(q)
    inv = np.linalg.inv(Szz)
    FWF = F.T @ (F * w[:, None])
    FWy = F.T @ (w * y)
    A = FWF - np.einsum("eap,eab,ebr->pr", SzF, inv, SzF)
    rhs = FWy - np.einsum("eap,eab,eb->p", SzF, inv, Szy)
    beta = np.linalg.solve(A + 1e-9 * np.eye(p), rhs)
    a = np.einsum("eab,eb->ea", inv, Szy - SzF @ beta)
    r = y - np.einsum("na,na->n", Z, a[eid]) - F @ beta
    return float(np.sum(w * r * r))


def k2_fit(D, evs, wev, ce_free):
    """evs: event ids (with repetitions for bootstrap), wev: event weights. Returns k (1/h)."""
    idx, eid = [], []
    for c, e in enumerate(evs):
        rr = D.rows.get(e)
        if rr is not None:
            idx.append(rr)
            eid.append(np.full(len(rr), c))
    if not idx:
        return np.nan
    idx, eid = np.concatenate(idx), np.concatenate(eid)
    uniq, eid = np.unique(eid, return_inverse=True)
    if len(uniq) < 5:
        return np.nan
    w = np.asarray(wev, float)[uniq][eid]
    y, t, F = D.y[idx], D.t[idx], D.F[idx]
    res = minimize_scalar(k2_sse, bounds=(KLO, KHI), method="bounded", args=(y, t, F, eid, len(uniq), w, ce_free),
                          options={"xatol": 1e-3})
    return float(np.exp(res.x))


# ------------------------------------------------------------------ bootstrap machinery
def combine(th, var):
    """Inverse-variance combination of per-mission estimates (arrays over missions)."""
    th, var = np.asarray(th, float), np.asarray(var, float)
    ok = np.isfinite(th) & np.isfinite(var) & (var > 0)
    if not ok.any():
        return np.nan, None
    w = 1 / var[ok]
    return float(np.sum(w * th[ok]) / w.sum()), (w / w.sum())


def summarize(theta, boots, log=False):
    boots = np.asarray(boots, float)
    boots = boots[np.isfinite(boots)]
    if not np.isfinite(theta) or len(boots) < 50:
        return {"est": theta, "ci95": [np.nan, np.nan], "p": np.nan, "se": np.nan, "nboot": int(len(boots))}
    lo, hi = np.quantile(boots, [0.025, 0.975])
    p = float(np.mean(np.abs(boots - theta) >= abs(theta)))
    out = {"est": theta, "ci95": [float(lo), float(hi)], "p": p, "se": float(np.std(boots)), "nboot": int(len(boots))}
    if log:
        out.update({"ratio": float(np.exp(theta)), "ratio_ci95": [float(np.exp(lo)), float(np.exp(hi))]})
    return out


def _stat_set(E, mode):
    """All scalar contrasts per mission for one (resampled) event table E (per-mission event rows)."""
    out = {}
    for msn, g in E.groupby("msn"):
        is3 = (g.fq == "F3").to_numpy()
        vmax, vint = g.vbs_max.to_numpy(), g.vbs_int.to_numpy()
        late = (g.post_h >= 48).to_numpy()
        iso = late & (g.prev_gap_h.fillna(1e9) >= 48).to_numpy()
        o = {}
        for s in SPECIES:
            o[f"K4_Epre_{s}"] = contrast(g[f"Epre_{s}"].to_numpy(), is3, vmax, vint, mode)
            o[f"K3_dElate_{s}"] = contrast(np.where(late, g[f"dElate_{s}"], np.nan), is3, vmax, vint, mode)
            o[f"K5iso_dElate_{s}"] = contrast(np.where(iso, g[f"dElate_{s}"], np.nan), is3, vmax, vint, mode)
        for nm in ("pre", "peak", "late"):
            o[f"K1_logfO_{nm}"] = contrast(np.where(late, g[f"logfO_{nm}"], np.nan), is3, vmax, vint, mode)
        o["K1all_logfO_peak"] = contrast(g["logfO_peak"].to_numpy(), is3, vmax, vint, mode)
        for ix in ("SMR", "SYM_H"):
            yy = np.where(late & np.isfinite(g.dElate_ion), g[f"idxlate_{ix}"], np.nan)
            o[f"IDX_late_{ix}"] = contrast(yy, is3, vmax, vint, mode)
        for s in ("ion", "O"):
            o[f"K5match_dElate_{s}"], _ = matched_epre(np.where(late, g[f"dElate_{s}"], np.nan), g.Epre_ion.to_numpy(), is3)
        out[msn] = o
    return out


def boot_worker(args):
    E, blocks, seeds, mode = args
    ub = np.unique(blocks)
    rows = {b: np.where(blocks == b)[0] for b in ub}
    res = []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        pick = rng.choice(ub, len(ub))
        ii = np.concatenate([rows[b] for b in pick])
        res.append(_stat_set(E.iloc[ii], mode))
    return res


def k2_worker(args):
    Ds, E, blocks, seeds, ce_free = args
    ub = np.unique(blocks)
    rows = {b: np.where(blocks == b)[0] for b in ub}
    res = []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        pick = rng.choice(ub, len(ub))
        ii = np.concatenate([rows[b] for b in pick])
        res.append(k2_all(Ds, E.iloc[ii], ce_free))
    return res


def k2_all(Ds, E, ce_free):
    out = {}
    for (msn, fq, s), D in Ds.items():
        g = E[(E.msn == msn) & (E.post_h >= 48)]
        g3 = g[g.fq.isin(["F1", "F3"])]
        if len(g3) < 6:
            out[(msn, fq, s)] = np.nan
            continue
        w = ipw(g3.vbs_max.to_numpy(), g3.vbs_int.to_numpy(), (g3.fq == "F3").to_numpy())
        sel = (g3.fq == fq).to_numpy()
        evs = g3.ev_i.to_numpy()[sel]
        # event weights indexed by position in evs
        out[(msn, fq, s)] = k2_fit(D, evs, w[sel], ce_free)
    return out


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--passes", default=str(DATA / "passes"))
    ap.add_argument("--tag", default="main")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--ref", default="quiet")
    ap.add_argument("--night", action="store_true")
    ap.add_argument("--match11", action="store_true")
    ap.add_argument("--ce-free", action="store_true")
    ap.add_argument("--no-k2", action="store_true")
    ap.add_argument("--nproc", type=int, default=1)
    ap.add_argument("--cal", default="crosscal.json")
    ap.add_argument("--no-trendnorm", action="store_true")
    a = ap.parse_args()
    out = OUT0 / a.tag
    out.mkdir(parents=True, exist_ok=True)
    big = DATA / "outcomes" / a.tag  # per-event tables (large; not kept in results/)
    big.mkdir(parents=True, exist_ok=True)
    mode = "match11" if a.match11 else "ipw"
    cal_j = json.loads((OUT0 / a.cal).read_text())
    cal = {s: cal_j[f"c_{s}"]["median"] for s in ("H", "O", "He")}
    qd = set(quiet_days().index)
    p = load_passes(a.passes, cal)
    p, trend = instrument_trend(p, qd, apply=not a.no_trendnorm)
    p = quiet_reference(p, qd)
    ev = events()
    ev = ev[ev.fq.isin(["F1", "F2", "F3"])]
    idx = omni_index(range(2012, 2026))
    e_sc = event_outcomes(p, ev, idx, night=a.night, ref=a.ref)
    e_sc.to_parquet(big / "event_outcomes_by_spacecraft.parquet")
    E = per_mission(e_sc)
    E.to_parquet(big / "event_outcomes.parquet")
    meta = {"tag": a.tag, "mode": mode, "ref": a.ref, "night": a.night, "cal": cal, "instrument_trend": trend,
            "n_passes": {k: int(v) for k, v in p.mission.value_counts().items()},
            "n_passes_with_ref": {k: int(v) for k, v in p[np.isfinite(p.a_ion)].mission.value_counts().items()}}
    # sets and counts
    E13 = E[E.fq.isin(["F1", "F3"])].reset_index(drop=True)
    cnt = {}
    for msn, g in E13.groupby("msn"):
        cnt[msn] = {"C-pre(Epre)": g[np.isfinite(g.Epre_ion)].fq.value_counts().to_dict(),
                    "C-late(dElate)": g[(g.post_h >= 48) & np.isfinite(g.dElate_ion)].fq.value_counts().to_dict(),
                    "C-iso": g[(g.post_h >= 48) & (g.prev_gap_h.fillna(1e9) >= 48) & np.isfinite(g.dElate_ion)].fq.value_counts().to_dict(),
                    "K1 peak (C-late)": g[(g.post_h >= 48) & np.isfinite(g.logfO_peak)].fq.value_counts().to_dict()}
    meta["counts"] = cnt
    # kappa
    meta["kappa"] = {k: {"median": float(np.nanmedian(v)), "iqr": np.nanquantile(v, [.25, .75]).tolist(), "n": int(np.isfinite(v).sum())}
                     for k, v in e_sc.groupby(e_sc.msn).kappa}
    # SEA (6-h bins, -24..72 h from f_end; event mean within bin, then mean over events)
    pp = p.set_index("t", drop=False)
    sea = []
    for r in ev.itertuples():
        w = pp.loc[r.f_end - pd.Timedelta("24h"):r.f_end + pd.Timedelta("72h")]
        if a.night:
            w = w[(w.MLT >= 18) | (w.MLT < 6)]
        if w.empty:
            continue
        b = np.floor(((w.t - r.f_end) / pd.Timedelta("1h")) / 6) * 6 + 3
        g = w.assign(bin=b.to_numpy()).groupby(["msn", "bin"])[[f"a_{s}" for s in SPECIES] + ["fO"]].mean().reset_index()
        g["ev_i"], g["fq"], g["late"] = r.Index, r.fq, r.post_h >= 48
        sea.append(g)
    sea = pd.concat(sea, ignore_index=True)
    sea.to_parquet(big / "sea_events.parquet")
    S = sea.groupby(["msn", "fq", "late", "bin"]).agg(**{f"{c}_mean": (c, "mean") for c in [f"a_{s}" for s in SPECIES] + ["fO"]},
                                                     **{f"{c}_sem": (c, "sem") for c in [f"a_{s}" for s in SPECIES]},
                                                     n=("a_ion", "count")).reset_index()
    S.to_parquet(out / "sea.parquet")
    # point estimates + block bootstrap
    blocks = ((E13.f_start - T0_BLOCK) // pd.Timedelta("27D")).to_numpy()
    th = _stat_set(E13, mode)
    seeds = np.arange(a.B) + 1000
    chunks = np.array_split(seeds, a.nproc * 4)
    with ProcessPoolExecutor(a.nproc, mp_context=mp.get_context("fork")) as ex:
        bres = [x for part in ex.map(boot_worker, [(E13, blocks, c, mode) for c in chunks]) for x in part]
    keys = sorted({k for m in th.values() for k in m})
    msns = sorted(th)
    con = {"per_mission": {}, "combined": {}}
    for k in keys:
        log = "logfO" in k
        bm = {m: np.array([b.get(m, {}).get(k, np.nan) for b in bres]) for m in msns}
        con["per_mission"][k] = {m: summarize(th[m].get(k, np.nan), bm[m], log) for m in msns}
        var = [np.nanvar(bm[m]) if np.isfinite(bm[m]).sum() > 50 else np.nan for m in msns]
        est, w = combine([th[m].get(k, np.nan) for m in msns], var)
        if w is None:
            continue
        okm = [m for m, v in zip(msns, var) if np.isfinite(th[m].get(k, np.nan)) and np.isfinite(v) and v > 0]
        bc = sum(wi * bm[m] for wi, m in zip(w, okm))
        con["combined"][k] = summarize(est, bc, log)
        con["combined"][k]["weights"] = dict(zip(okm, [float(x) for x in w]))
    # O+ share of K3 difference and K5 fractions (bootstrap ratio)
    def cboot(k):
        okm = list(con["combined"][k]["weights"])
        w = np.array([con["combined"][k]["weights"][m] for m in okm])
        return np.array([sum(wi * b.get(m, {}).get(k, np.nan) for wi, m in zip(w, okm)) for b in bres])
    if "K3_dElate_ion" in con["combined"] and "K3_dElate_O" in con["combined"]:
        # share with common weights (those of the ion contrast)
        okm = list(con["combined"]["K3_dElate_ion"]["weights"])
        w = np.array([con["combined"]["K3_dElate_ion"]["weights"][m] for m in okm])
        num = sum(wi * th[m]["K3_dElate_O"] for wi, m in zip(w, okm))
        den = sum(wi * th[m]["K3_dElate_ion"] for wi, m in zip(w, okm))
        bn = np.array([sum(wi * b[m]["K3_dElate_O"] for wi, m in zip(w, okm)) for b in bres])
        bd = np.array([sum(wi * b[m]["K3_dElate_ion"] for wi, m in zip(w, okm)) for b in bres])
        sh = bn / bd
        con["O_share_K3"] = {"est": float(num / den), "ci95": np.nanquantile(sh, [0.025, 0.975]).tolist()}
        for ix in ("SMR", "SYM_H"):
            di = sum(wi * th[m][f"IDX_late_{ix}"] for wi, m in zip(w, okm))
            bi = np.array([sum(wi * b[m][f"IDX_late_{ix}"] for wi, m in zip(w, okm)) for b in bres])
            rat, brat = 1.3 * den / di, 1.3 * bd / bi
            con[f"closure_{ix}"] = {"D_insitu": float(den), "D_index": float(di), "D_index_ci95": np.nanquantile(bi, [.025, .975]).tolist(),
                                    "ratio_1.3Dins_over_Didx": float(rat), "ci95": np.nanquantile(brat, [0.025, 0.975]).tolist()}
        for s in ("ion", "O"):
            km = f"K5match_dElate_{s}"
            if km in con["combined"]:
                mm = [m for m in okm if km in th[m]]
                wm = np.array([con["combined"]["K3_dElate_ion"]["weights"][m] for m in mm])
                wm = wm / wm.sum()
                n_ = sum(wi * th[m][km] for wi, m in zip(wm, mm))
                d_ = sum(wi * th[m][f"K3_dElate_{s}"] for wi, m in zip(wm, mm))
                con[f"K5_fraction_{s}"] = {"matched": float(n_), "unmatched": float(d_), "fraction": float(n_ / d_)}
    # MDEs (label-free SD; inflation = bootstrap SE / naive SE per mission)
    mde = {}
    for k, col, setf in (("K1_logfO_peak", "logfO_peak", lambda g: g.post_h >= 48), ("K3_dElate_ion", "dElate_ion", lambda g: g.post_h >= 48),
                         ("K4_Epre_ion", "Epre_ion", lambda g: np.ones(len(g), bool))):
        ses = []
        for m in msns:
            g = E13[(E13.msn == m) & setf(E13) & np.isfinite(E13[col])]
            sd = float(g[col].std())
            n1, n3 = int((g.fq == "F1").sum()), int((g.fq == "F3").sum())
            naive = sd * np.sqrt(1 / max(n1, 1) + 1 / max(n3, 1))
            bse = con["per_mission"][k][m]["se"]
            ses.append({"mission": m, "sd": sd, "n1": n1, "n3": n3, "naive_se": naive, "boot_se": bse, "inflation": bse / naive})
        cse = con["combined"].get(k, {}).get("se", np.nan)
        mde[k] = {"per_mission": ses, "combined_boot_se": cse, "MDE_80pct": 2.8 * cse}
    con["MDE"] = mde
    # K2
    k2 = {}
    if not a.no_k2:
        pl = p.copy()
        rows = []
        for r in ev[ev.fq.isin(["F1", "F3"]) & (ev.post_h >= 48)].itertuples():
            w = pl[(pl.t >= r.f_end + pd.Timedelta("10h")) & (pl.t <= r.f_end + pd.Timedelta("48h"))]
            if a.night:
                w = w[(w.MLT >= 18) | (w.MLT < 6)]
            if w.empty:
                continue
            w = w.assign(ev_i=r.Index, fq=r.fq, t_end=(w.t - r.f_end) / pd.Timedelta("1h"))
            rows.append(w)
        L = pd.concat(rows, ignore_index=True)
        if a.ref == "pre":
            ref2 = e_sc  # not used: K2 with the secondary reference is not run
        Ds = {}
        for msn in ("RBSP", "Arase"):
            for fq in ("F1", "F3"):
                for s in ("ion", "H", "O", "Hhi"):
                    if s == "Hhi" and msn == "Arase":
                        continue
                    Ds[(msn, fq, s)] = K2Data(L[(L.msn == msn) & (L.fq == fq)], f"a_{s}")
        th2 = k2_all(Ds, E13, a.ce_free)
        sk = np.arange(a.B) + 50_000
        with ProcessPoolExecutor(a.nproc, mp_context=mp.get_context("fork")) as ex:
            b2 = [x for part in ex.map(k2_worker, [(Ds, E13, blocks, c, a.ce_free) for c in np.array_split(sk, a.nproc * 4)]) for x in part]
        for s in ("ion", "H", "O", "Hhi"):
            per, bper = {}, {}
            for msn in ("RBSP", "Arase"):
                if (msn, "F1", s) not in Ds:
                    continue
                t3 = np.log(th2[(msn, "F3", s)] / th2[(msn, "F1", s)])
                bb = np.array([np.log(b[(msn, "F3", s)] / b[(msn, "F1", s)]) for b in b2])
                per[msn] = summarize(t3, bb, log=True)
                per[msn]["k_F1"], per[msn]["k_F3"] = th2[(msn, "F1", s)], th2[(msn, "F3", s)]
                per[msn]["tau_F1_h"], per[msn]["tau_F3_h"] = 1 / th2[(msn, "F1", s)], 1 / th2[(msn, "F3", s)]
                per[msn]["n_events"] = {fq: int(len(np.unique(Ds[(msn, fq, s)].ev))) for fq in ("F1", "F3")}
                bper[msn] = bb
            ms = list(per)
            var = [np.nanvar(bper[m]) for m in ms]
            est, w = combine([per[m]["est"] for m in ms], var)
            okm = [m for m, v in zip(ms, var) if np.isfinite(per[m]["est"]) and np.isfinite(v) and v > 0]
            comb = summarize(est, sum(wi * bper[m] for wi, m in zip(w, okm)), log=True) if w is not None else {}
            k2[s] = {"per_mission": per, "combined": comb}
        con["K2"] = k2
    meta["contrasts"] = con
    (out / "contrasts.json").write_text(json.dumps(meta, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    v = verdict(con)
    (out / "verdict.json").write_text(json.dumps(v, indent=1, default=str))
    print(json.dumps(v, indent=1, default=str))


# ------------------------------------------------------------------ decision rules
# Holm adjustment of the three main contrasts (K1 O+ fraction, K3 late increment, K4 pre-event anomaly) and the
# readings they support: a slow loss of the inner ring current faster at high activity ("A_prime") or
# preconditioning by a deeper pre-event ring current ("P").
def _res(c, null=0.0, log=False):
    lo, hi = c["ci95"]
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "na"
    return "pos" if lo > null else ("neg" if hi < null else "null")


def verdict(con):
    C = con["combined"]
    prim = {"K1": C.get("K1_logfO_peak"), "K3": C.get("K3_dElate_ion"), "K4": C.get("K4_Epre_ion")}
    ps = {k: v["p"] for k, v in prim.items() if v and np.isfinite(v["p"])}
    order = sorted(ps, key=ps.get)
    holm, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * ps[k]))
        holm[k] = run
    sig = {k: holm.get(k, 1.0) < 0.05 for k in prim}
    K1 = "pos" if sig["K1"] and prim["K1"]["est"] > 0 else ("neg" if sig["K1"] else "null")
    K3 = "pos" if sig["K3"] and prim["K3"]["est"] > 0 else ("neg" if sig["K3"] else "null")
    K4_deeper_F3 = sig["K4"] and prim["K4"]["est"] < 0
    k2 = con.get("K2", {})
    k2r = {s: k2[s]["combined"] for s in ("ion", "O") if s in k2 and k2[s].get("combined")}
    K2_pos = any(_res(c) == "pos" for c in k2r.values())
    K2_null = all(c["ratio_ci95"][0] >= 1 / 1.15 and c["ratio_ci95"][1] <= 1.15 for c in k2r.values()) if k2r else False
    oshare = con.get("O_share_K3", {}).get("est", np.nan)
    k5 = C.get("K5match_dElate_ion")
    unm = prim["K3"]["est"] if prim["K3"] else np.nan
    if k5 and np.isfinite(k5["est"]):
        frac = k5["est"] / unm if unm else np.nan
        excl0 = _res(k5) != "null"
        k5_vanish = (not excl0) and frac < 0.5
        k5_persist = excl0 and np.sign(k5["est"]) == np.sign(unm) and frac >= 0.5
        k5_partial = excl0 and np.sign(k5["est"]) == np.sign(unm)
    else:
        frac, k5_vanish, k5_persist, k5_partial = np.nan, False, False, False
    A = K1 == "pos" and (K2_pos or K3 == "pos") and oshare >= 0.5 and k5_persist
    P = K4_deeper_F3 and k5_vanish and K2_null
    both = K4_deeper_F3 and k5_partial
    mde3 = con["MDE"]["K3_dElate_ion"]["MDE_80pct"]
    clo = con.get("closure_SMR", {})
    closes = bool(clo) and ((clo["ci95"][0] <= 1 <= clo["ci95"][1]) or clo["ci95"][0] >= 0.5)
    not_close = bool(clo) and clo["ratio_1.3Dins_over_Didx"] < 0.25 and clo["ci95"][1] < 0.5
    none_ = (K3 == "null") and mde3 <= 0.5 and not_close
    return {"holm_p": holm, "raw_p": ps, "K1_peak": K1, "K3_ion": K3, "K4_F3_deeper": bool(K4_deeper_F3),
            "K2_pos_any(ion,O)": bool(K2_pos), "K2_null": bool(K2_null), "O_share_K3": oshare,
            "K5_matched_fraction": frac, "K5_vanish": bool(k5_vanish), "K5_persist": bool(k5_persist),
            "K3_MDE": mde3, "closure_SMR_closes": bool(closes), "closure_SMR_fails": bool(not_close),
            "A_prime_supported": bool(A), "P_supported": bool(P), "both_partition": bool(both),
            "none_outside_L3_6": bool(none_), "inconclusive": not (A or P or both or none_)}


if __name__ == "__main__":
    main()
