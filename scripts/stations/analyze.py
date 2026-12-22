"""Station test: high minus low activity of the late recovery by latitude, local time, season and baseline,
and the recovery-time ratio low/high of the rebuilt SMR-like indices.

Model and estimator as in the paper: Burton-type equation with a free rest level per event, alpha, b and tau
per F10.7 tercile; the index relative to its pre-event median (one subtraction).

Inputs: data/stations/station_event.parquet and indices.pkl (build.py main), meta/events.parquet (plan.py).
Late level per event and station group: mean over the group's stations of the mean of y_s over 10-48 h after
the end of forcing (samples after the window end excluded) in the MLT sector; y_s = N/cos(mlat) minus the
station's pre-event median. Event sets: 'clean48', events free of further forcing for 48 h (window end at
least 48 h after the end of forcing); 'cut', all events (window cut at the next event).
Contrast: mean F3 - mean F1 with an event bootstrap within terciles (B draws, 95% percentile interval);
paired differences between groups use the same draws on the events that have both.
Recovery times ('tau'): fitted to each rebuilt index on the events common to the indices of each block
('common') or on each index's own events ('own'); ratios between indices use the same bootstrap draws.

Writes results/stations/stations.json.
Usage: uv run python scripts/stations/analyze.py [--B 1000] [--workers 1] [--part all|late|tau]
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rc import estimator as F  # noqa: E402
from rc.analysis import event_stats, fit_stats  # noqa: E402
from rc.data import RESULTS, load_5min  # noqa: E402
from rc.geo import ipw_w  # noqa: E402

OUT = RESULTS / "stations"
WORK = ROOT / "data" / "stations"
META = ROOT / "data" / "supermag_stations" / "meta"
T0 = pd.Timestamp("1996-01-01")
STEP = pd.Timedelta("5min")
RES = {}


def dump():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "stations.json").write_text(json.dumps(RES, indent=1, default=float))


def q95(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return np.quantile(x, [.025, .975]).round(3).tolist() if len(x) else [np.nan, np.nan]


# ------------------------------------------------------------------ late-recovery contrasts
def contrast_table(Y, is3, B, seed, ref=None, w=None):
    """Y: DataFrame (events x columns). Returns per column F1, F3 means, F3 - F1 with CI, and if ref is given,
    the paired difference (col - ref) of the contrast on events with both."""
    rng = np.random.default_rng(seed)
    i1, i3 = np.where(~is3)[0], np.where(is3)[0]
    draws = [np.concatenate([rng.choice(i1, len(i1)), rng.choice(i3, len(i3))]) for _ in range(B)]
    V = Y.to_numpy(float)
    g3 = is3

    W = np.ones(len(Y)) if w is None else np.asarray(w, float)

    def c(v, j):
        vj, wj, gj = v[j], W[j], g3[j]
        ok = np.isfinite(vj)
        a = np.sum((vj * wj)[ok & ~gj]) / np.sum(wj[ok & ~gj])
        b = np.sum((vj * wj)[ok & gj]) / np.sum(wj[ok & gj])
        return b - a
    out = {}
    for k, col in enumerate(Y.columns):
        v = V[:, k]
        n1, n3 = int(np.isfinite(v[~g3]).sum()), int(np.isfinite(v[g3]).sum())
        if n1 < 10 or n3 < 10:
            out[col] = {"n": [n1, n3]}
            continue
        allj = np.arange(len(v))
        est = c(v, allj)
        bs = [c(v, j) for j in draws]
        r = {"n": [n1, n3], "F1": float(np.nanmean(v[~g3])), "F3": float(np.nanmean(v[g3])),
             "F3_F1": float(est), "ci": q95(bs)}
        if ref is not None and col != ref:
            w = V[:, list(Y.columns).index(ref)]
            both = np.isfinite(v) & np.isfinite(w)
            vv, ww = np.where(both, v, np.nan), np.where(both, w, np.nan)
            r["minus_" + ref] = {"est": float(c(vv, allj) - c(ww, allj)),
                                 "ci": q95([c(vv, j) - c(ww, j) for j in draws]), "n_both": int(both.sum())}
        out[col] = r
    return out


def late_contrasts(B):
    S = pd.read_parquet(WORK / "station_event.parquet")
    ev = pd.read_parquet(META / "events.parquet").set_index("event")
    ev = ev[ev.fq != "F2"]
    ev["clean48"] = (ev.w_end - ev.f_end) >= pd.Timedelta("48h")
    S = S[S.event.isin(ev.index)]
    S["clean48"] = ev.clean48.reindex(S.event).to_numpy()
    RES["coverage"] = {
        "stations_total": int(S.station.nunique()),
        "stations_by_cat": S.groupby("cat").station.nunique().to_dict(),
        "stations_yearly": int(S[S.bl == "yrq"].station.nunique()),
        "events_with_station_data": {g: int(ev.loc[ev.index.isin(S.event)].fq.eq(g).sum()) for g in ("F1", "F3")},
        "clean48_events": {g: int(ev[ev.clean48 & ev.index.isin(S.event)].fq.eq(g).sum()) for g in ("F1", "F3")},
        "median_stations_per_event_def": float(S[S.bl == "def"].groupby("event").station.nunique().median()),
        "median_by_cat_per_event": S[S.bl == "def"].groupby(["event", "cat"]).station.nunique().groupby("cat").median().to_dict(),
    }
    # SMR late minus pre-event level on the same events (5-min base)
    smr = load_5min(["SMR"], 1996, 2026)["SMR"]
    si = ((smr.index - T0) // STEP).to_numpy()
    arr = np.full(int(si.max()) + 1, np.nan); arr[si[si >= 0]] = smr.to_numpy()[si >= 0]
    smr_late = {}
    for e, r in ev.iterrows():
        ws, fs, fe, we = (int((r[c] - T0) // STEP) for c in ("w_start", "f_start", "f_end", "w_end"))
        pre = np.nanmedian(arr[ws:fs + 1])
        a, b = fe + 120, min(fe + 576, we) + 1
        smr_late[e] = np.nanmean(arr[a:b]) - pre if b - a >= 12 else np.nan
    ev["smr_late"] = pd.Series(smr_late)
    for evset in ("clean48", "cut"):
        sub = S if evset == "cut" else S[S.clean48]
        res = {}
        for bl in ("def", "defq", "yrq"):
            s = sub[sub.bl == bl]
            # categories by latitude, all MLT
            col = "L_ALL_10_48"
            Y = s.groupby(["event", "cat"])[col].mean().unstack()
            Y["ALLST"] = s.groupby("event")[col].mean()
            # by 10-deg bins of |magnetic latitude|
            s2 = s.assign(mb=(s.mlat.abs() // 10 * 10).astype(int).clip(upper=50))
            Yb = s2.groupby(["event", "mb"])[col].mean().unstack()
            Yb.columns = [f"mlat{c}-{c + 10}" for c in Yb.columns]
            Y = Y.join(Yb)
            # MLT: noon vs midnight, dayside vs nightside, by latitude category and all
            for sn in ("NO", "NI", "DA", "DU", "DAY", "NIGHT"):
                c2 = f"L_{sn}_10_48"
                Y[f"{sn}_ALLST"] = s.groupby("event")[c2].mean()
                Ym = s.groupby(["event", "cat"])[c2].mean().unstack()
                Ym.columns = [f"{sn}_{c}" for c in Ym.columns]
                Y = Y.join(Ym)
            # season (local summer vs winter hemisphere)
            Ys = s[s.season != "equ"].groupby(["event", "season"])[col].mean().unstack()
            Ys.columns = [f"seas_{c}" for c in Ys.columns]
            Y = Y.join(Ys)
            for sn in ("NO", "NI"):
                Yss = s[s.season != "equ"].groupby(["event", "season"])[f"L_{sn}_10_48"].mean().unstack()
                Yss.columns = [f"seas_{c}_{sn}" for c in Yss.columns]
                Y = Y.join(Yss)
            # late rise (24-48 minus 10-24)
            Y["rise_ALLST"] = s.groupby("event")["L_ALL_24_48"].mean() - s.groupby("event")["L_ALL_10_24"].mean()
            for c in ("EQ", "LOW", "MID"):
                ss = s[s.cat == c]
                Y[f"rise_{c}"] = ss.groupby("event")["L_ALL_24_48"].mean() - ss.groupby("event")["L_ALL_10_24"].mean()
            if bl == "def":
                Y["SMR_official"] = ev.smr_late.reindex(Y.index)
            Y = Y.join(ev.fq, how="inner")
            is3 = (Y.pop("fq") == "F3").to_numpy()
            r = contrast_table(Y, is3, B, 7100)
            # variant weighted to equal forcing (inverse-propensity weights on log peak and log integrated VBs)
            E_ = ev.loc[Y.index]
            wts = ipw_w(np.column_stack([np.log(E_.vbs_max), np.log(E_.vbs_int.clip(lower=1e-3))]), is3)
            kc = [c for c in ("SMR_official", "ALLST", "EQ", "LOW", "MID", "NO_ALLST", "NI_ALLST", "seas_sum", "seas_win", "rise_ALLST") if c in Y]
            r["ipw"] = contrast_table(Y[kc], is3, B, 7100, w=wts)
            # paired differences of interest
            pairs = {"EQ_minus_MID": ("EQ", "MID"), "LOW_minus_MID": ("LOW", "MID"), "EQ_minus_LOW": ("EQ", "LOW"),
                     "NO_minus_NI": ("NO_ALLST", "NI_ALLST"), "DAY_minus_NIGHT": ("DAY_ALLST", "NIGHT_ALLST"),
                     "DU_minus_DA": ("DU_ALLST", "DA_ALLST"),
                     "NO_minus_NI_EQ": ("NO_EQ", "NI_EQ"), "NO_minus_NI_LOW": ("NO_LOW", "NI_LOW"),
                     "NO_minus_NI_MID": ("NO_MID", "NI_MID"),
                     "SUM_minus_WIN": ("seas_sum", "seas_win"), "SUM_minus_WIN_noon": ("seas_sum_NO", "seas_win_NO"),
                     "SUM_minus_WIN_night": ("seas_sum_NI", "seas_win_NI")}
            for name, (a_, b_) in pairs.items():
                if a_ in Y and b_ in Y:
                    pr = contrast_table(Y[[b_, a_]], is3, B, 7100, ref=b_)[a_]
                    r[name] = pr.get("minus_" + b_, pr)
            res[bl] = r
        # baseline comparison on the same stations and events: yrq - def and defq - def
        sy = sub[sub.has_yr == 1]
        Yb = sy.pivot_table(index="event", columns="bl", values="L_ALL_10_48", aggfunc="mean")
        for c in ("EQ", "LOW", "MID"):
            t = sy[sy.cat == c].pivot_table(index="event", columns="bl", values="L_ALL_10_48", aggfunc="mean")
            t.columns = [f"{c}_{x}" for x in t.columns]
            Yb = Yb.join(t)
        for sn in ("NO", "NI"):
            t = sy.pivot_table(index="event", columns="bl", values=f"L_{sn}_10_48", aggfunc="mean")
            t.columns = [f"{sn}_{x}" for x in t.columns]
            Yb = Yb.join(t)
        Yb = Yb.join(ev.fq, how="inner")
        is3 = (Yb.pop("fq") == "F3").to_numpy()
        rb = {}
        for pre in ("", "EQ_", "LOW_", "MID_", "NO_", "NI_"):
            cols = [f"{pre}{x}" for x in ("def", "defq", "yrq") if f"{pre}{x}" in Yb]
            if len(cols) < 2:
                continue
            rb[pre.rstrip("_") or "ALLST"] = contrast_table(Yb[cols], is3, B, 7100, ref=f"{pre}def")
        res["baseline_same_stations"] = rb
        RES[f"late_{evset}"] = res
        dump()


# ------------------------------------------------------------------ rebuilt indices: tau ratio
def panel_from(ev, d, Ymap, inj=("VBs",), max_gap=12):
    """Panel as rc.estimator.prepare, with the index given per event: Ymap[event] = (grid index of the window
    start, index on [w_start, w_end])."""
    pieces = []
    for _, e in ev.iterrows():
        if e.event not in Ymap:
            continue
        ws_i, y = Ymap[e.event]
        w = d.loc[e["w_start"]:e["w_end"]]
        yi = ((w.index - T0) // STEP).to_numpy() - ws_i
        ok_i = (yi >= 0) & (yi < len(y))
        Yraw = np.full(len(w), np.nan); Yraw[ok_i] = y[yi[ok_i]]
        pre_m = np.asarray(w.index <= e["f_start"])
        pre = Yraw[pre_m]
        if np.isfinite(pre).sum() < 12:
            continue
        Y = Yraw - np.nanmedian(pre)
        S = w["sqrtP"].interpolate(limit=max_gap, limit_area="inside").to_numpy(np.float64)
        Fq = np.stack([w[c].interpolate(limit=max_gap, limit_area="inside").fillna(0).to_numpy(np.float64) for c in inj])
        VB = w["VBs"].interpolate(limit=max_gap, limit_area="inside").fillna(0).to_numpy(np.float64)
        ok = np.isfinite(Y) & np.isfinite(S)
        if ok.sum() < 24:
            continue
        k0 = int(np.argmax(ok))
        pieces.append((e["event"], e["fq"], Fq[:, k0:], VB[k0:], S[k0:], Y[k0:]))
    E = len(pieces); L = max(len(p[5]) for p in pieces)
    Q = np.zeros((len(inj), E, L)); VBa = np.zeros((E, L)); Sa = np.full((E, L), np.nan); Ya = np.full((E, L), np.nan)
    n = np.zeros(E, int)
    groups = sorted({p[1] for p in pieces})
    g = np.array([groups.index(p[1]) for p in pieces])
    for i, (_, _, Fq, VB, S, Y) in enumerate(pieces):
        m = len(Y); Q[:, i, :m] = Fq; VBa[i, :m] = VB; Sa[i, :m] = S; Ya[i, :m] = Y; n[i] = m
    M = np.isfinite(Ya) & np.isfinite(Sa)
    Sa = pd.DataFrame(Sa).ffill(axis=1).to_numpy()
    return F.Panel(Q, VBa, Sa, Ya, M, n, g, groups, list(inj), np.array([p[0] for p in pieces]),
                   np.zeros((E, 0)), [])


_JOB = {}


def _stats_job(name):
    P = _JOB["panels"][name]
    G, h, tt, _ = event_stats(P, False)
    return name, (G, h, tt, P.events, np.array(P.groups)[P.g])


def tau_ratios(B, workers):
    with open(WORK / "indices.pkl", "rb") as f:
        L = pickle.load(f)
    ev = pd.read_parquet(META / "events.parquet")
    ev = ev[ev.fq != "F2"]
    d = load_5min(["SMR", "VBs", "sqrtP"], 1996, 2026)
    names = sorted({k for _, _, ix in L for k in ix})
    Ymaps = {n: {} for n in names}
    for evn, ws, ix in L:
        for k, (v, nst) in ix.items():
            if np.isfinite(v).sum() >= 24:
                Ymaps[k][evn] = (ws, v.astype(float))
    # SMR on the same grid, for reference
    si = ((d.index - T0) // STEP).to_numpy()
    arr = np.full(int(si.max()) + 1, np.nan); arr[si[si >= 0]] = d.SMR.to_numpy()[si >= 0]
    Ymaps["SMR_official"] = {}
    for _, e in ev.iterrows():
        ws, we = int((e.w_start - T0) // STEP), int((e.w_end - T0) // STEP)
        Ymaps["SMR_official"][e.event] = (ws, arr[ws:we + 1])
    panels = {}
    for n, Ym in Ymaps.items():
        if len(Ym) >= 200:
            panels[n] = panel_from(ev, d, Ym)
    _JOB["panels"] = panels
    t0 = time.time()
    if workers > 1:
        with get_context("fork").Pool(workers) as pool:
            ST = dict(pool.map(_stats_job, list(panels)))
    else:
        ST = dict(map(_stats_job, list(panels)))
    print(f"event_stats for {len(ST)} indices in {time.time() - t0:.0f} s", flush=True)
    # rebuilt ALL50 against SMR (correlation and slope over the event windows, every third event)
    va = []
    for evn in list(Ymaps["ALL50"])[:: 3]:
        ws, v = Ymaps["ALL50"][evn]; v2 = arr[ws:ws + len(v)]
        ok = np.isfinite(v) & np.isfinite(v2)
        if ok.sum() > 50:
            va.append((np.corrcoef(v[ok], v2[ok])[0, 1], np.polyfit(v2[ok], v[ok], 1)[0]))
    RES["validation_ALL50_vs_SMR"] = {"median_r": float(np.median([x[0] for x in va])),
                                     "median_slope": float(np.median([x[1] for x in va])), "n_events": len(va)}
    groups = {
        "rebuilt": ["SMR_official", "ALL50", "NOEQ50", "NIGHT", "DAY", "NIGHT_NOEQ", "ALL55"],
        "latitude": ["MID", "LOW", "EQ"],
        "hemisphere": ["NH", "SH"],
        "season": ["WIN", "SUM"],
        "night_latitude": ["MID_N", "LOW_N", "EQ_N"],
        "day_latitude": ["MID_D", "LOW_D", "EQ_D"],
        "night_season": ["WIN_N", "SUM_N"],
        "day_season": ["WIN_D", "SUM_D"],
        "baseline": ["YSUB_def", "YSUB_defq", "YSUB_yrq"],
        "baseline_EQ": ["YSUBEQ_def", "YSUBEQ_defq", "YSUBEQ_yrq"],
        "baseline_NOEQ": ["YSUBNOEQ_def", "YSUBNOEQ_defq", "YSUBNOEQ_yrq"],
    }
    out = {}
    for gname, members in groups.items():
        members = [m for m in members if m in ST]
        if not members:
            continue
        for mode in ("common", "own"):
            if mode == "common":
                common = set(ST[members[0]][3])
                for m in members[1:]:
                    common &= set(ST[m][3])
                sets = {m: common for m in members}
            else:
                sets = {m: set(ST[m][3]) for m in members}
            # draws over event ids (stratified), shared across members
            allids = sorted(set().union(*sets.values()))
            lab = pd.Series({e: l for m in members for e, l in zip(ST[m][3], ST[m][4])})
            ids1 = [e for e in allids if lab[e] == "F1"]; ids3 = [e for e in allids if lab[e] == "F3"]
            if min(len(ids1), len(ids3)) < 10:
                continue
            rng = np.random.default_rng(91_000)
            draws = [(rng.choice(ids1, len(ids1)), rng.choice(ids3, len(ids3))) for _ in range(B)]
            res = {}
            ratios = {}
            for m in list(members):
                G, h, tt, evs, lb = ST[m]
                if min(sum(1 for e in ids1 if e in sets[m]), sum(1 for e in ids3 if e in sets[m])) < 10:
                    members.remove(m)
                    continue
                pos = {e: i for i, e in enumerate(evs)}
                keep = sets[m]

                def fit(i1, i3):
                    j1 = np.array([pos[e] for e in i1 if e in keep and e in pos], int)
                    j3 = np.array([pos[e] for e in i3 if e in keep and e in pos], int)
                    p1, p3 = fit_stats(G, h, tt, j1), fit_stats(G, h, tt, j3)
                    return p1, p3
                p1, p3 = fit(ids1, ids3)
                rr = []; ga = []
                for i1, i3 in draws:
                    a1, a3 = fit(i1, i3)
                    rr.append(a1["tau"] / a3["tau"]); ga.append(a1["alpha"] * a1["tau"] / (a3["alpha"] * a3["tau"]))
                ratios[m] = np.array(rr)
                n1 = sum(1 for e in ids1 if e in keep); n3 = sum(1 for e in ids3 if e in keep)
                res[m] = {"n": [n1, n3], "tau_F1_h": p1["tau"], "tau_F3_h": p3["tau"], "alpha_F1": p1["alpha"],
                          "alpha_F3": p3["alpha"], "tau_ratio": p1["tau"] / p3["tau"], "tau_ratio_ci": q95(rr),
                          "gain_ratio": p1["alpha"] * p1["tau"] / (p3["alpha"] * p3["tau"]), "gain_ratio_ci": q95(ga)}
            for m in members[1:]:
                if members[0] not in ratios:
                    break
                dd = ratios[m] - ratios[members[0]]
                res[m]["minus_" + members[0]] = {"est": res[m]["tau_ratio"] - res[members[0]]["tau_ratio"], "ci": q95(dd)}
            out[f"{gname}_{mode}"] = res
            print(gname, mode, {m: (round(v["tau_ratio"], 3), v["tau_ratio_ci"], v["n"]) for m, v in res.items()}, flush=True)
    RES["tau"] = out
    dump()


def main():
    global RES
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--part", default="all", choices=["all", "late", "tau"])
    a = ap.parse_args()
    if (OUT / "stations.json").exists():
        RES = json.loads((OUT / "stations.json").read_text())
    RES["design"] = {"B": a.B, "events": "SMR events of the common forcing range, F10.7 81-day centred terciles (edges 92.4, 135.1 sfu), F1 vs F3",
                     "late": "mean of y_s over 10-48 h after f_end (samples after w_end excluded), y_s = N/cos(mlat) - pre-event median",
                     "categories": "EQ |dip|<10; LOW 10<=|mlat|<30; MID 30<=|mlat|<=55",
                     "mlt_sectors": "NO 09-15, NI 21-03, DA 03-09, DU 15-21, DAY 06-18, NIGHT 18-06",
                     "season": "local summer/winter hemisphere: events in May-Aug or Nov-Feb; equinox months excluded",
                     "baselines": "def SuperMAG default; defq def minus quiet-day UT-slot reference; yrq baseline=yearly minus quiet-day reference",
                     "indices": "sector-balanced mean of per-station y over the 4 SMR MLT sectors (>=3 sectors; NIGHT=00+06, DAY=12+18, both required)"}
    if a.part in ("all", "late"):
        late_contrasts(a.B)
    if a.part in ("all", "tau"):
        tau_ratios(a.B, a.workers)
    dump()


if __name__ == "__main__":
    main()
