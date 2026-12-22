"""Selection on outcome and the per-event fits.

Usage: uv run python scripts/selection.py CMD [options]

Subcommands:
  ashna           Ashna et al. (2024) metric (integral of the index over integral of VBs in the main
                  phase) on the real data, with and without an outcome cut, plus grouped fits on the
                  cut events
  selection_null  equal cycles with between-event spread and a cut on the absolute index minimum
  heterogeneity   between-event spread of alpha and the selection inflation as a function of it
  per_event_null  per-event ratio by forcing tercile under equal cycles
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import replace  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rc import analysis as A  # noqa: E402
from rc import estimator as F  # noqa: E402
from rc import events as EV  # noqa: E402
from rc.data import RESULTS  # noqa: E402
from rc.analysis import (HI_T, LO_T, ashna_metric, boot, data, dump, fmt, panel_dir, per_event, say)
from rc.events import events  # noqa: E402
from rc.inference import chan, common_range, decide, load_panel  # noqa: E402
from rc.synthetic import lognorm_mult, real_resid, synth, synth_r, truth_Q, truths  # noqa: E402

OUT = RESULTS / "selection"
A.OUT = OUT
WORKERS = 15


# ------------------------------------------------------------------ outcome cut
def cmd_ashna(a):
    summ = {}
    for ix in ["SYM_H", "SMR"]:
        c = ix.lower()
        ev = events(ix)
        ev = ev[ev.cycle.isin(["SC23", "SC24"])]
        d = data(ev, [ix])
        P = F.prepare(ev, d, ix, ["VBs"], 0, group_col="cycle")
        evm = ev.set_index("event").loc[P.events]
        mins_abs = evm[f"{c}_min"].to_numpy()   # absolute index minimum (as in Ashna et al.)
        lo, hi = common_range(ev, groups=["SC23", "SC24"])
        inrange = ((evm.vbs_max >= lo) & (evm.vbs_max <= hi)).to_numpy()
        rng = np.random.default_rng(90_000)
        res = {}
        _, _, ratio = ashna_metric(P, P.Y, np.inf, mins_abs)
        for lab, sel in [("cut85", mins_abs <= -85), ("cut50", mins_abs <= -50), ("all", np.ones_like(inrange)),
                         ("range", inrange), ("range_cut85", inrange & (mins_abs <= -85))]:
            ok = sel & np.isfinite(ratio)
            r23, r24 = ratio[ok & (P.g == 0)], ratio[ok & (P.g == 1)]
            bsr = [rng.choice(r24, len(r24)).mean() / rng.choice(r23, len(r23)).mean() for _ in range(2000)]
            res[lab] = {"n23": int(len(r23)), "n24": int(len(r24)), "ratio": float(r24.mean() / r23.mean()),
                        "ci": decide(np.array(bsr))}
            say(f"ashna {ix} {lab}: n {len(r23)}/{len(r24)} | ∫X/∫VBs 24/23 = {r24.mean()/r23.mean():.3f} "
                f"{fmt(res[lab]['ci'])}")
        # grouped fit (Burton and OBM) only on the events that pass the outcome cut
        for lab, sel in [("cut85", mins_abs <= -85), ("cut50", mins_abs <= -50)]:
            Ps = F.subset(P, np.where(sel)[0])
            for dec in ["burton", "obm"]:
                bs = boot(f"ashna_{ix}_{lab}_{dec}", Ps, dec, a.B, a.workers, 91_000)
                col = "tau_h" if dec == "burton" else "tau0_h"
                res[f"fit_{lab}_{dec}"] = {"n": int(len(Ps.n)), "alpha": decide(bs["alpha_VBs@SC24"] / bs["alpha_VBs@SC23"]),
                                           "tau": decide(bs[f"{col}@SC24"] / bs[f"{col}@SC23"])}
                say(f"   grouped fit {ix} {lab} {dec} n={len(Ps.n)}: α24/23 {fmt(res[f'fit_{lab}_{dec}']['alpha'])}")
        summ[ix] = res
        (OUT / "ashna.json").write_text(json.dumps(summ, indent=1))

SELECTION_SCEN = {"hom": (False, False), "het_a": (True, False), "het_at": (True, True)}

def _w_selection_null(args):
    folder, scen, rep, t, nmatch = args
    P0 = load_panel(folder)
    Rres = np.load(Path(folder) / "resid.npy")
    off = np.load(Path(folder) / "offset.npy")
    rng = np.random.default_rng(600_000 + 1000 * rep + list(SELECTION_SCEN).index(scen))
    ha, ht = SELECTION_SCEN[scen]
    E = len(P0.n)
    mult = lognorm_mult(rng, E) if ha else None
    tau = t["VBs"]["tau"] * (lognorm_mult(rng, E) if ht else np.ones(E))
    Y = synth_r(P0, truth_Q(P0, t, "VBs", mult), tau, t["VBs"]["b"], rng, Rres)
    P = replace(P0, Y=Y)
    mins = np.array([np.nanmin(Y[e]) if np.isfinite(Y[e]).any() else np.nan for e in range(E)]) + off
    _, _, ratio = ashna_metric(P, Y, np.inf, mins)
    sels = {"all": np.isfinite(mins), "cut50": mins <= -50, "cut85": mins <= -85}
    # same number of events per cycle as the real cut at -85 nT (the most intense ones)
    m = np.zeros(E, bool)
    for k in range(2):
        ii = np.where((P.g == k) & np.isfinite(mins))[0]
        m[ii[np.argsort(mins[ii])[:nmatch[k]]]] = True
    sels["match85"] = m
    out = dict(scen=scen, rep=rep)
    for lab, sel in sels.items():
        idx = np.where(sel)[0]
        Ps = F.subset(P, idx)
        out[f"n_{lab}"] = int(len(idx)); out[f"n24_{lab}"] = int((Ps.g == 1).sum())
        ok = sel & np.isfinite(ratio)
        out[f"{lab}_int"] = float(ratio[ok & (P.g == 1)].mean() / ratio[ok & (P.g == 0)].mean())
        for dec in ["burton", "obm"]:
            try:
                th = F.readable(F.fit(Ps, dec, light=True)["theta"])
                out[f"{lab}_{dec}"] = float(th["alpha_VBs@SC24"] / th["alpha_VBs@SC23"])
            except Exception:
                out[f"{lab}_{dec}"] = np.nan
    return out

def cmd_selection_null(a):
    """Null for the outcome-based cut with per-event heterogeneity, cutting on the ABSOLUTE index
    minimum (as in the real data) and with the number of events matched to the real data."""
    ix = a.index
    ev = events(ix)
    ev = ev[ev.cycle.isin(["SC23", "SC24"])]
    d = data(ev, ["dPhiP", ix])
    P = F.prepare(ev, d, ix, ["VBs", "dPhiP"], 0, group_col="cycle")
    t = truths(P)
    P = chan(P, [0])
    mins_abs = ev.set_index("event").loc[P.events][f"{ix.lower()}_min"].to_numpy()
    mins_rel = np.array([np.nanmin(P.Y[e]) for e in range(len(P.n))])
    off = mins_abs - mins_rel
    off = np.where(np.isfinite(off), off, np.nanmedian(off))
    nmatch = [int(((mins_abs <= -85) & (P.g == k)).sum()) for k in range(2)]
    Rres = real_resid(P)
    say(f"selection_null {ix}: {len(P.n)} events; real <=-85: {nmatch}; median offset {np.median(off):.1f} nT; "
        f"real RMSE {np.sqrt(np.nanmean(Rres**2)):.2f}")
    folder = panel_dir(f"selection_null_{ix}", P)
    np.save(Path(folder) / "resid.npy", Rres); np.save(Path(folder) / "offset.npy", off)
    tasks = [(folder, s, r, t, nmatch) for s in SELECTION_SCEN for r in range(a.R)]
    rows = []
    with get_context("spawn").Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_w_selection_null, tasks)):
            rows.append(r)
            if (i + 1) % 50 == 0:
                pd.DataFrame(rows).to_parquet(OUT / f"selection_null_{ix}.parquet")
                say(f"   [{i+1}/{len(tasks)}]")
    df = pd.DataFrame(rows); df.to_parquet(OUT / f"selection_null_{ix}.parquet")
    summ = {"nmatch": nmatch}
    for scen, dd in df.groupby("scen"):
        summ[scen] = {}
        for c in [c for c in dd.columns if c.split("_")[0] in ("all", "cut50", "cut85", "match85")]:
            q = dd[c].quantile([0.025, 0.5, 0.975]).round(3).tolist()
            summ[scen][c] = q
            say(f"selection_null {ix} {scen:7s} {c:16s}: median {q[1]:.3f}  95% [{q[0]:.3f}, {q[2]:.3f}]")
    (OUT / f"selection_null_{ix}.json").write_text(json.dumps(summ, indent=1))


# ------------------------------------------------------------------ between-event spread
def _w_sigma_null(args):
    folder, rep, t = args
    P0 = load_panel(folder)
    Rres = np.load(Path(folder) / "resid.npy")
    rng = np.random.default_rng(170_000 + rep)
    Y = synth_r(P0, truth_Q(P0, t, "VBs"), t["VBs"]["tau"], t["VBs"]["b"], rng, Rres)
    pe = per_event(replace(P0, Y=Y))
    ok = np.isfinite(pe[:, 1]) & (pe[:, 1] > LO_T * 1.01) & (pe[:, 1] < HI_T * 0.99) & (pe[:, 0] < 0)
    la = np.log(-pe[ok, 0])
    return dict(rep=rep, sd_robust=float(1.4826 * np.median(np.abs(la - np.median(la)))),
                iqr=float(np.subtract(*np.percentile(la, [75, 25]))), at_bound=float(1 - ok.mean()))

def _w_sigma_sel(args):
    folder, s, rep, t, nmatch = args
    P0 = load_panel(folder)
    Rres = np.load(Path(folder) / "resid.npy")
    off = np.load(Path(folder) / "offset.npy")
    rng = np.random.default_rng(180_000 + 1000 * rep + int(round(100 * s)))
    E = len(P0.n)
    mult = lognorm_mult(rng, E, s) if s > 0 else None
    Y = synth_r(P0, truth_Q(P0, t, "VBs", mult), t["VBs"]["tau"], t["VBs"]["b"], rng, Rres)
    P = replace(P0, Y=Y)
    mins = np.array([np.nanmin(Y[e]) if np.isfinite(Y[e]).any() else np.nan for e in range(E)]) + off
    m = np.zeros(E, bool)
    for k in range(2):
        ii = np.where((P.g == k) & np.isfinite(mins))[0]
        m[ii[np.argsort(mins[ii])[:nmatch[k]]]] = True
    out = dict(s=s, rep=rep)
    for lab, sel in {"cut85": mins <= -85, "match85": m}.items():
        Ps = F.subset(P, np.where(sel)[0])
        for dec in ["burton", "obm"]:
            try:
                th = F.readable(F.fit(Ps, dec, light=True)["theta"])
                out[f"{lab}_{dec}"] = float(th["alpha_VBs@SC24"] / th["alpha_VBs@SC23"])
            except Exception:
                out[f"{lab}_{dec}"] = np.nan
    return out

def cmd_heterogeneity(a):
    ix = a.index
    ev = events(ix)
    ev = ev[ev.cycle.isin(["SC23", "SC24"])]
    d = data(ev, ["dPhiP", ix])
    P = F.prepare(ev, d, ix, ["VBs", "dPhiP"], 0, group_col="cycle")
    t = truths(P)
    P = chan(P, [0])
    mins_abs = ev.set_index("event").loc[P.events][f"{ix.lower()}_min"].to_numpy()
    mins_rel = np.array([np.nanmin(P.Y[e]) for e in range(len(P.n))])
    off = mins_abs - mins_rel
    off = np.where(np.isfinite(off), off, np.nanmedian(off))
    nmatch = [int(((mins_abs <= -85) & (P.g == k)).sum()) for k in range(2)]
    Rres = real_resid(P)
    folder = panel_dir(f"sigma_{ix}", P)
    np.save(Path(folder) / "resid.npy", Rres); np.save(Path(folder) / "offset.npy", off)
    # observed per-event spread
    pe = per_event(P)
    ok = np.isfinite(pe[:, 1]) & (pe[:, 1] > LO_T * 1.01) & (pe[:, 1] < HI_T * 0.99) & (pe[:, 0] < 0)
    la = np.log(-pe[ok, 0])
    sd_obs = float(1.4826 * np.median(np.abs(la - np.median(la))))
    with get_context("spawn").Pool(a.workers) as pool:
        nulls = pd.DataFrame(pool.map(_w_sigma_null, [(folder, r, t) for r in range(16)]))
    sd_null = float(nulls.sd_robust.median())
    s_hat = float(np.sqrt(max(sd_obs ** 2 - sd_null ** 2, 0)))
    summ = {"sd_obs": sd_obs, "sd_null_median": sd_null, "sd_null_range": [float(nulls.sd_robust.min()),
            float(nulls.sd_robust.max())], "sigma_between": s_hat, "n_ok_obs": int(ok.sum())}
    say(f"heterogeneity {ix}: robust sd of log|alpha| observed {sd_obs:.3f}, fit noise {sd_null:.3f} "
        f"-> between-event {s_hat:.3f}")
    dump(f"heterogeneity_{ix}", summ)
    S = sorted({0.0, 0.1, 0.2, 0.3, 0.4, round(s_hat, 2)})
    tasks = [(folder, s, r, t, nmatch) for s in S for r in range(a.R)]
    rows = []
    with get_context("spawn").Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_w_sigma_sel, tasks)):
            rows.append(r)
            if (i + 1) % 50 == 0:
                pd.DataFrame(rows).to_parquet(OUT / f"heterogeneity_{ix}.parquet")
                say(f"   [{i+1}/{len(tasks)}]")
    df = pd.DataFrame(rows); df.to_parquet(OUT / f"heterogeneity_{ix}.parquet")
    summ["inflation"] = {str(s): {c: dd[c].quantile([0.025, 0.5, 0.975]).round(3).tolist()
                                  for c in ["cut85_burton", "cut85_obm", "match85_burton", "match85_obm"]}
                         for s, dd in df.groupby("s")}
    for s, v in summ["inflation"].items():
        say(f"heterogeneity {ix} s={s}: " + " | ".join(f"{c} {q[1]:.3f} [{q[0]:.3f},{q[2]:.3f}]" for c, q in v.items()))
    dump(f"heterogeneity_{ix}", summ)


# ------------------------------------------------------------------ per-event null
PER_EVENT_SCEN = {"vbs": ("VBs", "r"), "mix_vbs": ("mix", "r"), "vbs_g": ("VBs", "g"), "mix_vbs_g": ("mix", "g")}

def _w_per_event_null(args):
    folder, scen, rep, t = args
    P0 = load_panel(folder)
    Rres = np.load(Path(folder) / "resid.npy")
    tb = np.load(Path(folder) / "tbin.npy")
    rng = np.random.default_rng(700_000 + 1000 * rep + list(PER_EVENT_SCEN).index(scen))
    nm, noise = PER_EVENT_SCEN[scen]
    Qt = truth_Q(P0, t, nm)
    Y = synth_r(P0, Qt, t[nm]["tau"], t[nm]["b"], rng, Rres) if noise == "r" else \
        synth(P0, Qt, t[nm]["tau"], t[nm]["b"], rng)
    P = chan(replace(P0, Y=Y), [0])
    pe = per_event(P)
    ok = np.isfinite(pe[:, 1]) & (pe[:, 1] > LO_T * 1.01) & (pe[:, 1] < HI_T * 0.99)
    out = dict(scen=scen, rep=rep, at_bound=float(1 - ok.mean()))
    med = lambda s: float(np.median(pe[s & (P.g == 1), 0]) / np.median(pe[s & (P.g == 0), 0]))  # noqa: E731
    for k in range(3):
        out[f"T{k+1}"] = med(ok & (tb == k))
    out["all"] = med(ok)
    out["T3/T1"] = out["T3"] / out["T1"]
    return out

def cmd_per_event_null(a):
    """Null for the per-event ratio by forcing tercile: equal cycles, correct coupling (VBs)
    or misspecified (VBs + Newell-P truth, VBs fit); noise from the real residuals (r) or the
    Gaussian noise of cycle_calib_gauss (g)."""
    ev = events(a.index)
    lo, hi = common_range(ev)
    evc = ev[(ev.vbs_max >= lo) & (ev.vbs_max <= hi)].copy()
    edges = evc.vbs_max.quantile([0, 1 / 3, 2 / 3, 1]).to_numpy()   # as in cycle_by_forcing (three cycles)
    evc = evc[evc.cycle.isin(["SC23", "SC24"])]
    d = data(evc, ["dPhiP", a.index])
    P = F.prepare(evc, d, a.index, ["VBs", "dPhiP"], 0, group_col="cycle")
    t = truths(P)
    vb = evc.set_index("event").loc[P.events].vbs_max.to_numpy()
    tb = np.clip(np.searchsorted(edges, vb, side="right") - 1, 0, 2)
    Rres = real_resid(chan(P, [0]))
    say(f"per_event_null {a.index}: {len(P.n)} events; terciles {np.bincount(tb).tolist()}; edges {edges.round(2).tolist()}")
    folder = panel_dir(f"per_event_null_{a.index}", P)
    np.save(Path(folder) / "resid.npy", Rres); np.save(Path(folder) / "tbin.npy", tb)
    tasks = [(folder, s, r, t) for s in PER_EVENT_SCEN for r in range(a.R)]
    rows = []
    with get_context("spawn").Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_w_per_event_null, tasks)):
            rows.append(r)
            if (i + 1) % 40 == 0:
                pd.DataFrame(rows).to_parquet(OUT / f"per_event_null_{a.index}.parquet")
                say(f"   [{i+1}/{len(tasks)}]")
    df = pd.DataFrame(rows); df.to_parquet(OUT / f"per_event_null_{a.index}.parquet")
    summ = {}
    for scen, dd in df.groupby("scen"):
        summ[scen] = {c: dd[c].quantile([0.025, 0.5, 0.975]).round(3).tolist()
                      for c in ["T1", "T2", "T3", "all", "T3/T1", "at_bound"]}
        summ[scen]["P(T1<=0.90)"] = float((dd.T1 <= 0.90).mean())
        summ[scen]["P(T3/T1>=1.14)"] = float((dd["T3/T1"] >= 1.14).mean())
        summ[scen]["P(all<=0.94)"] = float((dd["all"] <= 0.94).mean())
        say(f"per_event_null {a.index} {scen}: {json.dumps(summ[scen])}")
    (OUT / f"per_event_null_{a.index}.json").write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=sorted(n[4:] for n in list(globals()) if n.startswith("cmd_")))
    ap.add_argument("--B", type=int, default=1000, help="bootstrap replicates")
    ap.add_argument("--R", type=int, default=200, help="synthetic realizations")
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--index", default="SMR", help="SMR, SYM_H or Dst")
    ap.add_argument("--frac", type=float, default=1.0, help="random fraction of the events (quick tests)")
    a = ap.parse_args()
    WORKERS = A.WORKERS = a.workers
    EV.FRAC = a.frac
    OUT.mkdir(parents=True, exist_ok=True)
    say(f"\n===== {time.strftime('%Y-%m-%d %H:%M')} {a.cmd} B={a.B} R={a.R} index={a.index}")
    t0 = time.time()
    globals()[f"cmd_{a.cmd}"](a)
    say(f"done {a.cmd} ({(time.time() - t0) / 60:.1f} min)")
