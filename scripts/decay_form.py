"""Decay form and intensity-dependent decay (R3).

Usage: uv run python scripts/decay_form.py CMD [options]

Subcommands:
  decay_paired      paired event bootstrap of the out-of-event RMSE difference between decay forms
                    and couplings
  tau_by_forcing    tau per tercile of peak forcing, SMR and SYM-H
  tau_tercile_null  tau by forcing tercile on synthetic indices with one tau
  intensity_null    tau by class of synthetic storm depth on synthetic indices with one tau,
                    homogeneous and heterogeneous truths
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
from sklearn.model_selection import GroupKFold  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rc import analysis as A  # noqa: E402
from rc import estimator as F  # noqa: E402
from rc import events as EV  # noqa: E402
from rc.data import RESULTS  # noqa: E402
from rc.analysis import boot, data, dump, fmt, panel_dir, pool_map, say, tercile_panel  # noqa: E402
from rc.events import evc_common, events  # noqa: E402
from rc.inference import chan, common_range, decide, load_panel, one_group  # noqa: E402
from rc.synthetic import synth, truth_Q, truths  # noqa: E402

OUT = RESULTS / "decay_form"
A.OUT = OUT
WORKERS = 15


# ------------------------------------------------------------------ decay forms
def _w_oos_event(args):
    folder, decay = args
    P = load_panel(folder)
    sse, cnt = np.zeros(len(P.n)), np.zeros(len(P.n))
    for tr, te in GroupKFold(5).split(np.zeros(len(P.n)), groups=np.arange(len(P.n))):
        r = F.fit(F.subset(P, tr), decay)
        Pt = F.subset(P, te)
        prm = F.unpack(r["theta"].to_numpy(), list(r["theta"].index), Pt.groups, Pt.g)
        u = F.solve_u(Pt, prm, decay)
        Ys, _ = F.simulate(Pt, prm, decay, u)
        e2 = np.where(Pt.M, (Pt.Y - Ys) ** 2, 0.0)
        sse[te] = e2.sum(1); cnt[te] = Pt.M.sum(1)
    return sse, cnt

def cmd_decay_paired(a):
    ev = events(a.index)
    lo, hi = common_range(ev)
    evc = ev[(ev.vbs_max >= lo) & (ev.vbs_max <= hi)]
    d = data(evc, ["EKL", "dPhi", "dPhiP", a.index])
    tasks, keys = [], []
    for cpl in ["VBs", "EKL", "dPhi", "dPhiP", "VBs+dPhiP"]:
        inj = cpl.split("+")
        P = F.prepare(evc, d, a.index, inj, 0)  # single group, as in R3
        f = panel_dir(f"r3_{cpl}", P)
        for dec in (["burton", "obm", "cons_abs", "cons_norm"] if len(inj) == 1 else ["burton"]):
            tasks.append((f, dec)); keys.append((cpl, dec))
    vals = pool_map(_w_oos_event, tasks, a.workers)
    res = {k: v for k, v in zip(keys, vals)}
    rng = np.random.default_rng(95_000)
    E = len(vals[0][0])
    draws = [rng.integers(0, E, E) for _ in range(a.B)]
    rmse = lambda k, i=slice(None): np.sqrt(res[k][0][i].sum() / res[k][1][i].sum())  # noqa: E731
    summ = {}
    for (cpl, dec) in keys:
        base = (cpl.split("+")[0] if "+" in cpl else cpl, "burton")
        ref = ("VBs", "burton")
        dd = {"rmse": float(rmse((cpl, dec)))}
        for nm, other in [("vs_burton_same_cpl", base), ("vs_VBs_burton", ref)]:
            if other == (cpl, dec) or other not in res:
                continue
            g = np.array([1 - rmse((cpl, dec), i) / rmse(other, i) for i in draws])
            dd[nm] = {"gain_pct": float(100 * (1 - rmse((cpl, dec)) / rmse(other))),
                      "ci_pct": [float(100 * x) for x in np.percentile(g, [2.5, 97.5])]}
        summ[f"{cpl}_{dec}"] = dd
        say(f"r3 {cpl:10s} {dec:9s} RMSE {dd['rmse']:.3f} | " +
            " | ".join(f"{nm} {v['gain_pct']:+.2f}% [{v['ci_pct'][0]:+.2f}, {v['ci_pct'][1]:+.2f}]"
                       for nm, v in dd.items() if nm != "rmse"))
    (OUT / f"decay_paired_{a.index}.json").write_text(json.dumps(summ, indent=1))


# ------------------------------------------------------------------ decay by forcing and intensity
def cmd_tau_by_forcing(a):
    summ = {}
    for ix in ["SMR", "SYM_H"]:
        ev = events(ix)
        ev["fbin"] = pd.qcut(ev.vbs_max, 3, labels=["T1", "T2", "T3"]).astype(str)
        d = data(ev, [ix])
        P = F.prepare(ev, d, ix, ["VBs"], 0, group_col="fbin")
        summ[ix] = {"edges": [float(x) for x in ev.vbs_max.quantile([0, 1 / 3, 2 / 3, 1])]}
        for dec in ["burton", "obm"]:
            bs = boot(f"tau_by_forcing_{ix}_{dec}", P, dec, a.B, a.workers, 97_000)
            bs.to_parquet(OUT / f"tau_by_forcing_{ix}_{dec}.parquet")
            col = "tau_h" if dec == "burton" else "tau0_h"
            summ[ix][dec] = {g: [float(x) for x in np.percentile(bs[f"{col}@{g}"], [2.5, 50, 97.5])] for g in P.groups}
            summ[ix][dec]["T3/T1"] = decide(bs[f"{col}@T3"] / bs[f"{col}@T1"])
            if dec == "obm":
                summ[ix][dec]["a1"] = {g: [float(x) for x in np.percentile(bs[f"a1@{g}"], [2.5, 50, 97.5])]
                                       for g in P.groups}
            say(f"tau_by_forcing {ix} {dec}: " + " | ".join(f"{g} {summ[ix][dec][g][1]:.2f} [{summ[ix][dec][g][0]:.2f}, "
                                                     f"{summ[ix][dec][g][2]:.2f}]" for g in P.groups)
                + f" | T3/T1 {fmt(summ[ix][dec]['T3/T1'])}")
        (OUT / "tau_by_forcing.json").write_text(json.dumps(summ, indent=1))

def cmd_tau_tercile_null(a):
    """Constant-tau null for tau by forcing tercile: synthetic indices with one tau for all
    events (correct VBs truth, joint VBs + Newell-P truth fitted with VBs, and event-to-event
    alpha and tau), fitted with tau per tercile. Gaussian process and measurement noise."""
    P, tb = tercile_panel(a.index)
    t = truths(P)
    say(f"tau_tercile_null {a.index}: {len(P.n)} events; terciles {np.bincount(tb).tolist()}; truth {json.dumps(t)}")
    rows = []
    for scen in ["vbs", "mix_fit_vbs", "het_vbs"]:
        for rep in range(a.R):
            rng = np.random.default_rng(7000 + rep + 100 * len(scen))
            nm = "mix" if scen.startswith("mix") else "VBs"
            tau, mult = t[nm]["tau"], None
            if scen == "het_vbs":
                mult = np.exp(rng.normal(0, 0.4, len(P.n)))
                tau = tau * np.exp(rng.normal(0, 0.4, len(P.n)))
            Y = synth(P, truth_Q(P, t, nm, mult), tau, t[nm]["b"], rng)
            Pp = replace(chan(replace(P, Y=Y), [0]), g=tb, groups=["T1", "T2", "T3"])
            out = {"scen": scen, "rep": rep}
            for dec in ["burton", "obm"]:
                th = F.readable(F.fit(Pp, dec, light=True)["theta"])
                col = "tau_h" if dec == "burton" else "tau0_h"
                for k in ["T1", "T2", "T3"]:
                    out[f"{dec}_{k}"] = float(th[f"{col}@{k}"])
                out[f"{dec}_T3/T1"] = out[f"{dec}_T3"] / out[f"{dec}_T1"]
            rows.append(out)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / f"tau_tercile_null_{a.index}.parquet")
    summ = {scen: {c: dd[c].quantile([0.025, 0.5, 0.975]).round(3).tolist()
                   for c in ["burton_T3/T1", "obm_T3/T1"]} for scen, dd in df.groupby("scen")}
    say(f"tau_tercile_null {a.index}: {json.dumps(summ)}")
    (OUT / f"tau_tercile_null_{a.index}.json").write_text(json.dumps(summ, indent=1))

def _w_intensity_null(args):
    folder, scen, rep, tr = args
    P = load_panel(folder)
    rng = np.random.default_rng(440_000 + rep + 1000 * (scen == "het"))
    E = len(P.n)
    mult, tau = np.ones(E), np.full(E, tr["tau"])
    if scen == "het":
        mult = np.exp(rng.normal(0, 0.4, E)) / np.exp(0.08)
        tau = tau * np.exp(rng.normal(0, 0.4, E))
    Y = synth(P, tr["alpha"] * mult[:, None] * P.Q[0], tau, tr["b"], rng)
    Y = np.where(P.M, Y, np.nan)
    mn = -np.nanmin(Y - Y[:, :1], axis=1)
    lab = np.digitize(mn, [50, 100])
    names = ["<50", "50-100", ">=100"]
    Pp = replace(P, Y=Y, g=lab, groups=names)
    th = F.readable(F.fit(Pp, "burton", light=True)["theta"])
    return {"scen": scen, "rep": rep, **{k: float(th[f"tau_h@{k}"]) for k in names},
            **{f"n{k}": int((lab == i).sum()) for i, k in enumerate(names)}}

def cmd_intensity_null(a):
    """Constant-tau null for tau by intensity class: synthetic indices with one tau, classes by the
    synthetic depth below the pre-event level, homogeneous and heterogeneous truths."""
    ev = evc_common(a.index)
    d = data(ev, [a.index])
    P = one_group(F.prepare(ev, d, a.index, ["VBs"], 0, group_col="cycle"))
    th = F.readable(F.fit(P, "burton")["theta"])
    tr = {"alpha": float(th["alpha_VBs"]), "tau": float(th["tau_h"]), "b": float(th["b"])}
    folder = panel_dir("ibin", P)
    tasks = [(folder, sc, r, tr) for sc in ("hom", "het") for r in range(a.R)]
    with get_context("spawn").Pool(a.workers) as pool:
        df = pd.DataFrame(pool.map(_w_intensity_null, tasks))
    df.to_parquet(OUT / f"intensity_null_{a.index}.parquet")
    summ = {"truth": tr}
    for sc, g in df.groupby("scen"):
        summ[sc] = {k: [float(x) for x in g[k].quantile([0.025, 0.5, 0.975])] for k in ["<50", "50-100", ">=100"]}
        summ[sc]["n_median"] = {k: float(g[f"n{k}"].median()) for k in ["<50", "50-100", ">=100"]}
        say(f"intensity_null {a.index} {sc}: " + " | ".join(f"{k} {np.round(v, 2).tolist()}" for k, v in summ[sc].items() if k != "n_median") + f" | n {summ[sc]['n_median']}")
    dump(f"intensity_null_{a.index}", summ)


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
