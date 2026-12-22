"""Solar wind moderators of injection efficiency (H-mec).

Usage: uv run python scripts/moderators.py CMD [options]

Subcommands:
  moderators        M_A and beta separately, controls for peak VBs and log|B|, M_ms, and subsets
                    (M_A > 8, SIR/HSS only, ICME and sheath only)
  pressure_tercile  alpha and tau by dynamic-pressure tercile
  density_speed     log N and log V as separate moderators, against log P_dyn alone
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
from rc import estimator as F  # noqa: E402
from rc import events as EV  # noqa: E402
from rc.data import RESULTS  # noqa: E402
from rc.analysis import boot, data, dump, event_cov, fmt, say  # noqa: E402
from rc.events import evc_common, events  # noqa: E402
from rc.inference import common_range, decide  # noqa: E402

OUT = RESULTS / "moderators"
A.OUT = OUT
WORKERS = 15


# ------------------------------------------------------------------ moderators
def cmd_moderators(a):
    ev = events(a.index)
    d = data(ev, ["EKL", "dPhi", "dPhiP", "MA", "Mms", "beta", "P", "B", a.index])
    for m in ["MA", "Mms", "beta", "P", "B"]:
        ev[f"mod_{m}"] = [d.loc[x:y, m].median() for x, y in zip(ev.f_start, ev.f_end)]
    ev["mod_logbeta"] = np.log10(ev.pop("mod_beta"))
    ev["mod_logB"] = np.log10(ev.pop("mod_B"))
    ev["mod_vbsmax"] = ev["vbs_max"]
    lo, hi = common_range(ev)
    evc = ev[(ev.vbs_max >= lo) & (ev.vbs_max <= hi)].dropna(subset=[c for c in ev if c.startswith("mod_")])
    say(f"moderators: {len(evc)} events; Spearman:\n" +
        evc[["mod_MA", "mod_Mms", "mod_logbeta", "mod_P", "mod_logB", "mod_vbsmax"]].corr("spearman").round(2).to_string())
    V = {
        "base": (evc, ["mod_MA", "mod_logbeta", "mod_P"]),
        "MA_P": (evc, ["mod_MA", "mod_P"]),
        "beta_P": (evc, ["mod_logbeta", "mod_P"]),
        "MA_only": (evc, ["mod_MA"]),
        "P_only": (evc, ["mod_P"]),
        "base_vbsmax": (evc, ["mod_MA", "mod_logbeta", "mod_P", "mod_vbsmax"]),
        "base_logB": (evc, ["mod_MA", "mod_logbeta", "mod_P", "mod_logB"]),
        "Mms_beta_P": (evc, ["mod_Mms", "mod_logbeta", "mod_P"]),
        "base_MAgt8": (evc[evc.mod_MA > 8], ["mod_MA", "mod_logbeta", "mod_P"]),
        "base_sir": (evc[evc.driver_final == "sir_hss"], ["mod_MA", "mod_logbeta", "mod_P"]),
        "base_cme": (evc[evc.driver_final.isin(["icme", "sheath"])], ["mod_MA", "mod_logbeta", "mod_P"]),
    }
    summ = {}
    for name, (e, mods) in V.items():
        summ[name] = {"n": int(len(e))}
        for cpl in ["VBs", "EKL", "dPhi", "dPhiP"]:
            P = F.prepare(e, d, a.index, [cpl], 0, group_col="cycle", mod_cols=mods)
            r = F.fit(P, "burton")
            bs = boot(f"moderators_{name}_{cpl}", P, "burton", a.B, a.workers, 15_000)
            th = F.readable(r["theta"])
            res = {"alpha24/23": decide(bs[f"alpha_{cpl}@SC24"] / bs[f"alpha_{cpl}@SC23"]),
                   "alpha_SC23": float(th[f"alpha_{cpl}@SC23"])}
            for m in mods:
                q = np.percentile(bs[f"gmod_{m}"], [2.5, 50, 97.5])
                res[m] = [round(float(x), 4) for x in q]
                res[m + "_rel"] = round(float(q[1] / -th[f"alpha_{cpl}@SC23"]), 4)  # fraction of |alpha| per standard deviation
            summ[name][cpl] = res
            say(f"moderators {name:12s} n={len(e):4d} {cpl:5s} α24/23 {fmt(res['alpha24/23'])} | " +
                " ".join(f"{m[4:]} {res[m][1]:+.3f} [{res[m][0]:+.3f},{res[m][2]:+.3f}]" for m in mods))
        (OUT / f"moderators_{a.index}.json").write_text(json.dumps(summ, indent=1))

def cmd_pressure_tercile(a):
    ev = evc_common(a.index)
    d = data(ev, ["P", "dPhiP", a.index])
    ev["mod_P"] = [d.loc[x:y, "P"].median() for x, y in zip(ev.f_start, ev.f_end)]
    ev = ev.dropna(subset=["mod_P"])
    edges = ev.mod_P.quantile([0, 1 / 3, 2 / 3, 1]).to_numpy()
    ev["pbin"] = pd.cut(ev.mod_P, edges, labels=["P1", "P2", "P3"], include_lowest=True).astype(str)
    summ = {"edges_nPa": [float(x) for x in edges]}
    for cyc in [["SC23", "SC24", "SC25"], ["SC23"], ["SC24"]]:
        e = ev[ev.cycle.isin(cyc)]
        for inj in (["VBs"], ["dPhiP"]):
            P = F.prepare(e, d, a.index, inj, 0, group_col="pbin")
            bs = boot(f"ptau_{'_'.join(cyc)}_{inj[0]}", P, "burton", a.B, a.workers, 140_000)
            res = {"n": {g: int((P.g == k).sum()) for k, g in enumerate(P.groups)}}
            for g in ["P2", "P3"]:
                al = bs[f"alpha_{inj[0]}@{g}"] / bs[f"alpha_{inj[0]}@P1"]
                ta = bs[f"tau_h@{g}"] / bs["tau_h@P1"]
                res[f"alpha_{g}/P1"], res[f"tau_{g}/P1"], res[f"gain_{g}/P1"] = decide(al), decide(ta), decide(al * ta)
            res["median"] = {k: float(v) for k, v in bs.median().items()}
            key = f"{'+'.join(cyc)}_{inj[0]}"
            summ[key] = res
            say(f"pressure_tercile {key:22s} n={res['n']} | α P3/P1 {fmt(res['alpha_P3/P1'])} | "
                f"τ P3/P1 {fmt(res['tau_P3/P1'])} | gain P3/P1 {fmt(res['gain_P3/P1'])}")
            dump(f"pressure_tercile_{a.index}", summ)

def cmd_density_speed(a):
    ev = evc_common(a.index)
    d = data(ev, [a.index, "P", "V", "N"])
    ev = event_cov(ev, d)
    ev["mod_logN"] = [np.log(d.loc[x:y, "N"].median()) for x, y in zip(ev.f_start, ev.f_end)]
    ev["mod_logV"] = np.log(ev.Vf)
    ev["mod_logP"] = np.log(ev.Pf)
    ev = ev.replace([np.inf, -np.inf], np.nan).dropna(subset=["mod_logN", "mod_logV", "mod_logP"])
    summ = {}
    for spec, mods in {"P": ["mod_logP"], "N+V": ["mod_logN", "mod_logV"]}.items():
        P = F.prepare(ev, d, a.index, ["VBs"], 0, group_col="cycle", mod_cols=mods)
        bs = boot(f"pm_{spec}", P, "burton", a.B, a.workers, 420_000 + len(spec))
        out = {}
        for m in mods:
            g = bs[f"gmod_{m}"]
            rel = g / bs["alpha_VBs@SC23"]
            out[m] = {"gamma": decide(g + 1) if False else {"med": float(g.median()), "lo": float(g.quantile(.025)), "hi": float(g.quantile(.975))},
                      "relative_pct": {"med": float(100 * rel.median()), "lo": float(100 * rel.quantile(.025)), "hi": float(100 * rel.quantile(.975))}}
        al = bs["alpha_VBs@SC24"] / bs["alpha_VBs@SC23"]
        out["alpha24/23"] = decide(al)
        summ[spec] = out
        say(f"density_speed {spec}: " + " | ".join(f"{m} {v['relative_pct']['med']:+.1f}% [{v['relative_pct']['lo']:+.1f}, {v['relative_pct']['hi']:+.1f}]"
                                         for m, v in out.items() if m.startswith("mod_")) + f" | α24/23 {fmt(out['alpha24/23'])}")
        dump(f"density_speed_{a.index}", summ)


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
