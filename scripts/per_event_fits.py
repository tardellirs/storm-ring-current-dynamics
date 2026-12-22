"""Comparisons with the literature: decay by storm intensity and per-event fits.

(a) Consolini et al. 2026: does the decay depend on storm intensity?
    Burton with tau and alpha per |X*_min| bin (the index minimum relative to
    the pre-event level): < 50, 50-100 and >= 100 nT. All cycles, bootstrap
    by event. The result is compared with the effective tau implied at the
    minimum of each bin by the fitted absolute Consolini form.

(b) Lacal et al. 2026 (per-event Burton): fits a Burton model to each event
    separately. Reports the per-event spread of alpha and tau, the fraction
    of tau estimates pinned at the bounds, and the between-cycle ratios of
    the medians with bootstrap. This shows how much of the between-cycle
    signal an event-by-event fit can resolve, compared with the grouped fit.

Usage: python scripts/per_event_fits.py INDEX B WORKERS
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rc import estimator as F  # noqa: E402
from rc.data import PROC, RESULTS, load_5min  # noqa: E402
from rc.inference import CYCLES, _init_worker, _P, boot_panel, common_range, decide, save_panel  # noqa: E402

BINS = [0, 50, 100, np.inf]
LABELS = ["b<50", "b50-100", "b>=100"]


def _one_event(e):
    P = _P["panel"]
    Pe = F.subset(P, np.array([e]))
    Pe.g = np.zeros(1, dtype=P.g.dtype)
    Pe.groups = ["e"]
    try:
        r = F.fit(Pe, "burton")
        th = F.readable(r["theta"])
        return dict(i=e, alpha=float(th["alpha_VBs@e"] if "alpha_VBs@e" in th else th["alpha_VBs"]),
                    tau_h=float(th["tau_h@e"] if "tau_h@e" in th else th["tau_h"]), rmse=r["rmse"])
    except Exception as exc:  # degenerate event
        return dict(i=e, alpha=np.nan, tau_h=np.nan, rmse=np.nan, err=str(exc)[:80])


def main(index_col, B, workers):
    out = RESULTS / "per_event" / index_col
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.txt", "a")

    def say(*a):
        msg = " ".join(str(x) for x in a)
        print(msg, flush=True)
        log.write(msg + "\n"); log.flush()

    say(f"\n===== {time.strftime('%Y-%m-%d %H:%M')} index={index_col} B={B}")
    ev = pd.read_parquet(PROC / "events_thr1.parquet")
    c = index_col.lower()
    ev = ev[(ev.vbs_valid >= 0.8) & (ev[f"{c}_valid"] >= 0.95) & ev.cycle.isin(CYCLES)
            & (ev.f_start >= "1996-08-01") & ~ev.after_rc_end].copy()
    d = load_5min(["VBs", "sqrtP", index_col], (ev.w_start.min() - pd.Timedelta("1D")).year,
                  ev.w_end.dt.year.max())
    ev["xmin"] = ev[f"{c}_min"] - ev[f"{c}_base"]
    ev["ibin"] = pd.cut(-ev["xmin"], BINS, labels=LABELS, right=False).astype(str)
    summary = {}

    # (a) tau by intensity bin
    say(f"(a) events per |X*min| bin: {ev.ibin.value_counts().to_dict()}")
    P = F.prepare(ev, d, index_col, ["VBs"], 0, group_col="ibin")
    summary["a"] = {}
    for dec in ["burton", "obm"]:
        t = time.time()
        r = F.fit(P, dec)
        bs = boot_panel(P, dec, B, workers, r["theta"].to_numpy(), seed0=50_000)
        bs.to_parquet(out / f"tau_by_intensity_{dec}.parquet")
        tc = "tau_h" if dec == "burton" else "tau0_h"
        res = {"point": F.readable(r["theta"]).round(4).to_dict()}
        for lb in LABELS:
            q = np.percentile(bs[f"{tc}@{lb}"], [2.5, 50, 97.5])
            res[f"{tc}@{lb}"] = [round(float(x), 3) for x in q]
        for lb in LABELS[1:]:
            res[f"tau_{lb}/b<50"] = decide(bs[f"{tc}@{lb}"] / bs[f"{tc}@b<50"])
        summary["a"][dec] = res
        say(f"   {dec}: " + " | ".join(f"{lb} τ {res[f'{tc}@{lb}'][1]:.2f} h "
                                       f"[{res[f'{tc}@{lb}'][0]:.2f}, {res[f'{tc}@{lb}'][2]:.2f}]"
                                       for lb in LABELS) + f" | {time.time()-t:.0f} s")
    # effective tau implied by the absolute Consolini form (single group)
    P1 = F.prepare(ev, d, index_col, ["VBs"], 0)
    rc = F.fit(P1, "cons_abs")
    th = F.readable(rc["theta"])
    summary["a"]["cons_abs_point"] = th.round(6).to_dict()
    say(f"   absolute Consolini (single group): {th.round(5).to_dict()}")

    # (b) per-event Burton, common forcing range across cycles
    lo, hi = common_range(ev)
    evc = ev[(ev.vbs_max >= lo) & (ev.vbs_max <= hi)]
    Pc = F.prepare(evc, d, index_col, ["VBs"], 0, group_col="cycle")
    cyc = np.array(Pc.groups)[Pc.g]
    t = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        save_panel(Pc, tmp)
        with get_context("spawn").Pool(workers, initializer=_init_worker, initargs=(tmp,)) as pool:
            rows = pool.map(_one_event, range(len(Pc.n)), chunksize=20)
    pe = pd.DataFrame(rows)
    pe["cycle"] = cyc[pe.i]
    pe["event"] = Pc.events[pe.i]
    pe.to_parquet(out / "per_event_burton.parquet")
    lo_t, hi_t = np.exp(F.BOUNDS["log_tau"])
    ok = pe.dropna(subset=["tau_h"])
    at_bound = ((ok.tau_h <= lo_t * 1.01) | (ok.tau_h >= hi_t * 0.99))
    say(f"(b) per-event Burton: {len(pe)} events, {pe.tau_h.isna().sum()} failures, "
        f"{at_bound.mean():.1%} with tau at a bound | {time.time()-t:.0f} s")
    rng = np.random.default_rng(60_000)
    summary["b"] = {"n": int(len(pe)), "fail": int(pe.tau_h.isna().sum()), "frac_at_bound": float(at_bound.mean())}
    okb = ok[~at_bound]
    for cname in CYCLES:
        s = okb[okb.cycle == cname]
        summary["b"][cname] = {"n": int(len(s)), "alpha_med": float(s.alpha.median()),
                               "alpha_iqr": [float(x) for x in s.alpha.quantile([0.25, 0.75])],
                               "tau_med": float(s.tau_h.median()),
                               "tau_iqr": [float(x) for x in s.tau_h.quantile([0.25, 0.75])]}
        say(f"   {cname}: n {len(s)} | α median {s.alpha.median():.2f} (IQR {s.alpha.quantile(.25):.2f} to "
            f"{s.alpha.quantile(.75):.2f}) | τ median {s.tau_h.median():.2f} h "
            f"(IQR {s.tau_h.quantile(.25):.2f} to {s.tau_h.quantile(.75):.2f})")
    for cname in ["SC24", "SC25"]:
        a23, a = okb[okb.cycle == "SC23"], okb[okb.cycle == cname]
        ra, rt = [], []
        for _ in range(B):
            s23 = a23.sample(len(a23), replace=True, random_state=rng.integers(1 << 31))
            s = a.sample(len(a), replace=True, random_state=rng.integers(1 << 31))
            ra.append(s.alpha.median() / s23.alpha.median())
            rt.append(s.tau_h.median() / s23.tau_h.median())
        summary["b"][f"alpha_med_{cname}/SC23"] = decide(np.array(ra))
        summary["b"][f"tau_med_{cname}/SC23"] = decide(np.array(rt))
        say(f"   per-event median {cname}/SC23: α {summary['b'][f'alpha_med_{cname}/SC23']} | "
            f"τ {summary['b'][f'tau_med_{cname}/SC23']}")
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    say(f"done: {out / 'summary.json'}")


if __name__ == "__main__":
    a = sys.argv
    main(a[1], int(a[2]), int(a[3]))
