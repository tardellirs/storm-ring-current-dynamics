"""Robustness variants of the main fits.

Each variant repeats only the core tests, with the Burton and OBM decay forms:
  H  (alpha and tau per cycle, common VBs-max range, ratios against SC23)
  R2 (tau per driver), when the variant changes events or labels

Variants:
  iso24        isolated events: at least 24 h since the previous forcing episode
  agree        R2 only with concordant labels (the catalogs agree and the
               out-of-sample classifier reproduces the final label)
  clf          R2 with the out-of-sample classifier labels (driver_clf)
  pre2025      excludes 2025-2026 events (preliminary IKI catalog, classifier)
  lag30        30-min lag instead of the one chosen on SC23
  sc22         includes SC22 (events since 1981), with ratios against SC23
  sir_only     H with SIR/HSS events only (cycle x driver interaction)
  cme_only     H with ICME and sheath events only
  sir_pre2025  H with SIR/HSS only and without 2025-26 (IKI labels only)
  thr0.5       selection threshold of 0.5 mV/m (events_thr0.5.parquet)
  thr2         selection threshold of 2 mV/m (events_thr2.parquet)

Usage: uv run python scripts/robustness.py INDEX B WORKERS [variant ...]
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rc import estimator as F  # noqa: E402
from rc.data import PROC, RESULTS, load_5min  # noqa: E402
from rc.inference import COUPLINGS, CYCLES, DRIVERS, boot_panel, common_range, decide  # noqa: E402

VARIANTS = ["iso24", "agree", "clf", "pre2025", "lag30", "sc22"]
THR_VARIANTS = ["thr0.5", "thr2"]
LAG = 0  # lag chosen on SC23 by scripts/main_fits.py (SMR, SYM-H)


def base_events(index_col, variant):
    thr = variant[3:] if variant.startswith("thr") else "1"
    ev = pd.read_parquet(PROC / f"events_thr{thr}.parquet")
    vcol = f"{index_col.lower()}_valid"
    cycles = (["SC22"] + CYCLES) if variant == "sc22" else CYCLES
    t0 = "1981-01-02" if variant == "sc22" else "1996-08-01"
    ev = ev[(ev.vbs_valid >= 0.8) & (ev[vcol] >= 0.95) & ev.cycle.isin(cycles)
            & (ev.f_start >= t0) & ~ev.after_rc_end].copy()
    if variant == "iso24":
        ev = ev[ev.prev_gap_h >= 24]
    if variant == "sir_pre2025":   # SIR/HSS with IKI labels only (no 2025-26)
        ev = ev[(ev.driver_final == "sir_hss") & (ev.f_start < "2025-01-01")]
    if variant == "sir_only":
        ev = ev[ev.driver_final == "sir_hss"]
    if variant == "cme_only":
        ev = ev[ev.driver_final.isin(["icme", "sheath"])]
    if variant == "pre2025":
        ev = ev[ev.f_start < "2025-01-01"]
    return ev, cycles


def main(index_col, B, workers, variants):
    out = RESULTS / "robustness" / index_col
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.txt", "a")

    def say(*a):
        msg = " ".join(str(x) for x in a)
        print(msg, flush=True)
        log.write(msg + "\n"); log.flush()

    fsum = out / "summary.json"
    summary = json.loads(fsum.read_text()) if fsum.exists() else {}
    say(f"\n===== {time.strftime('%Y-%m-%d %H:%M')} index={index_col} B={B} variants={variants}")
    d = None
    for var in variants:
        ev, cycles = base_events(index_col, var)
        if d is None or var in ("sc22", "thr0.5", "thr2"):
            y0 = (ev.w_start.min() - pd.Timedelta("1D")).year
            d = load_5min(list(dict.fromkeys(COUPLINGS + ["VBs", "sqrtP", index_col])), y0,
                          ev.w_end.dt.year.max())
        lag = 30 if var == "lag30" else LAG
        res_v = {"n_events": int(len(ev)), "lag": lag}
        say(f"--- {var}: {len(ev)} events {ev.cycle.value_counts().to_dict()} | lag {lag}")
        # H (unchanged for agree and clf, which only alter the driver labels)
        if var not in ("agree", "clf"):
            lo, hi = common_range(ev, groups=cycles)
            evc = ev[(ev.vbs_max >= lo) & (ev.vbs_max <= hi)]
            for cpl in COUPLINGS:
                P = F.prepare(evc, d, index_col, [cpl], lag, group_col="cycle")
                for dec in ["burton", "obm"]:
                    t = time.time()
                    r = F.fit(P, dec)
                    bs = boot_panel(P, dec, B, workers, r["theta"].to_numpy(), seed0=30_000)
                    a, tc = f"alpha_{cpl}", ("tau_h" if dec == "burton" else "tau0_h")
                    res = {}
                    for c in [c for c in cycles if c != "SC23"]:
                        res[f"alpha_{c}/SC23"] = decide(bs[f"{a}@{c}"] / bs[f"{a}@SC23"])
                        res[f"tau_{c}/SC23"] = decide(bs[f"{tc}@{c}"] / bs[f"{tc}@SC23"])
                    res_v[f"H_{cpl}_{dec}"] = res
                    say(f"   H_{cpl}_{dec}: " + " | ".join(
                        f"{k} {v['med']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}] {v['verdict']}" for k, v in res.items())
                        + f" | {time.time()-t:.0f} s")
        # R2
        if var in ("iso24", "agree", "clf", "pre2025") or var.startswith("thr"):
            gcol = "driver_clf" if var == "clf" else "driver_final"
            evd = ev[ev[gcol].isin(DRIVERS)]
            if var == "agree":
                evd = evd[(evd.driver_final == evd.driver_clf)
                          & (evd.agree.fillna(True).astype(bool) | (evd.driver_src != "iki"))]
            say(f"   R2 events: {evd[gcol].value_counts().to_dict()}")
            for cpl in COUPLINGS:
                P = F.prepare(evd, d, index_col, [cpl], lag, group_col=gcol)
                t = time.time()
                r = F.fit(P, "burton")
                bs = boot_panel(P, "burton", B, workers, r["theta"].to_numpy(), seed0=40_000)
                res = {"tau_sir/icme": decide(bs["tau_h@sir_hss"] / bs["tau_h@icme"]),
                       "tau_sheath/icme": decide(bs["tau_h@sheath"] / bs["tau_h@icme"]),
                       "alpha_sir/icme": decide(bs[f"alpha_{cpl}@sir_hss"] / bs[f"alpha_{cpl}@icme"])}
                res_v[f"R2_{cpl}_burton"] = res
                say(f"   R2_{cpl}_burton: " + " | ".join(
                    f"{k} {v['med']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}] {v['verdict']}" for k, v in res.items())
                    + f" | {time.time()-t:.0f} s")
        summary[var] = res_v
        fsum.write_text(json.dumps(summary, indent=1, default=str))
    say(f"done: {fsum}")


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a[0], int(a[1]), int(a[2]), a[3:] or VARIANTS)
