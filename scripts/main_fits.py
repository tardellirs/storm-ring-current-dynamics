"""Main fits for one index: cycle comparison, moderators, drivers, decay forms and the
Alfvenic term.

Steps:
  0. Lag: chosen on SC23 as the value (0, 10, 20 or
     30 min) that minimizes the output-error RMSE (Burton, VBs).
  1. H1-H3 (cycle): output-error fit with alpha and tau per cycle, in the
     forcing range common to all cycles, for each coupling function and
     decay form. Event-level bootstrap stratified by cycle. Ratios
     alpha_SC24/alpha_SC23, alpha_SC25/alpha_SC23 (and tau), classified by
     the fixed decision criteria in decide().
  1b. H-mec: the same Burton model (each coupling) with
     alpha_e = alpha_cycle + sum_m gamma_m z_m (additive), where z are the
     standardized medians of M_A, log beta and P_dyn over the forcing
     interval. If the ratio alpha_SC24/alpha_SC23 returns to ~1 with the
     moderators, the cycle difference is explained by the solar-wind state.
  2. R2 (driver): the same with groups = driver (icme, sheath, sir_hss),
     cycles SC23-SC25. Ratio tau_sir_hss/tau_icme.
  3. R3 (decay form): out-of-event RMSE (GroupKFold by event) of each decay
     form, for each coupling.
  4. R1 (Alfvenic term): on SIR/HSS recoveries, out-of-event RMSE of the
     output-error fit with and without Q_A (and with and without VBs_sub).

--dry shuffles the cycle and driver labels, to exercise the code end to end
without producing any real comparison.

Usage: uv run python scripts/main_fits.py INDEX B WORKERS [--dry] [--quick]
"""

import os

# One BLAS thread per process (parallelism is across bootstrap replicates)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rc import estimator as F  # noqa: E402
from rc.data import PROC, RESULTS, load_5min  # noqa: E402
from rc.inference import (COUPLINGS, CYCLES, DECAYS, DRIVERS, LAGS, MOD_COLS, MODS, boot_panel,  # noqa: E402
                          common_range, decide, run_oos)

def main(index_col, B, workers, dry=False, quick=False):
    out = RESULTS / "main_fits" / f"{index_col}{'_DRY' if dry else ''}"
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.txt", "a")

    def say(*a):
        msg = " ".join(str(x) for x in a)
        print(msg, flush=True)
        log.write(msg + "\n"); log.flush()

    say(f"\n===== {time.strftime('%Y-%m-%d %H:%M')} index={index_col} B={B} dry={dry} quick={quick}")
    ev = pd.read_parquet(PROC / "events_thr1.parquet")
    vcol = f"{index_col.lower()}_valid"
    ev = ev[(ev.vbs_valid >= 0.8) & (ev[vcol] >= 0.95) & ev.cycle.isin(CYCLES)
            & (ev.f_start >= "1996-08-01") & ~ev.after_rc_end].copy()
    rng = np.random.default_rng(2026)
    if dry:
        ev["cycle"] = rng.permutation(ev["cycle"].to_numpy())
        ev["driver_final"] = rng.permutation(ev["driver_final"].to_numpy())
    if quick:
        ev = ev.sample(frac=1, random_state=0).groupby("cycle").head(150).sort_values("f_start")
    y0 = (ev.w_start.min() - pd.Timedelta("1D")).year
    cols = list(dict.fromkeys(COUPLINGS + ["VBs", "VBs_avg", "QA", "sqrtP", "MA", "beta", "P", index_col]))
    d = load_5min(cols, y0, ev.w_end.dt.year.max())
    d["VBs_sub"] = d["VBs"] - d["VBs_avg"]
    # Per-event moderators: medians over the forcing interval
    for m in MODS:
        ev[f"mod_{m}"] = [d.loc[a:b, m].median() for a, b in zip(ev.f_start, ev.f_end)]
    ev["mod_logbeta"] = np.log10(ev.pop("mod_beta"))
    say(f"events: {len(ev)}; per cycle {ev.cycle.value_counts().to_dict()}")

    # 0. Lag, chosen on SC23
    dev = ev[ev.cycle == "SC23"]
    lag_rmse = {}
    for lag in LAGS:
        P = F.prepare(dev, d, index_col, ["VBs"], lag)
        lag_rmse[lag] = F.fit(P, "burton")["rmse"]
    lag = min(lag_rmse, key=lag_rmse.get)
    say(f"0. lag: RMSE per lag {{{', '.join(f'{k}: {v:.3f}' for k, v in lag_rmse.items())}}} -> {lag} min")

    summary = {"index": index_col, "lag_min": lag, "n_events": int(len(ev)), "B": B, "dry": dry}

    # 1. H1-H3
    lo, hi = common_range(ev)
    evc = ev[(ev.vbs_max >= lo) & (ev.vbs_max <= hi)]
    say(f"1. common range of max VBs (1 h): [{lo:.2f}, {hi:.2f}] mV/m; events {len(evc)} "
        f"{evc.cycle.value_counts().to_dict()}")
    summary["H"] = {}
    for cpl in COUPLINGS:
        P = F.prepare(evc, d, index_col, [cpl], lag, group_col="cycle")
        for dec in DECAYS:
            key = f"H_{cpl}_{dec}"
            t = time.time()
            r = F.fit(P, dec)
            # The Consolini forms use the general optimizer (nonlinear in X): fewer replicates
            Bd = B if dec in ("burton", "obm") else max(100, B // 5)
            bs = boot_panel(P, dec, Bd, workers, r["theta"].to_numpy(), seed0=10_000)
            bs.to_parquet(out / f"{key}.parquet")
            a = f"alpha_{cpl}"
            res = {"point": F.readable(r["theta"]).round(4).to_dict(), "rmse": r["rmse"]}
            for c in ["SC24", "SC25"]:
                res[f"alpha_{c}/SC23"] = decide(bs[f"{a}@{c}"] / bs[f"{a}@SC23"])
                tcol = "tau_h" if dec == "burton" else "tau0_h"
                res[f"tau_{c}/SC23"] = decide(bs[f"{tcol}@{c}"] / bs[f"{tcol}@SC23"])
            summary["H"][key] = res
            res["B"] = Bd
            say(f"   {key}: α24/23 {res['alpha_SC24/SC23']} | α25/23 {res['alpha_SC25/SC23']} | "
                f"τ24/23 {res['tau_SC24/SC23']} | RMSE {r['rmse']:.2f} | B={Bd} | {time.time()-t:.0f} s")

    # 1b. H-mec: physical moderators (Burton)
    summary["Hmec"] = {}
    for cpl in COUPLINGS:
        key = f"Hmec_{cpl}"
        P = F.prepare(evc, d, index_col, [cpl], lag, group_col="cycle", mod_cols=MOD_COLS)
        t = time.time()
        r = F.fit(P, "burton")
        bs = boot_panel(P, "burton", B, workers, r["theta"].to_numpy(), seed0=15_000)
        bs.to_parquet(out / f"{key}.parquet")
        a = f"alpha_{cpl}"
        res = {"point": F.readable(r["theta"]).round(4).to_dict(), "rmse": r["rmse"], "n": int(len(P.n))}
        for c in ["SC24", "SC25"]:
            res[f"alpha_{c}/SC23"] = decide(bs[f"{a}@{c}"] / bs[f"{a}@SC23"])
        for m in MOD_COLS:
            q = np.percentile(bs[f"gmod_{m}"], [2.5, 50, 97.5])
            res[f"c_{m}"] = [round(float(x), 4) for x in q]
        summary["Hmec"][key] = res
        say(f"   {key}: α24/23 {res['alpha_SC24/SC23']} | α25/23 {res['alpha_SC25/SC23']} | "
            f"γ {[res[f'c_{m}'] for m in MOD_COLS]} | {time.time()-t:.0f} s")

    # 2. R2 (driver)
    evd = ev[ev.driver_final.isin(DRIVERS)]
    say(f"2. events per driver: {evd.driver_final.value_counts().to_dict()}")
    summary["R2"] = {}
    for cpl in COUPLINGS:
        for dec in ["burton", "obm"]:
            key = f"R2_{cpl}_{dec}"
            P = F.prepare(evd, d, index_col, [cpl], lag, group_col="driver_final")
            t = time.time()
            r = F.fit(P, dec)
            bs = boot_panel(P, dec, B, workers, r["theta"].to_numpy(), seed0=20_000)
            bs.to_parquet(out / f"{key}.parquet")
            tcol = "tau_h" if dec == "burton" else "tau0_h"
            res = {"point": F.readable(r["theta"]).round(4).to_dict(),
                   "tau_sir/icme": decide(bs[f"{tcol}@sir_hss"] / bs[f"{tcol}@icme"]),
                   "tau_sheath/icme": decide(bs[f"{tcol}@sheath"] / bs[f"{tcol}@icme"])}
            summary["R2"][key] = res
            say(f"   {key}: τ sir/icme {res['tau_sir/icme']} | τ sheath/icme {res['tau_sheath/icme']} | {time.time()-t:.0f} s")

    # 3. R3 (decay form), all events, single group
    t = time.time()
    panels = {}
    for cpl in COUPLINGS:
        P = F.prepare(ev, d, index_col, [cpl], lag)
        for dec in DECAYS:
            panels[(cpl, dec)] = (P, dec)
    vals = run_oos(panels, workers)
    summary["R3"] = {cpl: {dec: vals[(cpl, dec)] for dec in DECAYS} for cpl in COUPLINGS}
    for cpl in COUPLINGS:
        say(f"3. R3 {cpl}: out-of-event RMSE {{{', '.join(f'{k}: {v:.3f}' for k, v in summary['R3'][cpl].items())}}}")
    say(f"   R3: {time.time()-t:.0f} s")

    # 4. R1 (Alfvenic term) on SIR/HSS recoveries: window starting at the index minimum
    evs = ev[ev.driver_final == "sir_hss"].copy()
    tmin = [d.loc[a:b, index_col].idxmin() for a, b in zip(evs.w_start, evs.w_end)]
    evs["t_min"] = tmin
    evs = evs[(evs.w_end - evs.t_min) >= pd.Timedelta("6h")]
    summary["R1"] = {}
    panels = {}
    for cpl in COUPLINGS:
        for extra in [[], ["QA"], ["VBs_sub"], ["QA", "VBs_sub"]]:
            P = F.prepare(evs, d, index_col, [cpl] + extra, lag, start_col="t_min")
            panels["+".join([cpl] + extra)] = (P, "burton")
    vals = run_oos(panels, workers)
    for cpl in COUPLINGS:
        res = {k: v for k, v in vals.items() if k.split("+")[0] == cpl}
        base = res[cpl]
        res["gain_QA_%"] = 100 * (1 - res[f"{cpl}+QA"] / base)
        res["gain_VBs_sub_%"] = 100 * (1 - res[f"{cpl}+VBs_sub"] / base)
        summary["R1"][cpl] = res
        say(f"4. R1 {cpl} ({len(evs)} SIR/HSS recoveries): QA gain {res['gain_QA_%']:.2f}% | "
            f"VBs_sub gain {res['gain_VBs_sub_%']:.2f}%")

    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    say(f"done: {out / 'summary.json'}")


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a[0], int(a[1]), int(a[2]), dry="--dry" in sys.argv, quick="--quick" in sys.argv)
