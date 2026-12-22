"""Panels on disk, event bootstrap, decision rule and out-of-event RMSE."""

import json
import tempfile
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from rc import estimator as F

COUPLINGS = ["VBs", "EKL", "dPhi", "dPhiP"]

DECAYS = ["burton", "obm", "cons_abs", "cons_norm"]

CYCLES = ["SC23", "SC24", "SC25"]

DRIVERS = ["icme", "sheath", "sir_hss"]

LAGS = [0, 10, 20, 30]

MODS = ["MA", "beta", "P"]

MOD_COLS = ["mod_MA", "mod_logbeta", "mod_P"]

_P = {}  # worker-process panel, read from memory-mapped .npy files (spawn start method; fork hangs on macOS)

def save_panel(P, folder):
    folder = Path(folder)
    for k in ("Q", "VB", "S", "Y", "M", "n", "g", "events", "Z"):
        np.save(folder / f"{k}.npy", getattr(P, k))
    (folder / "meta.json").write_text(json.dumps({"groups": P.groups, "inj": P.inj, "mods": P.mods}))

def load_panel(folder):
    folder = str(folder)
    if folder not in _P:
        f = Path(folder)
        meta = json.loads((f / "meta.json").read_text())
        arr = {k: np.load(f / f"{k}.npy", mmap_mode="r", allow_pickle=True)
               for k in ("Q", "VB", "S", "Y", "M", "n", "g", "events", "Z")}
        _P[folder] = F.Panel(groups=meta["groups"], inj=meta["inj"], mods=meta.get("mods", []), **arr)
    return _P[folder]

def _init_worker(folder):
    _P["panel"] = load_panel(folder)

def _oos_task(args):
    folder, decay = args
    return oos_rmse(load_panel(folder), decay)

def run_oos(panels: dict, workers: int) -> dict:
    """panels: key -> (Panel, decay). Runs oos_rmse for each one in parallel."""
    with tempfile.TemporaryDirectory() as tmp:
        tasks, keys = [], []
        for i, (k, (P, dec)) in enumerate(panels.items()):
            f = Path(tmp) / f"p{i}"
            f.mkdir()
            save_panel(P, f)
            tasks.append((str(f), dec)); keys.append(k)
        with get_context("spawn").Pool(min(workers, len(tasks))) as pool:
            vals = pool.map(_oos_task, tasks, chunksize=1)
    return dict(zip(keys, vals))

def _boot_one(args):
    decay, seed, x0 = args
    P = _P["panel"]
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.choice(np.where(P.g == k)[0], (P.g == k).sum())
                          for k in range(len(P.groups))])
    r = F.fit(F.subset(P, idx), decay, x0=x0, light=True)
    return F.readable(r["theta"]).to_dict()

def boot_panel(P, decay, B, workers, x0, seed0):
    """Event bootstrap stratified by group, B replicates, from the point estimate x0."""
    args = [(decay, seed0 + b, x0) for b in range(B)]
    with tempfile.TemporaryDirectory() as tmp:
        save_panel(P, tmp)
        with get_context("spawn").Pool(workers, initializer=_init_worker, initargs=(tmp,)) as pool:
            rows = pool.map(_boot_one, args, chunksize=max(1, B // (workers * 4)))
    return pd.DataFrame(rows)

def common_range(ev, col="vbs_max", groups=CYCLES, q=(0.025, 0.975)):
    lo = max(ev.loc[ev.cycle == c, col].quantile(q[0]) for c in groups)
    hi = min(ev.loc[ev.cycle == c, col].quantile(q[1]) for c in groups)
    return lo, hi

def oos_rmse(P, decay, k=5):
    """Out-of-event RMSE: theta is fitted on the training events; on the test events only u_e is estimated."""
    errs = []
    for tr, te in GroupKFold(k).split(np.zeros(len(P.n)), groups=np.arange(len(P.n))):
        r = F.fit(F.subset(P, tr), decay)
        Pt = F.subset(P, te)
        prm = F.unpack(r["theta"].to_numpy(), list(r["theta"].index), Pt.groups, Pt.g)
        u = F.solve_u(Pt, prm, decay)
        Ys, _ = F.simulate(Pt, prm, decay, u)
        errs.append(((Pt.Y - Ys)[Pt.M]) ** 2)
    return float(np.sqrt(np.concatenate(errs).mean()))

def decide(ratio_draws):
    lo, hi = np.percentile(ratio_draws, [2.5, 97.5])
    if 0.9 <= lo and hi <= 1.1:
        verdict = "equal (H1)"
    elif hi < 1:
        verdict = "lower (H2)"
    elif lo > 1:
        verdict = "higher (H3)"
    else:
        verdict = "inconclusive"
    return dict(med=float(np.median(ratio_draws)), lo=float(lo), hi=float(hi), verdict=verdict)


def one_group(P):
    return replace(P, g=np.zeros_like(P.g), groups=["all"])

def chan(P, js):
    return replace(P, Q=np.ascontiguousarray(P.Q[js]), inj=[P.inj[j] for j in js])
