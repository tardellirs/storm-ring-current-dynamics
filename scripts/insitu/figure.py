"""Figure S3: ion energy at L = 3-6 and solar activity.

(a,b) superposed epoch of the ion energy anomaly (nT-eq, against same-month quiet days) at L = 3-6 for events with
>= 48 h after forcing, lowest vs highest F10.7 tercile, Van Allen Probes and Arase; (c) contrasts (F3 - F1, 95%
event-block bootstrap CIs) combined over missions. Source: results/insitu/<tag>/sea.parquet and contrasts.json.

Usage: uv run python scripts/insitu/figure.py [TAG=main]  ->  figs/figS3_insitu.{png,pdf}
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIGS = ROOT / "figs"
sys.path.insert(0, str(ROOT / "src"))
from rc.data import RESULTS  # noqa: E402
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
FLO, FHI = "#8a8a8a", "#191919"  # low / high F10.7 (as in figures.py)
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def main(tag="main"):
    d = RESULTS / "insitu" / tag
    S = pd.read_parquet(d / "sea.parquet")
    C = json.loads((d / "contrasts.json").read_text())["contrasts"]
    fig = plt.figure(figsize=(7.2, 4.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1])
    ax = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
    for a, msn in zip(ax[:2], ("RBSP", "Arase")):
        for fq, col, lab in (("F1", FLO, "lowest F10.7 tercile"), ("F3", FHI, "highest F10.7 tercile")):
            g = S[(S.msn == msn) & (S.fq == fq) & S.late].sort_values("bin")
            g = g[g.n >= 10]
            a.fill_between(g.bin, g.a_ion_mean - 1.96 * g.a_ion_sem, g.a_ion_mean + 1.96 * g.a_ion_sem, color=col, alpha=0.18, lw=0)
            a.plot(g.bin, g.a_ion_mean, color=col, lw=1.6, label=lab)
            a.plot(g.bin, g.a_O_mean, color=col, lw=1.0, ls=(0, (3, 2)))
        a.plot([], [], color=INK2, lw=1.0, ls=(0, (3, 2)), label="O$^+$ only")
        a.axhline(0, color=INK2, lw=0.8)
        a.axvline(0, color=GRID, lw=0.8)
        a.set_xlim(-24, 72)
        a.grid(color=GRID, lw=0.5)
        a.set_title(msn, fontsize=8, color=INK)
        a.set_xlabel("hours from end of forcing")
    ax[0].set_ylabel("ion energy anomaly, L = 3–6 (nT-eq)")
    ax[1].legend(frameon=False, fontsize=6.5, loc="lower right")
    cc = C["combined"]
    items = [("Ion energy, pre-event level", "K4_Epre_ion"), ("Late increment, all ions", "K3_dElate_ion"),
             ("Late increment, O$^+$ only", "K3_dElate_O"), ("Late increment, matched pre-event level", "K5match_dElate_ion"),
             ("Index late increment (SMR)", "IDX_late_SMR")]
    y = np.arange(len(items))[::-1]
    for yi, (lab, k) in zip(y, items):
        if k not in cc:
            continue
        c = cc[k]
        ax[2].plot(c["ci95"], [yi, yi], color=INK, lw=1.2)
        ax[2].plot(c["est"], yi, "o", color=INK, ms=3.5)
    ax[2].axvline(0, color=INK2, lw=0.8)
    ax[2].set_yticks(y, [i[0] for i in items], fontsize=6.5)
    ax[2].set_xlabel("highest − lowest F10.7 tercile (nT-eq; nT)")
    ax[2].grid(axis="x", color=GRID, lw=0.5)
    fig.tight_layout()
    FIGS.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"figS3_insitu.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main(*sys.argv[1:2])
