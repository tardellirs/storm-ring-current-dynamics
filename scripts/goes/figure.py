"""Figure S4: northward field at geosynchronous orbit and solar activity.

(a-d) superposed epoch of the GOES Hp disturbance (quiet-day reference, minus the pre-event level) in four
6-h MLT sectors, lowest vs highest F10.7 tercile (mean over events, 95% band), with SMR in the same hours
(dashed); (e) F3 - F1 contrasts with 95% event-bootstrap CIs: night side, sectors, windows, variants and SMR.
Source: results/goes/epoch_summary.csv and summary.json.

Usage: uv run python scripts/goes/figure.py  ->  figs/figS4_goes.{png,pdf}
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
sys.path.insert(0, str(ROOT / "src"))
from rc.data import RESULTS  # noqa: E402

FIGS, RES = ROOT / "figs", RESULTS / "goes"
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
FLO, FHI = "#8a8a8a", "#191919"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
SECN = {"DU": "dusk (15–21 MLT)", "NI": "midnight (21–03 MLT)", "DA": "dawn (03–09 MLT)", "NO": "noon (09–15 MLT)"}


def main():
    A = pd.read_csv(RES / "epoch_summary.csv")
    R = json.loads((RES / "summary.json").read_text())
    fig = plt.figure(figsize=(7.2, 6.6))
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 1.25])
    axs = [fig.add_subplot(gs[i // 2, (i % 2) * 2:(i % 2) * 2 + 2]) for i in range(4)]
    for a, sec in zip(axs, ("DU", "NI", "DA", "NO")):
        for fq, col, lab in (("F1", FLO, "lowest F10.7 tercile"), ("F3", FHI, "highest F10.7 tercile")):
            g = A[(A.fq == fq) & (A.sec == sec) & (A.n >= 20)].sort_values("h")
            x = g.h + 0.5
            a.fill_between(x, g.v - 1.96 * g.v_se, g.v + 1.96 * g.v_se, color=col, alpha=0.18, lw=0)
            a.plot(x, g.v, color=col, lw=1.5, label=f"GOES, {lab}")
            a.plot(x, g.smr, color=col, lw=0.9, ls=(0, (3, 2)))
        a.axhline(0, color=INK2, lw=0.8)
        a.axvspan(10, 48, color="#f2f2f2", lw=0, zorder=0)
        a.set_xlim(-12, 72)
        a.grid(color=GRID, lw=0.5)
        a.set_title(SECN[sec], fontsize=8, color=INK)
    for a in axs[2:]:
        a.set_xlabel("hours from end of forcing")
    for a in axs[::2]:
        a.set_ylabel("relative to pre-event (nT)")
    axs[2].plot([], [], color=INK2, lw=0.9, ls=(0, (3, 2)), label="SMR, same hours")
    axs[2].legend(frameon=False, fontsize=6, loc="upper left")
    ax = fig.add_subplot(gs[2, :])
    V, S = R["variants"], R["smr_relation"]
    items = [("night side 18–06 MLT, 10–48 h (weighted)", R["primary"]),
             ("dusk 15–21", V["q_y_DU_10_48"]), ("midnight 21–03", V["q_y_NI_10_48"]),
             ("dawn 03–09", V["q_y_DA_10_48"]), ("noon 09–15", V["q_y_NO_10_48"]),
             ("18–06, 10–24 h", V["q_y_ND_10_24"]), ("18–06, 24–48 h", V["q_y_ND_24_48"]),
             ("18–06, late increment (24–48 minus 10–24 h)", V["rise_ND"]),
             ("noon 09–15, late increment", V["rise_NO"]),
             ("18–06, previous-day baseline", V["p_y_ND_10_48"]),
             ("18–06, untruncated window", V["untruncated_ND"]),
             ("18–06, matched pre-event, forcing", V["match_geo_pre_smr_base_forcing"]),
             ("18–06, regression on forcing + pressure", V["primary_ols_forcing_pressure"]),
             ("SMR, same samples (18–06)", S["smr_same_samples_ND_10_48"]),
             ("SMR, late increment, same events (18–06)", S["smr_rise_ND"]),
             ("GOES 18–06 minus SMR-predicted", S["geo_resid_after_smr"])]
    y = np.arange(len(items))[::-1]
    for yi, (lab, c) in zip(y, items):
        if "est" not in c:
            continue
        col = "#257de0" if lab.startswith(("SMR", "GOES 18–06 minus")) else INK
        ax.plot(c["ci"], [yi, yi], color=col, lw=1.2)
        ax.plot(c["est"], yi, "o", color=col, ms=3.5)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(y, [i[0] for i in items], fontsize=6.3)
    ax.set_xlabel("highest − lowest F10.7 tercile (nT)")
    ax.grid(axis="x", color=GRID, lw=0.5)
    fig.tight_layout()
    FIGS.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"figS4_goes.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
