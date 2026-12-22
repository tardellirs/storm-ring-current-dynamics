"""Figure 6: single magnetometer stations (figs/fig6_stations.png and .pdf).

Sources: results/stations/stations.json (late level and latitude; B = 1000), fit_window_all.json and
bands_*.json (fit windows and sunlit/dark bands; B = 500).
(a) late rise, high minus low activity (10-48 h after the end of forcing minus pre-event; N/cos mlat; events
    free of forcing for 48 h): all stations, latitude band, hemisphere season and baseline
(b) recovery-time ratio low/high of the rebuilt night-side (00 + 06 MLT) and dayside (12 + 18 MLT) indices by
    latitude
(c) SMR, rebuilt, night-side and dayside indices over the full window and over the forcing plus the first 10 h
(d) dark (solar zenith angle >= 96 deg) and sunlit (< 90 deg) stations in the same magnetic local time band
Usage: uv run python scripts/stations/figure.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RS = ROOT / "results" / "stations"
R = json.loads((RS / "stations.json").read_text())
J = lambda name: json.loads((RS / f"{name}.json").read_text())  # noqa: E731
INK, MUTED, GRID = "#1f2328", "#59636e", "#d8dee4"
C1, C2, C_REF = "#2f6fbd", "#c2571a", "#59636e"   


def est_ci(r):
    if "F3_F1" in r:
        return r["F3_F1"], r["ci"]
    return r["tau_ratio"], r.get("ci", r.get("tau_ratio_ci"))


def style(ax, title, ylabel, ref, labels):
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=8, rotation=30, ha="right")
    ax.axhline(ref, color=MUTED, lw=0.8, ls="--")
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.set_ylabel(ylabel, fontsize=8.5, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.6); ax.tick_params(labelsize=8, colors=INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def point(ax, x, r, col, mk="o"):
    e, c = est_ci(r)
    ax.errorbar(x, e, yerr=[[e - c[0]], [c[1] - e]], fmt=mk, color=col, ms=6, capsize=3, lw=1.4,
                mec="white", mew=0.8)


def single(ax, items, title, ylabel, ref):
    for i, (lab, r, col) in enumerate(items):
        point(ax, i, r, col)
    style(ax, title, ylabel, ref, [x[0] for x in items])


def paired(ax, rows, title, ylabel, ref, names):
    for i, (lab, r1, r2) in enumerate(rows):
        if r1:
            point(ax, i - 0.13, r1, C1, "o")
        if r2:
            point(ax, i + 0.13, r2, C2, "s")
    style(ax, title, ylabel, ref, [x[0] for x in rows])
    h = [plt.Line2D([], [], color=C1, marker="o", ls="", ms=6), plt.Line2D([], [], color=C2, marker="s", ls="", ms=6)]
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.12)
    ax.legend(h, names, fontsize=7.5, frameon=False, loc="upper center", ncol=2)


def groups(ax, spans):
    """Group labels under the tick labels: spans = [(first index, last index, text)]."""
    for i0, i1, txt in spans:
        ax.annotate(txt, xy=((i0 + i1) / 2, 0), xycoords=("data", "axes fraction"), xytext=(0, -30),
                    textcoords="offset points", ha="center", va="top", fontsize=8, color=MUTED)


def main():
    L = R["late_clean48"]["def"]; Bl = R["late_clean48"]["baseline_same_stations"]["ALLST"]
    fig, axs = plt.subplots(2, 2, figsize=(10, 7.2))
    items = [("SMR", L["SMR_official"], C_REF), ("all\nstations", L["ALLST"], C1),
             ("< 10°\n(dip)", L["EQ"], C1), ("10–30°", L["LOW"], C1), ("30–55°", L["MID"], C1),
             ("summer", L["seas_sum"], C1), ("winter", L["seas_win"], C1),
             ("default", Bl["def"], C1), ("yearly", Bl["yrq"], C1)]
    single(axs[0, 0], items, "(a) Late rise, high minus low activity", "nT, high − low activity", 0)
    axs[0, 0].set_xticklabels([x[0] for x in items], rotation=0, ha="center", fontsize=8)
    for x in (1.5, 4.5, 6.5):
        axs[0, 0].axvline(x, color=GRID, lw=0.8)
    groups(axs[0, 0], [(2, 4, "latitude"), (5, 6, "hemisphere"), (7, 8, "baseline (10 st.)")])

    T = R["tau"]; nl, dl = T["night_latitude_common"], T["day_latitude_common"]
    rows = [("< 10° (dip)", nl["EQ_N"], dl["EQ_D"]), ("10–30°", nl["LOW_N"], dl["LOW_D"]), ("30–55°", nl["MID_N"], dl["MID_D"])]
    paired(axs[0, 1], rows, "(b) Recovery-time ratio by latitude", "τ ratio, low / high activity", 1,
           ["night side (00 + 06 MLT)", "dayside (12 + 18 MLT)"])
    axs[0, 1].set_xticklabels([x[0] for x in rows], rotation=0, ha="center", fontsize=8)

    F = J("fit_window_all"); b, t = F["base"], F["trunc10"]
    rows = [("SMR", b["SMR_official"], t["SMR_official"]), ("rebuilt", b["ALL50"], t["ALL50"]),
            ("night side", b["NIGHT"], t["NIGHT"]), ("dayside", b["DAY"], t["DAY"])]
    paired(axs[1, 0], rows, "(c) Full window and first 10 h after forcing", "τ ratio, low / high activity", 1,
           ["full window", "forcing + first 10 h"])
    axs[1, 0].set_xticklabels([x[0] for x in rows], rotation=0, ha="center", fontsize=8)

    def sd(name, a, k):
        x = J(name)["base"]; return x[f"{a}_{k}"] if f"{a}_{k}" in x else None
    rows = [("15–21", sd("bands_dusk", "DUSK", "DARK"), sd("bands_dusk", "DUSK", "SUN")),
            ("16–19", sd("bands_d1619", "D1619", "DARK"), sd("bands_d1619", "D1619", "SUN")),
            ("17–20", sd("bands_d1720", "D1720", "DARK"), sd("bands_d1720", "D1720", "SUN")),
            ("18–21", sd("bands_d1821", "D1821", "DARK"), sd("bands_d1821", "D1821", "SUN")),
            ("03–09", sd("bands_dawn", "DAWN", "DARK"), sd("bands_dawn", "DAWN", "SUN")),
            ("05–08", sd("bands_m0508", "M0508", "DARK"), sd("bands_m0508", "M0508", "SUN"))]
    paired(axs[1, 1], rows, "(d) Dark and sunlit stations at the same local time", "τ ratio, low / high activity", 1,
           ["dark", "sunlit"])
    axs[1, 1].set_xticklabels([x[0] for x in rows], rotation=0, ha="center", fontsize=8)
    axs[1, 1].axvline(3.5, color=GRID, lw=0.8)
    groups(axs[1, 1], [(0, 3, "dusk (MLT)"), (4, 5, "dawn (MLT)")])
    fig.tight_layout()
    for ext in ("png", "pdf"):
        out = ROOT / "figs" / f"fig6_stations.{ext}"
        fig.savefig(out, dpi=160)
        print("wrote", out)


if __name__ == "__main__":
    main()
