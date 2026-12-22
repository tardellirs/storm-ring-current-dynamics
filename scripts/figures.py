"""Paper figures from results/ (PNG and PDF in figs/).

fig1_overview   Figure 1: forcing episodes per year, event minima, F10.7 and event dates
fig2_activity   Figure 2: tau, alpha and gain alpha*tau by F10.7 quintile, three indices
fig3_epoch      Figure 3: model-free recovery of forcing-matched events, low vs high F10.7
fig4_controls   Figure 4: lowest/highest F10.7 tercile across samples, strata and indices
fig5_mechanism  Figure 5: what the activity dependence follows: averaging scale and local time;
                also Figure S2 (figS2_electrojets): electrojet and PCN per unit driving at equal driving
fig_epoch_model Figure S1 (figS1_epoch_model): all events aligned at the end of forcing, observed and model
fig_cycles      Figure S5 (figS5_cycles): cycles and activity; injection efficiency by forcing
fig_selection   Figure S6 (figS6_selection): selection on outcome on synthetic indices with equal cycles

Usage: uv run python scripts/figures.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIGS = ROOT / "results", ROOT / "figs"
IDX = {"SMR": "#257de0", "SYM_H": "#f47230", "Dst": "#00b894"}   # palette slots 1-3
LABEL = {"SMR": "SMR", "SYM_H": "SYM-H", "Dst": "Dst"}
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
DEC = {"burton": "Burton", "obm": "OBM", "cons_abs": "Consolini abs.", "cons_norm": "Consolini norm."}
CPL = {"VBs": "VBs", "EKL": "E$_{KL}$", "dPhi": "dΦ/dt", "dPhiP": "dΦ/dt·P$^{1/2}$"}

plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "DejaVu Sans"})


def save(fig, name):
    FIGS.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"{name}.{ext}", dpi=300, bbox_inches="tight",
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)


def band(ax):
    ax.axvline(1.0, color=INK2, lw=0.8, zorder=1)


def forest(ax, rows, get, title, idxs, xlim):
    """rows: list of labels; get(idx, row) -> dict(med, lo, hi) or None."""
    n, k = len(rows), len(idxs)
    off = np.linspace(0.22, -0.22, k) if k > 1 else [0]
    band(ax)
    for j, ix in enumerate(idxs):
        for i, r in enumerate(rows):
            v = get(ix, r)
            if v is None:
                continue
            y = n - 1 - i + off[j]
            ax.plot([v["lo"], v["hi"]], [y, y], color=IDX[ix], lw=2, solid_capstyle="round", zorder=3)
            ax.plot(v["med"], y, "o", ms=4.5, color=IDX[ix], mec="white", mew=1.0, zorder=4)
    ax.set_yticks(range(n)); ax.set_yticklabels(rows[::-1])
    ax.set_xlim(*xlim); ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.grid(axis="x", color=GRID, lw=0.5); ax.tick_params(axis="y", length=0)


def legend(fig, idxs, y=1.02):
    h = [plt.Line2D([], [], color=IDX[i], marker="o", lw=2, ms=4.5, mec="white") for i in idxs]
    fig.legend(h, [LABEL[i] for i in idxs], loc="upper center", ncol=len(idxs), frameon=False,
               bbox_to_anchor=(0.5, y))


def fig_selection():
    """Outcome-based selection: synthetic alpha24/23 (equal cycles) under a cut on the absolute minimum,
    with and without per-event heterogeneity (extended_tests.py selection_null, SMR), against the observed values (ashna.json)."""
    f, jf = RES / "selection" / "selection_null_SMR.parquet", RES / "selection" / "ashna.json"
    if not f.exists() or not jf.exists():
        return
    df = pd.read_parquet(f)
    A = json.loads(jf.read_text())
    rows = [("hom", "all", "One α, no cut"),
            ("hom", "match85", "One α, cut −85 nT"),
            ("het_a", "cut50", "Event-to-event α, cut −50 nT"),
            ("het_a", "match85", "Event-to-event α, cut −85 nT"),
            ("het_at", "match85", "Event-to-event α and τ, cut −85 nT")]
    idxs = [ix for ix in ("SMR", "SYM_H") if ix in A]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    for k, (dec, ttl) in enumerate([("burton", "(a) Burton decay"), ("obm", "(b) O'Brien–McPherron-type decay")]):
        ax = axs[k]
        band(ax)
        ny = len(rows) + 1
        for i, (sc, cut, _) in enumerate(rows):
            y = ny - 1 - i
            v = df.loc[df.scen == sc, f"{cut}_{dec}"].dropna().to_numpy()
            lo, med, hi = np.percentile(v, [2.5, 50, 97.5])
            ax.plot(v, y + np.random.default_rng(10 * i + k).uniform(-0.17, 0.17, len(v)), "o", ms=2.2,
                    color=INK2, alpha=0.35, mec="none", zorder=2)
            ax.plot([lo, hi], [y, y], color=INK, lw=1.2, zorder=3)
            ax.plot(med, y, "D", ms=5, color=INK, mec="white", mew=1, zorder=4)
        off = np.linspace(0.12, -0.12, len(idxs))
        for j, ix in enumerate(idxs):
            a = A[ix][f"fit_cut85_{dec}"]["alpha"]
            ax.plot([a["lo"], a["hi"]], [off[j]] * 2, color=IDX[ix], lw=2, solid_capstyle="round", zorder=3)
            ax.plot(a["med"], off[j], "o", ms=4.5, color=IDX[ix], mec="white", mew=1, zorder=4)
        ax.axhline(0.5, color=GRID, lw=0.8)
        ax.set_title(ttl, fontsize=8, color=INK, loc="left")
        ax.set_xlim(0.75, 1.92); ax.grid(axis="x", color=GRID, lw=0.5); ax.tick_params(axis="y", length=0)
    axs[0].set_yticks(range(len(rows) + 1))
    axs[0].set_yticklabels(["Observed, cut −85 nT"] + [r[2] for r in rows][::-1])
    h = [plt.Line2D([], [], color=INK2, marker="o", ls="", ms=3, alpha=0.6),
         plt.Line2D([], [], color=INK, marker="D", lw=1.2, ms=5, mec="white")] + \
        [plt.Line2D([], [], color=IDX[ix], marker="o", lw=2, ms=4.5, mec="white") for ix in idxs]
    fig.legend(h, ["synthetic realization (true ratio = 1)", "median and 95% range"] +
               [f"observed, {LABEL[ix]} (95% CI)" for ix in idxs],
               frameon=False, fontsize=7, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.supxlabel("α$_{SC24}$/α$_{SC23}$", fontsize=8, color=INK)
    fig.tight_layout()
    save(fig, "figS6_selection")


CYC3 = {"SC23": "#6a4ce2", "SC24": "#008a17", "SC25": "#ee7fac"}


FLO, FHI = "#8a8a8a", "#191919"   # low / high F10.7


def _j(name):
    for d in ("solar_activity", "cycle_comparison", "moderators", "decay_form", "mechanism"):
        f = RES / d / f"{name}.json"
        if f.exists():
            return json.loads(f.read_text())
    raise FileNotFoundError(name)


def _events_smr():
    return pd.read_parquet(RES / "overview" / "events_SMR.parquet")


def _f107():
    return pd.read_parquet(RES / "overview" / "f107.parquet")["F107"]


def fig1_overview():
    """Figure 1: (a) forcing episodes per year by cycle; (b) distribution of the SMR minimum
    relative to the pre-event level; (c) F10.7 with the tercile edges and the event dates."""
    ev = _events_smr()
    span = {"SC23": ("1996-08-01", "2008-12-01"), "SC24": ("2008-12-01", "2019-12-01"),
            "SC25": ("2019-12-01", str(ev.f_start.max().normalize().date()))}
    edges = _j("f107_bins_SMR")["c81_q3"]["edges"]
    fig = plt.figure(figsize=(7.2, 4.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 0.85], hspace=0.55, wspace=0.32)
    ax, bx, cx = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
    g = np.linspace(1, 10, 181)
    for c, (a, b) in span.items():
        s = ev[ev.cycle == c]
        yrs = (pd.Timestamp(b) - pd.Timestamp(a)) / pd.Timedelta("365.25D")
        r = np.array([(s.vbs_max >= x).sum() / yrs for x in g])
        ax.plot(g, r, color=CYC3[c], lw=1.8)
        ax.plot([], [], color=CYC3[c], lw=1.8, label=c)
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    ax.set_yscale("log"); ax.set_xlim(1, 10); ax.set_xlabel("peak VBs (mV/m)")
    ax.set_ylabel("episodes per year above threshold"); ax.grid(color=GRID, lw=0.5)
    ax.set_title("(a) Forcing episodes", fontsize=9, loc="left", color=INK)
    bins = np.arange(-200, 21, 10)
    for c in CYC3:
        s = ev[ev.cycle == c]
        d = (s.smr_min - s.smr_base).clip(lower=-199.9)
        h, _ = np.histogram(d, bins)
        ax_y = h / len(s)
        bx.step(bins[:-1], ax_y, where="post", color=CYC3[c], lw=1.6, label=f"{c} (n = {len(s):,})")
    bx.set_yscale("log"); bx.set_xlabel("SMR minimum − pre-event level (nT)"); bx.set_ylabel("fraction of events")
    bx.set_xlim(-200, 20); bx.grid(color=GRID, lw=0.5); bx.legend(frameon=False, fontsize=7, loc="upper left")
    bx.set_title("(b) Event minima", fontsize=9, loc="left", color=INK)
    f = _f107()["1996-01-01":ev.f_start.max()]
    cx.axhspan(0, edges[0], color="#f2f2f2", lw=0, zorder=0)
    cx.axhspan(edges[1], 300, color="#e0e0e0", lw=0, zorder=0)
    cx.plot(f.index, f.values, color=INK, lw=1.0, zorder=3)
    for c, (a, b) in span.items():
        cx.axvline(pd.Timestamp(a), color=INK2, lw=0.6, ls=":")
        cx.text(pd.Timestamp(a) + pd.Timedelta("120D"), 262, c, color=INK, fontsize=7)
    fe = _f107().reindex(ev.f_start.dt.normalize()).to_numpy()
    cx.scatter(ev.f_start, np.full(len(ev), 52), marker="|", s=14, lw=0.3,
               c=[CYC3[c] for c in ev.cycle], zorder=2)
    cx.text(pd.Timestamp("2026-09-01"), edges[0] / 2 + 32, "lowest\ntercile", fontsize=6.5, color=INK2, va="center")
    cx.text(pd.Timestamp("2026-09-01"), edges[1] + 40, "highest\ntercile", fontsize=6.5, color=INK2, va="center")
    cx.set_ylim(45, 280); cx.set_ylabel("F10.7, 81-day mean (sfu)")
    cx.set_xlim(pd.Timestamp("1996-01-01"), pd.Timestamp("2028-06-01"))
    cx.set_title("(c) Solar activity; ticks: event dates", fontsize=9, loc="left", color=INK)
    cx.grid(axis="y", color=GRID, lw=0.5)
    _ = fe
    save(fig, "fig1_overview")


def fig2_activity():
    """Figure 2: τ, α and gain α·τ by F10.7 quintile, three indices."""
    fb = {ix: _j(f"f107_bins_{ix}") for ix in IDX}
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
    plt.subplots_adjust(wspace=0.42)
    for j, ix in enumerate(IDX):
        q = fb[ix]["c81_q5"]
        gs_ = list(q["tau_h"])
        x = np.array([q["F_median"][g] for g in gs_]) * (1 + 0.012 * (j - 1))
        v = [q["tau_h"][g] for g in gs_]
        axs[0].vlines(x, [a["lo"] for a in v], [a["hi"] for a in v], color=IDX[ix], lw=2, zorder=3)
        axs[0].plot(x, [a["med"] for a in v], "-o", color=IDX[ix], lw=1, ms=4, mec="white", mew=1, zorder=4)
        for k, key in ((1, "alpha"), (2, "gain")):
            rr = [q["ratios"][f"{g}/F5"][key] for g in gs_[:-1]] + [{"med": 1, "lo": 1, "hi": 1}]
            axs[k].vlines(x, [a["lo"] for a in rr], [a["hi"] for a in rr], color=IDX[ix], lw=2, zorder=3)
            axs[k].plot(x, [a["med"] for a in rr], "-o", color=IDX[ix], lw=1, ms=4, mec="white", mew=1, zorder=4)
    axs[0].set_ylabel("τ (h)")
    axs[1].set_ylabel("|α| relative to highest quintile")
    axs[2].set_ylabel("gain α·τ relative to highest quintile")
    for k, t in enumerate(["(a) Recovery time τ", "(b) Injection efficiency", "(c) Gain α·τ"]):
        axs[k].set_title(t, fontsize=9, loc="left", color=INK)
        axs[k].set_xlabel("F10.7, 81-day mean (sfu)"); axs[k].grid(color=GRID, lw=0.5)
    for k in (1, 2):
        axs[k].axhline(1, color=INK2, lw=0.8)
    legend(fig, list(IDX), y=1.07)
    save(fig, "fig2_activity")


def fig3_epoch():
    """Figure 3: model-free recovery of forcing-matched isolated events, lowest vs highest F10.7 tercile,
    aligned at the SMR minimum (median over pairs, 95% bootstrap band)."""
    z = np.load(RES / "solar_activity" / "epoch_window_SMR.npz")
    t = z["t"]
    rng = np.random.default_rng(1)
    fig, ax = plt.subplots(1, 1, figsize=(3.6, 2.8))
    a1, a3 = z["win_min_F1"], z["win_min_F3"]
    n = a1.shape[0]
    sm = lambda y: pd.Series(y).rolling(5, center=True, min_periods=1).mean().to_numpy()  # noqa: E731
    for arr, col, lab in ((a1, FLO, "lowest F10.7 tercile"), (a3, FHI, "highest F10.7 tercile")):
        m = np.nanmedian(arr, 0)
        bs = np.array([np.nanmedian(arr[rng.integers(0, n, n)], 0) for _ in range(500)])
        lo, hi = np.nanpercentile(bs, [2.5, 97.5], 0)
        ok = np.isfinite(arr).sum(0) >= 30
        ax.fill_between(t[ok], sm(lo)[ok], sm(hi)[ok], color=col, alpha=0.18, lw=0)
        ax.plot(t[ok], sm(m)[ok], color=col, lw=1.8, label=lab)
    ax.axhline(0, color=INK2, lw=0.8); ax.set_xlim(-6, 24); ax.grid(color=GRID, lw=0.5)
    ax.axvline(10, color=INK2, lw=0.8, ls=":")
    ax.text(10.3, ax.get_ylim()[1] * 0.8, "10 h", fontsize=7, color=INK2, va="top")
    ax.set_xlabel("hours from SMR minimum"); ax.set_ylabel("SMR − pre-event level (nT)")
    ax.legend(frameon=False, fontsize=7, loc="lower right", title=f"medians, {n} matched pairs", title_fontsize=7)
    save(fig, "fig3_epoch")


def fig4_controls():
    """Figure 4: τ and gain, lowest / highest F10.7 tercile, across samples, strata, estimators."""
    fb = {ix: _j(f"f107_bins_{ix}") for ix in IDX}
    st, se, ph, pr = _j("f107_strata_SMR"), _j("local_time_sectors"), _j("cycle_phase_SMR"), _j("prior_activity")
    s50 = {ix: _j(f"storms_{ix}") for ix in ("SMR", "SYM_H")}
    s22, s22b, tr = _j("cycle22_SMR"), _j("cycle22_complete"), _j("rest_level_trend")
    rf = {ix: _j(f"exp_recovery_{ix}") for ix in IDX}
    r8 = {ix: _j(f"activity_controls_{ix}") for ix in ("SMR", "SYM_H")}

    def rr(key, grp="F1/F3"):
        return lambda ix, k: r8[ix][key][grp][k] if ix in r8 else None

    def r3(d):
        return {"lo": d[0], "med": d[1], "hi": d[2]}

    def smr(f):
        return lambda ix, k: f(k) if ix == "SMR" else None

    r10, r11 = _j("recovery_components_SMR"), _j("pre_event_level")
    rows = [
        ("all events", lambda ix, k: fb[ix]["c81_q3"]["ratios"]["F1/F3"][k]),
        ("within Cycle 23", lambda ix, k: fb[ix]["within_SC23"]["ratios"]["F1/F3"][k]),
        ("within Cycle 24", lambda ix, k: fb[ix]["within_SC24"]["ratios"]["F1/F3"][k]),
        ("within Cycle 25", rr("within_SC25")),
        ("ICME and sheath", smr(lambda k: st["driver"]["CME"][k])),
        ("SIR/HSS", smr(lambda k: st["driver"]["SIR"][k])),
        ("coupling E_KL", rr("coupling_EKL")),
        ("coupling Newell-P", rr("coupling_dPhiP")),
        ("quietest third, previous 7 days", rr("prior7d_quiet")),
        ("most active third, previous 7 days", rr("prior7d_active")),
        ("≥ 48 h without forcing before", lambda ix, k: pr[ix]["gap48"][k] if ix in pr else None),
        ("storms (≥ 50 nT below pre-event)", lambda ix, k: s50[ix]["obs50_post24"]["ratios"]["F1/F3"][k] if ix in s50 else None),
        ("night-side sectors (00 and 06 h)", smr(lambda k: r10["nightside_SMR00_06"]["F1/F3"][k])),
        ("level fixed at pre-event, 48-h slow relaxation", lambda ix, k: r11[f"{ix}_fixed_level_slow48h"]["F1/F3"][k] if f"{ix}_fixed_level_slow48h" in r11 else None),
    ]
    labs = [r[0] for r in rows]
    fn = dict(rows)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 4.0), sharey=True)
    plt.subplots_adjust(wspace=0.08)
    forest(axs[0], labs, lambda ix, r: fn[r](ix, "tau"), "(a) Recovery time τ", list(IDX), (0.35, 1.4))
    forest(axs[1], labs, lambda ix, r: fn[r](ix, "gain"), "(b) Gain α·τ", list(IDX), (0.35, 1.4))
    axs[0].set_xlabel("lowest / highest F10.7 tercile"); axs[1].set_xlabel("lowest / highest F10.7 tercile")
    legend(fig, list(IDX), y=1.03)
    save(fig, "fig4_controls")


def fig5_mechanism():
    """Figure 5: (a) out-of-event error by tercile of solar-activity and solar-wind/geomagnetic climate measures;
    (b) τ and α ratios by SMR local time sector. Figure S2: electrojets and PCN per unit driving, low/high F10.7."""
    m, m2, m3 = _j("climate_scale_SMR"), _j("electrojet_sectors"), _j("electrojet_matched")
    fig, axs = plt.subplots(1, 2, figsize=(5.4, 3.0), gridspec_kw={"width_ratios": [1.15, 0.8]})
    plt.subplots_adjust(wspace=0.45)
    # (a)
    ax = axs[0]
    rows = [("F1d", "F10.7, daily"), ("F27", "F10.7, 27 d"), ("F81c", "F10.7, 81 d"), ("F365", "F10.7, 365 d"),
            ("ISN81", "sunspot number, 81 d"), ("AP81", "ap, 81 d"), ("V81", "V, 81 d"), ("N81", "N, 81 d"),
            ("B81", "|B|, 81 d"), ("VBs81", "VBs, 81 d")]
    n = len(rows)
    ax.axvline(0, color=INK2, lw=0.8)
    for i, (k, l) in enumerate(rows):
        v = m["cv"][k]; y = n - 1 - i
        col = INK if i < 5 else INK2
        ax.plot(v["ci"], [y, y], color=col, lw=2, solid_capstyle="round")
        ax.plot(v["dSSE_pct"], y, "o" if i < 5 else "s", color=col, ms=4.5, mec="white", mew=1)
    ax.axhline(4.5, color=INK2, lw=0.5, ls=":")
    ax.set_yticks(range(n)); ax.set_yticklabels([r[1] for r in rows][::-1]); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("change in out-of-event\nsquared error (%; ← better)"); ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_title("(a) Parameters by tercile of", fontsize=9, loc="left", color=INK)
    # (b)
    ax = axs[1]
    ax.axhline(1, color=INK2, lw=0.8)
    secs = [("SMR00", "00"), ("SMR06", "06"), ("SMR12", "12"), ("SMR18", "18")]
    for j, (q, col, mk, lab) in enumerate((("tau", INK, "o", "τ"), ("alpha", INK2, "s", "|α|"))):
        for i, (k, _) in enumerate(secs):
            v = m2["sectors"][k][q]; x = i + (-0.13 if j == 0 else 0.13)
            ax.vlines(x, v["lo"], v["hi"], color=col, lw=2)
            ax.plot(x, v["med"], mk, color=col, ms=4.5, mec="white", mew=1, label=lab if i == 0 else None)
    ax.set_xticks(range(4)); ax.set_xticklabels([s[1] for s in secs]); ax.set_xlabel("SMR sector (MLT)")
    ax.set_xlim(-0.5, 3.5); ax.set_ylim(0.5, 1.5); ax.set_ylabel("lowest / highest F10.7 tercile")
    ax.legend(frameon=False, fontsize=7, loc="upper left", ncol=2, handletextpad=0.2, columnspacing=0.8)
    ax.set_title("(b) Local time", fontsize=9, loc="left", color=INK); ax.grid(axis="y", color=GRID, lw=0.5)
    save(fig, "fig5_mechanism")
    # SI figure: electrojets and polar cap index at equal driving
    fig, ax = plt.subplots(1, 1, figsize=(3.4, 3.0))
    m4, m5 = _j("electrojet_controls"), _j("polar_cap")
    def r3(r):
        return {"med": r[0], "lo": r[1], "hi": r[2]}
    ec = m4["electrojet_controlled"]
    pcn = lambda per: r3([1 + x for x in m5["pcn"][per]["all_controls"]["F1_rel"]])
    em = _j("activity_balance_SMR")["electrojet_mach"]
    rows = [("westward, SML", r3(em["SML"]), INK),
            ("westward, AL", r3(em["AL"]), INK),
            ("eastward, AU", r3(em["AU"]), INK2),
            ("  AU, May–Aug", r3(ec["AU"]["season_june"]["F1_factor"]), INK2),
            ("  AU, equinox", r3(ec["AU"]["season_equinox"]["F1_factor"]), INK2),
            ("  AU, Nov–Feb", r3(ec["AU"]["season_december"]["F1_factor"]), INK2),
            ("PCN, forcing", r3([1 + x for x in em["PCN_rel"]]), INK)]
    n = len(rows)
    band(ax)
    for i, (l, v, col) in enumerate(rows):
        y = n - 1 - i
        ax.plot([v["lo"], v["hi"]], [y, y], color=col, lw=2, solid_capstyle="round")
        ax.plot(v["med"], y, "o" if col == INK else "s", color=col, ms=4.5, mec="white", mew=1)
    ax.axhline(4.5, color=INK2, lw=0.5, ls=":"); ax.axhline(0.5, color=INK2, lw=0.5, ls=":")
    ax.set_yticks(range(n)); ax.set_yticklabels([r[0] for r in rows][::-1]); ax.tick_params(axis="y", length=0)
    ax.set_xlim(0.7, 1.35); ax.set_xlabel("lowest / highest F10.7 tercile")
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_title("At equal driving", fontsize=9, loc="left", color=INK)
    save(fig, "figS2_electrojets")


def fig_epoch_model():
    """Figure S1: all events aligned at the end of forcing, observed mean SMR and mean Burton-model prediction."""
    r = _j("recovery_components_SMR")
    lag = np.array(r["epoch_lags_h"])
    sm = lambda y: pd.Series(y).rolling(5, center=True, min_periods=1).mean().to_numpy()  # noqa: E731
    fig, ax = plt.subplots(1, 1, figsize=(3.6, 2.8))
    for g, col, lab in (("F1", FLO, "lowest F10.7 tercile"), ("F3", FHI, "highest F10.7 tercile")):
        c = r["epoch_curves"][g]
        ok = np.array(c["n"]) >= 300
        ax.plot(lag[ok], sm(np.array(c["obs"]))[ok], color=col, lw=1.8, label=lab)
        ax.plot(lag[ok], np.array(c["pred_tercile"])[ok], color=col, lw=1.2, ls=(0, (4, 2)))
    ax.plot([], [], color=INK2, lw=1.2, ls=(0, (4, 2)), label="model")
    ax.axhline(0, color=INK2, lw=0.8); ax.set_xlim(-6, 24); ax.grid(color=GRID, lw=0.5)
    ax.set_xlabel("hours from end of forcing"); ax.set_ylabel("SMR − pre-event level (nT)")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    save(fig, "figS1_epoch_model")


def fig_cycles():
    """Figure S5: (a) cycle ratios of τ observed and predicted from F10.7; (b) α24/23 by forcing bin."""
    fb, tr, h3 = _j("f107_bins_SMR"), _j("rest_level_trend"), _j("by_forcing_bin_SMR")
    q = fb["c81_q5"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1, 1.3]})
    plt.subplots_adjust(wspace=0.35)
    ax = axs[0]
    ax.axhline(1, color=INK2, lw=0.8)
    for i, c in enumerate(["SC24", "SC25"]):
        pr = _j("activity_controls_SMR")["pred_sc23only_as_fitted"][c]  # prediction learned on Cycle 23 alone
        o, p = pr["observed"], pr["predicted"]
        ax.vlines(i - 0.12, o["lo"], o["hi"], color=CYC3[c], lw=2.2)
        ax.plot(i - 0.12, o["med"], "o", color=CYC3[c], ms=6, mec="white", mew=1)
        ax.vlines(i + 0.12, p["lo"], p["hi"], color=CYC3[c], lw=2.2)
        ax.plot(i + 0.12, p["med"], "D", color="white", ms=5.5, mec=CYC3[c], mew=1.6)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Cycle 24\n/ Cycle 23", "Cycle 25\n/ Cycle 23"])
    ax.set_xlim(-0.6, 1.6); ax.set_ylim(0.88, 1.34); ax.set_ylabel("ratio of recovery times")
    h = [plt.Line2D([], [], color=INK2, marker="o", lw=0, ms=6),
         plt.Line2D([], [], color=INK2, marker="D", lw=0, ms=5.5, mfc="white", mew=1.6)]
    ax.legend(h, ["observed", "predicted from F10.7,\nlearned on Cycle 23"], frameon=False, fontsize=7, loc="upper left", ncol=2)
    ax.set_title("(a) Recovery time, cycle ratio", fontsize=9, loc="left", color=INK); ax.grid(axis="y", color=GRID, lw=0.5)
    ax = axs[1]
    band(ax)
    bins = list(h3["VBs"])
    edges = [1.0] + h3["bins"]
    lab = [f"{edges[i]:.1f}–{edges[i + 1]:.1f}" for i in range(len(edges) - 1)] + [f"> {edges[-1]:.1f}"]
    lab[0] = f"≤ {edges[1]:.1f}"
    for j, (inj, col, mk) in enumerate((("VBs", INK, "o"), ("VBs+dPhiP", INK2, "s"))):
        for i, b in enumerate(bins):
            v = h3[inj][b]["alpha_SC24/SC23"]
            y = len(bins) - 1 - i + (0.15 if j == 0 else -0.15)
            ax.plot([v["lo"], v["hi"]], [y, y], color=col, lw=2, solid_capstyle="round")
            ax.plot(v["med"], y, mk, color=col, ms=5, mec="white", mew=1)
    ax.set_yticks(range(len(bins))); ax.set_yticklabels(lab[::-1]); ax.set_ylabel("peak VBs (mV/m)")
    ax.axhline(0.5, color=INK2, lw=0.5, ls=":")
    ax.set_xlim(0.7, 1.7); ax.set_xlabel("α$_{SC24}$/α$_{SC23}$")
    h = [plt.Line2D([], [], color=INK, marker="o", lw=2, ms=5, mec="white"),
         plt.Line2D([], [], color=INK2, marker="s", lw=2, ms=5, mec="white")]
    ax.legend(h, ["VBs", "VBs + Newell-P"], frameon=False, fontsize=7, loc="upper right")
    ax.set_title("(b) Injection efficiency by forcing", fontsize=9, loc="left", color=INK)
    ax.tick_params(axis="y", length=0)
    save(fig, "figS5_cycles")

if __name__ == "__main__":
    fig1_overview(); fig2_activity(); fig3_epoch(); fig4_controls(); fig5_mechanism()
    fig_epoch_model(); fig_cycles(); fig_selection()
    print("ok:", sorted(p.name for p in FIGS.glob("fig*.png")))
