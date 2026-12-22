"""Supporting Information tables S1-S17 printed as markdown from results/, and the full versions of the
tables that the SI shortens, written as the Data Sets (results/data_sets/Data_Set_S<n>.csv).

With a manuscript file as argument, the tables are printed in the order of their first citation
({S:token} markers); otherwise in the order of the paper.

Usage: uv run python scripts/tables_supplement.py [manuscript.md]
"""
import json
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "results"
IX = {"SMR": "SMR", "SYM_H": "SYM-H", "Dst": "Dst"}
TN = {}  # token -> table number, filled in __main__ (used for cross-references in notes)
LH = "low/high"  # lowest relative to highest F10.7 tercile


def T(tok):
    return f"Table S{TN[tok]}"


def J(p):
    return json.loads(Path(p).read_text())


def ci(d, nd=2, verdict=False):
    if d is None:
        return "—"
    if isinstance(d, list):
        lo, m, hi = d
        s = f"{m:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"
        return s
    if nd == 2 and any(f"{d[k]:.2f}" == "1.00" for k in ("lo", "hi")):
        nd = 3  # a bound that rounds to unity is printed with three decimals
    return f"{d['med']:.{nd}f} [{d['lo']:.{nd}f}, {d['hi']:.{nd}f}]"


NUM = [0]
DSN = [0]
DS_CAPTIONS = []  # (data set number, SI table number, caption)
SI_DATA = RES / "data_sets"
_MINUS = (("| -", "| −"), ("[-", "[−"), (", -", ", −"), (" -0.", " −0."), (" -3.", " −3."), (" -5.", " −5."), (" -6.", " −6."))


def _pretty(cell):
    s = "| " + str(cell)
    for a, b in _MINUS:
        s = s.replace(a, b)
    return s[2:]


def _num(x):
    return x.replace("−", "-").replace(",", "").replace("%", "").strip()


def _split(value):
    """'0.77 [0.71, 0.83]' -> ('0.77', '0.71', '0.83'); a plain number -> (number, '', ''); otherwise ('', '', '')."""
    import re
    v = value.replace("−", "-")
    m = re.fullmatch(r"\s*([+-]?\d[\d,]*\.?\d*)%? \[([+-]?\d[\d.]*)%?, ([+-]?\d[\d.]*)%?\]\s*", v)
    if m:
        return _num(m.group(1)), _num(m.group(2)), _num(m.group(3))
    m = re.fullmatch(r"\s*([+-]?\d[\d,]*\.?\d*)%?\s*", v)
    if m:
        return _num(m.group(1)), "", ""
    return "", "", ""


def dataset(title, blocks, note):
    """Write the full table as Data Set S<n> (tidy CSV: one line per table cell) and return n.
    Columns: subtable, row, column, value (as printed in the SI), estimate, ci95_lower, ci95_upper."""
    import csv
    import re
    DSN[0] += 1
    n = DSN[0]
    SI_DATA.mkdir(parents=True, exist_ok=True)
    with open(SI_DATA / f"Data_Set_S{n}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["subtable", "row", "column", "value", "estimate", "ci95_lower", "ci95_upper"])
        group = ""
        for sub, head, rows in blocks:
            body = [r for r in rows if not (str(r[0]).startswith("**") and all(str(c) == "" for c in r[1:]))]
            k = 1  # leading columns needed to make the row label unique inside the block
            while k < len(head) - 1 and len({tuple(str(c) for c in r[:k]) for r in body}) < len(body):
                k += 1
            for r in rows:
                lab = "; ".join(str(c) for c in r[:k]) if not str(r[0]).startswith("**") else str(r[0])
                if lab.startswith("**") and all(str(c) == "" for c in r[1:]):
                    group = lab.strip("*")
                    continue
                for h, c in zip(head[k:] if not str(r[0]).startswith("**") else head[1:], r[k:] if not str(r[0]).startswith("**") else r[1:]):
                    if str(c) in ("", "—"):
                        continue
                    val = _pretty(c)
                    w.writerow([sub or group, lab, h, val, *_split(val)])
    cap = re.sub(r"^Table S\d+\. ", "", title)
    DS_CAPTIONS.append((n, NUM[0], cap, note))
    return n


def byrow(f):
    """Mark a keep predicate as acting on the whole row (list of cells) instead of the row label."""
    f.row = True
    return f


def _keep_rows(rows, keep):
    """Rows whose label is in keep; a bold group row is kept only if a row below it is kept."""
    out, grp = [], None
    for r in rows:
        if str(r[0]).startswith("**") and all(str(c) == "" for c in r[1:]):
            grp = r
            continue
        if (keep(r) if getattr(keep, "row", False) else keep(str(r[0]))):
            if grp is not None:
                out.append(grp)
                grp = None
            out.append(r)
    return out


def _ds_note(note, n):
    s = f"Selected rows; the full table is Data Set S{n}."
    return s + (" " + note if note else "")


NOTE_CUT = [' Residual series are transplanted within F10.7 terciles, so any activity dependence of the residuals themselves is present in all three truths. Transplanted residuals are not locked to the event, so a contribution to the index that follows each event and scales with activity would be absorbed into the fitted parameters and is not tested here.', ' Tercile edges over all events: 92 and 135 sfu.', ' (SMR medians over the previous 7 days −3.9 and −6.8 nT in the lowest and highest F10.7 tercile)', ' Bounds that round to 1.00 are given to three decimals.', ' Fit rows: per-event fits of y(t) = c + A exp(−t/τ) from the index minimum to the window end; median τ (h) in the lowest and highest F10.7 tercile and ratio of the medians with event-bootstrap 95% CI.', ' Quiet-day level: median of the daily medians of the index on the five days of lowest mean SME among the 27 days before the event; late level: median 24–48 h after the end of forcing, in events free of further forcing for 48 h (SMR 484/237).', ' Stations: 45 with |magnetic latitude| ≤ 55° (12 within 10° of the dip equator, 18 at 10–30° and 18 at 30–55° in at least one year), median 34 per event; yearly baseline at 10. Station field: northward component divided by the cosine of magnetic latitude, relative to the median of the pre-event part of the window. Rebuilt indices: mean over the stations in each SMR local time sector, then over the sectors (at least three; night side 00 + 06, dayside 12 + 18 MLT, both sectors required). Rebuilt index against SMR: median correlation 0.984, median slope 0.99 (1,368 events).', ' Sunlit: solar zenith angle < 90° at the station and sample; dark: ≥ 96°; stations within 10° of the dip equator excluded.', ' Ion energies are converted to the equivalent disturbance field at the ground with the Dessler–Parker–Sckopke relation and expressed as anomalies from the passes of the five quiet days of the same month;', ' Late increment: mean anomaly 24–48 h after forcing minus that at 10–24 h, in events with at least 48 h after forcing; a positive difference', ' Peak ion anomaly relative to the depth of SMR, median over events: 0.21 (Van Allen Probes) and 0.48 (Arase).', ' Prior-activity covariates: mean SME and VBs over the previous 1, 3 and 7 days and mean index over the previous 7 days, all ending 6 h before the forcing.', ' The 81-day means of Lyman-α and F10.7 correlate at 0.976.']  # note sentences that repeat the Texts (the Data Set captions refer to the Texts as well)
NOTE_FIX = [(' a negative anomaly', ' A negative anomaly'), (' is more recovery at high activity.', ' A positive late increment is more recovery at high activity.')]


def _trim(note):
    if not note:
        return note
    for c in NOTE_CUT:
        note = note.replace(c, "")
    for a, b in NOTE_FIX:
        note = note.replace(a, b)
    return note.strip()


def table(title, head, rows, note=None, keep=None):
    import re
    NUM[0] += 1
    title = re.sub(r"^Table S\d+\. ", f"Table S{NUM[0]}. ", title)
    if keep is not None:
        n = dataset(title, [("", head, rows)], note)
        rows, note = _keep_rows(rows, keep), _ds_note(note, n)
    out = [f"### {title}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    note = _trim(note)
    if note:
        out += ["", note]
    print(("\n".join(out) + "\n").replace("| -", "| −").replace("[-", "[−").replace(", -", ", −").replace(" -0.", " −0.").replace(" -3.", " −3.").replace(" -5.", " −5.").replace(" -6.", " −6."))


def table_blocks(title, blocks, note=None, keep=None):
    """One table number with several sub-tables, each with a bold subtitle and its own header.
    keep: dict subtitle-prefix (e.g. "(a)") -> predicate on the row label; blocks without an entry are left out
    of the SI table, and the full table is written as a Data Set."""
    import re
    NUM[0] += 1
    title = re.sub(r"^Table S\d+\. ", f"Table S{NUM[0]}. ", title)
    if keep is not None:
        n = dataset(title, blocks, note)
        kb = []
        for sub, head, rows in blocks:
            k = next((v for p, v in keep.items() if sub.startswith(p)), None)
            if k is None:
                continue
            if isinstance(k, tuple):  # (row predicate, indices of the columns kept in the SI)
                k, cols = k
                rows = [[r[i] for i in cols] for r in _keep_rows(rows, k)]
                head, sub = [head[i] for i in cols], sub + f" (SMR; other indices in Data Set S{n})"
                kb.append((sub, head, rows))
            else:
                kb.append((sub, head, _keep_rows(rows, k)))
        blocks, note = kb, _ds_note(note, n)
    out = [f"### {title}"]
    for sub, head, rows in blocks:
        out += ["", f"**{sub}**", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    note = _trim(note)
    if note:
        out += ["", note]
    print(("\n".join(out) + "\n").replace("| -", "| −").replace("[-", "[−").replace(", -", ", −").replace(" -0.", " −0.").replace(" -3.", " −3.").replace(" -5.", " −5.").replace(" -6.", " −6."))




def identification():
    d = J(RES / "solar_activity" / "identification_SMR.json")
    lab = {"null": "No dependence", "tau_only": "Only τ depends on F10.7 (ratio 0.77)",
           "alpha_only": "Only α depends on F10.7"}
    rows = [[l, ci(d[k]["tauF1/F3"]), ci(d[k]["alphaF1/F3"]), ci(d[k]["gainF1/F3"])] for k, l in lab.items()]
    cv = J(RES / "calibration" / "activity_coverage_SMR.json")
    for k, l in (("hom", "Coverage of the 95% bootstrap interval, fitted tercile parameters as truth"),
                 ("het", "Same, α and τ varying between events (lognormal, σ = 0.4)")):
        rows.append([l] + [f"{100 * cv[k][q]['coverage']:.0f}% (median {cv[k][q]['median_est']:.2f}, width {cv[k][q]['mean_width']:.2f})" for q in ("tau", "alpha", "gain")])
    table("Table S2. Synthetic identification of the solar-activity dependence (SMR events, real residuals; lowest relative to highest F10.7 tercile, median and 95% range over realizations)",
          ["Truth", "Fitted τ ratio", "Fitted α ratio", "Fitted gain ratio"], rows,
          f"Coverage rows: R = {cv['R']} realizations, B = {cv['B']} event-bootstrap draws each; truth τ ratio {cv['truth']['tau']:.2f}, α ratio {cv['truth']['alpha']:.2f}. Residual series are transplanted within F10.7 terciles, so any activity dependence of the residuals themselves is present in all three truths. Transplanted residuals are not locked to the event, so a contribution to the index that follows each event and scales with activity would be absorbed into the fitted parameters and is not tested here.")


def cycle_parameters():
    rows = []
    for ix in IX:
        s = J(RES / "main_fits" / ix / "summary.json")["H"]["H_VBs_burton"]
        bs = None
        p = s["point"]
        for c in ("SC23", "SC24", "SC25"):
            rows.append([IX[ix], c.replace("SC", "Cycle "), f"{p[f'alpha_VBs@{c}']:.2f}", f"{p[f'tau_h@{c}']:.2f}", f"{p[f'b@{c}']:.2f}"])
        _ = bs
    table("Table S3. Fitted parameters by cycle (VBs, common forcing range; point estimates)",
          ["Index", "Cycle", "α (nT h⁻¹ (mV/m)⁻¹)", "τ (h)", "b (nT nPa^−1/2)"], rows,
          "Bootstrap intervals for SMR are given in Text S12.")


def quintiles():
    rows = []
    for ix in IX:
        q = J(RES / "solar_activity" / f"f107_bins_{ix}.json")["c81_q5"]
        for g in q["tau_h"]:
            r = q["ratios"].get(f"{g}/F5")
            rows.append([IX[ix], g.replace("F", "Q"), f"{q['F_median'][g]:.0f}", q["n"][g], ci(q["tau_h"][g]),
                         ci(r["alpha"]) if r else "1", ci(r["gain"]) if r else "1"])
    table("Table S4. Recovery time, injection efficiency and gain by F10.7 quintile, from the lowest (Q1) to the highest (Q5) (81-day centered mean; VBs; B = 1000)",
          ["Index", "Quintile", "Median F10.7 (sfu)", "Events", "τ (h)", "α / α(Q5)", "Gain / gain(Q5)"], rows)


S5_GROUPS = [
    ("All events, indices and resampling", lambda l: l.startswith(("All events", "Trailing")) or "block bootstrap" in l),
    ("Cycles and phases", lambda l: "Cycle 2" in l or "phases" in l),
    ("Driver types", lambda l: l in ("ICME and sheath", "SIR/HSS")),
    ("Solar wind speed and storms", lambda l: "forcing third" in l or "pressure third" in l or "solar wind" in l and "third" in l or l.startswith("Storms")),
    ("Universal time", lambda l: l in ("Equinox months", "Solstice months") or l.startswith("Forcing ending")),
    ("Local time sectors", lambda l: "MLT sector" in l or "sectors (mean" in l or l.startswith("Noon sector")),
    ("Prior activity and isolation", lambda l: "index level, previous" in l or "without forcing" in l or l.startswith(("Steady index", "Pre-event level within", "Quiet-day SME")) or "of quiet-day SME" in l),
    ("Fit windows", lambda l: "post-forcing interval" in l and "level fixed" not in l or l.startswith("Fit restricted")),
    ("Model variants", lambda l: l.startswith(("Coupling", "Injection threshold", "Free level with", "Level fixed", "E_c =", "Common 24-h interval, level", "Common 48-h interval, level"))),
    ("Covariate weighting", lambda l: l.startswith(("Balanced on", "Same, "))),
    ("27-day modulation of F10.7", lambda l: l.startswith("27-day")),
]


S5_ORDER = {  # order inside a group: first matching substring (stable sort)
    "Cycles and phases": ["Within Cycle 23", "Within Cycle 24", "Within Cycle 25", "Without Cycle", "Within rising", "Within declining", "Declining relative"],
    "All events, indices and resampling": ["All events", "Trailing", "block bootstrap"],
    "Fit windows": ["restricted to the forcing", "restricted to the post-forcing", "Common 6-h", "Common 12-h", "Common 24-h", "Common 48-h"],
    "Model variants": ["Coupling", "Injection threshold", "Free level with linear", "Free level with", "Level fixed at pre-event", "E_c =", "interval, level fixed"],
    "Prior activity and isolation": ["third of index level, previous 3 days", "third of index level, previous 7 days", "third of index level, previous 27 days", "Steady index",
                                     "of the quiet-day level", "of the previous 7 days", "of quiet-day SME", "Quiet-day SME", "≥ 48 h", "≥ 72 h", "Linear drift"],
}


# rows of the controls table that are cited in the main text or the SI texts, or shown in Figure 4
S5_KEEP = {
    "All events", "All events, SYM-H", "All events, Dst", "Trailing 81-day F10.7", "81-day block bootstrap", "365-day block bootstrap",
    "Within Cycle 23", "Within Cycle 24", "Within Cycle 25", "Within Cycle 25, SYM-H", "Without Cycle 23", "Without Cycle 24", "Without Cycle 25",
    *[f"Declining relative to rising phases, inside the {l} F10.7 tercile" for l in ("lowest", "middle", "highest")],
    "ICME and sheath", "SIR/HSS",
    "Storms (minimum ≥ 50 nT below the pre-event level), ≥ 24 h recovery", "Storms (minimum ≥ 50 nT below the pre-event level), ≥ 24 h recovery, SYM-H", "Slowest solar wind third", "Slowest solar wind third, SYM-H",
    "Middle solar wind speed third", "Fastest solar wind third",
    "Forcing ending 00–06 UT", "Forcing ending 06–12 UT", "Forcing ending 12–18 UT", "Forcing ending 18–24 UT",
    "Night-side sectors (mean of SMR00 and SMR06)", "Noon sector (SMR12), May–Aug", "Noon sector (SMR12), equinox months", "Noon sector (SMR12), Nov–Feb",
    *[f"{ql} third of index level, previous {dd} days" for dd in (3, 7, 27) for ql in ("Quietest", "Middle", "Most active")],
    "Quietest third of index level, previous 7 days, SYM-H", "Most active third of index level, previous 7 days, SYM-H",
    "Steady index in the previous 24 h", "≥ 48 h without forcing before", "≥ 72 h without forcing before",
    *[f"Pre-event level within {x} nT of the {r}{sfx}" for x in (3, 5) for r in ("quiet-day level", "previous 7 days") for sfx in ("", ", SYM-H", ", Dst")],
    *[f"{t} third of quiet-day SME{sfx}" for t in ("Quietest", "Middle", "Most active") for sfx in ("", ", SYM-H")],
    "Quiet-day SME of 60–90 nT", "Quiet-day SME of 60–90 nT, SYM-H",
    "Fit restricted to the forcing interval", "Fit restricted to the post-forcing interval (state from data)",
    *[f"Common {h}-h post-forcing interval" for h in (6, 12, 24, 48)],
    "Coupling E_KL", "Coupling E_KL, SYM-H", "Coupling dΦ/dt", "Coupling Newell-P", "Coupling Newell-P, SYM-H",
    "Injection threshold E_c = 0.5 mV/m", "Injection threshold E_c = 1.0 mV/m",
    "Free level with linear drift", "Free level with linear drift, SYM-H",
    *[f"Free level with {h}-h slow relaxation" for h in (24, 48, 96)],
    "Level fixed at pre-event, no slow term", "Level fixed at pre-event, with 48-h slow relaxation",
    "Level fixed at pre-event, no slow term, SYM-H", "Level fixed at pre-event, with 48-h slow relaxation, SYM-H",
    "E_c = 0.5 mV/m, level fixed at pre-event", "E_c = 1.0 mV/m, level fixed at pre-event",
    "E_c = 0.5 mV/m, level fixed with 48-h slow relaxation", "E_c = 1.0 mV/m, level fixed with 48-h slow relaxation",
    "E_c = 0.5 mV/m, level fixed with 48-h slow relaxation, SYM-H", "E_c = 1.0 mV/m, level fixed with 48-h slow relaxation, SYM-H",
    "Balanced on nine covariates, weights re-estimated per draw (trimmed)", "Same, propensities clipped",
    "Same, plus season, driver and cycle (trimmed)", "Same, plus season, driver and cycle (clipped)",
    "27-day F10.7 modulation, all events", *[f"27-day modulation inside {l} tercile" for l in ("lowest", "middle", "highest")],
}


# rows of the controls table kept in the SI (cited in the main text or drawn in Figure 4); the full table is a Data Set
S5_SUMMARY = {
    "All events", "All events, SYM-H", "All events, Dst",
    "Within Cycle 23", "Within Cycle 24", "Within Cycle 25",
    "ICME and sheath", "SIR/HSS",
    "Storms (minimum ≥ 50 nT below the pre-event level), ≥ 24 h recovery", "Fastest solar wind third",
    *[f"{ql} third of index level, previous 7 days" for ql in ("Quietest", "Middle", "Most active")],
    "≥ 48 h without forcing before", "Night-side sectors (mean of SMR00 and SMR06)",
    "Fit restricted to the forcing interval", "Fit restricted to the post-forcing interval (state from data)",
    "Coupling E_KL", "Coupling dΦ/dt", "Coupling Newell-P",
    "Level fixed at pre-event, no slow term", "Level fixed at pre-event, no slow term, SYM-H",
    "Level fixed at pre-event, with 48-h slow relaxation",
    "Balanced on nine covariates, weights re-estimated per draw (trimmed)",
}


def _base(label):
    """Row label without the appended misfit factor or block count."""
    import re
    return re.sub(r" \((misfit ×[\d.]+|\d+ blocks)\)$", "", label)


def _group_s5(rows):
    """Order the rows of the controls table by group, with a bold group label row; keeps the order inside each group."""
    out, used = [], set()
    for name, test in S5_GROUPS:
        g = [r for i, r in enumerate(rows) if i not in used and test(r[0])]
        used.update(i for i, r in enumerate(rows) if i not in used and test(r[0]))
        key = S5_ORDER.get(name)
        if key:
            g.sort(key=lambda r: next((i for i, k in enumerate(key) if k in r[0]), len(key)))
        if g:
            out.append([f"**{name}**", "", "", "", ""])
            out += g
    left = [r[0] for i, r in enumerate(rows) if i not in used]
    assert not left, left
    return out


def controls():
    fb = {ix: J(RES / "solar_activity" / f"f107_bins_{ix}.json") for ix in IX}
    st, se, ph, pr = J(RES / "solar_activity" / "f107_strata_SMR.json"), J(RES / "solar_activity" / "local_time_sectors.json"), J(RES / "solar_activity" / "cycle_phase_SMR.json"), J(RES / "solar_activity" / "prior_activity.json")
    storms, tr, by = J(RES / "solar_activity" / "storms_SMR.json"), J(RES / "solar_activity" / "rest_level_trend.json"), J(RES / "cycle_comparison" / "block_long_SMR.json")
    rows = []

    def add(lab, d, n=""):
        rows.append([lab, n, ci(d["tau"], verdict=True), ci(d["alpha"]), ci(d["gain"], verdict=True)])

    q3 = fb["SMR"]["c81_q3"]
    add("All events", q3["ratios"]["F1/F3"], f"{q3['n']['F1']}/{q3['n']['F3']}")
    l81 = fb["SMR"]["l81_q3"]
    add("Trailing 81-day F10.7", l81["ratios"]["F1/F3"], f"{l81['n']['F1']}/{l81['n']['F3']}")
    for c in ("SC23", "SC24"):
        w = fb["SMR"][f"within_{c}"]
        add(f"Within {c.replace('SC', 'Cycle ')}", w["ratios"]["F1/F3"], f"{w['n']['F1']}/{w['n']['F3']}")
    for k, l in (("rise", "Within rising phases"), ("decl", "Within declining phases")):
        add(l, ph[f"F1/F3_{k}"], f"{ph[f'F1/F3_{k}']['n']['F1']}/{ph[f'F1/F3_{k}']['n']['F3']}")
    for q, l in (("F1", "lowest"), ("F2", "middle"), ("F3", "highest")):
        add(f"Declining relative to rising phases, inside the {l} F10.7 tercile", ph[f"decl/rise_{q}"], f"{ph[f'decl/rise_{q}']['n'][0]}/{ph[f'decl/rise_{q}']['n'][1]} (declining/rising)")
    for k, l in (("CME", "ICME and sheath"), ("SIR", "SIR/HSS")):
        add(l, st["driver"][k], f"{st['driver'][k]['n_F1']}/{st['driver'][k]['n_F3']}")
    for k, l in (("W", "Weakest forcing third"), ("M", "Middle forcing third"), ("S", "Strongest forcing third")):
        add(l, st["forcing"][k], f"{st['forcing'][k]['n_F1']}/{st['forcing'][k]['n_F3']}")
    for k, l in (("P1", "Lowest pressure third"), ("P2", "Middle pressure third"), ("P3", "Highest pressure third")):
        add(l, st["pressure"][k], f"{st['pressure'][k]['n_F1']}/{st['pressure'][k]['n_F3']}")
    for k, l in (("equinox", "Equinox months"), ("solstice", "Solstice months"), ("SMR00", "SMR 00 MLT sector"),
                 ("SMR06", "SMR 06 MLT sector"), ("SMR12", "SMR 12 MLT sector"), ("SMR18", "SMR 18 MLT sector")):
        add(l, se[k], f"{se[k]['n']['F1']}/{se[k]['n']['F3']}")
    for k, l in (("gap48", "≥ 48 h without forcing before"), ("gap72", "≥ 72 h without forcing before"),
                 ("flat24", "Steady index in the previous 24 h")):
        d = pr["SMR"][k]
        add(l, d, f"{d['n']['F1']}/{d['n']['F3']}")
    d = storms["obs50_post24"]
    add("Storms (minimum ≥ 50 nT below the pre-event level), ≥ 24 h recovery", d["ratios"]["F1/F3"], f"{d['n']['F1']}/{d['n']['F3']}")
    d = J(RES / "solar_activity" / "storms_SYM_H.json")["obs50_post24"]
    add("Storms (minimum ≥ 50 nT below the pre-event level), ≥ 24 h recovery, SYM-H", d["ratios"]["F1/F3"], f"{d['n']['F1']}/{d['n']['F3']}")
    t = tr["SMR"]["trend"]["fq"]
    add("Free level with linear drift", t["F1/F3"], f"{t['n']['F1']}/{t['n']['F3']}")
    t = tr["SYM_H"]["trend"]["fq"]
    add("Free level with linear drift, SYM-H", t["F1/F3"], f"{t['n']['F1']}/{t['n']['F3']}")
    t = tr["SMR"]["trend"]["fq_calm48"]
    add("Linear drift, ≥ 48 h without forcing", t["F1/F3"], f"{t['n']['F1']}/{t['n']['F3']}")
    for k, l in (("block81", "81-day block bootstrap"), ("block365", "365-day block bootstrap")):
        b = by[k]
        rows.append([l + f" ({b['n_blocks']} blocks)", f"{q3['n']['F1']}/{q3['n']['F3']}", ci(b["tau_F1/F3"], verdict=True), ci(b["alpha_F1/F3"]),
                     ci(b["gain_F1/F3"], verdict=True)])
    act_controls = {ix: J(RES / "solar_activity" / f"activity_controls_{ix}.json") for ix in ("SMR", "SYM_H")}
    for key, l in (("within_SC25", "Within Cycle 25"), ("without_SC23", "Without Cycle 23"), ("without_SC24", "Without Cycle 24"),
                   ("without_SC25", "Without Cycle 25"), ("common24h", "Common 24-h post-forcing interval"),
                   ("common48h", "Common 48-h post-forcing interval"), ("slow24h", "Free level with 24-h slow relaxation"),
                   ("slow48h", "Free level with 48-h slow relaxation"), ("slow96h", "Free level with 96-h slow relaxation"),
                   ("coupling_EKL", "Coupling E_KL"), ("coupling_dPhi", "Coupling dΦ/dt"), ("coupling_dPhiP", "Coupling Newell-P"),
                   ("speed_V1", "Slowest solar wind third"), ("speed_V2", "Middle solar wind speed third"),
                   ("speed_V3", "Fastest solar wind third"),
                   *[(f"prior{dd}d_{q}", f"{ql} third of index level, previous {dd} days") for dd in (3, 7, 27)
                     for q, ql in (("quiet", "Quietest"), ("mid", "Middle"), ("active", "Most active"))]):
        for ix in ("SMR", "SYM_H"):
            v = act_controls[ix][key]
            add(l + ("" if ix == "SMR" else ", SYM-H"), v["F1/F3"], f"{v['n']['F1']}/{v['n']['F3']}")
    for key, l in (("rotation_all", "27-day F10.7 modulation, all events"), ("rotation_in_F1", "27-day modulation inside lowest tercile"),
                   ("rotation_in_F2", "27-day modulation inside middle tercile"), ("rotation_in_F3", "27-day modulation inside highest tercile")):
        for ix in ("SMR", "SYM_H"):
            v = act_controls[ix][key]
            add(l + ("" if ix == "SMR" else ", SYM-H"), v["R1/R3"], f"{v['n']['R1']}/{v['n']['R3']}")
    for ix in ("SYM_H", "Dst"):
        add(f"All events, {IX[ix]}", fb[ix]["c81_q3"]["ratios"]["F1/F3"], f"{fb[ix]['c81_q3']['n']['F1']}/{fb[ix]['c81_q3']['n']['F3']}")
    pre_level = J(RES / "solar_activity" / "pre_event_level.json")
    for ix in ("SMR", "SYM_H"):
        sfx = "" if ix == "SMR" else ", SYM-H"
        for key, l in (("fixed_level", "Level fixed at pre-event, no slow term"), ("fixed_level_slow48h", "Level fixed at pre-event, with 48-h slow relaxation"),
                       ("common24h_fixed_level", "Common 24-h interval, level fixed at pre-event"), ("common48h_fixed_level", "Common 48-h interval, level fixed at pre-event"),
                       ("Ec0.5_fixed_level", "E_c = 0.5 mV/m, level fixed at pre-event"), ("Ec0.5_fixed_level_slow48h", "E_c = 0.5 mV/m, level fixed with 48-h slow relaxation"),
                       ("Ec1.0_fixed_level", "E_c = 1.0 mV/m, level fixed at pre-event"), ("Ec1.0_fixed_level_slow48h", "E_c = 1.0 mV/m, level fixed with 48-h slow relaxation")):
            v = pre_level[f"{ix}_{key}"]
            mis = "" if key.startswith("common") else f" (misfit ×{v['sse_total'] / pre_level[f'{ix}_free_level']['sse_total']:.2f})"
            add(l + sfx + mis, v["F1/F3"], f"{v['n']['F1']}/{v['n']['F3']}")
    act_balance = J(RES / "solar_activity" / "activity_balance_SMR.json")
    for key, l in (("Ec0.5_free", "Injection threshold E_c = 0.5 mV/m"),
                   ("Ec1.0_free", "Injection threshold E_c = 1.0 mV/m"),
                   ("common6h", "Common 6-h post-forcing interval"), ("common12h", "Common 12-h post-forcing interval"),
                   ("UT00", "Forcing ending 00–06 UT"), ("UT06", "Forcing ending 06–12 UT"), ("UT12", "Forcing ending 12–18 UT"), ("UT18", "Forcing ending 18–24 UT")):
        v = act_balance[key]
        add(l, v["F1/F3"], f"{v['n']['F1']}/{v['n']['F3']}")
    rec_comp = J(RES / "solar_activity" / "recovery_components_SMR.json")
    for key, l in (("forcing_only", "Fit restricted to the forcing interval"), ("post_forcing_only", "Fit restricted to the post-forcing interval (state from data)"),
                   ("nightside_SMR00_06", "Night-side sectors (mean of SMR00 and SMR06)"), ("noon_june", "Noon sector (SMR12), May–Aug"),
                   ("noon_equinox", "Noon sector (SMR12), equinox months"), ("noon_december", "Noon sector (SMR12), Nov–Feb")):
        v = rec_comp[key]
        add(l, v["F1/F3"], f"{v['n']['F1']}/{v['n']['F3']}")
    for key, l in (("base_trim", "Balanced on nine covariates, weights re-estimated per draw (trimmed)"), ("base_clip", "Same, propensities clipped"),
                   ("extended_trim", "Same, plus season, driver and cycle (trimmed)"), ("extended_clip", "Same, plus season, driver and cycle (clipped)")):
        ip = rec_comp["ipw2"][key]
        add(l, ip, f"{ip['n'][0]}/{ip['n'][1]}")
    sectors_t2 = J(RES / "mechanism" / "joint_sectors_SMR.json")["T2"]
    for ix in IX:
        sfx = "" if ix == "SMR" else f", {IX[ix]}"
        for key, l in (("matched_refQ_5nT", "Pre-event level within 5 nT of the quiet-day level"), ("matched_refQ_3nT", "Pre-event level within 3 nT of the quiet-day level"),
                       ("matched_ref7_5nT", "Pre-event level within 5 nT of the previous 7 days"), ("matched_ref7_3nT", "Pre-event level within 3 nT of the previous 7 days")):
            v = sectors_t2[ix][key]
            add(l + sfx, v["F1/F3"], f"{v['n']['F1']}/{v['n']['F3']}")
    quiet_e1b = J(RES / "mechanism" / "quiet_reference.json")["E1b"]
    for ix in ("SMR", "SYM_H"):
        sfx = "" if ix == "SMR" else ", SYM-H"
        for key, l in (("SME_T1", "Quietest third of quiet-day SME"), ("SME_T2", "Middle third of quiet-day SME"), ("SME_T3", "Most active third of quiet-day SME"),
                       ("SME_60_90", "Quiet-day SME of 60–90 nT")):
            v = quiet_e1b[ix][key]
            add(l + sfx, v["F1/F3"], f"{v['n']['F1']}/{v['n']['F3']}")
    rows = [r for r in rows if _base(r[0]) in S5_KEEP]
    rows = _group_s5(rows)
    table("Table S5. Lowest relative to highest F10.7 tercile across samples, strata, model variants and resampling (SMR unless stated; VBs; event bootstrap B = 500–1000)",
          ["Subset or variant", "Events low/high", "τ ratio", "α ratio", "Gain ratio"], rows,
          f"Tercile edges over all events: {q3['edges'][0]:.0f} and {q3['edges'][1]:.0f} sfu. Strata are formed before the terciles are applied. Solar wind speed thirds use the median V during forcing (edges {act_controls['SMR']['speed_tercile_edges_kms'][0]:.0f} and {act_controls['SMR']['speed_tercile_edges_kms'][1]:.0f} km/s); thirds of the prior index level use the mean index from the stated number of days to 6 h before the forcing (SMR medians over the previous 7 days {act_controls['SMR']['prior7d_median_by_fq']['F1']:.1f} and {act_controls['SMR']['prior7d_median_by_fq']['F3']:.1f} nT in the lowest and highest F10.7 tercile). The 27-day modulation is the daily F10.7 minus its 81-day centered mean, in thirds (edges {act_controls['SMR']['rotation_edges_sfu'][0]:.1f} and {act_controls['SMR']['rotation_edges_sfu'][1]:.1f} sfu); its rows give the lowest relative to the highest third. Inverse-propensity weights come from a logistic model of tercile membership (lowest vs highest) on log V and the log Alfvén Mach number during forcing, log time since the previous forcing, mean index over the previous 72 h and 7 days, its change over the previous 24 h, log peak and integrated VBs and mean VBs in the 12 h after forcing (propensities clipped to 0.05–0.95); the largest absolute standardized difference falls from {max(abs(x) for x in act_balance['ipw']['smd_raw']):.2f} to {max(abs(x) for x in act_balance['ipw']['smd_weighted']):.2f}. Misfit: squared misfit relative to that of the free level. Bounds that round to 1.00 are given to three decimals. Further variants are provided with the archived code and results (Open Research).",
          keep=lambda l: _base(l) in S5_SUMMARY)


def cycle22():
    c22, c22_complete = J(RES / "solar_activity" / "cycle22_SMR.json"), J(RES / "solar_activity" / "cycle22_complete.json")
    info = J(RES / "solar_activity" / "cycle22_data.json")
    rows = []
    for ix in IX:
        d = c22[ix]
        rows.append([IX[ix], "All Cycle 22 events", f"{d['n']['F1']}/{d['n']['F3']}", ci(d["ratios"]["F1/F3"]["tau"], verdict=True),
                     ci(d["ratios"]["F1/F3"]["gain"], verdict=True)])
        for k, l in (("wvalid_ge0.8", "≥ 80% valid VBs in the event window"), ("wvalid_ge0.9", "≥ 90% valid VBs in the event window")):
            d = c22_complete[ix][k]
            rows.append([IX[ix], l, f"{d['n']['F1']}/{d['n']['F3']}", ci(d["tau"], verdict=True), "—"])
    table("Table S6. Cycle 22 (1986–1996): lowest relative to highest F10.7 tercile, with terciles drawn inside the cycle (VBs)",
          ["Index", "Events", "Events low/high", "τ ratio", "Gain ratio"], rows,
          f"In Cycle 22 events, {100 * info['SC22']['frac_vbs_missing_in_windows']:.0f}% of the VBs samples in event windows are missing "
          f"(against {100 * info['SC23']['frac_vbs_missing_in_windows']:.0f}% in Cycle 23), and {100 * info['SC22']['frac_vbs_valid_ge95']:.0f}% of the Cycle 22 events in the common forcing range have at least 95% valid VBs in the forcing interval; the completeness rows of this table apply to the whole event window, which is longer and more often incomplete. "
          "Missing samples of Q(t) longer than 1 h are set to zero, which biases fits in incomplete windows; the rows with a completeness requirement remove most high-activity events.")


def recovery_fits():
    rows = []
    for ix in IX:
        r = J(RES / "solar_activity" / f"exp_recovery_{ix}.json")["all"]
        for k, l in (("tau_raw", "free level"), ("tau_pcorr", "free level, pressure-corrected"),
                     ("tau0_raw", "level fixed at pre-event")):
            d = r[k]
            rows.append([IX[ix], l, f"{d['n'][0]}/{d['n'][1]}", f"{d['med_h'][0]:.1f} / {d['med_h'][1]:.1f}",
                         ci(d["ratio_F1/F3"])])
        rows.append([IX[ix], "median fitted level − pre-event level (nT), low / high", "", f"{r['c_raw_med']['F1']:.1f} / {r['c_raw_med']['F3']:.1f}", ""])
    s = J(RES / "solar_activity" / "epoch_window_SMR.json")["win"]
    note = (f"Fit rows: per-event fits of y(t) = c + A exp(−t/τ) from the index minimum to the window end; median τ (h) in the lowest and highest F10.7 tercile and ratio of the medians with event-bootstrap 95% CI. "
            f"Matched pairs (Figure 3 of the main text): {s['n_pairs']} pairs of well-separated events matched in peak and integrated VBs, median F10.7 {int(s['F_med'][0] + 0.5)} and {int(s['F_med'][1] + 0.5)} sfu; "
            f"fraction of the minimum recovered 12 h after the minimum {s['min']['rec12h']['F1']:.2f} (low) and {s['min']['rec12h']['F3']:.2f} (high), difference {ci(s['min']['rec12h']['diff_F1_minus_F3'])}."
            + (lambda c, t: f" The same matching restricted to events preceded by at least 48 h without forcing gives {c['n_pairs']} pairs (recovered fraction after 12 h {c['min']['rec12h']['F1']:.2f} and {c['min']['rec12h']['F3']:.2f}), "
               f"and to events with minimum ≤ −50 nT (caliper 0.5 SD) {t['n_pairs']} pairs ({t['min']['rec12h']['F1']:.2f} and {t['min']['rec12h']['F3']:.2f}); both are too few to separate the terciles.")(
                J(RES / "solar_activity" / "epoch_window_SMR.json")["calm48"], J(RES / "solar_activity" / "epoch_window_SMR.json")["storm50"]))
    mfe = J(RES / "solar_activity" / "activity_balance_SMR.json")["model_free_early"]
    for k, l in (("t50", "median time to recover half the depth (h)"), ("f3", "median fraction recovered 3 h after the minimum"),
                 ("f6", "median fraction recovered 6 h after the minimum")):
        v = mfe[k]
        rows.append(["SMR", l + ", relative to pre-event level, depth ≥ 10 nT", f"{v['n'][0]}/{v['n'][1]}", f"{v['median'][0]:.2f} / {v['median'][1]:.2f}",
                     f"low − high {v['F1_minus_F3'][0]:+.2f} [{v['F1_minus_F3'][1]:+.2f}, {v['F1_minus_F3'][2]:+.2f}]".replace("-", "−")])
    pre_level = J(RES / "solar_activity" / "pre_event_level.json")
    for ix in ("SMR", "SYM_H"):
        u = pre_level[f"{ix}_u_e"]
        rows.append([IX[ix], "free level u_e of the model relative to the pre-event level (nT), lowest / middle / highest tercile (fitted tercile parameters)", "",
                     f"{u['median']['F1']:.1f} / {u['median']['F2']:.1f} / {u['median']['F3']:.1f}",
                     f"low − high {u['F1_minus_F3'][0]:+.1f} [{u['F1_minus_F3'][1]:+.1f}, {u['F1_minus_F3'][2]:+.1f}]".replace("-", "−")])
    A = rows
    sectors_t2 = J(RES / "mechanism" / "joint_sectors_SMR.json")["T2"]
    e1 = J(RES / "mechanism" / "quiet_reference.json")["E1"]

    def lv(v, nd=1):
        if v is None or "F3_minus_F1" not in v:
            return "—"
        d = v["F3_minus_F1"]
        return f"{v['F1']:+.{nd}f} / {v['F3']:+.{nd}f}; {d[0]:+.{nd}f} [{d[1]:+.{nd}f}, {d[2]:+.{nd}f}]".replace("-", "−")

    def lv12(v):
        d = v["F3_minus_F1_median"]
        return f"{v['median']['F1']:+.1f} / {v['median']['F3']:+.1f}; {d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}]".replace("-", "−")
    def lv12m(v):
        d = v["F3_minus_F1_mean"]
        return f"{v['mean']['F1']:+.1f} / {v['mean']['F3']:+.1f}; {d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}]".replace("-", "−")
    lrows = [["Pre-event − quiet-day level, all events"] + [lv12(sectors_t2[ix]["pre_minus_refQ"]) for ix in IX],
             ["Pre-event − quiet-day level, all events, means"] + [lv12m(sectors_t2[ix]["pre_minus_refQ"]) for ix in IX],
             ["Pre-event − previous 7 days, all events"] + [lv12(sectors_t2[ix]["pre_minus_ref7"]) for ix in IX],
             ["Late − pre-event level"] + [lv(e1[ix]["raw"]["late_minus_pre"]) for ix in IX],
             ["Late − quiet-day level"] + [lv(e1[ix]["raw"]["late_minus_refQ"]) for ix in IX],
             ["Late − quiet-day level, reference days of lowest VBs"] + [lv(e1[ix]["raw"]["late_minus_refV"]) for ix in IX],
             ["Late − quiet-day level, reference days below fixed SME and VBs thresholds"] + [lv(e1[ix]["raw"]["late_minus_refA"]) for ix in IX],
             ["Late − quiet-day level regressed on activity and reference-day SME and VBs: activity coefficient"]
             + [(lambda c: f"{c[0]:+.1f} [{c[1]:+.1f}, {c[2]:+.1f}]".replace("-", "−"))(e1[ix]["regression"]["refQ_F3+SME+VBs"]["F3_coef"]) for ix in IX]]
    for ck, l in (("sub_lin", "ambient-driving response subtracted"), ("sub_Ec0.5", "same, E_c = 0.5 mV/m"), ("sub_Ec1.0", "same, E_c = 1.0 mV/m"),
                  ("sub_lin_P", "ambient-driving and pressure responses subtracted"), ("sub_terc", "ambient-driving response with tercile parameters subtracted")):
        for k, q in (("pre_minus_refQ", "Pre-event − quiet-day level"), ("late_minus_pre", "Late − pre-event level"), ("late_minus_refQ", "Late − quiet-day level")):
            if k == "pre_minus_refQ" and ck not in ("sub_lin", "sub_lin_P"):
                continue
            lrows.append([f"{q}, {l}"] + [lv(e1[ix][ck][k]) for ix in IX])
    lrows.append(["Late (48–72 h) − pre-event level, events free of forcing for 72 h"] + [lv(e1[ix]["late48_72"]["late3_minus_pre"]) for ix in IX])
    lrows.append(["Late (48–72 h) − quiet-day level, events free of forcing for 72 h"] + [lv(e1[ix]["late48_72"]["late3_minus_refQ"]) for ix in IX])
    for rk, l in (("Q", "five days of lowest SME"), ("A", "days below fixed thresholds")):
        lrows.append([f"Reference days, {l}: mean SME (nT)"] + [lv(e1[ix][f"ref{rk}_days"]["SME"], 0) for ix in IX])
        lrows.append([f"Reference days, {l}: mean VBs (mV/m)"] + [lv(e1[ix][f"ref{rk}_days"]["VBs"], 2) for ix in IX])
    lrows.append(["Slope of the late rise on the pre-event depression (nT per nT), low / high"]
                 + [f"{sectors_t2[ix]['overshoot_on_depression']['F1']['slope']:.2f} / {sectors_t2[ix]['overshoot_on_depression']['F3']['slope']:.2f}" for ix in IX])
    n = e1["SMR"]["raw"]["late_minus_pre"]["n"]
    pp = e1["SMR"]["params"]
    th = e1["SMR"]["thresholds"]
    note += (f" Levels block: medians in nT unless stated, low / high activity; high − low with event-bootstrap 95% CI (B = 500). Quiet-day level: median of the daily medians of the index on the five days of lowest mean SME among the 27 days before the event; "
             f"late level: median 24–48 h after the end of forcing, in events free of further forcing for 48 h (SMR {n[0]}/{n[1]}). Lowest-VBs reference: the five days of lowest mean VBs; fixed thresholds: up to five days with SME < {th['SME_nT']:.0f} nT and VBs < {th['VBs_mVm']:.2f} mV/m, at least three. "
             f"Ambient-driving response: Equation 1 driven by the continuous 5-min VBs with α and τ fitted to all events together (SMR α = {pp['lin']['pooled']['alpha']:.2f} nT h⁻¹ (mV/m)⁻¹, τ = {pp['lin']['pooled']['tau']:.1f} h; fitted per index and per threshold), subtracted from the index before all levels are computed; the pressure variant also subtracts b√P. "
             f"The tercile-parameter variant uses the contrast under test and is a sensitivity check only. Regression: ordinary least squares on events of both terciles (activity coefficient in nT).")
    table_blocks("Table S7. Exponential recovery fits to single events, early recovery and levels relative to quiet days, by F10.7 tercile",
                 [("(a) Exponential fits, early recovery and free level", ["Index", "Fit or measure", "Events low/high", "Median, low / high", "Ratio or difference, low vs high"], A),
                  ("(b) Levels relative to the pre-event level and to quiet days (low / high; high − low)", ["Quantity", "SMR", "SYM-H", "Dst"], lrows)], note,
                 keep={"(a)": byrow(lambda r: r[1] in ("free level", "level fixed at pre-event") or (r[0] == "SMR" and r[1].startswith("free level u_e"))),
                       "(b)": (lambda l: l in S7_KEEP_B, [0, 1])})


S7_KEEP_B = {"Pre-event − quiet-day level, all events", "Pre-event − quiet-day level, all events, means", "Late − pre-event level", "Late − quiet-day level",
             "Late − quiet-day level, reference days below fixed SME and VBs thresholds",
             "Late − quiet-day level regressed on activity and reference-day SME and VBs: activity coefficient",
             "Pre-event − quiet-day level, ambient-driving response subtracted", "Late − pre-event level, ambient-driving response subtracted",
             "Late − pre-event level, ambient-driving and pressure responses subtracted", "Late − quiet-day level, ambient-driving and pressure responses subtracted",
             "Reference days, five days of lowest SME: mean SME (nT)"}


def model_comparison():
    n, a = J(RES / "solar_activity" / "nested_SMR.json"), J(RES / "solar_activity" / "activity_vs_cycle.json")
    rows = []
    lab = {"tau_shared": "α varies with tercile, τ shared", "alpha_shared": "τ varies with tercile, α shared",
           "both_free": "α and τ vary with tercile"}
    for k, l in lab.items():
        rows.append(["SMR", "no", l, f"{n[k]['dSSE_vs_both_shared_pct']:+.2f}%", f"{n[k]['folds_better']} of 10"])
    for ix in ("SMR", "SYM_H"):
        for tk, tl in (("no_trend", "no"), ("trend", "yes")):
            if tk not in a[ix]:
                continue
            d = a[ix][tk]
            for k in ("F10.7 tercile", "F10.7 quintile", "cycle", "cycle x tercile"):
                v = d[k]
                rows.append([IX[ix], tl, f"parameters by {k.replace('x', '×')}", f"{v['dSSE_pct']:+.2f}% [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]", ""])
            v = d["tercile_minus_cycle_pct"]
            rows.append([IX[ix], tl, "F10.7 tercile minus cycle", f"{v['med']:+.2f}% [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]", ""])
    x = J(RES / "solar_activity" / "cross_cycle_SMR.json")
    for t, tl in (("c81", "centered"), ("l81", "trailing")):
        for c in ("SC24", "SC25"):
            d = x[t][c]
            rows.append(["SMR", "no", f"trained on Cycle 23, τ by F10.7 tercile ({tl}), tested on {c.replace('SC', 'Cycle ')}",
                         f"{100 * (d['dSSE_tauF_pct']['med'] - 1):+.2f}% [{100 * (d['dSSE_tauF_pct']['lo'] - 1):+.2f}, {100 * (d['dSSE_tauF_pct']['hi'] - 1):+.2f}]", ""])
    table("Table S8. Out-of-event comparison of parameterizations (change in squared error relative to one α and one τ for all events; negative is better)",
          ["Index", "Drift term", "Model", "ΔSSE [95% CI]", "Folds better"], rows,
          "Rows 1–3: 10-fold cross-validation grouped by event, free level re-estimated in test events. Rows with parameters by tercile, quintile or cycle: 10-fold out-of-event error with bootstrap intervals over events. Last rows: trained on Cycle 23 only, tested on later cycles.",
          keep=byrow(lambda r: (r[0] == "SMR" and r[1] == "no") or "tercile minus cycle" in r[2]))


def event_regression():
    d, p = J(RES / "solar_activity" / "event_regression_SMR.json"), J(RES / "solar_activity" / "prior_activity.json")["regression_SMR"]
    lab = {"F107": "F10.7", "log_vbs_max": "log peak VBs", "log_vbs_int": "log integrated VBs", "log_P": "log P_dyn",
           "V": "V", "vbs_post": "VBs after the forcing", "season": "equinox", "sir": "SIR/HSS label", "cme": "ICME/sheath label",
           "prior_m72": "index level in the previous 72 h", "prior_d24": "index change in the previous 24 h", "log_gap": "log time since previous forcing"}
    rows = []
    for k, l in lab.items():
        a = d["full"]["coef"].get(k); b = p["coef"].get(k)
        f = lambda v: f"{v['point']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]" if v else "—"  # noqa: E731
        rows.append([l, f(a), f(b)])
    table("Table S9. Regression of per-event log τ on standardized event covariates (SMR; event-bootstrap 95% CI)",
          ["Covariate", f"Model A ({d['n']:,} events)", f"Model B, with prior activity ({p['n']:,} events)"], rows,
          f"Per-event fits of the model with τ inside its search bounds. R² of model A: {d['full']['r2']:.3f}.")












def mechanism():
    m, m2, m3 = J(RES / "mechanism" / "climate_scale_SMR.json"), J(RES / "mechanism" / "electrojet_sectors.json"), J(RES / "mechanism" / "electrojet_matched.json")
    mh = J(RES / "mechanism" / "climate_scale_SYM_H.json")
    m4, m5 = J(RES / "mechanism" / "electrojet_controls.json"), J(RES / "mechanism" / "polar_cap.json")

    def l3(r):
        return f"{r[0]:.2f} [{r[1]:.2f}, {r[2]:.2f}]"
    rows = []  # (a) out-of-event error
    lab = {"F1d": "F10.7, daily", "F27": "F10.7, 27-d mean", "F81c": "F10.7, 81-d centered mean", "F81t": "F10.7, 81-d trailing mean",
           "F365": "F10.7, 365-d mean", "ISN81": "Sunspot number, 81-d mean", "AP81": "ap, 81-d mean", "V81": "V, 81-d mean",
           "N81": "N, 81-d mean", "B81": "IMF magnitude B, 81-d mean", "VBs81": "VBs, 81-d mean"}
    for k, l in lab.items():
        v, w = m["cv"][k], mh["cv"][k]
        rows.append([l, f"{v['dSSE_pct']:+.2f}% [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]",
                     f"{w['dSSE_pct']:+.2f}% [{w['ci'][0]:+.2f}, {w['ci'][1]:+.2f}]",
                     f"{m['corr_with_F81c'][k]:.2f}"])
    for k, l in (("F81c x AP81", "ap"), ("F81c x V81", "V"), ("F81c x VBs81", "VBs")):
        v = m["cv"][k]
        rows.append([f"F10.7 × {l}, 81-d means", f"{v['dSSE_pct']:+.2f}% [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]", "—", ""])
    A, rows = rows, []  # (b) strata
    clab = {"AP81": "ap", "V81": "V", "N81": "N", "B81": "IMF magnitude B", "VBs81": "VBs", "vbs_post": "post-forcing VBs",
            "sme_r": "SME in recovery", "sme_per_vbs": "SME per unit VBs during forcing"}
    for c, l in clab.items():
        for t in ("T1", "T2", "T3"):
            k = f"F_within_{c}_{t}"
            if k in m["contrast"] and "F1/F3" in m["contrast"][k]:
                d = m["contrast"][k]; n = d["n"]
                rows.append([f"{l}, tercile {t[1]}", ci(d["F1/F3"]["tau"]), f"{n['F1']:,}/{n['F3']:,}"])
    med = m5["mediation_pcn"]
    for k in ("T1", "T2", "T3"):
        rows.append([f"PCN per unit E_KL during forcing, tercile {k[1]}", ci(med[k]["tau"]), f"{med[k]['n']['F1']:,}/{med[k]['n']['F3']:,}"])
    B, rows = rows, []  # (c) local time and season
    se = m2["sectors"]
    for k, l in (("SMR00", "00 MLT"), ("SMR06", "06 MLT"), ("SMR12", "12 MLT"), ("SMR18", "18 MLT")):
        rows.append([f"SMR {l} sector (common events)", ci(se[k]["tau"]), ci(se[k]["alpha"]), f"{se['n_common']:,}"])
    for k, l in (("day_over_night_tau", "Dayside (12, 18 MLT) relative to night-side (00, 06 MLT) τ ratio"),
                 ("noon_over_midnight_tau", "Noon relative to midnight τ ratio"), ("dusk_over_dawn_tau", "Dusk relative to dawn τ ratio")):
        rows.append([l + " (joint bootstrap)", ci(se[k]), "—", ""])
    sea = m2["season"]
    for k, l in (("equinox", "Equinox months (Mar, Apr, Sep, Oct)"), ("june", "June solstice (May–Aug)"), ("december", "December solstice (Nov–Feb)")):
        rows.append([l, ci(sea[k]["tau"]), ci(sea[k]["alpha"]), f"{sea[k]['n']:,}"])
    rows.append(["Equinox relative to solstice τ ratio (joint bootstrap)", ci(sea["equinox_over_solstice_tau"]), "—", ""])
    C, rows = rows, []  # (d) electrojets and polar cap
    ej = m2["electrojet_per_driving"]
    for c, l in (("all", "all cycles"), ("SC23", "Cycle 23"), ("SC24", "Cycle 24"), ("SC25", "Cycle 25")):
        rows.append([f"Index per unit VBs during forcing, low/high, {l}: SML / AL", l3(ej[c]["SML"]["ratio"]), l3(ej[c]["AL"]["ratio"]),
                     f"stations {ej[c]['nsta']['ratio'][0]:.2f}; SME {ej[c]['SME']['ratio'][0]:.2f}; AU {m3['AU_by_cycle'][c]['ratio'][0]:.2f} [{m3['AU_by_cycle'][c]['ratio'][1]:.2f}, {m3['AU_by_cycle'][c]['ratio'][2]:.2f}]"])
    e = m3["v_edges"]
    for i, t in enumerate(("V1", "V2", "V3")):
        rows.append([f"Index per unit VBs, low/high, forcing VBs tercile {i + 1}: SML / AL", l3(m3["matched"]["SML"][t]["ratio"]),
                     l3(m3["matched"]["AL"][t]["ratio"]), f"AU {m3['matched']['AU'][t]['ratio'][0]:.2f}; edges {e[0]:.2f}, {e[1]:.2f} mV/m"])
    for c in ("SML", "AL", "SME", "AU"):
        d = m3["loglog"][c]
        rows.append([f"Log-log regression on VBs, low-activity factor: {c}", l3(d["F1_factor"]), "", f"slope {d['slope'][0]:.2f}; {d['n']:,} events"])
    ec = m4["electrojet_controlled"]
    for c in ("SML", "AL", "AU", "SME"):
        e = ec[c]
        rows.append([f"{c}, low-activity factor at equal VBs: + speed / + speed, driver, season, cycle", l3(e["VBs_V"]["F1_factor"]),
                     l3(e["all_controls"]["F1_factor"]), f"{e['all_controls']['n']:,} events"])
        rows.append([f"{c}, low-activity factor by season (+ speed): May–Aug / Nov–Feb", l3(e["season_june"]["F1_factor"]),
                     l3(e["season_december"]["F1_factor"]), f"equinox {e['season_equinox']['F1_factor'][0]:.2f}"])
        rows.append([f"{c}, low-activity factor by cycle (+ speed, driver, season): Cycle 23 / Cycle 24", l3(e["cycle_SC23"]["F1_factor"]),
                     l3(e["cycle_SC24"]["F1_factor"]), f"Cycle 25 {e['cycle_SC25']['F1_factor'][0]:.2f}"])
    for per, l in (("forcing", "during forcing, per unit E_KL"), ("forcing_VBs", "during forcing, per unit VBs"), ("recovery", "12 h after forcing, per unit E_KL")):
        r = m5["pcn"][per]
        rows.append([f"PCN {l}, low-activity relative difference: driving only / all covariates", f"{100 * r['driving_only']['F1_rel'][0]:+.1f}% [{100 * r['driving_only']['F1_rel'][1]:+.1f}, {100 * r['driving_only']['F1_rel'][2]:+.1f}]",
                     f"{100 * r['all_controls']['F1_rel'][0]:+.1f}% [{100 * r['all_controls']['F1_rel'][1]:+.1f}, {100 * r['all_controls']['F1_rel'][2]:+.1f}]",
                     f"Cycle 23 {100 * r['cycle_SC23']['F1_rel'][0]:+.1f}%, Cycle 24 {100 * r['cycle_SC24']['F1_rel'][0]:+.1f}%"])
    em = J(RES / "solar_activity" / "activity_balance_SMR.json")["electrojet_mach"]
    rows.append(["Low-activity factor at equal VBs, all covariates plus log Alfvén Mach number: SML / AL", l3(em["SML"]), l3(em["AL"]), f"AU {em['AU'][0]:.2f} [{em['AU'][1]:.2f}, {em['AU'][2]:.2f}]"])
    rows.append(["PCN during forcing per unit E_KL, all covariates plus log Alfvén Mach number", f"{100 * em['PCN_rel'][0]:+.1f}% [{100 * em['PCN_rel'][1]:+.1f}, {100 * em['PCN_rel'][2]:+.1f}]", "—", "to 2024"])
    D, rows = rows, []  # (e) after forcing: residual driving and asymmetry
    for c, l in (("v_r", "VBs"), ("ekl_r", "E_KL"), ("dphi_r", "dΦ/dt")):
        po = m5["post"][c]
        rows.append([f"Median {l}, low/high", l3(po["F1/F3"]), f"medians {po['median']['F1']:.2f} / {po['median']['F3']:.2f}"])
    for c, l in (("dd", "SMR18 − SMR06"), ("asy", "ASY-H")):
        x = m4[f"diff_{c}"]
        rows.append([f"Median {l}, low − high (nT)", f"{x[0]:+.1f} [{x[1]:+.1f}, {x[2]:+.1f}]", ""])
    E, rows = rows, []  # (f) direct term
    dt = m4["direct_term"]
    for k, l in (("SMR", "SMR"), ("SMR00", "SMR00"), ("SMR06", "SMR06"), ("SMR12", "SMR12"), ("SMR18", "SMR18")):
        b0, b1 = dt[f"{k}_base"], dt[f"{k}_direct"]
        rows.append([l, ci(b0["tau"]), ci(b1["tau"]), f"{b1['c1']['med']:.2f} / {b1['c3']['med']:.2f}"])
    F = rows
    # keep the rows cited in the main text or the SI texts (others are in the archived results)
    A = [r for r in A if not r[0].startswith("F10.7 ×")]
    B = [r for r in B if not r[0].startswith("SME in recovery")]
    C = [r for r in C if not r[0].startswith(("Noon relative", "Dusk relative"))]
    dkeep = ("Index per unit VBs during forcing, low/high, Cycle 24", "Index per unit VBs during forcing, low/high, Cycle 25",
             "Log-log regression on VBs, low-activity factor: SML", "Log-log regression on VBs, low-activity factor: AU",
             "SML, low-activity factor at equal VBs", "AU, low-activity factor", "PCN during forcing, per unit E_KL",
             "Low-activity factor at equal VBs, all covariates plus log Alfvén Mach number", "PCN during forcing per unit E_KL, all covariates")
    D = [r for r in D if r[0].startswith(dkeep)]
    E = [r for r in E if not r[0].startswith("Median dΦ/dt")]
    t1 = J(RES / "mechanism" / "joint_sectors_SMR.json")["T1"]
    e2 = J(RES / "mechanism" / "quiet_reference.json")["E2"]
    G = []
    for k, l in (("none", "No lagged term"), ("lag3h", "Lagged term peaking at 3 h, all sectors"), ("lag6h", "Lagged term peaking at 6 h, all sectors"),
                 ("lag9h", "Lagged term peaking at 9 h, all sectors"), ("lag12h", "Lagged term peaking at 12 h, all sectors"),
                 ("dayside_lag3h", "Lagged term peaking at 3 h, noon and dusk only"), ("dayside_lag6h", "Lagged term peaking at 6 h, noon and dusk only")):
        b = t1["boot"][k]
        G.append([l, l3(b["tau_ratio"]), f"{t1['point'][k]['dSSE_pct_vs_none']:+.1f}%"])

    def l1(r):
        return f"{r[0]:+.1f} [{r[1]:+.1f}, {r[2]:+.1f}]".replace("-", "−")
    H = []
    for k, l in (("d0_SMR00", "00 MLT"), ("d0_SMR06", "06 MLT"), ("d0_SMR12", "12 MLT"), ("d0_SMR18", "18 MLT")):
        v = e2["lag3h"]["d"][k]
        H.append([f"d, {l} sector (3 h)", l1(v["F1"]), l1(v["F3"]), l1(v["F3_minus_F1"])])
    for kk, kl in (("lag3h", "3 h"), ("lag6h", "6 h")):
        for c, l in (("noon_minus_midnight", "Noon − midnight"), ("dusk_minus_dawn", "Dusk − dawn"),
                     ("noon_dusk_minus_midnight_dawn", "Mean of noon and dusk − mean of midnight and dawn")):
            v = e2[kk]["contrasts"][c]
            H.append([f"{l} ({kl})", l1(v["F1"]), l1(v["F3"]), l1(v["F3_minus_F1"])])
    blocks = [("(a) Out-of-event error with parameters by tercile of activity and climate measures (81-day means unless stated)",
               ["Tercile variable", "ΔSSE, SMR", "ΔSSE, SYM-H", "Correlation with 81-day centered F10.7"], A),
              ("(b) τ ratio inside terciles of climate, driving and convection measures (SMR)",
               ["Stratifying variable", "τ ratio", "Events low/high"], B),
              ("(c) Local time sectors and seasons (SMR)", ["Sector, season or contrast", "τ ratio", "α ratio", "Events"], C),
              ("(d) Electrojets and polar cap at equal driving, low relative to high activity",
               ["Index and model", "First value", "Second value", "Note"], D),
              ("(e) The 12 h after forcing: residual driving and asymmetry", ["Quantity", "Value", "Note"], E),
              ("(f) Direct term c·Q(t) in the observation equation (common events)",
               ["Index", "τ ratio without", "τ ratio with", "c, low / high (nT (mV/m)⁻¹)"], F),
              (f"(g) Joint model of the four sectors with one α and one τ per tercile and a lagged term d_s(K∗Q) ({t1['n'][0]:,} and {t1['n'][1]:,} events; B = 500)",
               ["Model", "τ ratio", "ΔSSE"], G),
              ("(h) Lagged term by sector and its contrasts between sectors (nT (mV/m)⁻¹; point estimate and 95% CI, B = 500)",
               ["Sector or contrast (kernel peak)", "Low activity", "High activity", "High − low"], H)]
    table_blocks("Table S15. What the dependence on solar activity follows: solar cycle and climate measures, local time, electrojets and polar cap (SMR unless stated; low/high is the lowest relative to the highest F10.7 tercile; median and 95% CI, B = 1000)",
          blocks,
          "Out-of-event error: change in squared error relative to one parameter set, 10-fold cross-validation by event. Electrojet indices are averaged over the forcing interval and divided by the mean VBs (floor 0.3 mV/m); AU = AE + AL. Stations: ratio of the mean SuperMAG station count. Intervals of the out-of-event rows differ slightly from " + T("model") + " because folds and bootstrap draws differ. Covariates: log V, driver label, season class and cycle. PCN: hourly OMNI2 values to 2024; linear regression on the driving, the low-activity coefficient relative to the highest-tercile mean. Direct term: c·Q(t) added to the observation equation, c fitted per tercile, on the 6,167 events common to all sectors. Sector rows come from a separate bootstrap on the events common to all sectors, so blocks (c) and (f) can differ in the second decimal. Log-log regression: log|index| = a + b log VBs + c·[lowest tercile], on lowest- and highest-tercile events; the factor is exp(c). Lagged term (g, h): K is a gamma kernel of shape 3 and unit integral peaking at the stated delay after the driving; d_s in nT per mV/m, to be compared with a gain α·τ of about −23 (low) and −27 (high) nT per mV/m; ΔSSE is the change in squared error relative to the model without the term. Further variants are provided with the archived code and results (Open Research).",
          keep={"(a)": lambda l: True, "(b)": lambda l: l.startswith(("SME per unit VBs", "PCN per unit E_KL")),
                "(c)": lambda l: "MLT sector" in l or l.startswith("Dayside")})


def cycles():
    """Cycle ratios: by index and coupling (a), under alternative windows and matching (b), on identical events in three indices (c)."""
    a = []
    for ix in IX:
        s = J(RES / "main_fits" / ix / "summary.json")["H"]
        for cp, l in (("VBs", "VBs"), ("EKL", "E_KL"), ("dPhi", "dΦ/dt"), ("dPhiP", "Newell-P")):
            if ix != "SMR" and cp != "VBs":
                continue  # other couplings in SYM-H and Dst: archived results
            h = s[f"H_{cp}_burton"]
            a.append([IX[ix], l, ci(h["alpha_SC24/SC23"], verdict=True), ci(h["tau_SC24/SC23"]),
                      ci(h["alpha_SC25/SC23"], verdict=True), ci(h["tau_SC25/SC23"])])
    h = J(RES / "cycle_comparison" / "joint.json")["SMR"]["H"]
    a.append(["SMR", "Joint VBs + Newell-P (α_eff)", ci(h["SC24/SC23"]["alpha_eff"], verdict=True), "—",
              ci(h["SC25/SC23"]["alpha_eff"], verdict=True), "—"])
    h3 = J(RES / "cycle_comparison" / "by_forcing_bin_SMR.json")
    v, j = h3["VBs"]["beyond"], h3["VBs+dPhiP"]["beyond"]
    for l, d in (("VBs", v), ("Joint VBs + Newell-P (α_eff)", j)):
        a.append(["SMR", f"{l}, peak VBs > {h3['bins'][-1]:.1f} mV/m ({v['n']['SC23']}/{v['n']['SC24']} events)",
                  ci(d["alpha_SC24/SC23"], verdict=True), "—", "—", "—"])

    cw, mf = J(RES / "cycle_comparison" / "common_window_SMR.json"), J(RES / "cycle_comparison" / "matched_forcing_SMR.json")
    g4, fc, fm = J(RES / "cycle_comparison" / "data_gaps_SMR.json"), J(RES / "solar_activity" / "f107_cycle_SMR.json"), J(RES / "solar_activity" / "f107_cycle_window.json")
    b_ = []

    def add(l, x, n=""):
        b_.append([l, n, ci(x["alpha_SC24/SC23" if "alpha_SC24/SC23" in x else "alpha24/23"], verdict=True),
                   ci(x["tau_SC24/SC23" if "tau_SC24/SC23" in x else "tau24/23"], verdict=True),
                   ci(x["gain_SC24/SC23" if "gain_SC24/SC23" in x else "gain24/23"], verdict=True)])
    b = cw["base"]["VBs_burton"]
    add("All events (B = 500)", b, f"{b['n']['SC23']}/{b['n']['SC24']}")
    for k, l in (("post24", "Common 24-h post-forcing interval"), ("post48", "Common 48-h post-forcing interval")):
        b = cw[k]["VBs_burton"]
        add(l, b, f"{b['n']['SC23']}/{b['n']['SC24']}")
    b = mf["VBs_burton"]
    add("Matched forcing (1:1)", b, f"{b['n']['SC23']}/{b['n']['SC24']}")
    b = g4["fits"]["valid95"]["VBs_burton"]
    add("≥ 95% valid VBs", b, f"{b['n']['SC23']}/{b['n']['SC24']}")
    e = fc["edges_sfu"]
    for i, q in enumerate(("F1", "F2", "F3")):
        add(f"Common F10.7 tercile {e[i]:.0f}–{e[i + 1]:.0f} sfu", fc[f"VBs_{q}"], f"{fc['n'][f'SC23_{q}']}/{fc['n'][f'SC24_{q}']}")
    for q in ("F1", "F2", "F3"):
        d = fm["SMR"][f"common24_{q}"]
        b_.append([f"Common F10.7 tercile {dict(F1='(lowest)', F2='(middle)', F3='(highest)')[q]}, common 24-h interval", "", "—", ci(d["tau_SC24/SC23"], verdict=True), "—"])

    d = J(RES / "cycle_comparison" / "index_paired.json")
    c_ = []
    for k, l in (("VBs_burton", "VBs"), ("dPhi_burton", "dΦ/dt")):
        v = d[k]
        c_.append([l, ci(v["SMR"]["tau"]), ci(v["SYM_H"]["tau"]), ci(v["Dst"]["tau"]),
                   ci(v["SYM_H-SMR_tau"], 3), ci(v["Dst-SMR_tau"], 3)])
    table_blocks("Table S9. Cycle ratios: Cycle 24 and Cycle 25 relative to Cycle 23 (common forcing range unless stated; median and 95% event-bootstrap CI)",
                 [("(a) By index and coupling function (B = 1000)",
                   ["Index", "Coupling", "α, Cycle 24 / Cycle 23", "τ, Cycle 24 / Cycle 23", "α, Cycle 25 / Cycle 23", "τ, Cycle 25 / Cycle 23"], a),
                  ("(b) Cycle 24 relative to Cycle 23 under alternative windows, matching, completeness and common F10.7 terciles (SMR, VBs)",
                   ["Variant", "Events, Cycle 23 / Cycle 24", "α ratio", "τ ratio", "Gain ratio"], b_),
                  (f"(c) Ratio of recovery times, Cycle 24 to Cycle 23, on identical events in three indices ({d['n_events_in']:,} events)",
                   ["Coupling", "SMR", "SYM-H", "Dst", "SYM-H − SMR", "Dst − SMR"], c_)],
                 "α_eff = Σ_j α_j Q̄_j, with Q̄_j the mean of coupling j over Cycle 23. The rows with peak VBs > 5.8 mV/m use the Cycle 23 and 24 events beyond the common range; the ratio by bin of peak VBs is shown in Figure S5b. "
                 "Further variants (other coupling functions in SYM-H and Dst, block resampling, storm subsets) are provided with the archived code and results (Open Research).",
                 keep={"(a)": lambda l: True, "(c)": lambda l: True, "(b)": lambda l: "common 24-h interval" not in l or l.startswith("Common 24")})


def calib():
    """Synthetic calibration of the cycle comparison (a) and selection on outcome (b)."""
    c = J(RES / "calibration" / "cycle_calib_resid.json")
    av, a = c["alpha_verdict"], c["alpha"]
    lab = {"null": "Equal cycles", "a095": "α ratio 0.95", "a090": "α ratio 0.90",
           "het": "Equal cycles, α and τ vary between events (σ = 0.4)",
           "mix_vbs": "Equal cycles, mixed VBs + Newell-P truth, VBs fit",
           "mix_dphip": "Equal cycles, mixed truth, Newell-P fit"}
    A = [[l, f"{a['a_med'][k]:.2f}", f"{100 * a['a_cover'][k]:.0f}%", f"{a['a_width'][k]:.2f}", f"{100 * av['equal (H1)'][k]:.0f}%"]
         for k, l in lab.items()]
    s = J(RES / "selection" / "selection_null_SMR.json")
    lab = {("hom", "all"): "One α, no cut", ("hom", "cut85"): "One α, cut −85 nT",
           ("het_a", "all"): "α varies between events (σ = 0.4), no cut", ("het_a", "cut50"): "α varies, cut −50 nT",
           ("het_a", "cut85"): "α varies, cut −85 nT", ("het_at", "cut85"): "α and τ vary, cut −85 nT"}
    B = [[l, ci(s[x][f"{y}_burton"]), ci(s[x][f"{y}_obm"])] for (x, y), l in lab.items()]
    table_blocks("Table S11. Synthetic calibration of the comparison of injection efficiency between Cycles 24 and 23 (SMR, common forcing range unless stated)",
                 [("(a) Coverage and resolution (R = 200 realizations, B = 150)",
                   ["Truth and fit", "Mean of the median α ratio (Cycle 24 / Cycle 23)", "Coverage of the 95% interval", "Mean interval width",
                    "Interval inside 0.9–1.1"], A),
                  ("(b) Selection on outcome: ratio of injection efficiency on synthetic indices with equal cycles (median and 95% range over R = 200)",
                   ["Truth and selection", "Fit with constant τ (Equation 1)", "Fit with O'Brien–McPherron-type decay"], B)],
                 f"Synthetic indices: deterministic truth following Equations 1 and 2 of the main text, driven by the real forcing and event windows, plus the output-error residual series of a real event of the same cycle (circular shift, random start; RMSE {c['rmse_real']:.2f} nT). "
                 "In (a), last column: fraction of realizations whose 95% interval lies inside 0.9–1.1. "
                 f"In (b), events are cut on the synthetic absolute minimum (relative minimum plus the real pre-event level), with the same number of events per cycle as have an absolute SMR minimum at or below −85 nT in the real data ({s['nmatch'][0]}/{s['nmatch'][1]}, all Cycle 23 and 24 events).")



def c3(v, nd=2, sign=False):
    """[estimate, lo, hi] -> 'est [lo, hi]'"""
    if v is None:
        return "—"
    f = f"{{:+.{nd}f}}" if sign else f"{{:.{nd}f}}"
    return f"{f.format(v[0])} [{f.format(v[1])}, {f.format(v[2])}]"


def source():
    d = J(RES / "source_terms" / "source_terms.json")
    ixs = ("SMR", "SYM_H", "Dst")

    def tr(ix, k, sub="tau_ratio"):
        x = d[ix]["A1"].get(k)
        return c3(x[sub]) if x and sub in x else "—"

    rowsA = [["All events", *[tr(i, "base") for i in ixs]]]
    for pre, lab in (("post10_48", "10–48 h after forcing"), ("postwin", "fit window after forcing")):
        suf = "10_48" if pre == "post10_48" else "win"
        rowsA += [[f"Events with covariates, {lab}", *[tr(i, f"{pre}_same_events") for i in ixs]],
                  [f"Thirds of speed, {lab}, pooled", *[tr(i, f"{pre}_strata_V_{suf}", "pooled") for i in ixs]],
                  [f"Thirds of pressure, {lab}, pooled", *[tr(i, f"{pre}_strata_P_{suf}", "pooled") for i in ixs]],
                  [f"Thirds of VBs, {lab}, pooled", *[tr(i, f"{pre}_strata_VBs_{suf}", "pooled") for i in ixs]],
                  [f"Speed × pressure (9 cells), {lab}, pooled", *[tr(i, f"{pre}_strata_VxP", "pooled") for i in ixs]],
                  [f"Inverse-probability weighting, {lab}", *[tr(i, f"{pre}_ipw") for i in ixs]],
                  [f"Matched 1:1, {lab}", *[tr(i, f"{pre}_match") for i in ixs]]]
    rowsA.append(["Weighting on 12 covariates (post-forcing and forcing)", *[tr(i, "ipw_post_plus_forcing") for i in ixs]])
    for k, lab in (("none", "Per-event regression of log τ, no covariates"), ("post10_48", "Per-event regression, forcing and 10–48 h covariates"),
                   ("both", "Per-event regression, forcing, 10–48 h and window covariates")):
        rowsA.append([lab, *[c3(d[i]["A1"]["per_event_regression"][k]["tau_ratio_F1_F3"]) for i in ixs]])

    def lm(ix, k):
        x = d[ix]["A1"]["late_minus_pre"]["V_P_VBs_10_48"]
        return c3(x[k], 1, True) if k in x else "—"
    rowsB = [["Median difference", *[lm(i, "raw_median_diff") for i in ixs]],
             ["Mean difference", *[lm(i, "raw_mean_diff") for i in ixs]],
             ["Regression with speed, pressure and VBs at 10–48 h", *[lm(i, "ols_F3_adjusted") for i in ixs]],
             ["Inverse-probability weighting on the same covariates", *[lm(i, "ipw_mean_diff") for i in ixs]]]
    n = d["SMR"]["A1"]["late_minus_pre"]["V_P_VBs_10_48"]["n"]

    def a2(ix, k):
        x = d[ix]["A2"].get(k)
        return c3(x["tau_ratio"]) if x else "—"
    labs = (("base", "Q = VBs"), ("split_forcing_recovery", "Separate α during forcing and recovery"),
            ("viscous_V2", "+ viscous term (V/400)²"), ("viscous_N05V2", "+ viscous term √(N/5)(V/400)²"),
            ("northward_VBn", "+ northward term V·B_N"), ("recovery_constant", "+ constant source in the recovery"),
            ("recovery_viscous_V2", "+ viscous term in the recovery"), ("split_plus_recovery_V2", "Separate α + viscous term in the recovery"),
            ("SML_channel", "+ term proportional to SML"), ("post_only_base", "Post-forcing interval only"),
            ("post_only_viscous_V2", "Post-forcing interval only + viscous term"))
    rowsC = []
    for k, lab in labs:
        x = d["SMR"]["A2"][k]
        rowsC.append([lab, a2("SMR", k), f"{x['tau_h']['F1']:.1f} / {x['tau_h']['F3']:.1f}", a2("SYM_H", k), a2("Dst", k)])
    o = d["SMR"]["A3"]["obm"]
    rowsC.append(["Loss rate linear in VBs: τ at zero driving", c3(o["tau0_ratio"]), f"{o['tau0_h']['F1']:.1f} / {o['tau0_h']['F3']:.1f}", "—", "—"])
    rowsC.append(["Loss rate linear in VBs: τ at 1 mV/m", c3(o["tau_eff_ratio_VBs1.0"]), "", "—", "—"])
    sp = d["SMR"]["A2"]["split_forcing_recovery"]
    m = d["SMR"]["A1"]["cov_medians"]
    table_blocks("Table S9. Source-term controls: τ at low relative to high activity under controls on the post-forcing solar wind and with alternative injection terms (median and 95% event-bootstrap CI, B = 500)",
                 [("(a) Controls on the post-forcing solar wind (τ ratio)", ["Control", "SMR", "SYM-H", "Dst"], rowsA),
                  (f"(b) Late rise (late level 24–48 h after forcing minus pre-event level), high minus low activity, nT ({n[0]} and {n[1]} events without further forcing in SMR)",
                   ["Estimator", "SMR", "SYM-H", "Dst"], rowsB),
                  ("(c) Injection terms (one τ for all terms; free level)", ["Model", "τ ratio, SMR", "τ low / high (h), SMR", "τ ratio, SYM-H", "τ ratio, Dst"], rowsC)],
                 f"Medians at low / high activity 10–48 h after forcing: speed {m['F1']['V_10_48']:.0f} / {m['F3']['V_10_48']:.0f} km/s, pressure {m['F1']['P_10_48']:.2f} / {m['F3']['P_10_48']:.2f} nPa, "
                 f"VBs {m['F1']['VBs_10_48']:.2f} / {m['F3']['VBs_10_48']:.2f} mV/m; inside the fit window: VBs {m['F1']['VBs_win']:.2f} / {m['F3']['VBs_win']:.2f} mV/m. "
                 f"With separate efficiencies, α during the recovery is −{-sp['coef_VBs_recovery']['F1'][0]:.2f} at low and −{-sp['coef_VBs_recovery']['F3'][0]:.2f} nT h⁻¹ (mV/m)⁻¹ at high activity. "
                 "SML grows with the conductance, so the row with a term proportional to SML is a sensitivity test only.",
                 keep={"(a)": (lambda l: l in ("All events", "Thirds of VBs, 10–48 h after forcing, pooled", "Inverse-probability weighting, 10–48 h after forcing",
                                               "Matched 1:1, 10–48 h after forcing", "Weighting on 12 covariates (post-forcing and forcing)",
                                               "Per-event regression, forcing, 10–48 h and window covariates"), [0, 1]),
                       "(b)": lambda l: True,
                       "(c)": (lambda l: l not in ("+ viscous term √(N/5)(V/400)²", "Separate α + viscous term in the recovery", "Separate α during forcing and recovery",
                                                   "+ term proportional to SML", "Loss rate linear in VBs: τ at 1 mV/m"), [0, 1, 2])})


def cxm():
    d = J(RES / "charge_exchange" / "measured_spectra.json")
    cols = (("RBSP_total", "Van Allen Probes, total"), ("RBSP_excess", "Van Allen Probes, excess"), ("Arase_total", "Arase, total"), ("Arase_excess", "Arase, excess"))

    def pc(x, nd=2):
        return f"{x['p50']:.{nd}f} ({x['p5']:.{nd}f}–{x['p95']:.{nd}f})"
    A = [["Events, low / high activity", *[f"{d[k]['n_events'][0]} / {d[k]['n_events'][1]}" for k, _ in cols]],
         ["O⁺ fraction of the ion energy, low / high", *[f"{d[k]['F1']['f_O']:.3f} / {d[k]['F3']['f_O']:.3f}" for k, _ in cols]],
         ["Ratio of the O⁺ fractions, high / low (bootstrap median)", *[f"{d[k]['f_O_ratio_boot']['p50']:.1f} ({d[k]['f_O_ratio_boot']['p5']:.1f}–{d[k]['f_O_ratio_boot']['p95']:.1f})" for k, _ in cols]],
         ["Mean energy of H⁺ (keV), low / high", *[f"{d[k]['F1']['Ebar_H_keV']:.0f} / {d[k]['F3']['Ebar_H_keV']:.0f}" for k, _ in cols]],
         ["Mean energy of O⁺ (keV), low / high", *[f"{d[k]['F1']['Ebar_O_keV']:.0f} / {d[k]['F3']['Ebar_O_keV']:.0f}" for k, _ in cols]],
         ["Fraction of H⁺ energy above 100 keV, low / high", *[f"{d[k]['F1']['frac_H_above_100keV']:.2f} / {d[k]['F3']['frac_H_above_100keV']:.2f}" for k, _ in cols]]]
    B = [["Decay time 10–48 h at high activity (h)", *[pc(d[k]["full"]["tau_fit_high"], 0) for k, _ in cols]],
         ["Ratio of decay times, low / high: spectra, composition and hydrogen", *[pc(d[k]["full"]["ratio_fit"]) for k, _ in cols]],
         ["Same, equal hydrogen density (measured spectra and composition only)", *[pc(d[k]["RH1_spectra_only"]["ratio_fit"]) for k, _ in cols]],
         ["Same, equal spectra (hydrogen density only)", *[pc(d[k]["same_spectra_RH_only"]["ratio_fit"]) for k, _ in cols]],
         ["Synthetic index, fit with free level: τ ratio", *[pc(d[k]["full"]["ratio_free"]) for k, _ in cols]],
         ["Synthetic index, fit with fixed level: τ ratio", *[pc(d[k]["full"]["ratio_fixed"]) for k, _ in cols]],
         ["Fraction of draws with free-level ratio ≤ 0.83", *[f"{d[k]['full']['frac_ratio_free_le_0.83']:.2f}" for k, _ in cols]],
         ["Late difference at 48 h, low minus high (nT)", *[pc(d[k]["full"]["late_resid_nT"]) for k, _ in cols]]]
    e = J(RES / "source_terms" / "source_terms.json")["C"]
    F, P = e["full_window"], e["post_forcing_only"]
    C = [["Observed", f"{e['observed']['ratio_full']:.2f}", f"{e['observed']['ratio_post_only']:.2f}",
          f"{e['observed']['late_minus_pre_F1_F3_nT'][1] - e['observed']['late_minus_pre_F1_F3_nT'][0]:+.1f}"]]
    n0 = F["null_same_dynamics"]["tau_m7.1"]
    C.append(["Same dynamics at low and high activity", f"{n0['ratio']:.2f}", f"{P['null_same_dynamics']['tau_m7.1']['ratio']:.2f}", f"{n0['late_F3_minus_F1_nT']:+.1f}"])

    def life(t):
        return "frozen" if t > 1e5 else f"{t:.0f} h"

    def add(fam, cond, lab):
        for x, y in zip(F[fam], P[fam]):
            if x["tau_m"] == 7.1 and cond(x):
                C.append([lab(x), f"{x['ratio']:.2f}", f"{y['ratio']:.2f}", f"{x['late_F3_minus_F1_nT']:+.1f}"])
    add("event_remnant", lambda x: x["r"] == 0.2 and x["tau_r_high"] == 24 and x["tau_r_low"] in (48, 120, 1e6),
        lambda x: f"Injected slow component (share 0.2): 24 h at high activity, {life(x['tau_r_low'])} at low")
    add("preexisting_remnant", lambda x: x["A_p"] in (7, 10) and x["tau_p_high"] == 24 and x["tau_p_low"] >= 1e6,
        lambda x: f"Pre-event depression of {x['A_p']:.0f} nT: relaxes in 24 h at high activity, frozen at low")
    add("share_contrast", lambda x: x["tau_r"] == 24 and x["r_low"] == 0 and x["r_high"] in (0.1, 0.2, 0.3),
        lambda x: f"24-h component with share {x['r_high']:.1f} at high activity only")
    add("share_plus_preexisting", lambda x: x["tau_r"] == 24 and x["r_low"] == 0 and x["r_high"] == 0.2 and x["A_p"] >= 7 and x["tau_p_low"] >= 1e6,
        lambda x: f"24-h component (share 0.2) and pre-event depression of {x['A_p']:.0f} nT relaxing in {x['tau_p_high']:.0f} h, both at high activity only")
    en = J(RES / "source_terms" / "emulation_night_side.json")
    FN, PN, TN_ = en["full_window"], en["post_forcing_only"], en["first10h"]
    stn = J(RES / "stations" / "fit_window_all.json")
    lat = J(RES / "stations" / "stations.json")["late_clean48"]["def"]["NIGHT_ALLST"]
    Dn = [["Observed, night-side station index", f"{stn['base']['NIGHT']['tau_ratio']:.2f}", f"{stn['trunc10']['NIGHT']['tau_ratio']:.2f}", "—", f"{lat['F3_F1']:+.1f}"]]
    for x, y, z in zip(FN["share_plus_preexisting"], PN["share_plus_preexisting"], TN_["share_plus_preexisting"]):
        if (x["tau_m"] == 10.1 and x["tau_r"] == 24 and x["r_low"] == 0 and x["r_high"] in (0.1, 0.2) and x["A_p"] in (7, 10)
                and x["tau_p_high"] in (24, 48) and x["tau_p_low"] >= 1e6):
            Dn.append([f"24-h component (share {x['r_high']:.1f}) and pre-event depression of {x['A_p']:.0f} nT relaxing in {x['tau_p_high']:.0f} h, both at high activity only",
                       f"{x['ratio']:.2f}", f"{z['ratio']:.2f}", f"{y['ratio']:.2f}", f"{x['late_F3_minus_F1_nT']:+.1f}"])
    table_blocks("Table S10. Charge exchange with the measured ion spectra, and emulation of the fitted ratios",
                 [("(a) Ion spectra and composition 10–48 h after forcing (L = 3–6, within 15° of the magnetic equator)", ["Quantity", *[c for _, c in cols]], A),
                  ("(b) Charge-exchange and Coulomb loss of the measured spectra (median and 90% range of 500 draws)", ["Quantity", *[c for _, c in cols]], B),
                  ("(c) Emulation on the SMR events and windows (noise-free; fitted as the data)",
                   ["Truth", "τ ratio, full window", "τ ratio, post-forcing interval", "Late rise, high minus low (nT)"], C),
                  ("(d) Emulation with the main recovery time of the night side (τ_m = 10.1 h)",
                   ["Truth", "τ ratio, full window", "τ ratio, forcing and first 10 h", "τ ratio, post-forcing interval", "Late rise, high minus low (nT)"], Dn)],
                 "Total: all ions measured in the interval; excess: the same minus the spectrum of the five quiet days of the same month. Ranges in (a) are 90% bootstrap ranges over events. "
                 "In (b), the synthetic index adds the charge-exchange decay to a loss common to both levels of activity that sets the slow time constant at high activity to 12 h. "
                 f"In (c), Y = α[(1 − r)·(Q∗e^(−t/τ_m)) + r·(Q∗e^(−t/τ_r))] + A_p(1 − e^(−t/τ_p)) with α = {e['alpha_nT_per_h_per_mVm']} nT h⁻¹ (mV/m)⁻¹ and τ_m = 7.1 h; "
                 "r is the share of the injection that enters the slow component and A_p the pre-event depression; frozen means no decay within the window. "
                 "In (d), the same emulation with τ_m = 10.1 h, the night-side recovery time at high and low activity, compared with the night-side station index of Table S9c (events covered at all latitudes) and its late rise in Table S9a; forcing and first 10 h: fit window ending 10 h after the end of forcing.",
                 keep={"(a)": lambda l: not l.startswith("Fraction of H⁺ energy above"),
                       "(b)": lambda l: l not in ("Synthetic index, fit with fixed level: τ ratio", "Fraction of draws with free-level ratio ≤ 0.83"),
                       "(c)": lambda l: l in ("Observed", "Same dynamics at low and high activity", "Injected slow component (share 0.2): 24 h at high activity, frozen at low",
                                              "Pre-event depression of 7 nT: relaxes in 24 h at high activity, frozen at low", "24-h component with share 0.2 at high activity only",
                                              "24-h component (share 0.2) and pre-event depression of 7 nT relaxing in 24 h, both at high activity only")})


def clock():
    d = J(RES / "activity_clock" / "activity_clock.json")
    ixs = ("SMR", "SYM_H", "Dst")
    A = [["log τ, cells: slope on the 81-day F10.7", *[c3(d[i]["T1_cells_dev_pre"]["bF_joint"]) for i in ixs]],
         ["log τ, cells: slope on the daily departure", *[c3(d[i]["T1_cells_dev_pre"]["bX_joint"]) for i in ixs]],
         ["log τ, cells: ratio of the slopes", *[c3(d[i]["T1_cells_dev_pre"]["kappa"]) for i in ixs]],
         ["log τ, per event: ratio of the slopes", *[c3(d[i]["T1_event_logtau_dev_pre"]["kappa"]) for i in ixs]],
         ["Late rise (nT): slope on the 81-day F10.7", *[c3(d[i]["T1_event_late_dev_pre"]["F81_100"], 1, True) for i in ixs]],
         ["Late rise (nT): slope on the daily departure", *[c3(d[i]["T1_event_late_dev_pre"]["dev_pre_100"], 1, True) for i in ixs]],
         ["Late rise: ratio of the slopes", *[c3(d[i]["T1_event_late_dev_pre"]["kappa"]) for i in ixs]],
         ["Late level minus level of the previous 7 days: ratio of the slopes", *[c3(d[i]["T1_event_late_ref7_dev_pre"]["kappa"]) for i in ixs]]]
    B = [["log τ: slope on F10.7 alone", *[c3(d[i]["T2_event_logtau"]["F_only"]["F81_100"], 3) for i in ixs]],
         ["log τ: slope on F10.7 with all prior-activity covariates", *[c3(d[i]["T2_event_logtau"]["all"]["F81_100"], 3) for i in ixs]],
         ["log τ: fraction absorbed", *[c3(d[i]["T2_event_logtau_absorption_ci"]["all"]) for i in ixs]],
         ["Late rise (nT): slope on F10.7 alone", *[c3(d[i]["T2_event_late"]["F_only"]["F81_100"], 1, True) for i in ixs]],
         ["Late rise (nT): slope on F10.7 with all prior-activity covariates", *[c3(d[i]["T2_event_late"]["all"]["F81_100"], 1, True) for i in ixs]],
         ["Late rise: fraction absorbed, all covariates", *[c3(d[i]["T2_event_late_absorption_ci"]["all"]) for i in ixs]]]
    for k, lab in (("SME7", "mean SME of the previous 7 days"), ("VBs7", "mean VBs of the previous 7 days"), ("IX7", "mean index of the previous 7 days")):
        B.append([f"Late rise: fraction absorbed, {lab}", *[c3(d[i]["T2_event_late_absorption_ci"][k]) for i in ixs]])
    s = d["SMR"]
    table_blocks("Table S11. Daily against 81-day solar activity, and prior geomagnetic activity (slopes per 100 sfu; median and 95% event-bootstrap CI, B = 500)",
                 [("(a) Slopes on the 81-day centered F10.7 and on the departure of the previous day from it", ["Quantity", "SMR", "SYM-H", "Dst"], A),
                  ("(b) Dependence on the 81-day F10.7 with and without covariates of prior activity (per-event regressions)", ["Quantity", "SMR", "SYM-H", "Dst"], B)],
                 f"Cells: terciles of the 81-day F10.7 by thirds of the daily departure inside each tercile; τ fitted in each cell and log τ regressed on the cell medians. "
                 f"Per event: τ fitted to each event (SMR: {s['n_tau_event']:,} events with τ inside the search bounds), with peak VBs, pressure, speed and post-forcing VBs as covariates. "
                 f"Late rise: median index 24–48 h after forcing minus the pre-event level, in the {s['n_late']:,} SMR events without further forcing in that interval. "
                 f"Prior-activity covariates: mean SME and VBs over the previous 1, 3 and 7 days and mean index over the previous 7 days, all ending 6 h before the forcing. "
                 f"Standard deviations over events (SMR): 81-day F10.7 {s['spread']['F81']['sd']:.0f} sfu, daily departure {s['spread']['dev_pre']['sd']:.0f} sfu; their correlation is {s['corr']['F81~dev_pre']:.2f}. "
                 f"The 81-day means of Lyman-α and F10.7 correlate at {s['corr']['F81~Lya81']:.3f}.")


def insitu():
    S = J(RES / "insitu" / "summary_variants.json")
    m = S["main"]
    cc = J(RES / "insitu" / "main" / "contrasts.json")

    def r(x):
        if x is None:
            return "—"
        v = x.get("ratio", x.get("est"))
        ci_ = x.get("ci", x.get("ci95"))
        sg = "" if "ratio" in x else "+"
        return f"{v:{sg}.2f} [{ci_[0]:{sg}.2f}, {ci_[1]:{sg}.2f}]".replace("-0.00", "0.00").replace("+0.00", "0.00")
    labs = (("K1_logfO_pre", "O⁺ fraction of the ion energy before the event, high / low"), ("K1_logfO_peak", "O⁺ fraction from forcing to 10 h after it, high / low"),
            ("K1_logfO_late", "O⁺ fraction 10–48 h after forcing, high / low"),
            ("K3_dElate_ion", "Late increment of the ion energy (nT)"), ("K3_dElate_O", "Late increment, O⁺ (nT)"), ("K3_dElate_H", "Late increment, H⁺ (nT)"),
            ("K4_Epre_ion", "Pre-event ion energy anomaly (nT)"), ("K4_Epre_O", "Pre-event anomaly, O⁺ (nT)"), ("K4_Epre_H", "Pre-event anomaly, H⁺ (nT)"),
            ("K5match_dElate_ion", "Late increment of the ion energy, events matched in pre-event anomaly (nT)"),
            ("IDX_late_SMR", "Late increment of SMR on the same events (nT)"))
    A = [[lab, r(m["combined"].get(k)), r(m["RBSP"].get(k)), r(m["Arase"].get(k))] for k, lab in labs]
    k2 = m["K2"]
    B = []
    for sp_, lab in (("ion", "All ions"), ("O", "O⁺"), ("H", "H⁺"), ("Hhi", "H⁺ above 50 keV")):
        x = k2[sp_]

        def cell(y):
            return f"{y['tauF1']:.0f} / {y['tauF3']:.0f}; {y['ratio']:.2f} [{y['ci'][0]:.2f}, {y['ci'][1]:.2f}]" if y and "tauF1" in y else "—"
        B.append([lab, cell(x.get("RBSP")), cell(x.get("Arase")) if sp_ != "Hhi" else "—", f"{x['comb']['ratio']:.2f} [{x['comb']['ci'][0]:.2f}, {x['comb']['ci'][1]:.2f}]"])
    vl = (("main", "Reference analysis"), ("sens_notrendnorm", "Arase without yearly normalization"), ("sens_arase184", "Arase with the full energy range"),
          ("sens_preref", "Reference from 72 to 24 h before the event"), ("sens_night", "Night-side passes only (18–06 MLT)"),
          ("sens_match11", "Matched 1:1 in forcing"), ("sens_mlat10", "Arase within 10° of the magnetic equator"))
    C = [[lab, r(S[k]["combined"].get("K1_logfO_peak")), r(S[k]["combined"].get("K3_dElate_ion")), r(S[k]["combined"].get("K3_dElate_O")), r(S[k]["combined"].get("K4_Epre_ion"))]
         for k, lab in vl]
    cn, kp = cc["counts"], cc["kappa"]
    table_blocks("Table S12. Ion energy at L = 3–6 from the Van Allen Probes and Arase: high relative to low activity (propensity-weighted means; 95% CI from a bootstrap of 27-day blocks, B = 2000)",
                 [("(a) Contrasts between the highest and the lowest F10.7 tercile", ["Quantity", "Combined", "Van Allen Probes", "Arase"], A),
                  ("(b) Decay time of the ion energy 10–48 h after forcing: τ at low / high activity (h); ratio of the decay rates, high / low", ["Species", "Van Allen Probes", "Arase", "Combined ratio"], B),
                  ("(c) Variants (combined missions; B = 1000)", ["Variant", "O⁺ fraction, high / low", "Late increment, ions (nT)", "Late increment, O⁺ (nT)", "Pre-event anomaly, ions (nT)"], C)],
                 "Ion energies are converted to the equivalent disturbance field at the ground with the Dessler–Parker–Sckopke relation and expressed as anomalies from the passes of the five quiet days of the same month; a negative anomaly is more energy than on quiet days. "
                 "Late increment: mean anomaly 24–48 h after forcing minus that at 10–24 h, in events with at least 48 h after forcing; a positive difference is more recovery at high activity. "
                 f"Events at low / high activity: pre-event set {cn['RBSP']['C-pre(Epre)']['F1']} / {cn['RBSP']['C-pre(Epre)']['F3']} (Van Allen Probes) and {cn['Arase']['C-pre(Epre)']['F1']} / {cn['Arase']['C-pre(Epre)']['F3']} (Arase); "
                 f"late set {cn['RBSP']['C-late(dElate)']['F1']} / {cn['RBSP']['C-late(dElate)']['F3']} and {cn['Arase']['C-late(dElate)']['F1']} / {cn['Arase']['C-late(dElate)']['F3']}. "
                 f"Smallest late-increment difference detectable with 80% power: {m['verdict']['K3_MDE']:.2f} nT. Holm-adjusted p values of the three main contrasts (O⁺ fraction, late increment, pre-event anomaly): "
                 f"{'< 0.001' if m['verdict']['holm_p']['K1'] < 0.001 else m['verdict']['holm_p']['K1']}, {m['verdict']['holm_p']['K3']:.2f} and {m['verdict']['holm_p']['K4']:.2f}. "
                 f"Peak ion anomaly relative to the depth of SMR, median over events: {kp['RBSP']['median']:.2f} (Van Allen Probes) and {kp['Arase']['median']:.2f} (Arase).",
                 keep={"(a)": lambda l: l in ("O⁺ fraction from forcing to 10 h after it, high / low", "Late increment of the ion energy (nT)", "Late increment, O⁺ (nT)",
                                              "Pre-event ion energy anomaly (nT)", "Late increment of the ion energy, events matched in pre-event anomaly (nT)",
                                              "Late increment of SMR on the same events (nT)"),
                       "(b)": lambda l: True})


def goes():
    d = J(RES / "goes" / "summary.json")
    v, sr = d["variants"], d["smr_relation"]

    def row(lab, x):
        n = x.get("n")
        ns = f"{n[0]:,} / {n[1]:,}" if n else f"{x['n_pairs']} pairs"
        return [lab, ns, f"{x['est']:+.1f} [{x['ci'][0]:+.1f}, {x['ci'][1]:+.1f}]"]
    A = [row("Night side (18–06 MLT), 10–48 h after forcing, weighted", d["primary"]),
         row("Dusk (15–21 MLT)", v["q_y_DU_10_48"]), row("Midnight (21–03 MLT)", v["q_y_NI_10_48"]),
         row("Dawn (03–09 MLT)", v["q_y_DA_10_48"]), row("Noon (09–15 MLT)", v["q_y_NO_10_48"]),
         row("Dusk minus dawn in the same event", v["dusk_minus_dawn_same_event"]), row("Midnight minus noon in the same event", v["night_minus_noon_same_event"]),
         row("Night side, 10–24 h", v["q_y_ND_10_24"]), row("Night side, 24–48 h", v["q_y_ND_24_48"]),
         row("Night side, late increment (24–48 h minus 10–24 h)", v["rise_ND"]),
         row("Noon, late increment (24–48 h minus 10–24 h)", v["rise_NO"]),
         row("Peak (within 2 h of the end of forcing, all local times)", v["peak_q"]),
         row("Pre-event level relative to quiet days", v["pre_q"]),
         row("Night side, late level relative to quiet days (pre-event level not subtracted)", v["q_z_ND_10_48"])]
    B = [row("Baseline from the previous day", v["p_y_ND_10_48"]), row("Unweighted means", v["primary_unweighted"]), row("Medians", v["primary_median"]),
         row("Regression on forcing and pressure", v["primary_ols_forcing_pressure"]),
         row("Weighting on forcing, pre-event field and pre-event SMR", v["primary_ipw_forcing_pre"]),
         row("Matched in pre-event field", v["match_geo_pre"]), row("Matched in pre-event field, pre-event SMR and forcing", v["match_geo_pre_smr_base_forcing"]),
         row("Matched in pre-event SMR, forcing and pressure", v["match_smr_base_forcing_pressure"]),
         row("Events without further forcing for 48 h", v["primary_clean48"]), row("Window not cut at the next event", v["untruncated_ND"]),
         row("At least 3 h of night-side samples", v["minh3_ND"]),
         row("GOES 8–15", v["primary_genL"]), row("GOES 16–18", v["primary_genR"]),
         row("Cycle 23", v["primary_SC23"]), row("Cycle 24", v["primary_SC24"]), row("Cycle 25", v["primary_SC25"])]
    C = [row("SMR in the same samples, night side, 10–48 h", sr["smr_same_samples_ND_10_48"]), row("SMR, late increment (24–48 h minus 10–24 h)", sr["smr_rise_ND"]),
         row("SMR at the peak", sr["smr_peak"]),
         row("Field at geosynchronous orbit minus the value predicted from SMR", sr["geo_resid_after_smr"])]
    cv, q = d["coverage"], d["qc"]
    table_blocks("Table S13. Northward magnetic field at geosynchronous orbit (GOES 8–18): high minus low activity, in nT (95% event-bootstrap CI, B = 500)",
                 [("(a) Field relative to quiet days and to its pre-event value", ["Contrast", "Events, low / high", "High minus low (nT)"], A),
                  ("(b) Variants of the night-side contrast at 10–48 h", ["Variant", "Events, low / high", "High minus low (nT)"], B),
                  ("(c) SMR on the same events", ["Quantity", "Events, low / high", "High minus low (nT)"], C)],
                 f"Events with a valid night-side contrast: {cv['F1']['primary_valid']} of {cv['F1']['events']:,} at low and {cv['F3']['primary_valid']} of {cv['F3']['events']:,} at high activity; smallest difference detectable with 80% power, {d['primary']['mde80']:.1f} nT. "
                 f"Event by event, the late field at geosynchronous orbit follows SMR with a slope of {sr['slope_geo_on_smr_late_ND']:.2f} (correlation {sr['corr_geo_smr_late_ND']:.2f}); the slope is {sr['slope_ND_F1']:.2f} at low and {sr['slope_ND_F3']:.2f} at high activity, "
                 f"and the contrast predicted from SMR with the common slope is {sr['predicted_geo_contrast_from_smr']:+.1f} nT. "
                 f"At the peak of the {q['n_smr_lt_-30']} events with SMR below −30 nT, the median field at geosynchronous orbit is {-q['peak_median_geo_all_smr_lt_-30']:.1f} nT below the quiet-day value.",
                 keep={"(a)": lambda l: l in ("Night side (18–06 MLT), 10–48 h after forcing, weighted", "Dusk (15–21 MLT)", "Dusk minus dawn in the same event",
                                              "Midnight minus noon in the same event", "Night side, late increment (24–48 h minus 10–24 h)",
                                              "Noon, late increment (24–48 h minus 10–24 h)", "Peak (within 2 h of the end of forcing, all local times)",
                                              "Pre-event level relative to quiet days", "Night side, late level relative to quiet days (pre-event level not subtracted)"),
                       "(c)": lambda l: True,
                       "(b)": lambda l: l in ("Baseline from the previous day", "Unweighted means", "Matched in pre-event field", "Window not cut at the next event",
                                              "GOES 8–15", "GOES 16–18")})


def stations():
    RS = RES / "stations"
    st = J(RS / "stations.json")
    def sk(n):  # fit-window checks on all and solstice events; local-time, illumination and station bands
        f = {"checks_full": "fit_window_all", "checks": "fit_window_solstice"}.get(n) or "bands_" + n.split("_", 1)[1]
        return J(RS / f"{f}.json")
    L, Lc = st["late_clean48"]["def"], st["late_cut"]["def"]
    Bl, Blc = st["late_clean48"]["baseline_same_stations"]["ALLST"], st["late_cut"]["baseline_same_stations"]["ALLST"]

    def nt(x):
        if "F3_F1" in x:
            e, c, nd = x["F3_F1"], x["ci"], 1
        else:
            e, c, nd = x["est"], x["ci"], 2
        return f"{e:+.{nd}f} [{c[0]:+.{nd}f}, {c[1]:+.{nd}f}]".replace("−0.00", "+0.00").replace("-0.00", "+0.00")

    def nn(x):
        n = x.get("n")
        return f"{n[0]:,} / {n[1]:,}" if n else f"{x['n_both']:,} (paired)"
    A = [["SMR", nn(L["SMR_official"]), nt(L["SMR_official"]), nt(Lc["SMR_official"])],
         ["All stations", nn(L["ALLST"]), nt(L["ALLST"]), nt(Lc["ALLST"])],
         ["Dip latitude < 10°", nn(L["EQ"]), nt(L["EQ"]), "—"], ["10–30° magnetic latitude", nn(L["LOW"]), nt(L["LOW"]), "—"],
         ["30–55°", nn(L["MID"]), nt(L["MID"]), "—"]]
    for k in ("mlat0-10", "mlat10-20", "mlat20-30", "mlat30-40", "mlat40-50", "mlat50-60"):
        lab = k[4:].replace("50-60", "50-55").replace("-", "–")
        A.append([f"Magnetic latitude {lab}° (absolute)", nn(L[k]), nt(L[k]), "—"])
    A += [["Dip latitude < 10° minus 30–55° (paired)", nn(L["EQ_minus_MID"]), nt(L["EQ_minus_MID"]), nt(Lc["EQ_minus_MID"])],
          ["10–30° minus 30–55° (paired)", nn(L["LOW_minus_MID"]), nt(L["LOW_minus_MID"]), "—"],
          ["Noon (09–15 MLT) / midnight (21–03 MLT) stations", "", f"{L['NO_ALLST']['F3_F1']:+.1f} / {L['NI_ALLST']['F3_F1']:+.1f}", "—"],
          ["Noon minus midnight (paired)", nn(L["NO_minus_NI"]), nt(L["NO_minus_NI"]), nt(Lc["NO_minus_NI"])],
          ["Noon minus midnight, dip latitude < 10° / 10–30° / 30–55°", "",
           " / ".join(nt(L[f"NO_minus_NI_{c}"]) for c in ("EQ", "LOW", "MID")), "—"],
          ["Dusk (15–21 MLT) minus dawn (03–09 MLT) (paired)", nn(L["DU_minus_DA"]), nt(L["DU_minus_DA"]), "—"],
          ["Local summer / winter hemisphere (solstice months)", "", f"{L['seas_sum']['F3_F1']:+.1f} / {L['seas_win']['F3_F1']:+.1f}", "—"],
          ["Summer minus winter (paired)", nn(L["SUM_minus_WIN"]), nt(L["SUM_minus_WIN"]), nt(Lc["SUM_minus_WIN"])],
          ["Summer minus winter, noon stations", nn(L["SUM_minus_WIN_noon"]), nt(L["SUM_minus_WIN_noon"]), "—"],
          ["10 stations: default baseline", nn(Bl["def"]), nt(Bl["def"]), nt(Blc["def"])],
          ["10 stations: default minus quiet-day reference", nn(Bl["defq"]), nt(Bl["defq"]), nt(Blc["defq"])],
          ["10 stations: yearly baseline minus quiet-day reference", nn(Bl["yrq"]), nt(Bl["yrq"]), nt(Blc["yrq"])],
          ["10 stations: yearly minus default (paired)", nn(Bl["yrq"]["minus_def"]), nt(Bl["yrq"]["minus_def"]), nt(Blc["yrq"]["minus_def"])],
          ["Late rise (24–48 h minus 10–24 h), all stations", nn(L["rise_ALLST"]), nt(L["rise_ALLST"]), "—"],
          ["Late rise, dip latitude < 10° / 10–30° / 30–55°", "", " / ".join(f"{L[f'rise_{c}']['F3_F1']:+.1f}" for c in ("EQ", "LOW", "MID")), "—"],
          ["Weighted to equal forcing, all stations", nn(L["ipw"]["ALLST"]), nt(L["ipw"]["ALLST"]), "—"],
          ["Weighted to equal forcing, SMR", nn(L["ipw"]["SMR_official"]), nt(L["ipw"]["SMR_official"]), "—"]]

    T = st["tau"]

    def tr(x, lab):
        c = x.get("tau_ratio_ci", x.get("ci"))
        g = x.get("gain_ratio")
        return [lab, nn(x), f"{x['tau_F1_h']:.1f} / {x['tau_F3_h']:.1f}", f"{x['tau_ratio']:.2f} [{c[0]:.2f}, {c[1]:.2f}]",
                f"{x['alpha_F1'] / x['alpha_F3']:.2f}", f"{g:.2f}"]
    rb, hl = T["rebuilt_common"], T["hemisphere_common"]
    Bt = [tr(rb["SMR_official"], "SMR"), tr(rb["ALL50"], "Rebuilt index, stations ≤ 50°"), tr(rb["ALL55"], "Rebuilt index, stations ≤ 55°"),
          tr(rb["NOEQ50"], "Rebuilt index without dip-equator stations"),
          tr(rb["NIGHT"], "Night side (00 + 06 MLT)"), tr(rb["DAY"], "Dayside (12 + 18 MLT)"),
          tr(hl["NH"], "Northern stations"), tr(hl["SH"], "Southern stations")]
    for grp, lab in (("latitude_common", ""), ("night_latitude_common", "night side, "), ("day_latitude_common", "dayside, ")):
        for k, nm in (("EQ", "dip latitude < 10°"), ("LOW", "10–30°"), ("MID", "30–55°")):
            kk = k + ("" if grp == "latitude_common" else ("_N" if "night" in grp else "_D"))
            Bt.append(tr(T[grp][kk], f"{lab}{nm}".capitalize()))
    for grp, lab in (("season_common", ""), ("night_season_common", "night side, "), ("day_season_common", "dayside, ")):
        sfx = "" if grp == "season_common" else ("_N" if "night" in grp else "_D")
        Bt += [tr(T[grp]["SUM" + sfx], f"{lab}local summer".capitalize()), tr(T[grp]["WIN" + sfx], f"{lab}local winter".capitalize())]
    for k, lab in (("YSUB_def", "10 stations, default baseline"), ("YSUB_yrq", "10 stations, yearly baseline minus quiet-day reference")):
        Bt.append(tr(T["baseline_common"][k], lab))

    F = sk("checks_full")

    def rr(x):
        return f"{x['tau_ratio']:.2f} [{x['ci'][0]:.2f}, {x['ci'][1]:.2f}]"

    def ro(x):
        return f"{x['ratio_of_ratios']:.2f} [{x['ci'][0]:.2f}, {x['ci'][1]:.2f}]"
    C = []
    for k, lab in (("SMR_official", "SMR"), ("ALL50", "Rebuilt index"), ("NIGHT", "Night side"), ("DAY", "Dayside"),
                   ("EQ_D", "Dayside, dip latitude < 10°"), ("LOW_D", "Dayside, 10–30°"), ("MID_D", "Dayside, 30–55°"),
                   ("EQ_N", "Night side, dip latitude < 10°"), ("MID_N", "Night side, 30–55°")):
        b, t, u = F["base"][k], F["trunc10"][k], F["ufix0"][k]
        C.append([lab, rr(b), rr(t), rr(u), f"{b['alpha_ratio']:.2f} / {t['alpha_ratio']:.2f}", f"{b['gain_ratio']:.2f} / {t['gain_ratio']:.2f}"])
    C.append(["Dayside relative to night side (paired)", ro(F["base"]["DAY_over_NIGHT"]), ro(F["trunc10"]["DAY_over_NIGHT"]), ro(F["ufix0"]["DAY_over_NIGHT"]), "", ""])
    C.append(["Dayside: dip latitude < 10° relative to 30–55° (paired)", ro(F["base"]["EQ_D_over_MID_D"]), ro(F["trunc10"]["EQ_D_over_MID_D"]), ro(F["ufix0"]["EQ_D_over_MID_D"]), "", ""])
    Ssn = sk("checks")
    for k, lab in (("DAY", "Dayside, solstice events"), ("NIGHT", "Night side, solstice events")):
        C.append([lab, rr(Ssn["base"][k]), rr(Ssn["trunc10"][k]), rr(Ssn["ufix0"][k]), "", ""])
    C.append(["Dayside relative to night side, solstice events (paired)", ro(Ssn["base"]["DAY_over_NIGHT"]), ro(Ssn["trunc10"]["DAY_over_NIGHT"]), ro(Ssn["ufix0"]["DAY_over_NIGHT"]), "", ""])
    C.append(["Same, window ending 24 h after forcing (in the full-window column)", ro(Ssn["trunc24"]["DAY_over_NIGHT"]), "—", "—", "", ""])
    C.append(["Same, with a direct term c·Q(t) (in the full-window column)", ro(Ssn["direct"]["DAY_over_NIGHT"]), "—", "—", "", ""])

    D = []
    for f_, a, lab in (("extra_dusk", "DUSK", "15–21 MLT"), ("extra2_d1619", "D1619", "16–19 MLT"), ("extra2_d1720", "D1720", "17–20 MLT"),
                       ("extra2_d1720m", "D1720", "17–20 MLT, 30–55° only"), ("extra2_d1821", "D1821", "18–21 MLT"),
                       ("extra_dawn", "DAWN", "03–09 MLT"), ("extra2_m0508", "M0508", "05–08 MLT")):
        x = sk(f_)
        sfx = "MID" if f_.endswith("m") else ""
        s_, d_ = x["base"][f"{a}_SUN{sfx}"], x["base"][f"{a}_DARK{sfx}"]
        D.append([f"Sunlit / dark, {lab}", nn(s_), f"{rr(s_)} / {rr(d_)}", ro(x["base"][f"{a}_SUN{sfx}_over_{a}_DARK{sfx}"]),
                  ro(x["trunc10"][f"{a}_SUN{sfx}_over_{a}_DARK{sfx}"])])
    x = sk("extra_noon")
    D.append(["Noon stations, solar zenith angle < 45° / 45–90°", nn(x["base"]["NOON_HI"]), f"{rr(x['base']['NOON_HI'])} / {rr(x['base']['NOON_LO'])}",
              ro(x["base"]["NOON_HI_over_NOON_LO"]), ro(x["trunc10"]["NOON_HI_over_NOON_LO"])])
    for side, lab in (("D", "dayside"), ("N", "night side")):
        D.append([f"Local summer / winter, {lab} (solstice events)", nn(Ssn["base"][f"SUM_{side}"]),
                  f"{rr(Ssn['base'][f'SUM_{side}'])} / {rr(Ssn['base'][f'WIN_{side}'])}",
                  ro(Ssn["base"][f"SUM_{side}_over_WIN_{side}"]), ro(Ssn["trunc10"][f"SUM_{side}_over_WIN_{side}"])])
    si = Ssn["base"]["season_x_side"]; si10 = Ssn["trunc10"]["season_x_side"]
    D.append(["Season × side interaction (dayside summer/winter relative to night side)", "", "",
              f"{si['est']:.2f} [{si['ci'][0]:.2f}, {si['ci'][1]:.2f}]", f"{si10['est']:.2f} [{si10['ci'][0]:.2f}, {si10['ci'][1]:.2f}]"])
    x = sk("extra_ysub")
    for side, lab in (("D", "dayside"), ("N", "night side")):
        D.append([f"Yearly minus quiet reference / default baseline, {lab} (10 stations)", nn(x["base"][f"YSUB{side}_yrq"]),
                  f"{rr(x['base'][f'YSUB{side}_yrq'])} / {rr(x['base'][f'YSUB{side}_def'])}",
                  ro(x["base"][f"YSUB{side}_yrq_over_YSUB{side}_def"]), ro(x["trunc10"][f"YSUB{side}_yrq_over_YSUB{side}_def"])])
    x = sk("extra_coast")
    D.append(["Inland / coastal and island stations, dayside 30–55°", nn(x["base"]["MIDIN_D"]), f"{rr(x['base']['MIDIN_D'])} / {rr(x['base']['MIDCO_D'])}",
              ro(x["base"]["MIDIN_D_over_MIDCO_D"]), ro(x["trunc10"]["MIDIN_D_over_MIDCO_D"])])
    x = sk("extra_midlat")
    for side, lab in (("D", "dayside"), ("N", "night side")):
        D.append([f"45–55° / 30–45°, {lab}", nn(x["base"][f"MIDHI_{side}"]), f"{rr(x['base'][f'MIDHI_{side}'])} / {rr(x['base'][f'MIDLO_{side}'])}",
                  ro(x["base"][f"MIDHI_{side}_over_MIDLO_{side}"]), ro(x["trunc10"][f"MIDHI_{side}_over_MIDLO_{side}"])])
    x = sk("extra_sec")
    for a_, b_, lab in (("S2", "S0", "Noon / midnight sector"), ("S3", "S1", "Dusk / dawn sector"), ("S2", "S3", "Noon / dusk sector")):
        D.append([lab + " (single-sector indices)", nn(x["base"][a_]), f"{rr(x['base'][a_])} / {rr(x['base'][b_])}",
                  ro(x["base"][f"{a_}_over_{b_}"]), ro(x["trunc10"][f"{a_}_over_{b_}"])])
    x = sk("extra_seclat")
    for a_, lab in (("S2", "Noon sector"), ("S3", "Dusk sector")):
        D.append([f"{lab}, 30–55° / below 30°", nn(x["base"][f"{a_}_MID"]), f"{rr(x['base'][f'{a_}_MID'])} / {rr(x['base'][f'{a_}_LE'])}",
                  ro(x["base"][f"{a_}_MID_over_{a_}_LE"]), ro(x["trunc10"][f"{a_}_MID_over_{a_}_LE"])])

    K = F["clock"]

    def sl(v, c):
        return f"{v:+.2f} [{c[0]:+.2f}, {c[1]:+.2f}]"
    E_ = []
    for k, lab in (("SMR_official", "SMR"), ("DAY", "Dayside"), ("NIGHT", "Night side"), ("MID_D", "Dayside, 30–55°"), ("EQ_D", "Dayside, dip latitude < 10°")):
        y = K[k]
        E_.append([lab, sl(y["b_81_per100"], y["b_81_ci"]), sl(y["b_dev_per100"], y["b_dev_ci"])])
    y = K["DAY_minus_NIGHT"]
    E_.append(["Dayside minus night side", sl(y["b_81"], y["b_81_ci"]), sl(y["b_dev"], y["b_dev_ci"])])

    cv = st["coverage"]; v = st["validation_ALL50_vs_SMR"]
    table_blocks("Table S9. Single magnetometer stations: late level and recovery time by latitude, local time, season, illumination and baseline (45 SuperMAG stations; low/high is the lowest relative to the highest F10.7 tercile)",
                 [("(a) Late level, 10–48 h after forcing minus the pre-event level, high minus low activity (nT; B = 1000)",
                   ["Station group", "Events, low / high", "Events free of forcing for 48 h", "All events, window cut at the next event"], A),
                  ("(b) Recovery time of the rebuilt indices, all events (paired bootstrap, B = 1000)",
                   ["Index", "Events, low / high", "τ (h), low / high", "τ ratio, low/high", "α ratio", "Gain ratio"], Bt),
                  ("(c) Fit window and level, events covered at all latitudes (1,381 / 1,712; solstice rows 1,054 / 1,284; B = 500)",
                   ["Index", "τ ratio, full window", "τ ratio, forcing and first 10 h", "τ ratio, level fixed at pre-event", "α ratio, full / 10 h", "Gain ratio, full / 10 h"], C),
                  ("(d) Illumination, season, baseline, coast and sector (ratio of τ ratios, paired; B = 500)",
                   ["Comparison", "Events, low / high", "τ ratio, first / second", "Ratio, full window", "Ratio, first 10 h"], D),
                  ("(e) Daily against 81-day F10.7: slope of log τ per 100 sfu (events covered at all latitudes; B = 500)",
                   ["Index", "81-day F10.7", "Departure of the day from the 81-day mean"], E_)],
                 f"Stations: {cv['stations_total']} with |magnetic latitude| ≤ 55° ({cv['stations_by_cat']['EQ']} within 10° of the dip equator, {cv['stations_by_cat']['LOW']} at 10–30° and {cv['stations_by_cat']['MID']} at 30–55° in at least one year), "
                 f"median {cv['median_stations_per_event_def']:.0f} per event; yearly baseline at {cv['stations_yearly']}. "
                 "Station field: northward component divided by the cosine of magnetic latitude, relative to the median of the pre-event part of the window. "
                 "Rebuilt indices: mean over the stations in each SMR local time sector, then over the sectors (at least three; night side 00 + 06, dayside 12 + 18 MLT, both sectors required). "
                 f"Rebuilt index against SMR: median correlation {v['median_r']:.3f}, median slope {v['median_slope']:.2f} ({v['n_events']:,} events). "
                 "Recovery times use the model and estimator of the main text on the events common to the indices of each block; paired ratios use the same bootstrap draws. "
                 "Forcing and first 10 h: the fit window ends 10 h after the end of forcing. Level fixed: u_e = 0 (pre-event level). Direct term: an added term c·Q(t). "
                 "Sunlit: solar zenith angle < 90° at the station and sample; dark: ≥ 96°; stations within 10° of the dip equator excluded. "
                 "In (e), F10.7 departure: the previous day minus the 81-day mean, in cells of tercile × half of the departure.",
                 keep={"(a)": lambda l: l in ("SMR", "All stations", "Dip latitude < 10°", "10–30° magnetic latitude", "30–55°",
                                              "Dip latitude < 10° minus 30–55° (paired)", "Local summer / winter hemisphere (solstice months)",
                                              "10 stations: yearly minus default (paired)"),
                       "(b)": lambda l: l in ("SMR", "Rebuilt index, stations ≤ 50°", "Night side (00 + 06 MLT)", "Dayside (12 + 18 MLT)")
                       or l.startswith(tuple(f"{sd}, {b}" for sd in ("Night side", "Dayside") for b in ("dip", "10–30", "30–55"))),
                       "(c)": lambda l: l in ("Night side", "Dayside", "Dayside relative to night side (paired)"),
                       "(d)": lambda l: l in ("Sunlit / dark, 15–21 MLT", "Sunlit / dark, 03–09 MLT", "Yearly minus quiet reference / default baseline, dayside (10 stations)")})


# token used in the manuscript -> table function; tables are numbered in order of first citation
TOKENS = {"ident": identification, "quint": quintiles, "controls": controls, "model": model_comparison, "recfit": recovery_fits, "sc22": cycle22, "regr": event_regression, "mech": mechanism,
          "stations": stations, "source": source, "cxm": cxm, "clock": clock, "insitu": insitu, "goes": goes,
          "cycles": cycles, "cycpar": cycle_parameters, "calib": calib}


def order(manuscript):
    import re
    seen = []
    for t in re.findall(r"\{S:(\w+)\}", Path(manuscript).read_text()):
        if t not in seen:
            seen.append(t)
    return seen


if __name__ == "__main__":
    import sys
    toks = order(sys.argv[1]) if len(sys.argv) > 1 else list(TOKENS)
    TN.update({t: i + 1 for i, t in enumerate(toks)})
    for t in toks:
        print(f"<!-- token {t} -->")
        TOKENS[t]()
    if DS_CAPTIONS:  # captions of the data sets (files results/data_sets/Data_Set_S<n>.csv), AGU style
        print("## Data Sets\n")
        print("Each data set is a comma-separated file (UTF-8) with one line per cell of the full table and the columns subtable "
              "(sub-table or row group), row (row label, with the leading columns joined by semicolons where they identify the row), column (column header, with units), value (as printed in the tables), and "
              "estimate, ci95_lower and ci95_upper parsed from the value (empty when it is not a single estimate with its 95% interval). "
              "The title and notes of the corresponding table, and the Text that cites it, apply.\n")
        for n, tn, cap, _ in DS_CAPTIONS:
            short = cap.split(" (")[0].rstrip(".")
            print(f"**Data Set S{n}.** Full version of Table S{tn}: {short[0].lower() + short[1:]}. File Data_Set_S{n}.csv.\n")
