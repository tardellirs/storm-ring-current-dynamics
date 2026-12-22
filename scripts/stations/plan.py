"""Days of single-station SuperMAG data needed by the station test.

Events: the SMR events of the common forcing range with terciles of the 81-day centred F10.7
(rc.events.evc_common, rc.analysis.add_f). Only the lowest (F1) and highest (F3) terciles are needed. For each,
the days from the window start to max(window end, end of forcing + 48 h), plus the 5 days of lowest mean SME
in the 27 days before the forcing (quiet-day reference).

Writes to data/supermag_stations/meta/: events.parquet (event table with the tercile label fq),
plan_days.parquet (day, need_event, need_quiet) and quiet_days.parquet (event, quiet_days).
Usage: uv run python scripts/stations/plan.py
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rc import geo  # noqa: E402
from rc.analysis import add_f  # noqa: E402
from rc.events import evc_common  # noqa: E402

META = ROOT / "data" / "supermag_stations" / "meta"


def main():
    ev, edges = add_f(evc_common("SMR"))
    ev = ev.reset_index(drop=True)
    META.mkdir(parents=True, exist_ok=True)
    keep = [c for c in ev.columns if not c.startswith("_")]
    ev[keep].to_parquet(META / "events.parquet")
    sme = geo.sme_daily()
    ev_days, q_days = set(), set()
    qd_rows = []
    for _, e in ev[ev.fq != "F2"].iterrows():
        s = e.w_start.normalize()
        t = max(e.w_end, e.f_end + pd.Timedelta("48h")).normalize()
        ev_days.update(pd.date_range(s, t, freq="D"))
        qd = geo.quiet_days(sme, e.f_start)
        q_days.update(qd)
        qd_rows.append({"event": e.event, "quiet_days": [str(x.date()) for x in qd]})
    days = sorted(ev_days | q_days)
    P = pd.DataFrame({"day": days})
    P["need_event"] = P.day.isin(ev_days)
    P["need_quiet"] = P.day.isin(q_days)
    P.to_parquet(META / "plan_days.parquet")
    pd.DataFrame(qd_rows).to_parquet(META / "quiet_days.parquet")
    print(f"events {len(ev)} (F1 {int((ev.fq == 'F1').sum())}, F3 {int((ev.fq == 'F3').sum())}); edges {edges[1:3]}; "
          f"days: event {len(ev_days)}, quiet {len(q_days)}, union {len(days)}")


if __name__ == "__main__":
    main()
