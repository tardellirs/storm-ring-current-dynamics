"""Forcing-selected event tables (written by scripts/prepare/events.py and sir_hss.py)."""

import pandas as pd

from rc.data import PROC
from rc.inference import CYCLES, DRIVERS, common_range

FRAC = 1.0  # random fraction of the events, for quick tests


def events(index_col, drivers=False):
    ev = pd.read_parquet(PROC / "events_thr1.parquet")
    ev = ev[(ev.vbs_valid >= 0.8) & (ev[f"{index_col.lower()}_valid"] >= 0.95) & ev.cycle.isin(CYCLES)
            & (ev.f_start >= "1996-08-01") & ~ev.after_rc_end].copy()
    if drivers:
        ev = ev[ev.driver_final.isin(DRIVERS)]
    if FRAC < 1:  # quick test
        ev = ev.sample(frac=FRAC, random_state=0).sort_values("f_start")
    return ev


def evc_common(index):
    ev = events(index)
    lo, hi = common_range(ev)
    return ev[(ev.vbs_max >= lo) & (ev.vbs_max <= hi)].copy()


def events_all(index):
    """Events of Cycles 22-25 (from 1986-09) with the same validity rules."""
    ev = pd.read_parquet(PROC / "events_thr1.parquet")
    return ev[(ev.vbs_valid >= 0.8) & (ev[f"{index.lower()}_valid"] >= 0.95)
              & ev.cycle.isin(["SC22", "SC23", "SC24", "SC25"]) & (ev.f_start >= "1981-01-02")
              & ~ev.after_rc_end].copy()
