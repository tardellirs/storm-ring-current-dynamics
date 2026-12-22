"""Shared definitions of the in situ analysis: data folders, the event set and the quiet days.

Events: the forcing-selected SMR events of Cycles 23-25 (rc.events.events), with F10.7 terciles from the
81-day centred mean and the tercile edges of the whole event set rounded to 92 and 135 sfu.
Quiet days: the five quietest days of each month, ranked from Kp with the IAGA rule (sum of the eight Kp,
sum of their squares and maximum Kp; the three ranks are averaged), Kp from data/ext/SW-All.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rc.data import RESULTS  # noqa: E402
from rc.events import events as _events  # noqa: E402

DATA = ROOT / "data" / "insitu"
RAW = DATA / "raw"
LISTS = DATA / "lists"
OUT = RESULTS / "insitu"
EDGES = [-np.inf, 92.0, 135.0, np.inf]  # F10.7 tercile edges over all events (sfu)


def f107_center81():
    return pd.read_csv(ROOT / "data" / "ext" / "SW-All.csv", usecols=["DATE", "F10.7_OBS_CENTER81"],
                       parse_dates=["DATE"]).set_index("DATE")["F10.7_OBS_CENTER81"]


def events():
    ev = _events("SMR")
    ev["F107"] = f107_center81().reindex(ev.f_start.dt.normalize()).to_numpy()
    ev = ev.dropna(subset=["F107"])
    ev["fq"] = pd.cut(ev.F107, EDGES, labels=["F1", "F2", "F3"]).astype(str)
    ev["post_h"] = (ev.w_end - ev.f_end) / pd.Timedelta("1h")
    ev["depth"] = ev.smr_min - ev.smr_base
    return ev


def quiet_days(n=5):
    kp = pd.read_csv(ROOT / "data" / "ext" / "SW-All.csv", usecols=["DATE"] + [f"KP{i}" for i in range(1, 9)],
                     parse_dates=["DATE"]).set_index("DATE") / 10.0
    kp = kp.dropna()
    d = pd.DataFrame({"s": kp.sum(axis=1), "s2": (kp ** 2).sum(axis=1), "mx": kp.max(axis=1)})
    m = d.index.to_period("M")
    r = d.groupby(m).rank(method="average").mean(axis=1)
    q = r.groupby(m, group_keys=False).nsmallest(n)
    return d.loc[q.index.sort_values()]
