"""Per-event, per-satellite GOES Hp disturbance quantities and hourly superposed-epoch rows.

Hp is the field component perpendicular to the orbit plane, positive northward (GOES 8-15 'hp'; GOES 16-18
'b_epn' P component, same definition). The disturbance is measured relative to a per-satellite quiet-day reference
built for each event: the 5 days with the lowest daily mean SME in the 27 days before the event, taken slot by slot
in UT (a geostationary satellite is at a fixed MLT for a given UT), median over the quiet days (satellite within
1.5 deg of its event longitude), smoothed with a 1-h running mean. This cancels the quiet diurnal (MLT) variation,
the dipole-tilt and seasonal dependence on a month scale and the satellite and instrument offsets without a field
model.

For each analysis event (rc.events.evc_common('SMR') with F10.7 terciles) and each GOES satellite with data:
  dHp(t) = Hp(t) - quiet reference(UT slot)     [primary baseline, 'q']
  dHp24(t) = Hp(t) - previous-24-h reference    [variant, 'p']
Scalars (5-min samples; data after w_end, i.e. the next event's window, are excluded):
  pre      mean dHp over [w_start, f_start], all MLT (>= 1 h of data)
  L_<sec>_<win>  mean dHp over samples in the MLT sector and the window (h after f_end), with >= MINH hours
            sectors: ND 18-06 (primary), DU 15-21, NI 21-03, DA 03-09, NO 09-15, DD 12-24, ALL;
            windows: 10-48 (primary), 10-24, 24-48
  peak     mean dHp, all MLT, f_end - 2 h .. f_end + 2 h
Also: SMR, SMR sector and sqrtP over the same windows (from the 5-min base), for the same samples.
Hourly epoch rows: (event, sat, epoch hour from f_end, sector of the hour, mean dHp - pre).
A satellite that drifts by more than 1.5 deg within the window is dropped.

Inputs: data/goes/hp5_<sat>.parquet (fetch.py). Outputs (data/goes/): event_satellite.parquet,
epoch_hourly.parquet and events.parquet.
Usage: uv run python scripts/goes/extract.py
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rc import geo as G  # noqa: E402
from rc.analysis import add_f  # noqa: E402
from rc.data import load_5min  # noqa: E402
from rc.events import evc_common  # noqa: E402

GD = ROOT / "data" / "goes"
GOESR = ["g16", "g17", "g18"]


class Sat:
    """Regular 5-min grid of one satellite from T0: arrays hp, lon (deg E)."""

    def __init__(self, name):
        d = pd.read_parquet(GD / f"hp5_{name}.parquet", columns=["hp", "lon"])
        d = d[~d.index.duplicated()]
        hp = d.hp.astype(float)
        # physical range screen (GEO Hp is ~ +50..+150 nT quiet; allow strong storms and compressions)
        hp = hp.where(hp.between(-300, 400))
        n = int(G.idx(d.index.max())[0]) + 1
        self.name = name
        self.hp = np.full(n, np.nan)
        self.lon = np.full(n, np.nan)
        i = G.idx(d.index)
        ok = i >= 0
        self.hp[i[ok]] = hp.to_numpy()[ok]
        self.lon[i[ok]] = d.lon.astype(float).to_numpy()[ok]
        # fill longitude within days (legacy files give one value per day already broadcast)
        self.lon = pd.Series(self.lon).ffill(limit=G.NDAY).bfill(limit=G.NDAY).to_numpy()
        self.first = int(i[ok].min())
        self.gen = "R" if name in GOESR else "L"

    def get(self, a, b, arr="hp"):
        x = getattr(self, arr)
        out = np.full(b - a, np.nan)
        lo, hi = max(a, 0), min(b, len(x))
        if hi > lo:
            out[lo - a:hi - a] = x[lo:hi]
        return out


def load_sats(names=None):
    names = names or [p.stem.replace("hp5_", "") for p in sorted(GD.glob("hp5_g*.parquet"))]
    return {n: Sat(n) for n in names}


def quiet_ref(sat, day_starts, lon_evt, min_days=3, cov=0.8, dlon=1.5):
    """Median UT-slot Hp over the quiet days (day_starts: Timestamps at 00 UT)."""
    rows = []
    for d0 in day_starts:
        a = int(G.idx(d0)[0])
        h = sat.get(a, a + G.NDAY)
        lo = np.nanmedian(sat.get(a, a + G.NDAY, "lon")) if np.isfinite(sat.get(a, a + G.NDAY, "lon")).any() else np.nan
        if np.isfinite(h).mean() < cov or not np.isfinite(lo) or abs(lo - lon_evt) > dlon:
            continue
        rows.append(h)
    if len(rows) < min_days:
        return None, len(rows)
    return G.smooth_circ(np.nanmedian(np.vstack(rows), 0)), len(rows)


def prevday_ref(sat, f_start_i, cov=0.8):
    """Reference from the 24 h before forcing start, by UT slot (the '24-h difference' baseline)."""
    a = f_start_i - G.NDAY
    h = sat.get(a, f_start_i)
    if np.isfinite(h).mean() < cov:
        return None
    slots = (np.arange(a, f_start_i) % G.NDAY)
    r = np.full(G.NDAY, np.nan)
    r[slots] = h
    return G.smooth_circ(r)



SECT = {"ND": (18, 6), "DU": (15, 21), "NI": (21, 3), "DA": (3, 9), "NO": (9, 15), "DD": (12, 24), "ALL": (0, 24)}
WINS = {"10_48": (10, 48), "10_24": (10, 24), "24_48": (24, 48)}
MINH = {"10_48": 3, "10_24": 3, "24_48": 3}  # the primary contrast requires >= 6 h at 10-48 h (analyze.py)
SEA_H = (-12, 72)


def in_sec(m, s):
    a, b = SECT[s]
    if s == "ALL":
        return np.ones_like(m, bool)
    return (m >= a) & (m < b) if a < b else (m >= a) | (m < b)


def sec4(m):
    """Four 6-h sectors centred on 00, 06, 12, 18 MLT (as SMR00/06/12/18)."""
    return np.select([(m >= 21) | (m < 3), (m >= 3) & (m < 9), (m >= 9) & (m < 15)], ["NI", "DA", "NO"], "DU")


def events():
    ev, edges = add_f(evc_common("SMR"))
    return ev.reset_index(drop=True), edges


def main():
    t0 = time.time()
    ev, edges = events()
    sats = load_sats()
    print("sats", {k: (str(G.T0 + v.first * G.STEP)[:10], str(G.T0 + (len(v.hp) - 1) * G.STEP)[:10]) for k, v in sats.items()}, flush=True)
    smed = G.sme_daily()
    base = load_5min(["SMR", "SMR00", "SMR06", "SMR12", "SMR18", "sqrtP", "SYM_H"], 1995, 2026)
    bi = G.idx(base.index)
    nb = int(bi.max()) + 1
    B = {c: np.full(nb, np.nan) for c in base.columns}
    for c in base.columns:
        B[c][bi[bi >= 0]] = base[c].to_numpy(float)[bi >= 0]
    del base

    def bget(c, a, b):
        out = np.full(b - a, np.nan)
        lo, hi = max(a, 0), min(b, nb)
        out[lo - a:hi - a] = B[c][lo:hi]
        return out

    rows, sea = [], []
    for k, e in ev.iterrows():
        fs, fe = G.idx(e.f_start)[0], G.idx(e.f_end)[0]
        ws, we = G.idx(e.w_start)[0], G.idx(e.w_end)[0]
        a, b = fs - 12 * 24, fe + 72 * 12 + 1           # 1 day before f_start .. f_end + 72 h
        t = G.T0 + G.STEP * np.arange(a, b)
        rel = (np.arange(a, b) - fe) / 12.0              # hours from f_end
        valid_time = np.arange(a, b) <= we               # exclude the next event's window
        qd = G.quiet_days(smed, e.f_start)
        smr = bget("SMR", a, b) - e.smr_base
        sP = bget("sqrtP", a, b)
        smr_sec = {s: bget(f"SMR{s}", a, b) for s in ("00", "06", "12", "18")}
        for sn, S in sats.items():
            if b < S.first or a >= len(S.hp):
                continue
            hp = S.get(a, b)
            if np.isfinite(hp).sum() < 24:
                continue
            lon = S.get(a, b, "lon")
            lon_e = np.nanmedian(lon[(rel >= -2) & (rel <= 48)]) if np.isfinite(lon[(rel >= -2) & (rel <= 48)]).any() else np.nan
            if not np.isfinite(lon_e):
                continue
            # satellite drifting (relocation): skip
            lw = lon[(rel >= -30) & (rel <= 48)]
            if np.nanmax(lw) - np.nanmin(lw) > 1.5:
                continue
            m = G.mlt(t, np.where(np.isfinite(lon), lon, lon_e))
            slot = np.arange(a, b) % G.NDAY
            refq, nq = quiet_ref(S, qd, lon_e)
            refp = prevday_ref(S, fs)
            r = {"event": int(e.event), "sat": sn, "gen": S.gen, "lon": float(lon_e), "nq": nq}
            pre_m = (np.arange(a, b) >= ws) & (np.arange(a, b) <= fs)
            for tag, ref in (("q", refq), ("p", refp)):
                if ref is None:
                    continue
                d = hp - ref[slot]
                pv = d[pre_m]
                r[f"{tag}_pre"] = float(np.nanmean(pv)) if np.isfinite(pv).sum() >= 12 else np.nan
                pk = (rel >= -2) & (rel <= 2)
                r[f"{tag}_peak"] = float(np.nanmean(d[pk])) if np.isfinite(d[pk]).sum() >= 24 else np.nan
                for wn, (w0, w1) in WINS.items():
                    tw = (rel >= w0) & (rel < w1) & valid_time
                    for sc in SECT:
                        mm = tw & in_sec(m, sc) & np.isfinite(d)
                        ok = mm.sum() >= MINH[wn] * 12
                        r[f"{tag}_L_{sc}_{wn}"] = float(d[mm].mean()) if ok else np.nan
                        if tag == "q":
                            r[f"n_{sc}_{wn}"] = int(mm.sum())
                            if ok:  # SMR and pressure over the same samples
                                r[f"smr_{sc}_{wn}"] = float(np.nanmean(smr[mm]))
                                r[f"sP_{sc}_{wn}"] = float(np.nanmean(sP[mm]))
                if tag == "q":  # untruncated variant: samples after w_end (next event) kept
                    for sc in ("ND", "ALL", "NI", "DU", "DA", "NO"):
                        mm = (rel >= 10) & (rel < 48) & in_sec(m, sc) & np.isfinite(d)
                        r[f"u_L_{sc}_10_48"] = float(d[mm].mean()) if mm.sum() >= 72 else np.nan
                    r["sP_pre"] = float(np.nanmean(sP[pre_m])) if np.isfinite(sP[pre_m]).any() else np.nan
                    r["smr_peak"] = float(np.nanmean(smr[pk]))
                    # hourly SEA rows
                    if np.isfinite(r["q_pre"]):
                        hh = np.floor(rel).astype(int)
                        sel = (hh >= SEA_H[0]) & (hh < SEA_H[1]) & valid_time & np.isfinite(d)
                        if sel.any():
                            df = pd.DataFrame({"h": hh[sel], "v": d[sel] - r["q_pre"], "sec": sec4(m[sel]),
                                               "smr": smr[sel]})
                            ss = np.select([df.sec == "NI", df.sec == "DA", df.sec == "NO"], ["00", "06", "12"], "18")
                            df["smrs"] = np.array([smr_sec[x][i] for x, i in zip(ss, np.where(sel)[0])]) - e.smr_base
                            g = df.groupby(["h", "sec"]).agg(v=("v", "mean"), smr=("smr", "mean"),
                                                             smrs=("smrs", "mean"), n=("v", "size")).reset_index()
                            g = g[g.n >= 6]
                            g["event"], g["sat"] = int(e.event), sn
                            sea.append(g)
            rows.append(r)
        if k % 250 == 0:
            print(f"{k}/{len(ev)} events, {len(rows)} event-sat rows, {time.time() - t0:.0f} s", flush=True)
    R = pd.DataFrame(rows)
    S_ = pd.concat(sea, ignore_index=True) if sea else pd.DataFrame()
    R.to_parquet(GD / "event_satellite.parquet")
    S_.to_parquet(GD / "epoch_hourly.parquet")
    ev.to_parquet(GD / "events.parquet")
    print("done", len(R), "rows", len(S_), "sea rows", f"{time.time() - t0:.0f} s", "edges", edges, flush=True)


if __name__ == "__main__":
    main()
