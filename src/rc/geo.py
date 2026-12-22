"""Geometry and quiet-day helpers shared by the single-station and geosynchronous-orbit tests.

- centred-dipole magnetic local time (`mlt` for a point on the geographic equator, `mlt_station` for a
  station at any latitude) and solar zenith angle (`sza`);
- quiet days: the 5 days with the lowest daily mean SME in the 27 days before an event (`sme_daily`,
  `quiet_days`), and a circular running mean over the 5-min slots of the day (`smooth_circ`);
- propensity weights for a two-group contrast (`ipw_w`).

Times are indexed on a regular 5-min grid from T0 (`idx`).
"""
import numpy as np
import pandas as pd

T0 = pd.Timestamp("1995-01-01")
STEP = pd.Timedelta("5min")
NDAY = 288

# centred-dipole north pole (geographic lat, lon), IGRF; linear interpolation in time
_POLE = {1995: (79.3, -71.4), 2000: (79.6, -71.6), 2005: (79.8, -71.8), 2010: (80.1, -72.2),
         2015: (80.4, -72.6), 2020: (80.7, -72.7), 2025: (80.8, -72.8), 2030: (80.9, -72.9)}


def idx(t):
    """5-min grid index of time(s) t from T0."""
    return ((pd.DatetimeIndex(np.atleast_1d(t)) - T0) // STEP).to_numpy()


def pole(year):
    """Geographic latitude and longitude (rad) of the centred-dipole north pole at decimal year(s)."""
    ys = np.array(sorted(_POLE))
    la = np.interp(year, ys, [_POLE[y][0] for y in ys])
    lo = np.interp(year, ys, [_POLE[y][1] for y in ys])
    return np.radians(la), np.radians(lo)


def _mag_lon(lat, lon, plat, plon):
    """Centred-dipole magnetic longitude (rad) of geographic (lat, lon) (rad)."""
    x, y, z = np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)
    # rotate about z by -plon, then about y by -(90 - plat)
    c, s = np.cos(-plon), np.sin(-plon)
    x1, y1 = c * x - s * y, s * x + c * y
    th = -(np.pi / 2 - plat)
    c, s = np.cos(th), np.sin(th)
    x2 = c * x1 + s * z
    return np.arctan2(y1, x2)


def _sun(t):
    """Solar declination (rad) and equation of time (min) from the day of year (Spencer series)."""
    doy = t.dayofyear.to_numpy() + (t.hour.to_numpy() + t.minute.to_numpy() / 60) / 24
    g = 2 * np.pi / 365.25 * (doy - 1)
    dec = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
           + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eot = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g)
                    - 0.040849 * np.sin(2 * g))
    return dec, eot


def mlt(times, glon_deg):
    """Magnetic local time (h) of a point at geographic latitude 0 and longitude glon (deg E)."""
    t = pd.DatetimeIndex(times)
    yr = t.year + t.dayofyear / 365.25
    plat, plon = pole(np.asarray(yr, float))
    dec, eot = _sun(t)
    ut = t.hour.to_numpy() + t.minute.to_numpy() / 60 + t.second.to_numpy() / 3600
    sslon = np.radians(-15 * (ut - 12) - eot / 4)
    ml_p = _mag_lon(np.zeros_like(sslon), np.radians(np.asarray(glon_deg, float)), plat, plon)
    ml_s = _mag_lon(dec, sslon, plat, plon)
    return (12 + np.degrees(ml_p - ml_s) / 15) % 24


def mlt_station(times, glat, glon):
    """Centred-dipole magnetic local time (h) of a station at geographic (glat, glon) deg."""
    t = pd.DatetimeIndex(times)
    yr = t.year + t.dayofyear / 365.25
    plat, plon = pole(np.asarray(yr, float))
    dec, eot = _sun(t)
    ut = t.hour.to_numpy() + t.minute.to_numpy() / 60
    sslon = np.radians(-15 * (ut - 12) - eot / 4)
    ml_p = _mag_lon(np.full_like(sslon, np.radians(glat)), np.full_like(sslon, np.radians(glon)), plat, plon)
    ml_s = _mag_lon(dec, sslon, plat, plon)
    return (12 + np.degrees(ml_p - ml_s) / 15) % 24


def sza(times, glat, glon):
    """Solar zenith angle (deg) at geographic (glat, glon) deg."""
    t = pd.DatetimeIndex(times)
    dec, eot = _sun(t)
    ut = t.hour.to_numpy() + t.minute.to_numpy() / 60
    ha = np.radians(15 * (ut - 12) + glon + eot / 4)
    la = np.radians(glat)
    c = np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def smooth_circ(r, w=13):
    """Circular running mean over w slots ignoring NaN."""
    k = np.ones(w)
    v = np.where(np.isfinite(r), r, 0.0)
    m = np.isfinite(r).astype(float)
    pad = w // 2
    vv = np.concatenate([v[-pad:], v, v[:pad]])
    mm = np.concatenate([m[-pad:], m, m[:pad]])
    num = np.convolve(vv, k, "valid")
    den = np.convolve(mm, k, "valid")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den >= w / 2, num / den, np.nan)


def sme_daily():
    """Daily mean SME with >= 80% coverage (5-min base)."""
    from rc.data import load_5min
    s = load_5min(["SME"], 1995, 2026)["SME"]
    g = s.resample("1D").agg(["mean", "count"])
    return g["mean"].where(g["count"] >= 0.8 * NDAY)


def quiet_days(sme_d, f_start, n=5):
    """The n days with the lowest daily mean SME in the 27 days before f_start (at least 10 valid days)."""
    dd = sme_d.loc[f_start.normalize() - pd.Timedelta("27D"):f_start.normalize() - pd.Timedelta("1D")].dropna()
    if len(dd) < 10:
        return []
    return list(dd.nsmallest(n).index)


def _logit(X, y, iters=50):
    X = np.column_stack([np.ones(len(X)), X])
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p_ = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        W = p_ * (1 - p_)
        b += np.linalg.solve(X.T @ (X * W[:, None]) + 1e-6 * np.eye(X.shape[1]), X.T @ (y - p_))
    return 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))


def ipw_w(X, is3):
    """Inverse-propensity weights (logistic model on standardized X, propensities clipped to 0.05-0.95)
    for the contrast of the group is3 against the rest."""
    Z = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
    ps = np.clip(_logit(Z, is3.astype(float)), 0.05, 0.95)
    return np.where(is3, 1 / ps, 1 / (1 - ps))
