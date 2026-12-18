"""Physical and upwind inputs of Stage 2b (decision D33).

Every quantity uses values at or before the origin t of the same site, after the same
past-only forward fill as the D20 matrix; other sites enter at t - 1 only (D9, D13).
The functions take the panel sorted by (city, site, ts), as `make_direct_frame` sorts it,
and return frames aligned row by row with that order.

F1 (2b-1)
  pres_tend24      PRES(t) - PRES(t - 24)
  wind_u, wind_v   -ws sin(theta), -ws cos(theta); theta = direction the wind comes from
  dewpt_dep        TEMP(t) - DEWP(t)
  rain_sum6/24     precipitation over [t - 5, t] / [t - 23, t]; missing when fewer than half
                   of the hours are observed
Upwind (2b-1 option)
  pm25_upwind_lag1 inverse-distance, wind-aligned mean of the other sites' PM2.5 at t - 1
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import LeakageError

COMPASS16 = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
             "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
CBWD = {"NE": 45.0, "SE": 135.0, "SW": 225.0, "NW": 315.0}

# Column names per dataset (UCI 501 and UCI 394 use different covariates).
COLUMNS = {
    "bj12": {"pres": "PRES", "temp": "TEMP", "dewp": "DEWP", "rain": "RAIN", "wind": "wd",
             "speed": "WSPM"},
    "five": {"pres": "PRES", "temp": "TEMP", "dewp": "DEWP", "rain": "precipitation",
             "wind": "cbwd", "speed": "Iws"},
}
PM_DERIVED_PREFIXES = ("pm25_lag", "pm25_roll", "pm25_others_lag", "pm25_upwind_lag")


def _check_sorted(panel: pd.DataFrame) -> None:
    key = panel[["city", "site", "ts"]]
    if not key.equals(key.sort_values(["city", "site", "ts"], kind="mergesort")):
        raise LeakageError("panel must be sorted by city, site, ts")


def wind_degrees(values: pd.Series, kind: str) -> tuple[pd.Series, pd.Series]:
    """Direction the wind comes from (degrees) and a calm flag (UCI 394 'cv')."""
    v = values.astype("string")
    if kind == "wd":
        deg = v.map({k: i * 22.5 for i, k in enumerate(COMPASS16)}).astype(float)
        calm = pd.Series(False, index=v.index)
    else:
        deg = v.map(CBWD).astype(float)
        calm = (v == "cv").fillna(False).astype(bool)
    return deg, calm


def physical_frame(panel: pd.DataFrame, name: str, ffill_limit: int,
                   rain_windows: tuple[int, ...] = (6, 24), pres_lag: int = 24) -> pd.DataFrame:
    """F1 inputs at each (site, t), aligned with the sorted panel."""
    _check_sorted(panel)
    c = COLUMNS[name]
    keys = [panel["city"], panel["site"]]
    g = panel.groupby(["city", "site"], sort=False)

    def ff(col):
        return g[col].ffill(limit=ffill_limit) if ffill_limit else panel[col]

    out = pd.DataFrame(index=panel.index)
    pres = ff(c["pres"])
    out[f"pres_tend{pres_lag}"] = pres - pres.groupby(keys, sort=False).shift(pres_lag)
    out["dewpt_dep"] = ff(c["temp"]) - ff(c["dewp"])

    wind_raw = g[c["wind"]].ffill(limit=ffill_limit) if ffill_limit else panel[c["wind"]]
    deg, calm = wind_degrees(wind_raw, c["wind"])
    if name == "five":
        # Iws is the wind speed cumulated while the direction class stays the same; the
        # hourly speed is the increment, or the value itself after a change of class.
        iws = panel[c["speed"]].astype(float)
        cb = panel[c["wind"]].astype("string")
        prev_iws = iws.groupby(keys, sort=False).shift(1)
        prev_cb = cb.groupby(keys, sort=False).shift(1)
        same = (cb == prev_cb).fillna(False).astype(bool) & prev_iws.notna() & (iws >= prev_iws)
        ws = pd.Series(np.where(same, iws - prev_iws, iws), index=panel.index)
        ws = ws.groupby(keys, sort=False).ffill(limit=ffill_limit) if ffill_limit else ws
    else:
        ws = ff(c["speed"])
    rad = np.deg2rad(deg)
    u = -ws * np.sin(rad)
    v = -ws * np.cos(rad)
    out["wind_u"] = u.where(~calm, 0.0).where(ws.notna())
    out["wind_v"] = v.where(~calm, 0.0).where(ws.notna())

    rain = ff(c["rain"]).astype(float)
    for W in rain_windows:
        out[f"rain_sum{W}"] = rain.groupby(keys, sort=False).transform(
            lambda s: s.rolling(W, min_periods=(W + 1) // 2).sum()).to_numpy()
    return out


def _bearing_distance(coords: dict) -> tuple[list, np.ndarray, np.ndarray]:
    """Initial bearing (degrees from north, clockwise) and great-circle distance (km)
    from every site (row) to every other site (column)."""
    names = sorted(coords)
    lat = np.deg2rad(np.array([coords[n]["lat"] for n in names]))
    lon = np.deg2rad(np.array([coords[n]["lon"] for n in names]))
    dlon = lon[None, :] - lon[:, None]
    y = np.sin(dlon) * np.cos(lat[None, :])
    x = np.cos(lat[:, None]) * np.sin(lat[None, :]) - np.sin(lat[:, None]) * np.cos(lat[None, :]) * np.cos(dlon)
    bearing = (np.rad2deg(np.arctan2(y, x)) + 360.0) % 360.0
    a = np.sin((lat[None, :] - lat[:, None]) / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2) ** 2
    dist = 2 * 6371.0 * np.arcsin(np.sqrt(a))
    return names, bearing, dist


def upwind_frame(panel: pd.DataFrame, name: str, coords: dict, ffill_limit: int,
                 lag: int = 1) -> pd.DataFrame:
    """pm25_upwind_lag{lag}: weights w_j = max(0, cos(beta_sj - theta_s(t))) / d_sj applied to
    the other sites' PM2.5 at t - lag (lag >= 1, D9). One city per call of the inner loop."""
    if lag < 1:
        raise LeakageError("other sites may enter at t - 1 at the latest (D9)")
    _check_sorted(panel)
    c = COLUMNS[name]
    g = panel.groupby(["city", "site"], sort=False)
    pm = g["pm25"].ffill(limit=ffill_limit) if ffill_limit else panel["pm25"]
    wind_raw = g[c["wind"]].ffill(limit=ffill_limit) if ffill_limit else panel[c["wind"]]
    deg, calm = wind_degrees(wind_raw, c["wind"])
    res = pd.Series(np.nan, index=panel.index)
    for city, idx_city in panel.groupby("city", sort=False).indices.items():
        sub_sites = list(dict.fromkeys(panel["site"].to_numpy()[idx_city]))
        missing = [s for s in sub_sites if s not in coords.get(city, {})]
        if missing:
            raise KeyError(f"no coordinates for {city}: {missing}")
        names, bearing, dist = _bearing_distance({s: coords[city][s] for s in sub_sites})
        pos = {s: i for i, s in enumerate(names)}
        ts = panel["ts"].to_numpy()[idx_city]
        site_arr = panel["site"].to_numpy()[idx_city]
        grid = pd.DatetimeIndex(np.unique(ts))
        # PM2.5 matrix (time x site) shifted by `lag` hours: row t holds PM(t - lag)
        wide = pd.DataFrame(index=grid, columns=names, dtype=float)
        for s in names:
            m = site_arr == s
            wide.loc[pd.DatetimeIndex(ts[m]), s] = pm.to_numpy()[idx_city][m]
        lagged = wide.shift(lag).to_numpy(float)
        row_t = grid.get_indexer(pd.DatetimeIndex(ts))
        theta = deg.to_numpy()[idx_city]
        is_calm = calm.to_numpy()[idx_city]
        out = np.full(len(idx_city), np.nan)
        for s in names:
            m = np.nonzero(site_arr == s)[0]
            i = pos[s]
            others = [j for j in range(len(names)) if j != i]
            th = theta[m]
            ang = np.deg2rad(bearing[i, others][None, :] - th[:, None])
            w = np.maximum(np.cos(ang), 0.0) / dist[i, others][None, :]
            x = lagged[row_t[m]][:, others]
            w = np.where(np.isnan(x), 0.0, w)
            num = np.nansum(w * np.nan_to_num(x), axis=1)
            den = w.sum(axis=1)
            val = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
            val[np.isnan(th) | is_calm[m]] = np.nan
            out[m] = val
        res.iloc[idx_city] = out
    return pd.DataFrame({f"pm25_upwind_lag{lag}": res.to_numpy()}, index=panel.index)


def pm_derived_columns(columns) -> list[str]:
    """PM2.5-derived inputs that are log1p-transformed with a log1p target (D33)."""
    return [c for c in columns if c.startswith(PM_DERIVED_PREFIXES) and not c.endswith("_isna")]
