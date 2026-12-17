"""Leakage-safe construction of direct multi-horizon design matrices.

For a forecast origin t and horizon h the target is y(t + h) and every feature uses
information observable at t at the latest:
  * own-site PM2.5 at t - L for L >= 0;
  * other sites' PM2.5 at t - L for L >= cross_site_min_lag (1 h by default, D9 and D13);
  * covariates observed at t - L for L >= 0 (no future weather; the data hold no forecasts);
  * calendar terms of the origin and of the target hour (known in advance).
Inputs may be forward-filled within a site for at most `forward_fill_limit` hours; forward
filling looks backwards only. Targets are never filled: rows whose target is missing are
kept with target = NaN and must be dropped from fitting and scoring by the caller.

The panel must be a complete hourly grid per site (as produced by pm25l1.build).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


class LeakageError(ValueError):
    pass


@dataclass(frozen=True)
class FrameSpec:
    horizon: int
    own_lags: tuple[int, ...] = (0, 1, 2, 3, 6, 12, 23)
    own_rolling: tuple[int, ...] = ()          # means over the last W hours, ending at t
    cross_lags: tuple[int, ...] = (1,)
    covariates: tuple[str, ...] = ()
    covariate_lags: tuple[int, ...] = (0,)
    categorical: tuple[str, ...] = ()
    forward_fill_limit: int = 3
    rules: dict = field(default_factory=lambda: {
        "own_site_min_lag_hours": 0, "cross_site_min_lag_hours": 1, "covariate_min_lag_hours": 0})

    def validate(self) -> None:
        if self.horizon < 1:
            raise LeakageError("horizon must be >= 1")
        if min(self.own_lags, default=0) < self.rules["own_site_min_lag_hours"]:
            raise LeakageError("own-site lag below the allowed minimum")
        if self.cross_lags and min(self.cross_lags) < self.rules["cross_site_min_lag_hours"]:
            raise LeakageError("cross-site lag below the allowed minimum (hour-label ambiguity)")
        if self.covariate_lags and min(self.covariate_lags) < self.rules["covariate_min_lag_hours"]:
            raise LeakageError("covariate lag below the allowed minimum")


def _check_grid(panel: pd.DataFrame) -> None:
    for (city, site), g in panel.groupby(["city", "site"], sort=False):
        d = g["ts"].diff().dropna()
        if not (d == pd.Timedelta("1h")).all():
            raise LeakageError(f"{city}/{site}: panel is not a complete hourly grid; lags would misalign")


def make_direct_frame(panel: pd.DataFrame, spec: FrameSpec) -> pd.DataFrame:
    spec.validate()
    panel = panel.sort_values(["city", "site", "ts"], kind="mergesort").reset_index(drop=True)
    _check_grid(panel)
    lim = spec.forward_fill_limit
    grp = panel.groupby(["city", "site"], sort=False)

    filled_pm = grp["pm25"].ffill(limit=lim) if lim else panel["pm25"]
    out = panel[["dataset", "city", "site", "ts"]].copy()
    out = out.rename(columns={"ts": "origin"})
    out["target_ts"] = out["origin"] + pd.Timedelta(hours=spec.horizon)
    out["y"] = grp["pm25"].shift(-spec.horizon)           # raw target, never filled
    out["pm25_raw_t"] = panel["pm25"]                     # for persistence and masks

    tmp = panel[["city", "site"]].copy()
    tmp["pm"] = filled_pm
    g2 = tmp.groupby(["city", "site"], sort=False)["pm"]
    for L in spec.own_lags:
        out[f"pm25_lag{L}"] = g2.shift(L)
    for W in spec.own_rolling:
        # window [t - W + 1, t]; mean of the available (forward-filled) values
        out[f"pm25_roll{W}"] = g2.transform(lambda s: s.rolling(W, min_periods=1).mean()).to_numpy()

    # Cross-site: mean of the other sites in the same city at t - L (L >= 1).
    if spec.cross_lags:
        wide = tmp.assign(ts=panel["ts"]).pivot(index=["city", "ts"], columns="site", values="pm")
        city_sum = wide.sum(axis=1, min_count=1)
        city_cnt = wide.notna().sum(axis=1)
        key = pd.MultiIndex.from_arrays([panel["city"], panel["ts"]])
        s_all = city_sum.reindex(key).to_numpy()
        n_all = city_cnt.reindex(key).to_numpy()
        own = tmp["pm"].to_numpy()
        own_ok = ~np.isnan(own)
        others_sum = s_all - np.where(own_ok, own, 0.0)
        others_n = n_all - own_ok.astype(int)
        others_mean = pd.Series(np.where(others_n > 0, others_sum / np.maximum(others_n, 1), np.nan))
        for L in spec.cross_lags:
            out[f"pm25_others_lag{L}"] = others_mean.groupby([panel["city"], panel["site"]], sort=False).shift(L).to_numpy()

    for col in spec.covariates:
        x = grp[col].ffill(limit=lim) if lim else panel[col]
        gx = x.groupby([panel["city"], panel["site"]], sort=False)
        for L in spec.covariate_lags:
            out[f"{col}_lag{L}"] = gx.shift(L).to_numpy()
    for col in spec.categorical:
        x = grp[col].ffill(limit=lim) if lim else panel[col]
        out[f"{col}_lag0"] = x.to_numpy()

    # Calendar terms (deterministic, known in advance).
    out["origin_hour"] = out["origin"].dt.hour.astype("int8")
    out["target_hour"] = out["target_ts"].dt.hour.astype("int8")
    out["target_month"] = out["target_ts"].dt.month.astype("int8")
    out["target_dow"] = out["target_ts"].dt.dayofweek.astype("int8")
    return out


# ---------------------------------------------------------------------------
# Chronological split with a horizon embargo
# ---------------------------------------------------------------------------
def split_bounds(start: str, end: str, fractions: dict) -> dict:
    """Boundaries of the 70/15/15 split of an hourly window (whole hours)."""
    grid = pd.date_range(start, end, freq="h")
    n = len(grid)
    n_tr = int(np.floor(fractions["train"] * n))
    n_va = int(np.floor(fractions["validation"] * n))
    return {
        "n_hours": n,
        "train": (grid[0], grid[n_tr - 1]),
        "validation": (grid[n_tr], grid[n_tr + n_va - 1]),
        "test": (grid[n_tr + n_va], grid[-1]),
    }


def assign_split(frame: pd.DataFrame, bounds: dict) -> pd.Series:
    """Label each row by where its *target* hour falls; an origin is usable in a block
    only when its target lies in the same block (horizon embargo)."""
    lab = pd.Series(pd.NA, index=frame.index, dtype="string")
    for part in ("train", "validation", "test"):
        lo, hi = bounds[part]
        in_target = frame["target_ts"].between(lo, hi)
        in_origin = frame["origin"].between(lo, hi) if part == "train" else frame["origin"] >= lo
        lab[in_target & in_origin] = part
    return lab
