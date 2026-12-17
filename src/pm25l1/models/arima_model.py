"""ARIMA(5,1,2) per site (order published by Badouch and Belhoucine, 2026), statsmodels.

Deviation from the source (D25): the source refits on the last 200 points at every step
of a 500-step test. Here the parameters are estimated once on the training block (for
validation forecasts) and once on training + validation (for test forecasts), as for every
other model; the Kalman filter then runs over the whole series with the parameters fixed,
so each h-step forecast from origin t uses exactly the observations up to t. Missing hours
are handled by the filter. The h-step forecast is Z T^(h-1) a(t+1|t), computed for all
origins at once; tests/ checks it against statsmodels' own forecast.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from . import Result, Timer


_CACHE: dict = {}


def _fit(y: np.ndarray, order, key=None):
    """Maximum-likelihood fit; cached by (site, fit end, order) because the fit does not
    depend on the horizon, so h = 1, 6, 24 share one estimate per site and block."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    if key is not None and key in _CACHE:
        return _CACHE[key]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = SARIMAX(y, order=tuple(order), trend="n").fit(disp=False, maxiter=200)
    if key is not None:
        _CACHE[key] = res
    return res


def hstep_forecasts(res_fixed, origins_idx: np.ndarray, h: int) -> np.ndarray:
    """Forecast of y(t + h) from data up to t, for every t in `origins_idx` (0-based)."""
    fr = res_fixed.filter_results
    T = fr.transition[:, :, 0]
    Z = fr.design[:, :, 0]
    a = fr.predicted_state[:, origins_idx + 1]          # a(t+1 | t)
    M = np.linalg.matrix_power(T, h - 1)
    d = fr.obs_intercept[:, 0] if fr.obs_intercept.shape[1] == 1 else 0.0
    return (Z @ M @ a).ravel() + d


def run_arima(design, panel: pd.DataFrame, mcfg: dict) -> Result:
    order = mcfg["models"]["arima"]["order"]
    h = design.horizon
    fr = design.frame
    tr_end, va_end = design.bounds["train"][1], design.bounds["validation"][1]
    val_pred = np.full(int((fr["block"] == "validation").sum()), np.nan)
    test_pred = np.full(int((fr["block"] == "test").sum()), np.nan)
    va_rows = fr.index[fr["block"] == "validation"]
    te_rows = fr.index[fr["block"] == "test"]
    va_pos = {r: i for i, r in enumerate(va_rows)}
    te_pos = {r: i for i, r in enumerate(te_rows)}
    params = {}
    with Timer() as t:
        for (city, site), g in panel.groupby(["city", "site"], sort=True):
            g = g.sort_values("ts")
            ts = g["ts"].to_numpy()
            y = g["pm25"].to_numpy(float)
            idx_of = pd.Series(np.arange(len(ts)), index=pd.DatetimeIndex(ts))
            for part, fit_end, rows, pos, out in (("validation", tr_end, va_rows, va_pos, val_pred),
                                                  ("test", va_end, te_rows, te_pos, test_pred)):
                n_fit = int(idx_of[fit_end]) + 1
                res = _fit(y[:n_fit], order, key=(city, site, str(fit_end), tuple(order), n_fit))
                params[f"{city}/{site}/{part}"] = [round(float(v), 6) for v in res.params]
                full = res.apply(y, refit=False)
                sub = fr.loc[rows]
                sub = sub[(sub["city"] == city) & (sub["site"] == site)]
                if sub.empty:
                    continue
                oi = idx_of[pd.DatetimeIndex(sub["origin"])].to_numpy()
                f = hstep_forecasts(full, oi, h)
                for r, v in zip(sub.index, f):
                    out[pos[r]] = v
    return Result("arima", np.maximum(val_pred, 0.0), np.maximum(test_pred, 0.0),
                  params={"order": order}, runtime_s=t.s, extra={"fitted_params": params}).check(design)
