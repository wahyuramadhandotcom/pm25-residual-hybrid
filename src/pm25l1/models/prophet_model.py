"""Prophet per site and horizon (Gondal et al., 2025), with origin-time regressors only (D26).

Gondal et al. fit Prophet with pollutant regressors at the target time, which a forecaster
cannot know in advance. Here the series is indexed by the target time t + h, and the extra
regressors are values observed at the origin t (own PM2.5 at t and t-1, its 24-hour mean),
so the model is a direct h-step forecaster under the same information set as the others.
Daily, weekly and yearly seasonality; changepoint prior scale chosen on pooled validation
RMSE; refit on training + validation; uncertainty sampling off.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import Result, Timer


def _quiet():
    for name in ("cmdstanpy", "prophet", "prophet.plot"):
        lg = logging.getLogger(name)
        lg.setLevel(logging.ERROR)
        lg.disabled = True


def _fit_predict(fit: pd.DataFrame, ev: pd.DataFrame, regs, cps, seed):
    from prophet import Prophet
    m = Prophet(changepoint_prior_scale=cps, daily_seasonality=True, weekly_seasonality=True,
                yearly_seasonality=True, uncertainty_samples=0)
    for r in regs:
        m.add_regressor(r)
    np.random.seed(seed)                 # MAP fit (L-BFGS) is deterministic; set for safety
    m.fit(fit[["ds", "y", *regs]])
    return m.predict(ev[["ds", *regs]])["yhat"].to_numpy()


def run_prophet(design, mcfg: dict, seed: int = 42) -> Result:
    _quiet()
    cfgp = mcfg["models"]["prophet"]
    regs = list(cfgp["regressors"])
    fr = design.frame.rename(columns={"target_ts": "ds"})
    va = fr["block"] == "validation"
    te = fr["block"] == "test"
    tr = fr["block"] == "train"
    tv = tr | va
    with Timer() as t:
        best = (np.inf, None, None)
        for cps in cfgp["changepoint_prior_scale"]:
            pv = np.full(int(va.sum()), np.nan)
            vidx = {r: i for i, r in enumerate(fr.index[va])}
            for code, g in fr.groupby("site_code"):
                f, e = g[tr[g.index]], g[va[g.index]]
                if e.empty:
                    continue
                p = _fit_predict(f, e, regs, cps, seed)
                for r, v in zip(e.index, p):
                    pv[vidx[r]] = v
            pv = np.maximum(pv, 0.0)
            rmse = float(np.sqrt(np.mean((fr.loc[va, "y"].to_numpy() - pv) ** 2)))
            if rmse < best[0]:
                best = (rmse, cps, pv)
        cps = best[1]
        pt = np.full(int(te.sum()), np.nan)
        tidx = {r: i for i, r in enumerate(fr.index[te])}
        for code, g in fr.groupby("site_code"):
            f, e = g[tv[g.index]], g[te[g.index]]
            if e.empty:
                continue
            p = _fit_predict(f, e, regs, cps, seed)
            for r, v in zip(e.index, p):
                pt[tidx[r]] = v
    return Result("prophet", best[2], np.maximum(pt, 0.0), params={"changepoint_prior_scale": cps,
                  "regressors": regs}, runtime_s=t.s).check(design)
