"""Reference forecasts and pooled tabular models (one model for all sites of a dataset).

Tabular models receive the identical imputed feature matrix of `Design` and go through
the published AR-LRX protocol runner `P.run_model` (tuning on validation only, refit on
training + validation, test touched once, predictions clipped at zero).
"""
from __future__ import annotations

import numpy as np

from . import Result, Timer


def _blocks(design):
    fr = design.frame
    return fr[fr["block"] == "validation"], fr[fr["block"] == "test"]


def persistence(design) -> Result:
    va, te = _blocks(design)
    return Result("persistence", va["pm25_lag0"].to_numpy(float), te["pm25_lag0"].to_numpy(float)).check(design)


def seasonal_naive_24(design, panel, ffill_limit: int = 3) -> Result:
    """y(t + h - 24): the same hour one day before the target (known at the origin for
    h <= 24), read from the panel with the same past-only forward fill as the features;
    when that value is still missing, y(t) is used and the rows are counted."""
    import pandas as pd
    h = design.horizon
    if h > 24:
        raise ValueError("seasonal naive defined for h <= 24")
    p = panel.sort_values(["city", "site", "ts"], kind="mergesort")
    filled = p.groupby(["city", "site"], sort=False)["pm25"].ffill(limit=ffill_limit)
    lookup = pd.Series(filled.to_numpy(), index=pd.MultiIndex.from_arrays([p["city"], p["site"], p["ts"]]))
    va, te = _blocks(design)
    out, fb = [], 0
    for part in (va, te):
        key = pd.MultiIndex.from_arrays([part["city"], part["site"], part["target_ts"] - pd.Timedelta(hours=24)])
        v = lookup.reindex(key).to_numpy(float)
        miss = np.isnan(v)
        v[miss] = part["pm25_lag0"].to_numpy(float)[miss]
        fb += int(miss.sum())
        out.append(v)
    return Result("seasonal_naive_24", out[0], out[1], extra={"fallback_rows": fb}).check(design)


def _run(name, design, fp, grid, scaler=None) -> Result:
    from ..ext import P
    ds = design.panel_dataset()
    with Timer() as t:
        row = P.run_model(name, fp, ds, grid, scaler_kind=scaler, clip_nonnegative=True)
    import json
    return Result(name, row["_val_pred"], row["_test_pred"], json.loads(row["params"] or "{}"),
                  t.s).check(design)


def linear_regression(design) -> Result:
    from ..ext import P
    return _run("linear_regression", design, P.fp_linear_regression, None)


def _fp_ridge(X_fit, y_fit, X_eval, params):
    from sklearn.linear_model import Ridge
    return Ridge(alpha=float(params["alpha"])).fit(X_fit, y_fit).predict(X_eval)


def _fp_enet(X_fit, y_fit, X_eval, params):
    from sklearn.linear_model import ElasticNet
    m = ElasticNet(alpha=float(params["alpha"]), l1_ratio=float(params["l1_ratio"]),
                   max_iter=5000, tol=1e-4, selection="cyclic")
    return m.fit(X_fit, y_fit).predict(X_eval)


def ridge(design, mcfg) -> Result:
    g = {"alpha": mcfg["models"]["ridge"]["alpha"]}
    return _run("ridge", design, _fp_ridge, g, scaler="standard")


def elastic_net(design, mcfg) -> Result:
    m = mcfg["models"]["elastic_net"]
    return _run("elastic_net", design, _fp_enet, {"alpha": m["alpha"], "l1_ratio": m["l1_ratio"]},
                scaler="standard")


def xgboost(design) -> Result:
    from ..ext import A, P
    return _run("xgboost", design, P.fp_xgboost, A.GRID_XGB_ARLRX)


def lightgbm(design) -> Result:
    from ..ext import B
    return _run("lightgbm", design, B.fp_lightgbm, B.GRID_LIGHTGBM)
