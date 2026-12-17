"""XGBoost-LSTM combinations of Kang et al. (2021), China Environmental Science 41(9).

Equal     0.5 / 0.5.
Residual  weights inversely proportional to each member's sum of squared errors over the
          last m realised forecasts of the same site (errors of forecasts whose target hour
          is at or before the origin t, so nothing later than t is used); equal weights until
          the first error is realised in the block. m is chosen on validation (D27).
The source's third variant ("Variable") switches weights using the error at the current
hour; its equations could not be recovered unambiguously from the published text and the
switch appears to use the observation being forecast, so it is not reproduced (D27).

Members' validation predictions come from their training-block fits and test predictions
from their refits, so the realised-error history restarts at the test block.
"""
from __future__ import annotations

import numpy as np

from . import Result


def residual_weights(part, pred_a, pred_b, m: int) -> np.ndarray:
    """Weight of member A for every row of one block (DataFrame `part`, same order)."""
    w = np.full(len(part), 0.5)
    y = part["y"].to_numpy(float)
    ea2, eb2 = (y - pred_a) ** 2, (y - pred_b) ** 2
    for code in np.unique(part["site_code"]):
        rows = np.nonzero(part["site_code"].to_numpy() == code)[0]
        tgt = part["target_ts"].to_numpy()[rows]
        org = part["origin"].to_numpy()[rows]
        order = np.argsort(tgt, kind="mergesort")
        tgt_s = tgt[order]
        ca = np.concatenate([[0.0], np.cumsum(ea2[rows][order])])
        cb = np.concatenate([[0.0], np.cumsum(eb2[rows][order])])
        k = np.searchsorted(tgt_s, org, side="right")      # realised errors: target <= origin
        lo = np.maximum(k - m, 0)
        sa, sb = ca[k] - ca[lo], cb[k] - cb[lo]
        has = k > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            inv_a, inv_b = 1.0 / sa, 1.0 / sb
            wa = inv_a / (inv_a + inv_b)
        wa = np.where(has & np.isfinite(wa), wa, 0.5)
        w[rows] = wa
    return w


def run_kang(design, res_a: Result, res_b: Result, mcfg: dict) -> dict:
    fr = design.frame
    va, te = fr[fr["block"] == "validation"], fr[fr["block"] == "test"]
    out = {"kang_equal": Result("kang_equal", 0.5 * (res_a.val_pred + res_b.val_pred),
                                0.5 * (res_a.test_pred + res_b.test_pred),
                                params={"members": [res_a.model, res_b.model]}).check(design)}
    best = (np.inf, None)
    yv = va["y"].to_numpy(float)
    for m in mcfg["models"]["kang_combination"]["window_hours"]:
        wa = residual_weights(va, res_a.val_pred, res_b.val_pred, int(m))
        p = wa * res_a.val_pred + (1 - wa) * res_b.val_pred
        rmse = float(np.sqrt(np.mean((yv - p) ** 2)))
        if rmse < best[0]:
            best = (rmse, int(m), p)
    m = best[1]
    wt = residual_weights(te, res_a.test_pred, res_b.test_pred, m)
    out["kang_residual"] = Result("kang_residual", best[2], wt * res_a.test_pred + (1 - wt) * res_b.test_pred,
                                  params={"window_hours": m, "members": [res_a.model, res_b.model]}).check(design)
    return out
