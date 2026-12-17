"""AR-LRX on the L1 panels with the published code, and per-site gates (D16, D22).

* Plain AR-LRX: `sag.trace.trace_arlrx` repeats `experiments.arlrx.run_arlrx`
  (v1.0-dissertation, unchanged) step by step and keeps the validation components.
* Augmented AR-LRX (stage one as an extra stage-two feature): `trace_arlrx_aug` repeats
  `run_arlrx_segmented(schemes=("global",), augment_stage1=True)` in the same way.
* `identity_check` runs the published functions themselves and asserts that the traced
  test predictions are identical; tools/stage2_check.py runs it for every stage one and
  horizon on the pseudo split.

Gates (decision D16), all chosen on validation data only:
  scalar     w*_s per site (primary): `series_gate.decide_one` of the earlier study
  soft       w*_s x share of block-bootstrap replicates with uncentred R2res > 0 (secondary)
  panel      w* of the whole panel (AR-LRX as published)
  ungated    w = 1
The stage-two model is trained once on the pooled panel; the gates only reweight its
correction per site. Bootstrap blocks are 168 hours counted from the first validation
origin, identical for every site (D13); the bootstrap seed is the earlier study's constant
(series_gate.SEED = 20261207) + site code, as there.
"""
from __future__ import annotations

import numpy as np

from . import Result, Timer

RULES = {"scalar": "scalar_w", "soft": "soft_w", "panel": "panel_scalar_w", "ungated": "ungated_w"}
BLOCK_HOURS = 168
N_BOOT = 2000


def trace_arlrx_aug(dataset, stage1_kind, param_grid, gate_grid=None, clip_nonnegative=True,
                    cross_fit_folds=None):
    """Validation trace of run_arlrx_segmented(schemes=("global",), augment_stage1=True)."""
    from ..ext import A, P
    gate_grid = list(A.GATE_GRID if gate_grid is None else gate_grid)
    cross_fit_folds = A.N_CROSS_FIT_FOLDS if cross_fit_folds is None else cross_fit_folds
    grid = P.param_grid_list(param_grid) if param_grid else [{}]
    stage1 = A.make_stage1(stage1_kind, dataset.feature_names)
    X_tr, y_tr = dataset.X_train, dataset.y_train
    X_va, y_va = dataset.X_val, dataset.y_val
    _, s1_va = stage1(X_tr, y_tr, X_va)
    s1_tr = A._cross_fitted_stage1(stage1, X_tr, y_tr, cross_fit_folds)
    residual_tr = y_tr - s1_tr
    s1_va_c = np.maximum(s1_va, 0.0) if clip_nonnegative else s1_va
    stage1_val_rmse = float(np.sqrt(np.mean((y_va - s1_va_c) ** 2)))
    X_tr_s2 = np.hstack([X_tr, s1_tr.reshape(-1, 1)])
    X_va_s2 = np.hstack([X_va, s1_va.reshape(-1, 1)])
    ids = np.zeros(len(y_va), dtype=np.int64)
    corrections_va = np.empty((len(grid), len(y_va)))
    best = {"oof": np.inf, "g": None, "w": 0.0}
    for g, params in enumerate(grid):
        corr = P.make_xgb(params).fit(X_tr_s2, residual_tr).predict(X_va_s2)
        corrections_va[g] = corr
        gw = A._best_global_w(y_va, s1_va, corr, gate_grid, clip_nonnegative)
        oof = A._oof_gate_rmse(y_va, s1_va, corr, ids, gate_grid, A.N_GATE_FOLDS, clip_nonnegative)
        if oof < best["oof"]:
            best = {"oof": oof, "g": g, "w": float(gw)}
    X_tv, y_tv = dataset.X_trainval, dataset.y_trainval
    _, s1_te = stage1(X_tv, y_tv, dataset.X_test)
    s1_tv = A._cross_fitted_stage1(stage1, X_tv, y_tv, cross_fit_folds)
    final = P.make_xgb(grid[best["g"]]).fit(np.hstack([X_tv, s1_tv.reshape(-1, 1)]), y_tv - s1_tv)
    corr_te = final.predict(np.hstack([dataset.X_test, s1_te.reshape(-1, 1)]))
    # run_arlrx_segmented applies w through `_apply_w_map`, a float64 weight array, so the
    # product is float64 (unlike run_arlrx, where a Python float times float32 stays float32)
    test_pred = s1_te + np.full(len(corr_te), best["w"], dtype=float) * corr_te
    if clip_nonnegative:
        test_pred = np.maximum(test_pred, 0.0)
    return {"grid": grid, "gate_grid": np.asarray(gate_grid, float), "g_best": int(best["g"]),
            "w_best": best["w"], "stage1_val_rmse": stage1_val_rmse,
            "y_val": np.asarray(y_va, float), "s1_val": np.asarray(s1_va, float),
            "corrections_val": corrections_va, "y_test": np.asarray(dataset.y_test, float),
            "s1_test": np.asarray(s1_te, float), "correction_test": np.asarray(corr_te, float),
            "test_pred": np.asarray(test_pred, float)}


def identity_check(dataset, stage1_kind, trace, augmented) -> float:
    """Max |difference| between traced and published test predictions (must be 0)."""
    from ..ext import A
    if augmented:
        row = A.run_arlrx_segmented("check", dataset, stage1_kind, A.GRID_XGB_ARLRX,
                                    schemes=("global",), augment_stage1=True)
    else:
        row = A.run_arlrx("check", dataset, stage1_kind, A.GRID_XGB_ARLRX)
    return float(np.max(np.abs(np.asarray(row["_test_pred"]) - trace["test_pred"])))


def site_gates(design, tr, seed: int | None = None) -> tuple[dict, list]:
    """Per-site gate weights for every rule, from validation data only."""
    from ..ext import series_gate
    seed = series_gate.SEED if seed is None else seed
    fr = design.frame
    va = fr[fr["block"] == "validation"]
    te = fr[fr["block"] == "test"]
    t_val_all = (va["origin"].astype("int64") // 3_600_000_000_000).to_numpy()
    t0 = int(t_val_all.min())
    grid = tr["gate_grid"]
    weights, rows = {}, []
    for code in np.unique(va["site_code"]):
        mv = (va["site_code"] == code).to_numpy()
        mt = (te["site_code"] == code).to_numpy()
        r = series_gate.decide_one(
            tr["y_val"][mv], tr["s1_val"][mv], tr["corrections_val"][:, mv], tr["g_best"],
            t_val_all[mv], t0, tr["y_test"][mt], tr["s1_test"][mt], tr["correction_test"][mt],
            grid, seed=seed + int(code), w_panel=tr["w_best"], inverse=None,
            block=BLOCK_HOURS, n_boot=N_BOOT, sensitivity=False, clip=True)
        weights[int(code)] = {k: float(r[col]) for k, col in RULES.items()}
        rows.append({"site_code": int(code), "w_star": r["w_star"], "soft_share": r["R2u_share_pos"],
                     "R2c_val": r["R2c"], "R2u_val": r["R2u"], "val_gain_pct": r["val_gain_pct"],
                     "n_val": r["n_val"], "n_blocks": r["n_blocks"],
                     "zero_var_residual": r["zero_var_residual"]})
    return weights, rows


def run_arlrx_l1(design, stage1_kind: str, augmented: bool = False, check: bool = False) -> dict:
    from ..ext import A, P, trace_arlrx
    ds = design.panel_dataset()
    with Timer() as t:
        if augmented:
            tr = trace_arlrx_aug(ds, stage1_kind, A.GRID_XGB_ARLRX)
        else:
            tr = trace_arlrx(ds, stage1_kind, A.GRID_XGB_ARLRX)
    tag = f"arlrx_{stage1_kind}" + ("_aug" if augmented else "")
    extra = {"g_best": tr["g_best"], "params": tr["grid"][tr["g_best"]], "w_panel": tr["w_best"],
             "stage1_val_rmse": tr["stage1_val_rmse"]}
    if check:
        extra["identity_max_abs_diff"] = identity_check(ds, stage1_kind, tr, augmented)
    weights, gate_rows = site_gates(design, tr)
    fr = design.frame
    sv = fr.loc[fr["block"] == "validation", "site_code"].to_numpy()
    st = fr.loc[fr["block"] == "test", "site_code"].to_numpy()
    cv = tr["corrections_val"][tr["g_best"]]
    out = {f"s1_{stage1_kind}" if not augmented else f"s1_{stage1_kind}_aug_dup":
           Result(f"s1_{stage1_kind}", np.maximum(tr["s1_val"], 0), np.maximum(tr["s1_test"], 0),
                  runtime_s=0.0).check(design)}
    for rule in RULES:
        wv = np.array([weights[int(c)][rule] for c in sv])
        wt = np.array([weights[int(c)][rule] for c in st])
        # Same arithmetic as the published function: run_arlrx multiplies the float32
        # XGBoost correction by a Python float (float32 product); run_arlrx_segmented uses a
        # float64 weight array (float64 product).
        dt = np.float64 if augmented else np.float32
        pv = np.maximum(tr["s1_val"] + wv.astype(dt) * cv.astype(dt), 0.0)
        pt = np.maximum(tr["s1_test"] + wt.astype(dt) * tr["correction_test"].astype(dt), 0.0)
        out[f"{tag}_{rule}"] = Result(f"{tag}_{rule}", pv, pt, params=extra["params"], runtime_s=t.s,
                                      extra={"site_w": {k: v[rule] for k, v in weights.items()}}).check(design)
    # the panel rule must reproduce the published AR-LRX prediction exactly
    if not np.array_equal(out[f"{tag}_panel"].test_pred, tr["test_pred"]):
        raise AssertionError(f"{tag}: panel gate does not reproduce the traced AR-LRX prediction")
    out["_meta"] = {"tag": tag, **extra, "gates": gate_rows, "runtime_s": t.s,
                    "s1_val": tr["s1_val"], "s1_test": tr["s1_test"],
                    "correction_val": cv, "correction_test": tr["correction_test"]}
    if augmented:
        out.pop(f"s1_{stage1_kind}_aug_dup")
    return out
