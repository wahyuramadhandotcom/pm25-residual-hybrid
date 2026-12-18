"""Target scale of Stage 2b (2b-2, decision D33).

`log1p_design` returns a copy of a Design in which the target and the PM2.5-derived inputs
are log1p-transformed; every model then runs unchanged on it (tuning, gates and early
stopping all happen on the log scale). `back_transform` returns the predictions to ug/m3:

  naive     expm1(f)                     (a median forecast under symmetric log errors)
  smearing  exp(f) * S - 1, clipped at 0  (Duan, 1983, JASA 78:605-610), S = mean exp(e)
            over validation residuals e = Y - f of the same fit. Validation predictions use
            S from the other folds of K chronological folds of the validation block (out of
            fold); test predictions use S from the whole validation block. S is estimated per
            model and horizon. Primary back-transform of D33.
"""
from __future__ import annotations

import copy

import numpy as np

from .physical import pm_derived_columns


def log1p_design(design):
    d = copy.copy(design)
    fr = design.frame.copy()
    if (fr["y"] < 0).any():
        raise ValueError("negative PM2.5 targets; log1p undefined")
    fr["y_ugm3"] = fr["y"].to_numpy(float)
    fr["y"] = np.log1p(fr["y"].to_numpy(float))
    cols = pm_derived_columns(design.features)
    for c in cols:
        x = fr[c].to_numpy(float)
        if (x < 0).any():
            raise ValueError(f"{c}: negative values; log1p undefined")
        fr[c] = np.log1p(x)
    d.frame = fr
    d.medians = {k: (float(np.log1p(v)) if k in cols else v) for k, v in design.medians.items()}
    d.target_scale = "log1p"
    d.log_columns = cols
    return d


def _folds(n: int, k: int) -> list[np.ndarray]:
    return [a for a in np.array_split(np.arange(n), k) if len(a)]


def smearing_factor(y_log: np.ndarray, f_log: np.ndarray) -> float:
    return float(np.mean(np.exp(np.asarray(y_log, float) - np.asarray(f_log, float))))


def back_transform(y_val_log, f_val_log, f_test_log, k: int = 5) -> dict:
    """Both back-transforms for one model and horizon. The validation rows must be in
    chronological order (Design orders them by origin, then site)."""
    y_val_log = np.asarray(y_val_log, float)
    f_val_log = np.asarray(f_val_log, float)
    f_test_log = np.asarray(f_test_log, float)
    s_oof = np.empty(len(f_val_log))
    for idx in _folds(len(f_val_log), k):
        rest = np.setdiff1d(np.arange(len(f_val_log)), idx, assume_unique=True)
        s_oof[idx] = smearing_factor(y_val_log[rest], f_val_log[rest])
    s_all = smearing_factor(y_val_log, f_val_log)
    return {
        "naive": (np.expm1(f_val_log), np.expm1(f_test_log)),
        "smearing": (np.maximum(np.exp(f_val_log) * s_oof - 1.0, 0.0),
                     np.maximum(np.exp(f_test_log) * s_all - 1.0, 0.0)),
        "S_val_oof_mean": float(np.mean(s_oof)), "S_test": s_all,
    }
