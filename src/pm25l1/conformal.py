"""Split conformal prediction intervals (decision D39).

Method A: one quantile of the absolute calibration residuals per group (site; each model is
fitted per horizon). Method B (Mondrian): one quantile per group and origin regime; a regime
group with too few calibration rows falls back to its method-A quantile.

    q = k-th smallest |y - yhat| of the group's calibration rows, k = ceil((n + 1)(1 - alpha))
    interval = [max(yhat - q, 0), yhat + q]

Vovk, Gammerman and Shafer (2005); Lei et al. (2018, JASA 113:1094-1111) for the split
version; interval score of Gneiting and Raftery (2007, JASA 102:359-378).
"""
from __future__ import annotations

import math

import numpy as np


def conformal_k(n: int, alpha: float) -> int:
    return int(math.ceil((n + 1) * (1.0 - alpha)))


def min_calibration_rows(alpha: float) -> int:
    """Smallest n for which k <= n, i.e. a finite quantile: ceil(1/alpha) - 1."""
    return int(math.ceil(1.0 / alpha)) - 1


def conformal_quantile(scores, alpha: float) -> float:
    s = np.sort(np.asarray(scores, float))
    n = len(s)
    k = conformal_k(n, alpha)
    return float("inf") if k > n else float(s[k - 1])


def group_quantiles(scores, groups, alpha: float) -> dict:
    scores = np.asarray(scores, float)
    groups = np.asarray(groups)
    return {g: conformal_quantile(scores[groups == g], alpha) for g in np.unique(groups)}


def method_a(y_cal, f_cal, site_cal, f_test, site_test, alpha: float):
    """Per-site split conformal. Returns lower, upper and the quantile of each test row."""
    q = group_quantiles(np.abs(np.asarray(y_cal) - np.asarray(f_cal)), site_cal, alpha)
    qt = np.array([q[s] for s in np.asarray(site_test)], float)
    f_test = np.asarray(f_test, float)
    return np.maximum(f_test - qt, 0.0), f_test + qt, qt


def method_b(y_cal, f_cal, site_cal, reg_cal, f_test, site_test, reg_test, alpha: float):
    """Mondrian split conformal per site and origin regime, with fallback to method A for a
    (site, regime) group with fewer than ceil(1/alpha) - 1 calibration rows."""
    sc = np.abs(np.asarray(y_cal, float) - np.asarray(f_cal, float))
    site_cal, reg_cal = np.asarray(site_cal), np.asarray(reg_cal)
    qa = group_quantiles(sc, site_cal, alpha)
    nmin = min_calibration_rows(alpha)
    qb, fallback = {}, []
    for s in np.unique(site_cal):
        for r in (False, True):
            m = (site_cal == s) & (reg_cal == r)
            if m.sum() >= nmin:
                qb[(s, r)] = conformal_quantile(sc[m], alpha)
            else:
                qb[(s, r)] = qa[s]
                fallback.append((s, bool(r), int(m.sum())))
    qt = np.array([qb[(s, bool(r))] for s, r in zip(np.asarray(site_test), np.asarray(reg_test))], float)
    f_test = np.asarray(f_test, float)
    return np.maximum(f_test - qt, 0.0), f_test + qt, qt, fallback


def interval_score(y, lo, hi, alpha: float) -> np.ndarray:
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    return (hi - lo) + (2.0 / alpha) * (lo - y) * (y < lo) + (2.0 / alpha) * (y - hi) * (y > hi)


def summarize(y, lo, hi, alpha: float, mask=None) -> dict:
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    if mask is not None:
        y, lo, hi = y[mask], lo[mask], hi[mask]
    if len(y) == 0:
        return {"n": 0}
    cover = (y >= lo) & (y <= hi)
    return {"n": int(len(y)), "coverage": float(cover.mean()), "mean_width": float(np.mean(hi - lo)),
            "interval_score": float(np.mean(interval_score(y, lo, hi, alpha))),
            "below": float(np.mean(y < lo)), "above": float(np.mean(y > hi))}
