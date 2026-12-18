"""Warning evaluation (decision D41): exceedance probabilities from the split conformal
predictive system of method B (D39), Brier score with the Murphy decomposition, and the
2 x 2 contingency measures of a categorical warning.

    P(Y > c) = 1 - (#{i: r_i < c - yhat} + 1/2) / (n + 1),   r_i = y_i - yhat_i (signed)

computed per site and origin regime from the calibration rows (Vovk et al., 2017, PMLR
60:82-102; Vovk et al., 2020, Neurocomputing 397:292-308).
"""
from __future__ import annotations

import numpy as np

from .conformal import min_calibration_rows


def exceedance_probability(y_cal, f_cal, site_cal, reg_cal, f_test, site_test, reg_test,
                           c: float, alpha_for_min_rows: float = 0.05):
    """P(Y > c) per test row; groups (site, regime) with fewer than ceil(1/alpha) - 1
    calibration rows use all rows of the site (the D39 fallback)."""
    r = np.asarray(y_cal, float) - np.asarray(f_cal, float)
    site_cal, reg_cal = np.asarray(site_cal), np.asarray(reg_cal).astype(bool)
    site_test, reg_test = np.asarray(site_test), np.asarray(reg_test).astype(bool)
    f_test = np.asarray(f_test, float)
    nmin = min_calibration_rows(alpha_for_min_rows)
    p = np.full(len(f_test), np.nan)
    fallback = []
    for s in np.unique(site_test):
        for g in (False, True):
            mt = (site_test == s) & (reg_test == g)
            if not mt.any():
                continue
            mc = (site_cal == s) & (reg_cal == g)
            if mc.sum() < nmin:
                mc = site_cal == s
                fallback.append((s, bool(g)))
            rs = np.sort(r[mc])
            cnt = np.searchsorted(rs, c - f_test[mt], side="left")       # #{r_i < c - yhat}
            p[mt] = 1.0 - (cnt + 0.5) / (len(rs) + 1.0)
    if np.isnan(p).any():
        raise ValueError("test rows without a calibration group")
    return p, fallback


def contingency(event, warn) -> dict:
    e, w = np.asarray(event, bool), np.asarray(warn, bool)
    hits, misses = int(np.sum(e & w)), int(np.sum(e & ~w))
    fa, cn = int(np.sum(~e & w)), int(np.sum(~e & ~w))

    def ratio(a, b):
        return float(a / b) if b > 0 else float("nan")

    pod, pofd = ratio(hits, hits + misses), ratio(fa, fa + cn)
    return {"n": int(len(e)), "events": hits + misses, "base_rate": ratio(hits + misses, len(e)),
            "hits": hits, "misses": misses, "false_alarms": fa, "correct_negatives": cn,
            "POD": pod, "FAR": ratio(fa, hits + fa), "POFD": pofd,
            "CSI": ratio(hits, hits + misses + fa),
            "PSS": (pod - pofd) if np.isfinite(pod) and np.isfinite(pofd) else float("nan")}


def brier(p, event) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(event, float)) ** 2))


def murphy(p, event, n_bins: int = 10) -> dict:
    """Reliability, resolution and uncertainty over equal-width bins (Murphy, 1973);
    BS = REL - RES + UNC up to the within-bin variance of p."""
    p, o = np.asarray(p, float), np.asarray(event, float)
    N = len(p)
    if N == 0:
        return {}
    obar = o.mean()
    b = np.minimum((p * n_bins).astype(int), n_bins - 1)
    rel = res = 0.0
    bins = []
    for k in range(n_bins):
        m = b == k
        nk = int(m.sum())
        if nk == 0:
            continue
        pk, ok = p[m].mean(), o[m].mean()
        rel += nk * (pk - ok) ** 2
        res += nk * (ok - obar) ** 2
        bins.append({"bin": k, "n": nk, "mean_p": float(pk), "obs_freq": float(ok)})
    return {"reliability": rel / N, "resolution": res / N, "uncertainty": float(obar * (1 - obar)),
            "bins": bins}


def evaluate(p, event, warn_prob, warn_point, clim) -> dict:
    event = np.asarray(event, bool)
    if len(event) == 0:
        return {"n": 0}
    bs = brier(p, event)
    bs_ref = brier(clim, event)
    return {"n": int(len(event)), "base_rate": float(event.mean()), "brier": bs,
            "brier_climatology": bs_ref,
            "bss": (1.0 - bs / bs_ref) if bs_ref > 0 else float("nan"),
            "murphy": murphy(p, event),
            "warn_p_ge_0.5": contingency(event, warn_prob),
            "warn_point": contingency(event, warn_point)}
