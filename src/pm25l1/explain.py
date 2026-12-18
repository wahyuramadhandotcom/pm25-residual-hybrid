"""Explanation of the AR-LRX second-stage correction by TreeSHAP (Stage 2b item 2b-5, D43).

The second stage S2 of AR-LRX is an XGBoost regression of the cross-fitted first-stage
residual on the common feature matrix. Its output c(x) is the correction; the forecast of a
row of site s is max(S1(x) + w_s c(x), 0) with the scalar gate weight w_s (D16).

* `tree_shap`      exact path-dependent TreeSHAP of c(x), computed by XGBoost itself
                   (pred_contribs=True, approx_contribs=False); additivity is checked.
* `group_map`      input groups G1..G7 of D43, assigned by column name; every column in
                   exactly one group (asserted).
* `summarize`      importance, shares and signed means per stratum, for c and for the
                   applied correction w_s c (exact Shapley values of w_s c, because w_s is a
                   constant per site and Shapley values are linear in the game).
* `rank_stability` Kendall tau-b and Spearman rho between the rankings of several seeds.

Nothing here fits a model or reads data; the runner is tools/stage2b_shap.py.
"""
from __future__ import annotations

import itertools
import re

import numpy as np

GROUPS = ("own_pm25", "other_sites", "co_pollutants", "meteorology", "physical_F1",
          "calendar", "site")
GROUP_LABELS = {
    "own_pm25": "G1 own PM2.5 history",
    "other_sites": "G2 other sites",
    "co_pollutants": "G3 co-pollutants",
    "meteorology": "G4 meteorology (D20)",
    "physical_F1": "G5 physical set F1",
    "calendar": "G6 calendar",
    "site": "G7 site identity",
}
ADDITIVITY_TOL = 0.01          # ug/m3 (D43)
SMALL_STRATUM = 1000           # rows; flagged and not described in the text (D43)
TOP_K = 10                     # top-k columns for the driver rule (D43)
STABLE_TAU = 0.8               # group-ranking tau-b for "seed-stable" (D43)

_CO_POLLUTANTS = {"PM10", "SO2", "NO2", "CO", "O3"}
_METEOROLOGY = {"TEMP", "PRES", "DEWP", "RAIN", "WSPM",                      # UCI 501
                "HUMI", "Iws", "precipitation", "Iprec"}                     # UCI 394
_METEO_WIND = {"wind_sin", "wind_cos", "wind_calm"}
_PHYSICAL = {"pres_tend24", "dewpt_dep", "wind_u", "wind_v", "rain_sum6", "rain_sum24"}
_CALENDAR = {"origin_hour", "target_hour", "target_month", "target_dow", "target_hour_sin",
             "target_hour_cos", "target_doy_sin", "target_doy_cos", "target_heating",
             "DayOfWeek", "Promo"}                     # aliases of target hour and month (D21)
_SITE = {"site_code", "Store"}                         # alias of the site code (D21)


def group_of(col: str) -> str:
    """Group of one column (D43). A missingness indicator c_isna belongs to the group of c."""
    base = col[:-5] if col.endswith("_isna") else col
    if re.fullmatch(r"pm25_lag\d+|pm25_roll\d+", base):
        return "own_pm25"
    if re.fullmatch(r"pm25_others_lag\d+", base):
        return "other_sites"
    m = re.fullmatch(r"(.+)_lag(\d+)", base)
    if m and m.group(1) in _CO_POLLUTANTS:
        return "co_pollutants"
    if (m and m.group(1) in _METEOROLOGY) or base in _METEO_WIND:
        return "meteorology"
    if base in _PHYSICAL:
        return "physical_F1"
    if base in _CALENDAR:
        return "calendar"
    if base in _SITE or re.fullmatch(r"site_d\d+", base):
        return "site"
    raise KeyError(f"column {col!r} has no group in D43")


def group_map(names) -> dict:
    """{column: group}; raises if a column has no group or a name repeats."""
    names = list(names)
    if len(set(names)) != len(names):
        raise ValueError("duplicate column names")
    return {c: group_of(c) for c in names}


def group_matrix(names) -> np.ndarray:
    """0/1 matrix [n_columns, n_groups] with exactly one 1 per row (asserted)."""
    gm = group_map(names)
    M = np.zeros((len(gm), len(GROUPS)))
    for i, c in enumerate(names):
        M[i, GROUPS.index(gm[c])] = 1.0
    assert (M.sum(axis=1) == 1).all()
    return M


def tree_shap(model, X) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact path-dependent TreeSHAP of a fitted XGBRegressor.

    Returns (phi [n, p], phi0 [n], max additivity error in the units of y). The check
    compares phi0 + sum(phi) with model.predict(X), the quantity AR-LRX uses as c(x)."""
    import xgboost as xgb
    X = np.asarray(X)
    contrib = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True,
                                          approx_contribs=False)
    contrib = np.asarray(contrib, dtype=np.float64)
    if contrib.shape != (X.shape[0], X.shape[1] + 1):
        raise ValueError(f"unexpected contribution shape {contrib.shape}")
    phi, phi0 = contrib[:, :-1], contrib[:, -1]
    c = np.asarray(model.predict(X), dtype=np.float64)
    err = float(np.max(np.abs(phi0 + phi.sum(axis=1) - c))) if len(c) else 0.0
    if not err <= ADDITIVITY_TOL:
        raise AssertionError(f"TreeSHAP additivity error {err:.3g} > {ADDITIVITY_TOL} (D43)")
    return phi, phi0, err


def _stats(phi_g, c, w, mask) -> dict:
    n = int(mask.sum())
    out = {"n": n, "small": bool(n < SMALL_STRATUM)}
    if n == 0:
        return out
    pg, wc = phi_g[mask], (w * c)[mask]
    ww = w[mask][:, None]
    I = np.abs(pg).mean(axis=0)
    Ia = np.abs(ww * pg).mean(axis=0)
    out.update({
        "I_group": dict(zip(GROUPS, I.tolist())),
        "share_group": dict(zip(GROUPS, (I / I.sum() if I.sum() > 0 else I).tolist())),
        "signed_group": dict(zip(GROUPS, pg.mean(axis=0).tolist())),
        "I_group_applied": dict(zip(GROUPS, Ia.tolist())),
        "share_group_applied": dict(zip(GROUPS, (Ia / Ia.sum() if Ia.sum() > 0 else Ia).tolist())),
        "mean_c": float(c[mask].mean()), "mean_abs_c": float(np.abs(c[mask]).mean()),
        "mean_applied": float(wc.mean()), "mean_abs_applied": float(np.abs(wc).mean()),
        "mean_w": float(w[mask].mean()),
    })
    return out


def summarize(phi, names, c, w, strata: dict, sites=None) -> dict:
    """Summaries of one (block, horizon, seed) for the strata of D43.

    phi [n, p] TreeSHAP of c; names the p column names; c [n] S2 output; w [n] gate weight
    of each row's site; strata {name: {label: bool mask}}; sites [n] site labels (applied
    correction by site)."""
    names = list(names)
    M = group_matrix(names)
    phi_g = phi @ M
    w = np.asarray(w, float)
    c = np.asarray(c, float)
    allm = np.ones(len(c), bool)
    out = {"all": _stats(phi_g, c, w, allm)}
    Ij = np.abs(phi).mean(axis=0)
    Ija = np.abs(w[:, None] * phi).mean(axis=0)
    isna = np.array([n.endswith("_isna") for n in names])
    out["all"]["I_feature"] = dict(zip(names, Ij.tolist()))
    out["all"]["I_feature_applied"] = dict(zip(names, Ija.tolist()))
    out["all"]["indicator_share"] = float(Ij[isna].sum() / Ij.sum()) if Ij.sum() > 0 else 0.0
    for key, groups in strata.items():
        out[key] = {}
        for lab, m in groups.items():
            s = _stats(phi_g, c, w, np.asarray(m, bool))
            out[key][str(lab)] = s
    if sites is not None:
        sites = np.asarray(sites)
        out["site"] = {str(s): {"n": int((sites == s).sum()), "w": float(w[sites == s][0]),
                                "mean_abs_c": float(np.abs(c[sites == s]).mean()),
                                "mean_abs_applied": float(np.abs((w * c)[sites == s]).mean())}
                       for s in np.unique(sites)}
    return out


def _kendall_spearman(a, b) -> tuple[float, float]:
    from scipy.stats import kendalltau, spearmanr
    return float(kendalltau(a, b, variant="b").statistic), float(spearmanr(a, b).statistic)


def rank_stability(values: dict, top_k: int = TOP_K) -> dict:
    """values = {seed: {item: importance}}; rankings compared over all seed pairs (D43)."""
    seeds = list(values)
    items = list(values[seeds[0]])
    V = np.array([[values[s][i] for i in items] for s in seeds])
    taus, rhos = [], []
    for i, j in itertools.combinations(range(len(seeds)), 2):
        t, r = _kendall_spearman(V[i], V[j])
        taus.append(t)
        rhos.append(r)
    tops = [set(np.array(items)[np.argsort(-V[k], kind="stable")[:top_k]]) for k in range(len(seeds))]
    common = set.intersection(*tops) if tops else set()
    mean_rank = np.argsort(np.argsort(-V.mean(axis=0), kind="stable"), kind="stable")
    return {"n_pairs": len(taus), "kendall_tau_b": {"median": float(np.median(taus)), "min": float(np.min(taus))},
            "spearman_rho": {"median": float(np.median(rhos)), "min": float(np.min(rhos))},
            "top_k": top_k, "in_top_k_all_seeds": sorted(common, key=lambda x: int(mean_rank[items.index(x)])),
            "order_by_seed_mean": [items[k] for k in np.argsort(-V.mean(axis=0), kind="stable")]}


def seed_aggregate(per_seed: list) -> dict:
    """Mean and range over seeds of every number in a list of equally shaped dicts."""
    first = per_seed[0]
    if isinstance(first, dict):
        return {k: seed_aggregate([d[k] for d in per_seed]) for k in first}
    if isinstance(first, bool) or first is None or isinstance(first, str):
        return first
    a = np.asarray(per_seed, float)
    return {"mean": float(a.mean()), "min": float(a.min()), "max": float(a.max())}
