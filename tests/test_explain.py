"""Tests of the 2b-5 explanation code (D43): input groups, TreeSHAP additivity, the exact
attribution of the applied correction w_s c, and the seed-stability measures."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pm25l1.explain import (GROUPS, group_matrix, group_of, rank_stability,  # noqa: E402
                            seed_aggregate, summarize, tree_shap)

PROCESSED = ROOT / "data" / "processed"


def test_key_aliases_and_indicators():
    assert group_of("Store") == "site"
    assert group_of("site_d11") == "site"
    assert group_of("DayOfWeek") == "calendar"      # target hour (D21)
    assert group_of("Promo") == "calendar"          # target month (D21)
    assert group_of("pm25_lag72") == "own_pm25"
    assert group_of("pm25_roll24_isna") == "own_pm25"
    assert group_of("pm25_others_lag2") == "other_sites"
    assert group_of("PM10_lag0_isna") == "co_pollutants"
    assert group_of("TEMP_lag0") == "meteorology"
    assert group_of("wind_cos") == "meteorology"
    assert group_of("wind_u") == "physical_F1"
    assert group_of("rain_sum24_isna") == "physical_F1"
    with pytest.raises(KeyError):
        group_of("pm25_upwind_lag1")                # not in the D34 matrix
    with pytest.raises(ValueError):
        group_matrix(["TEMP_lag0", "TEMP_lag0"])


@pytest.mark.parametrize("name", ["bj12", "five"])
def test_group_map_complete_for_the_real_designs(name):
    """Every column of the AR-LRX input (D34 matrix, key aliases) is in exactly one group."""
    if not (PROCESSED / f"{name}_panel.parquet").exists():
        pytest.skip("processed panel not built")
    from pm25l1.design import build_design, load_models_config, load_panel
    mcfg = copy.deepcopy(load_models_config())
    mcfg["features"]["physical"]["enabled"] = True
    mcfg["features"]["upwind"]["enabled"] = False
    panel = load_panel(name)
    keep = panel[["city", "site"]].drop_duplicates().head(3)
    panel = panel.merge(keep, on=["city", "site"]).reset_index(drop=True)
    d = build_design(name, 6, "pseudo", panel=panel, mcfg=mcfg)
    names = list(d.panel_dataset().feature_names)
    M = group_matrix(names)
    assert M.shape == (len(names), len(GROUPS))
    assert (M.sum(axis=1) == 1).all()
    used = {GROUPS[i] for i in np.nonzero(M.sum(axis=0))[0]}
    expected = {"own_pm25", "other_sites", "meteorology", "physical_F1", "calendar", "site"}
    assert expected <= used
    assert ("co_pollutants" in used) == (name == "bj12")


def _toy_model(seed=0):
    from xgboost import XGBRegressor
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(2000, 5))
    y = np.where(X[:, 0] > 0, 10 * X[:, 0], 0) + 3 * X[:, 1] * X[:, 2] + rng.normal(0, 0.1, 2000)
    m = XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.1, subsample=0.8,
                     colsample_bytree=0.8, random_state=seed, tree_method="hist", n_jobs=1).fit(X, y)
    return m, X


def test_tree_shap_additivity_and_unused_input():
    m, X = _toy_model()
    phi, phi0, err = tree_shap(m, X)
    assert phi.shape == X.shape
    assert err <= 1e-3
    # x3 and x4 never enter y; with this seed no split uses them strongly
    assert np.abs(phi[:, 3:]).mean() < 0.05 * np.abs(phi[:, 0]).mean()


def test_applied_attribution_is_w_times_phi():
    rng = np.random.default_rng(1)
    names = ["pm25_lag0", "pm25_others_lag1", "TEMP_lag0", "wind_u", "DayOfWeek", "Store"]
    phi = rng.normal(size=(300, len(names)))
    c = phi.sum(axis=1) + 2.0
    sites = np.repeat(["A", "B", "C"], 100)
    w = np.select([sites == "A", sites == "B"], [0.5, 0.0], 1.0)
    s = summarize(phi, names, c, w, {"x": {"all": np.ones(300, bool)}}, sites=sites)
    # site A only: applied importance = 0.5 x importance, same shares
    sa = summarize(phi[:100], names, c[:100], w[:100], {})
    for g in GROUPS:
        assert sa["all"]["I_group_applied"][g] == pytest.approx(0.5 * sa["all"]["I_group"][g])
        assert sa["all"]["share_group_applied"][g] == pytest.approx(sa["all"]["share_group"][g])
    # site B: gate closed, nothing applied
    sb = summarize(phi[100:200], names, c[100:200], w[100:200], {})
    assert sb["all"]["mean_abs_applied"] == 0.0
    assert s["site"]["B"]["mean_abs_applied"] == 0.0
    assert s["x"]["all"]["n"] == 300
    assert sum(s["all"]["share_group"].values()) == pytest.approx(1.0)


def test_rank_stability():
    a = {"g1": 5.0, "g2": 4.0, "g3": 3.0, "g4": 2.0, "g5": 1.0}
    rev = {k: -v for k, v in a.items()}
    same = rank_stability({1: a, 2: dict(a)}, top_k=2)
    assert same["kendall_tau_b"]["min"] == pytest.approx(1.0)
    assert same["in_top_k_all_seeds"] == ["g1", "g2"]
    opp = rank_stability({1: a, 2: rev}, top_k=2)
    assert opp["kendall_tau_b"]["min"] == pytest.approx(-1.0)
    assert opp["in_top_k_all_seeds"] == []


def test_seed_aggregate():
    out = seed_aggregate([{"a": 1.0, "b": {"c": 2.0}, "f": True}, {"a": 3.0, "b": {"c": 4.0}, "f": True}])
    assert out["a"] == {"mean": 2.0, "min": 1.0, "max": 3.0}
    assert out["b"]["c"]["mean"] == 3.0
    assert out["f"] is True
