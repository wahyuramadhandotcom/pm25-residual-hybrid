"""Warning evaluation (D41): conformal exceedance probabilities, contingency measures and
the Brier decomposition."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pm25l1.warning import brier, contingency, exceedance_probability, murphy  # noqa: E402


def test_exceedance_probability_formula_and_monotonicity():
    r = np.arange(-9.0, 10.0)                       # 19 signed residuals, -9..9
    y_cal, f_cal = 100 + r, np.full(19, 100.0)
    site = np.zeros(19)
    reg = np.zeros(19, bool)
    f_test = np.array([80.0, 100.0, 120.0, 95.5])
    p, fb = exceedance_probability(y_cal, f_cal, site, reg, f_test, np.zeros(4), np.zeros(4, bool), c=100.0)
    # yhat = 100: #{r < 0} = 9 -> p = 1 - 9.5/20
    assert np.isclose(p[1], 1 - 9.5 / 20)
    assert np.isclose(p[0], 1 - 19.5 / 20) and np.isclose(p[2], 1 - 0.5 / 20)
    assert np.isclose(p[3], 1 - 14.5 / 20)          # c - yhat = 4.5: 14 residuals below
    assert p[0] < p[3] < p[1] < p[2] and fb == []


def test_exceedance_fallback_to_site_group():
    y_cal = np.r_[np.full(30, 50.0), np.full(3, 300.0)]
    f_cal = np.r_[np.full(30, 50.0), np.full(3, 250.0)]
    reg = np.r_[np.zeros(30, bool), np.ones(3, bool)]
    p, fb = exceedance_probability(y_cal, f_cal, np.zeros(33), reg, np.array([200.0]), np.zeros(1),
                                   np.array([True]), c=150.0)
    assert fb == [(0.0, True)] and 0 < p[0] < 1


def test_contingency_measures():
    e = np.array([1, 1, 1, 0, 0, 0, 0, 0], bool)
    w = np.array([1, 1, 0, 1, 0, 0, 0, 0], bool)
    c = contingency(e, w)
    assert (c["hits"], c["misses"], c["false_alarms"], c["correct_negatives"]) == (2, 1, 1, 4)
    assert np.isclose(c["POD"], 2 / 3) and np.isclose(c["FAR"], 1 / 3) and np.isclose(c["POFD"], 1 / 5)
    assert np.isclose(c["CSI"], 2 / 4) and np.isclose(c["PSS"], 2 / 3 - 1 / 5)


def test_murphy_identity_with_constant_bin_probabilities():
    rng = np.random.default_rng(1)
    p = rng.choice([0.05, 0.25, 0.55, 0.85], 5000)
    o = rng.random(5000) < p
    m = murphy(p, o)
    assert np.isclose(brier(p, o), m["reliability"] - m["resolution"] + m["uncertainty"])
