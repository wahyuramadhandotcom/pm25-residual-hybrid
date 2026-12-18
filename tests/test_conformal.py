"""Split conformal intervals (D39): the finite-sample quantile, nominal coverage on
exchangeable data, the Mondrian fallback and the interval score."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pm25l1.conformal import (conformal_k, conformal_quantile, interval_score,  # noqa: E402
                              method_a, method_b, min_calibration_rows, summarize)


def test_quantile_rank_and_infinite_case():
    s = np.arange(1, 20, dtype=float)             # n = 19
    assert conformal_k(19, 0.05) == 19
    assert conformal_quantile(s, 0.05) == 19.0
    assert conformal_quantile(s[:18], 0.05) == float("inf")   # n = 18 < 19
    assert conformal_quantile(s, 0.20) == 16.0    # k = ceil(20 * 0.8) = 16
    assert min_calibration_rows(0.05) == 19 and min_calibration_rows(0.20) == 4


def test_marginal_coverage_on_exchangeable_data():
    rng = np.random.default_rng(0)
    cov = {0.2: [], 0.05: []}
    for _ in range(300):
        e_cal = rng.standard_t(4, 200) * 10
        e_te = rng.standard_t(4, 200) * 10
        f_te = np.full(200, 100.0)
        for a in cov:
            lo, hi, _ = method_a(e_cal + 100, np.full(200, 100.0), np.zeros(200), f_te, np.zeros(200), a)
            cov[a].append(np.mean((f_te + e_te >= lo) & (f_te + e_te <= hi)))
    # guarantee: E[coverage] >= 1 - alpha, and at most 1 - alpha + 1/(n+1)
    for a, c in cov.items():
        assert 1 - a - 0.01 <= np.mean(c) <= 1 - a + 1 / 201 + 0.01


def test_mondrian_groups_and_fallback():
    y_cal = np.r_[np.full(50, 10.0), np.full(5, 300.0)]
    f_cal = np.r_[np.full(50, 9.0), np.full(5, 200.0)]       # residual 1 normal, 100 episode
    site = np.zeros(55)
    reg = np.r_[np.zeros(50, bool), np.ones(5, bool)]
    lo, hi, q, fb = method_b(y_cal, f_cal, site, reg, np.array([50.0, 250.0]), np.zeros(2),
                             np.array([False, True]), 0.20)
    assert q[0] == 1.0 and q[1] == 100.0 and fb == []
    lo, hi, q, fb = method_b(y_cal, f_cal, site, reg, np.array([50.0, 250.0]), np.zeros(2),
                             np.array([False, True]), 0.05)
    qa = conformal_quantile(np.abs(y_cal - f_cal), 0.05)
    assert q[1] == qa and fb == [(0.0, True, 5)]              # 5 < 19 rows: site quantile


def test_lower_bound_clipped_and_interval_score():
    lo, hi, _ = method_a(np.array([5.0] * 9), np.array([0.0] * 9), np.zeros(9),
                         np.array([2.0]), np.zeros(1), 0.2)
    assert lo[0] == 0.0 and hi[0] == 7.0
    s = interval_score(np.array([12.0, 5.0, -1.0]), np.array([0.0, 0.0, 0.0]),
                       np.array([10.0, 10.0, 10.0]), 0.2)
    assert np.allclose(s, [10 + 10 * 2, 10, 10 + 10 * 1])
    r = summarize(np.array([1.0, 20.0]), np.array([0.0, 0.0]), np.array([10.0, 10.0]), 0.2)
    assert r["coverage"] == 0.5 and r["above"] == 0.5
