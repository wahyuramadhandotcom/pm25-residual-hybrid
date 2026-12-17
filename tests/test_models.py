"""Model-level tests. Synthetic where possible; the AR-LRX identity test needs the
external submodule and the processed Beijing panel and is skipped without them."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pm25l1.models.arima_model import _fit, hstep_forecasts  # noqa: E402
from pm25l1.models.combination import residual_weights  # noqa: E402
from pm25l1.models.neural import _gather  # noqa: E402


def test_arima_hstep_equals_statsmodels_forecast():
    rng = np.random.default_rng(1)
    e = rng.normal(size=1500)
    y = np.cumsum(0.6 * np.r_[0, e[:-1]] + e) + 50
    y[[300, 301, 900]] = np.nan
    res = _fit(y[:1000], (5, 1, 2))
    full = res.apply(y, refit=False)
    origins = np.array([1050, 1200, 1400])
    for h in (1, 6, 24):
        mine = hstep_forecasts(full, origins, h)
        ref = [res.apply(y[:o + 1], refit=False).forecast(h)[-1] for o in origins]
        assert np.allclose(mine, ref, atol=1e-8)


def test_residual_weights_use_realised_errors_only():
    n = 60
    t = pd.date_range("2015-01-01", periods=n, freq="h")
    h = 6
    part = pd.DataFrame({"site_code": 0, "origin": t, "target_ts": t + pd.Timedelta(hours=h),
                         "y": np.linspace(10, 70, n)})
    a = part["y"].to_numpy() + 1.0
    b = part["y"].to_numpy() + 3.0
    w = residual_weights(part, a, b, m=24)
    assert np.all(w[:h] == 0.5)                       # no realised error before the first target
    assert np.all(w[h:] > 0.5)                        # the more accurate member gets more weight
    a2 = a.copy()
    a2[30:] += 100.0                                  # errors of targets after origin 29 + h
    w2 = residual_weights(part, a2, b, m=24)
    k = 30 + h - 1                                    # last origin whose realised set excludes row 30
    assert np.array_equal(w[: k], w2[: k])


def test_sequence_window_ends_at_origin():
    arr = np.arange(100, dtype=np.float32).reshape(-1, 1)
    pos = np.array([10, 50, 99])
    first = np.array([0, 0, 0])
    x = _gather(arr, pos, first, 24)
    assert np.all(x.max(axis=(1, 2)) == arr[pos, 0])  # last element = origin hour, never later
    x0 = _gather(arr, np.array([5]), np.array([0]), 24)
    assert x0.min() == 0.0                            # left padding repeats the first hour


DATA = ROOT / "data" / "processed" / "bj12_panel.parquet"
SAG = ROOT / "external" / "sag" / "src" / "sag"


@pytest.mark.skipif(not (DATA.exists() and SAG.exists()), reason="needs data and the sag submodule")
def test_arlrx_trace_identical_to_published_small_panel():
    from pm25l1.design import build_design, load_panel
    from pm25l1.models.arlrx_l1 import run_arlrx_l1
    p = load_panel("bj12")
    p = p[p["site"].isin(["Dongsi", "Huairou"]) & (p["ts"] < pd.Timestamp("2014-03-01"))]
    import yaml
    cfg = yaml.safe_load(open(ROOT / "configs" / "data.yaml", encoding="utf-8"))
    cfg["bj12"]["window"] = ["2013-03-01 00:00", "2014-02-28 23:00"]
    d = build_design("bj12", 6, "main", panel=p, cfg=cfg)
    for kind, aug in (("linear", False), ("structural", True)):
        out = run_arlrx_l1(d, kind, augmented=aug, check=True)
        assert out["_meta"]["identity_max_abs_diff"] == 0.0


@pytest.mark.skipif(__import__("os").name != "nt", reason="Windows only (D32)")
def test_system_cpp_runtime_loaded_before_pyarrow():
    import pm25l1
    import pyarrow  # noqa: F401
    path = (pm25l1.cpp_runtime() or "").lower()
    assert "pyarrow" not in path and path.endswith("msvcp140.dll")
