"""Synthetic tests of the leakage rules and of the integrity checks (no real data needed)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pm25l1 import raw  # noqa: E402
from pm25l1.build import run_length, season_columns  # noqa: E402
from pm25l1.features import (FrameSpec, LeakageError, assign_split,  # noqa: E402
                             make_direct_frame, split_bounds)

CFG = {"seasons": {"codes": {1: "spring", 2: "summer", 3: "autumn", 4: "winter"},
                   "months": {1: [3, 4, 5], 2: [6, 7, 8], 3: [9, 10, 11], 4: [12, 1, 2]}}}


def toy_panel(hours=400, sites=("A", "B", "C"), seed=0):
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2014-11-20", periods=hours, freq="h")
    rows = []
    for s in sites:
        y = rng.gamma(2, 30, hours)
        y[rng.random(hours) < 0.05] = np.nan
        rows.append(pd.DataFrame({"dataset": "toy", "city": "X", "site": s, "ts": ts, "pm25": y,
                                  "TEMP": rng.normal(0, 5, hours), "wd": rng.choice(["N", "S"], hours)}))
    return pd.concat(rows, ignore_index=True)


@pytest.mark.parametrize("h", [1, 6, 24])
def test_features_ignore_future_and_other_sites_now(h):
    P = toy_panel()
    spec = FrameSpec(horizon=h, covariates=("TEMP",), categorical=("wd",), cross_lags=(1, 3))
    t0 = P["ts"].iloc[200]
    base = make_direct_frame(P, spec)
    Q = P.copy()
    later = Q["ts"] > t0
    Q.loc[later, ["pm25", "TEMP"]] = 12345.0
    Q.loc[later, "wd"] = "ZZ"
    Q.loc[(Q["ts"] == t0) & (Q["site"] != "A"), "pm25"] = 999.0
    new = make_direct_frame(Q, spec)
    cols = [c for c in base.columns if c not in ("y", "target_ts", "origin", "dataset", "city", "site", "pm25_raw_t")]
    m = (base["origin"] == t0) & (base["site"] == "A")
    pd.testing.assert_frame_equal(base.loc[m, cols], new.loc[m, cols])
    assert new.loc[m, "y"].iloc[0] in (12345.0,) or np.isnan(base.loc[m, "y"].iloc[0])


def test_target_never_filled():
    P = toy_panel()
    f = make_direct_frame(P, FrameSpec(horizon=1, forward_fill_limit=24))
    raw_next = P.groupby("site")["pm25"].shift(-1)
    assert np.array_equal(np.isnan(f["y"].to_numpy()), np.isnan(raw_next.to_numpy()))


def test_rules_reject_unsafe_lags():
    with pytest.raises(LeakageError):
        FrameSpec(horizon=1, cross_lags=(0,)).validate()
    with pytest.raises(LeakageError):
        FrameSpec(horizon=0).validate()
    with pytest.raises(LeakageError):
        FrameSpec(horizon=1, own_lags=(-1,)).validate()


def test_incomplete_grid_rejected():
    P = toy_panel().drop(index=5)
    with pytest.raises(LeakageError):
        make_direct_frame(P, FrameSpec(horizon=1))


def test_split_embargo():
    P = toy_panel(hours=1000, sites=("A",))
    b = split_bounds(str(P["ts"].min()), str(P["ts"].max()), {"train": 0.7, "validation": 0.15, "test": 0.15})
    f = make_direct_frame(P, FrameSpec(horizon=24, cross_lags=()))
    lab = assign_split(f, b)
    tr = f[lab == "train"]
    assert tr["target_ts"].max() <= b["train"][1]
    te = f[lab == "test"]
    assert te["origin"].min() >= b["test"][0]


def test_run_length_and_seasons():
    s = pd.Series([1.0, 1.0, np.nan, 2.0, 2.0, 2.0, 3.0])
    assert run_length(s).tolist() == [2, 2, 0, 3, 3, 3, 1]
    ts = pd.Series(pd.to_datetime(["2013-12-01", "2014-01-15", "2014-03-01", "2014-11-30"]))
    sc = season_columns(ts, CFG)
    assert sc["season"].tolist() == [4, 4, 1, 3]
    assert sc["season_label"].tolist() == ["2014-winter", "2014-winter", "2014-spring", "2014-autumn"]


def test_integrity_mismatch_stops(tmp_path):
    p = tmp_path / "x.zip"
    p.write_bytes(b"abc")
    src = {"file": "x.zip", "bytes": 3, "sha256": "0" * 64, "url": "u"}
    with pytest.raises(raw.IntegrityError):
        raw.verify_archive(src, tmp_path)
