"""Stage 2b tests (D33): physical and upwind inputs never use information after the origin
(other sites: after t - 1), the D20 matrix is unchanged when they are off, and the log1p
back-transform is correct."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pm25l1.physical import physical_frame, upwind_frame  # noqa: E402
from pm25l1.target_scale import back_transform, smearing_factor  # noqa: E402

DATA = ROOT / "data" / "processed" / "bj12_panel.parquet"


def _toy(n=60, sites=("A", "B", "C"), wd="E", seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    t = pd.date_range("2014-01-01", periods=n, freq="h")
    for s in sites:
        rows.append(pd.DataFrame({
            "dataset": "bj12", "city": "X", "site": s, "ts": t,
            "pm25": rng.uniform(5, 200, n), "PRES": 1010 + rng.normal(0, 3, n),
            "TEMP": rng.normal(5, 3, n), "DEWP": rng.normal(-5, 3, n),
            "RAIN": rng.choice([0.0, 0.0, 0.5], n), "WSPM": rng.uniform(0, 5, n), "wd": wd}))
    return pd.concat(rows, ignore_index=True)


def test_wind_vector_convention():
    p = _toy(wd="N")
    p["WSPM"] = 2.0
    f = physical_frame(p, "bj12", 3)
    assert np.allclose(f["wind_u"], 0.0, atol=1e-12)   # wind from the north blows southward
    assert np.allclose(f["wind_v"], -2.0)
    p["wd"] = "W"
    f = physical_frame(p, "bj12", 3)
    assert np.allclose(f["wind_u"], 2.0) and np.allclose(f["wind_v"], 0.0, atol=1e-12)


def test_pressure_tendency_and_rain_windows_look_back():
    p = _toy(n=50, sites=("A",))
    f = physical_frame(p, "bj12", 3)
    pres = p["PRES"].to_numpy()
    assert np.isnan(f["pres_tend24"].iloc[23])
    assert np.isclose(f["pres_tend24"].iloc[30], pres[30] - pres[6])
    r = p["RAIN"].to_numpy()
    assert np.isclose(f["rain_sum6"].iloc[20], r[15:21].sum())
    assert np.isclose(f["rain_sum24"].iloc[40], r[17:41].sum())
    assert np.isnan(f["rain_sum24"].iloc[10])          # fewer than 12 of 24 hours


def test_upwind_weights_follow_the_wind():
    coords = {"X": {"A": {"lat": 40.0, "lon": 116.0},
                    "B": {"lat": 40.0, "lon": 116.2},     # east of A
                    "C": {"lat": 40.0, "lon": 115.8}}}    # west of A
    p = _toy(wd="E")                                       # wind from the east
    f = upwind_frame(p, "bj12", coords, 0)
    a = p["site"] == "A"
    b_pm = p.loc[p["site"] == "B", "pm25"].to_numpy()
    got = f.loc[a, "pm25_upwind_lag1"].to_numpy()
    assert np.isnan(got[0])                                # nothing at t - 1 for the first hour
    assert np.allclose(got[1:], b_pm[:-1])                 # only the eastern site, at t - 1


def test_iws_speed_recovery():
    t = pd.date_range("2014-01-01", periods=6, freq="h")
    p = pd.DataFrame({"dataset": "five", "city": "X", "site": "A", "ts": t, "pm25": 50.0,
                      "PRES": 1010.0, "TEMP": 5.0, "DEWP": 0.0, "precipitation": 0.0,
                      "Iws": [1.0, 3.0, 6.0, 2.0, 1.0, 2.0],
                      "cbwd": ["NW", "NW", "NW", "SE", "cv", "cv"]})
    f = physical_frame(p, "five", 3)
    s2 = np.sqrt(2) / 2
    # speeds 1, 2, 3 (NW, cumulated), 2 (new class SE), calm, calm
    assert np.allclose(f["wind_u"].iloc[:4], [s2 * 1, s2 * 2, s2 * 3, -s2 * 2])
    assert np.allclose(f["wind_v"].iloc[:4], [-s2 * 1, -s2 * 2, -s2 * 3, s2 * 2])
    assert np.allclose(f[["wind_u", "wind_v"]].iloc[4:], 0.0)


def test_smearing_exact_for_constant_residual():
    f = np.log1p(np.array([10.0, 40.0, 90.0, 5.0, 60.0]))
    y = f + 0.2
    S = smearing_factor(y, f)
    assert np.isclose(S, np.exp(0.2))
    bt = back_transform(y, f, f, k=5)
    assert np.allclose(bt["smearing"][1], np.maximum(np.exp(f) * np.exp(0.2) - 1, 0))
    assert np.allclose(bt["naive"][1], np.expm1(f))


@pytest.mark.skipif(not DATA.exists(), reason="needs the processed Beijing panel")
def test_stage2b_inputs_leakage_perturbation_and_d20_unchanged():
    from pm25l1.config import load_config
    from pm25l1.design import feature_frame, load_models_config, load_panel
    cfg = load_config()
    mcfg = copy.deepcopy(load_models_config())
    mcfg["features"]["physical"]["enabled"] = False          # the D20 matrix
    mcfg["features"]["upwind"]["enabled"] = False
    p = load_panel("bj12")
    p = p[(p["ts"] >= "2014-01-01") & (p["ts"] < "2014-02-01")].reset_index(drop=True)
    on = copy.deepcopy(mcfg)
    on["features"]["physical"]["enabled"] = True
    on["features"]["upwind"]["enabled"] = True
    t0 = pd.Timestamp("2014-01-20 12:00")
    for h in (1, 6, 24):
        base = feature_frame(p, "bj12", h, mcfg, cfg)
        full = feature_frame(p, "bj12", h, on, cfg)
        new = [c for c in full.columns if c not in base.columns]
        assert set(new) == {"pres_tend24", "wind_u", "wind_v", "dewpt_dep", "rain_sum6",
                            "rain_sum24", "pm25_upwind_lag1"}
        pd.testing.assert_frame_equal(full[base.columns], base)     # D20 matrix untouched
        # perturb every value after t0 (all sites) and other sites' PM2.5 at t0
        q = p.copy()
        rng = np.random.default_rng(h)
        after = q["ts"] > t0
        for c in ("pm25", "PRES", "TEMP", "DEWP", "RAIN", "WSPM"):
            q.loc[after, c] = rng.uniform(0, 500, int(after.sum()))
        q.loc[after, "wd"] = rng.choice(["N", "S", "E", "W"], int(after.sum()))
        at0_other = (q["ts"] == t0) & (q["site"] != "Dongsi")
        q.loc[at0_other, "pm25"] = rng.uniform(0, 500, int(at0_other.sum()))
        pert = feature_frame(q, "bj12", h, on, cfg)
        m = full["origin"] == t0
        dong = m & (full["site"] == "Dongsi")
        pd.testing.assert_frame_equal(full.loc[dong, new], pert.loc[dong, new])
        own = ["pres_tend24", "wind_u", "wind_v", "dewpt_dep", "rain_sum6", "rain_sum24"]
        pd.testing.assert_frame_equal(full.loc[m, own], pert.loc[m, own])


@pytest.mark.skipif(not DATA.exists(), reason="needs the processed Beijing panel")
def test_neural_inputs_take_physical_channels_without_future_values():
    from pm25l1.design import build_design, load_models_config, load_panel
    from pm25l1.models.neural import sequence_inputs
    from pm25l1.config import load_config
    mcfg = load_models_config()
    on = copy.deepcopy(mcfg)
    on["features"]["physical"]["enabled"] = True
    p = load_panel("bj12")
    p = p[p["site"].isin(["Dongsi", "Huairou"]) & (p["ts"] < pd.Timestamp("2014-03-01"))].reset_index(drop=True)
    cfg = load_config()
    cfg["bj12"]["window"] = ["2013-03-01 00:00", "2014-02-28 23:00"]
    d = build_design("bj12", 6, "main", panel=p, cfg=cfg, mcfg=on)
    arr, pos, first, static, cols = sequence_inputs(d, p, on, 24)
    for c in ("pres_tend24", "wind_u", "wind_v", "dewpt_dep", "rain_sum6", "rain_sum24"):
        assert c in cols
    # perturb everything after an origin in the validation block (training statistics are
    # then unchanged): the windows ending at that origin must be identical
    t0 = pd.Timestamp("2014-01-10 08:00")
    assert t0 > d.bounds["train"][1]
    q = p.copy()
    after = q["ts"] > t0
    for c in ("pm25", "PRES", "TEMP", "DEWP", "RAIN", "WSPM"):
        q.loc[after, c] = 999.0
    q.loc[after, "wd"] = "S"
    arr2, pos2, first2, _, _ = sequence_inputs(d, q, on, 24)
    from pm25l1.models.neural import _gather
    k = np.nonzero((d.frame["origin"] == t0).to_numpy())[0]
    assert len(k) == 2
    assert np.array_equal(_gather(arr, pos[k], first[k], 24), _gather(arr2, pos2[k], first2[k], 24))
    k2 = np.nonzero((d.frame["origin"] == t0 + pd.Timedelta("1h")).to_numpy())[0]
    assert not np.array_equal(_gather(arr, pos[k2], first[k2], 24), _gather(arr2, pos2[k2], first2[k2], 24))
