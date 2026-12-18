"""Stage 2b item 2b-3 (decision D39): split conformal prediction intervals on the Beijing
pseudo split, D34 matrix (D20 + F1), for persistence, LR, Ridge, XGBoost, LightGBM and AR-LRX.
The tree models are read from the cached fits of the five seeds of D37/D38; nothing is
refitted. Output: reports/stage2b/conformal.json and a section of stage2b_report.md.

    python tools/stage2b_conformal.py
"""
from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from pm25l1.config import load_config  # noqa: E402
from pm25l1.conformal import method_a, method_b, summarize  # noqa: E402
from pm25l1.design import build_design, load_models_config, load_panel  # noqa: E402
from pm25l1.models import tabular as T  # noqa: E402
from stage2b_dev import CACHE, OUT, config_mcfg  # noqa: E402

HORIZONS = (1, 6, 24)
ALPHAS = (0.20, 0.05)
SEEDS = (42, 1, 2, 3, 4)
DETERMINISTIC = ("persistence", "linear_regression", "ridge")
SEED_DEPENDENT = ("xgboost", "lightgbm", "arlrx_linear_scalar")
SEASON = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
          6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}


def load_cached(h: int, seed: int) -> dict:
    name = f"full__F1__ugm3__h{h}.npz" if seed == 42 else f"full__F1__ugm3__h{h}__seed{seed}.npz"
    z = np.load(CACHE / name, allow_pickle=False)
    return {k: z[k] for k in z.files}


def strata(fr_block: pd.DataFrame, cfg: dict, thr: float) -> dict:
    o = fr_block["origin"]
    md = o.dt.month * 100 + o.dt.day
    hs = cfg["beijing_heating_season"]
    (sm, sd), (em, ed) = hs["start_month_day"], hs["end_month_day"]
    return {
        "site": fr_block["site"].to_numpy(),
        "season": o.dt.month.map(SEASON).to_numpy(),
        "heating": ((md >= sm * 100 + sd) | (md <= em * 100 + ed)).to_numpy(),
        "origin_episode": (fr_block["pm25_lag0"].to_numpy(float) > thr),
        "target_episode": (fr_block["y"].to_numpy(float) > thr),
    }


def evaluate(y, lo, hi, a, st) -> dict:
    out = {"overall": summarize(y, lo, hi, a)}
    for key in ("site", "season"):
        out[key] = {str(v): summarize(y, lo, hi, a, st[key] == v) for v in np.unique(st[key])}
    for key in ("heating", "origin_episode", "target_episode"):
        out[key] = {str(bool(v)): summarize(y, lo, hi, a, st[key] == v) for v in (False, True)}
    return out


def main() -> int:
    cfg = load_config()
    thr = float(cfg["episode_threshold_ugm3"])
    mcfg = config_mcfg(load_models_config(), True, False)       # D34 matrix
    panel = load_panel("bj12")
    rep = {"decision": "D39", "matrix": "D34 (D20 + F1)", "seeds": list(SEEDS),
           "episode_threshold_ugm3": thr, "alphas": list(ALPHAS),
           "environment": {"python": platform.python_version(), "platform": platform.platform()},
           "per_horizon": {}}
    for h in HORIZONS:
        d = build_design("bj12", h, "pseudo", panel=panel, mcfg=mcfg)
        fr = d.frame
        va, te = fr[fr["block"] == "validation"], fr[fr["block"] == "test"]
        base = load_cached(h, 42)
        for k, blk in (("val", va), ("test", te)):
            if not (np.array_equal(base[f"y_{k}"], blk["y"].to_numpy(float))
                    and np.array_equal(base[f"site_{k}"], blk["site_code"].to_numpy())):
                raise AssertionError(f"cache and design rows differ (h={h}, {k})")
        pers = T.persistence(d)
        preds = {"persistence": {0: (pers.val_pred, pers.test_pred)}}
        for m in ("linear_regression", "ridge"):
            preds[m] = {0: (base[f"{m}__val"], base[f"{m}__test"])}
        for m in SEED_DEPENDENT:
            preds[m] = {}
            for s in SEEDS:
                z = load_cached(h, s)
                preds[m][s] = (z[f"{m}__val"], z[f"{m}__test"])
        y_cal, y_te = va["y"].to_numpy(float), te["y"].to_numpy(float)
        s_cal, s_te = va["site"].to_numpy(), te["site"].to_numpy()
        r_cal = va["pm25_lag0"].to_numpy(float) > thr
        st = strata(te, cfg, thr)
        res_h = {"n_calibration": int(len(va)), "n_test": int(len(te)),
                 "calibration_episode_share": float(r_cal.mean()),
                 "test_origin_episode_share": float(st["origin_episode"].mean()), "models": {}}
        for m, runs in preds.items():
            res_m = {}
            for a in ALPHAS:
                per_run = {"A": [], "B": []}
                fallbacks = []
                for s, (fv, ft) in runs.items():
                    lo, hi, _ = method_a(y_cal, fv, s_cal, ft, s_te, a)
                    per_run["A"].append(evaluate(y_te, lo, hi, a, st))
                    lo, hi, _, fb = method_b(y_cal, fv, s_cal, r_cal, ft, s_te, st["origin_episode"], a)
                    per_run["B"].append(evaluate(y_te, lo, hi, a, st))
                    fallbacks.append(fb)
                res_m[str(a)] = {meth: _aggregate(v) for meth, v in per_run.items()}
                res_m[str(a)]["B_fallback_groups"] = fallbacks[0]
            res_h["models"][m] = res_m
        rep["per_horizon"][h] = res_h
        print(f"h={h} done", flush=True)
    (OUT / "conformal.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    print(json.dumps({h: {m: {a: {k: round(v[k]["overall"]["coverage"]["mean"], 4) for k in ("A", "B")}
                              for a, v in r["models"][m].items()} for m in r["models"]}
                      for h, r in rep["per_horizon"].items()}, indent=1))
    return 0


def _aggregate(runs: list) -> dict:
    """Mean and range over seeds of every number in the nested summaries (one run for the
    deterministic models)."""
    def rec(objs):
        first = objs[0]
        if isinstance(first, dict):
            return {k: rec([o[k] for o in objs]) for k in first}
        vals = np.array(objs, float)
        return {"mean": float(vals.mean()), "min": float(vals.min()), "max": float(vals.max())}
    return rec(runs)


if __name__ == "__main__":
    raise SystemExit(main())
