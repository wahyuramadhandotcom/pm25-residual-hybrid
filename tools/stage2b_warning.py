"""Stage 2b item 2b-4 (decision D41): warning evaluation for PM2.5 > 75 and > 150 ug/m3 on the
Beijing pseudo split, D34 matrix, from the cached fits of D37/D38 (no refit).
Output: reports/stage2b/warning.json and a section of stage2b_report.md.

    python tools/stage2b_warning.py
"""
from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from pm25l1.config import load_config  # noqa: E402
from pm25l1.design import build_design, load_models_config, load_panel  # noqa: E402
from pm25l1.models import tabular as T  # noqa: E402
from pm25l1.warning import evaluate, exceedance_probability  # noqa: E402
from stage2b_conformal import HORIZONS, SEASON, SEED_DEPENDENT, SEEDS, _aggregate, load_cached  # noqa: E402
from stage2b_dev import OUT, config_mcfg  # noqa: E402

THRESHOLDS = (75.0, 150.0)


def main() -> int:
    cfg = load_config()
    reg_thr = float(cfg["episode_threshold_ugm3"])           # origin regime of method B (D39)
    mcfg = config_mcfg(load_models_config(), True, False)
    panel = load_panel("bj12")
    rep = {"decision": "D41", "matrix": "D34 (D20 + F1)", "thresholds": list(THRESHOLDS),
           "seeds": list(SEEDS), "origin_regime_threshold": reg_thr,
           "environment": {"python": platform.python_version(), "platform": platform.platform()},
           "per_horizon": {}}
    for h in HORIZONS:
        d = build_design("bj12", h, "pseudo", panel=panel, mcfg=mcfg)
        fr = d.frame
        va, te = fr[fr["block"] == "validation"], fr[fr["block"] == "test"]
        base = load_cached(h, 42)
        if not np.array_equal(base["y_test"], te["y"].to_numpy(float)):
            raise AssertionError("cache and design rows differ")
        pers = T.persistence(d)
        runs = {"persistence": {0: (pers.val_pred, pers.test_pred)}}
        for m in ("linear_regression", "ridge"):
            runs[m] = {0: (base[f"{m}__val"], base[f"{m}__test"])}
        for m in SEED_DEPENDENT:
            runs[m] = {s: (load_cached(h, s)[f"{m}__val"], load_cached(h, s)[f"{m}__test"]) for s in SEEDS}
        y_cal, y_te = va["y"].to_numpy(float), te["y"].to_numpy(float)
        s_cal, s_te = va["site"].to_numpy(), te["site"].to_numpy()
        o_cal, o_te = va["pm25_lag0"].to_numpy(float), te["pm25_lag0"].to_numpy(float)
        r_cal, r_te = o_cal > reg_thr, o_te > reg_thr
        season = te["origin"].dt.month.map(SEASON).to_numpy()
        res_h = {}
        for c in THRESHOLDS:
            ev = y_te > c
            clim_site = {s: float(np.mean(y_cal[s_cal == s] > c)) for s in np.unique(s_cal)}
            clim = np.array([clim_site[s] for s in s_te])
            masks = {"all": np.ones(len(y_te), bool), "onset (origin <= c)": o_te <= c,
                     "continuation (origin > c)": o_te > c}
            masks.update({f"season {k}": season == k for k in ("winter", "spring", "summer", "autumn")})
            res_c = {"base_rate_test": float(ev.mean()), "base_rate_calibration": float(np.mean(y_cal > c)),
                     "models": {}}
            for m, rr in runs.items():
                per_seed = []
                for s, (fv, ft) in rr.items():
                    p, fb = exceedance_probability(y_cal, fv, s_cal, r_cal, ft, s_te, r_te, c)
                    out = {}
                    for name, mk in masks.items():
                        out[name] = evaluate(p[mk], ev[mk], p[mk] >= 0.5, ft[mk] > c, clim[mk])
                    per_seed.append(out)
                res_c["models"][m] = _aggregate_nan(per_seed)
                res_c["models"][m]["fallback_groups"] = [list(map(str, x)) for x in fb]
            res_h[str(int(c))] = res_c
        rep["per_horizon"][h] = res_h
        print(f"h={h} done", flush=True)
    (OUT / "warning.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    return 0


def _aggregate_nan(runs):
    """As _aggregate, but bins lists (variable length) are taken from the first run only."""
    def strip(o):
        if isinstance(o, dict):
            return {k: strip(v) for k, v in o.items() if k != "bins"}
        return o
    agg = _aggregate([strip(r) for r in runs])

    def put_bins(a, r):
        for k, v in r.items():
            if isinstance(v, dict):
                if "bins" in v:
                    a[k]["bins_first_seed"] = v["bins"]
                put_bins(a[k], v)
    put_bins(agg, runs[0])
    return agg


if __name__ == "__main__":
    raise SystemExit(main())
