"""Stage 2 check: every model runs on the pseudo split, AR-LRX traces are identical to the
published functions, neural fits are deterministic, and the pipeline reproduces the
published persistence RMSE (Wang and Du, 2026). No accuracy of any fitted model is
computed or printed. Output: reports/stage2/check.json and timings.

    python tools/stage2_check.py                 # 3 Beijing sites, all horizons
    python tools/stage2_check.py --quick         # neural models capped at 2 epochs
    python tools/stage2_check.py --sites all     # all 12 Beijing sites (slow)

The UCI 394 code path is checked on Chengdu (supplementary city, not a confirmation city;
D14), again without computing accuracy.
"""
from __future__ import annotations

import argparse
import copy
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pm25l1.design import build_design, load_models_config, load_panel  # noqa: E402
from pm25l1.models import tabular as T  # noqa: E402
from pm25l1.models.arima_model import run_arima  # noqa: E402
from pm25l1.models.arlrx_l1 import run_arlrx_l1  # noqa: E402
from pm25l1.models.combination import run_kang  # noqa: E402
from pm25l1.models.neural import run_neural  # noqa: E402
from pm25l1.models.prophet_model import run_prophet  # noqa: E402

PUBLISHED_PERSISTENCE = {1: 21.369, 6: 61.341, 24: 98.151}   # Wang and Du (2026), test RMSE


def persistence_replication(panel) -> dict:
    """Wang and Du split: unique target hours 70/15/15 per horizon; rows with an observed
    target and an observed y(t); persistence = y(t)."""
    from pm25l1.features import FrameSpec, make_direct_frame
    out = {}
    for h, ref in PUBLISHED_PERSISTENCE.items():
        f = make_direct_frame(panel, FrameSpec(horizon=h, own_lags=(0,), cross_lags=(), forward_fill_limit=0))
        f = f[f["y"].notna()]
        tt = np.sort(f["target_ts"].unique())
        test = f[(f["target_ts"] >= tt[int(np.floor(0.85 * len(tt)))]) & f["pm25_raw_t"].notna()]
        rmse = float(np.sqrt(np.mean((test["y"] - test["pm25_raw_t"]) ** 2)))
        out[f"h{h}"] = {"rmse": round(rmse, 3), "published": ref, "n": int(len(test)),
                        "rel_diff_pct": round(100 * (rmse - ref) / ref, 3)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", default="Dongsi,Huairou,Tiantan")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()
    mcfg = load_models_config()
    if a.quick:
        mcfg = copy.deepcopy(mcfg)
        for k in ("lstm", "cnn_lstm"):
            mcfg["models"][k]["max_epochs"] = 2
    full = load_panel("bj12")
    panel = full if a.sites == "all" else full[full["site"].isin(a.sites.split(","))]
    rep = {"environment": {"python": platform.python_version(), "platform": platform.platform()},
           "sites": a.sites, "quick": a.quick, "persistence_replication": persistence_replication(full),
           "runs": {}}
    import importlib
    for mod in ("numpy", "pandas", "sklearn", "xgboost", "lightgbm", "statsmodels", "torch", "prophet",
                "pyarrow"):
        rep["environment"][mod] = importlib.import_module(mod).__version__
    import pm25l1
    rep["environment"]["msvcp140"] = pm25l1.cpp_runtime()   # D32: must be the system copy
    t_all = time.time()
    for h in (1, 6, 24):
        d = build_design("bj12", h, "pseudo", panel=panel, mcfg=mcfg)
        R = {"rows": d.frame["block"].value_counts().to_dict(), "dropped": d.n_dropped, "models": {}}

        def rec(res):
            R["models"][res.model] = {"finite": True, "runtime_s": res.runtime_s, "params": res.params}
            return res

        rec(T.persistence(d))
        rec(T.seasonal_naive_24(d, panel))
        rec(T.linear_regression(d))
        rec(T.ridge(d, mcfg))
        rec(T.elastic_net(d, mcfg))
        rx = rec(T.xgboost(d))
        rec(T.lightgbm(d))
        rec(run_arima(d, panel, mcfg))
        rec(run_prophet(d, mcfg))
        rl = rec(run_neural(d, panel, mcfg, "lstm", seeds=[42], threads=a.threads))
        rl2 = run_neural(d, panel, mcfg, "lstm", seeds=[42], threads=a.threads)
        R["lstm_rerun_identical"] = bool(np.array_equal(rl.test_pred, rl2.test_pred)
                                         and np.array_equal(rl.val_pred, rl2.val_pred))
        rec(run_neural(d, panel, mcfg, "cnn_lstm", seeds=[42], threads=a.threads))
        for res in run_kang(d, rx, rl, mcfg).values():
            rec(res)
        R["arlrx"] = {}
        for kind in ("linear", "structural", "struct_linear"):
            for aug in (False, True):
                out = run_arlrx_l1(d, kind, augmented=aug, check=True)
                m = out.pop("_meta")
                for res in out.values():
                    rec(res)
                R["arlrx"][m["tag"]] = {"identity_max_abs_diff": m["identity_max_abs_diff"],
                                        "g_best": m["g_best"], "w_panel": m["w_panel"],
                                        "runtime_s": m["runtime_s"]}
        rep["runs"][f"bj12_h{h}"] = R
        print(f"h={h} done, {round(time.time() - t_all)} s", flush=True)
    # UCI 394 code path on Chengdu (supplementary): build + persistence + one AR-LRX variant
    five = load_panel("five", cities=("Chengdu",))
    d5 = build_design("five", 6, "pseudo", panel=five, mcfg=mcfg)
    out = run_arlrx_l1(d5, "structural", augmented=False, check=True)
    rep["five_chengdu_h6"] = {"rows": d5.frame["block"].value_counts().to_dict(),
                              "identity_max_abs_diff": out["_meta"]["identity_max_abs_diff"],
                              "n_features": len(d5.features)}
    ident = [v["identity_max_abs_diff"] for r in rep["runs"].values() for v in r["arlrx"].values()]
    ident.append(rep["five_chengdu_h6"]["identity_max_abs_diff"])
    rep["summary"] = {
        "arlrx_identity_all_zero": bool(all(x == 0.0 for x in ident)),
        "lstm_deterministic": bool(all(r["lstm_rerun_identical"] for r in rep["runs"].values())),
        "persistence_within_0.5pct": bool(all(abs(v["rel_diff_pct"]) < 0.5 for v in rep["persistence_replication"].values())),
        "total_seconds": round(time.time() - t_all, 1)}
    out_dir = ROOT / "reports" / "stage2"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "check.json").write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    print(json.dumps(rep["summary"], indent=2))
    print(json.dumps(rep["persistence_replication"], indent=2))
    return 0 if all(rep["summary"][k] for k in ("arlrx_identity_all_zero", "lstm_deterministic",
                                                  "persistence_within_0.5pct")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
