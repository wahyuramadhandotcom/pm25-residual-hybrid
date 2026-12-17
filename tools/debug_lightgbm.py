"""Diagnose the LightGBM crash seen on Windows (Stage 2 check):
'OSError: access violation reading 0x0' in LGBM_DatasetSetField.

Tests on the pseudo split of three Beijing sites, h = 1 (no accuracy computed):
  A. LightGBM alone (pm25l1 imported first, so its C++ runtime fix is active, D32);
  B. XGBoost fitted first, then LightGBM in the same process (order of stage2_check);
  N. pyarrow imported BEFORE pm25l1 (fix bypassed): expected to reproduce the crash.
Logs the path of the msvcp140.dll loaded in the process. Output appended to
reports/stage2/debug_lightgbm.txt.

    python tools/debug_lightgbm.py A
    python tools/debug_lightgbm.py B
    python tools/debug_lightgbm.py N
"""
from __future__ import annotations

import os
import platform
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "reports" / "stage2" / "debug_lightgbm.txt"
OUT.parent.mkdir(parents=True, exist_ok=True)
mode = (sys.argv[1] if len(sys.argv) > 1 else "A").upper()
if mode == "N":
    import pyarrow  # noqa: F401  (loads pyarrow's bundled msvcp140.dll first)


def log(*a):
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    with open(OUT, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


log(f"===== mode {mode} =====")
try:
    import pm25l1
    import numpy as np
    import pyarrow
    log("pyarrow", pyarrow.__version__, "| msvcp140 loaded from:", pm25l1.cpp_runtime())
    log("python", platform.python_version(), platform.platform(), "numpy", np.__version__)
    from pm25l1.design import build_design, load_panel
    p = load_panel("bj12")
    p = p[p["site"].isin(["Dongsi", "Huairou", "Tiantan"])]
    ds = build_design("bj12", 1, "pseudo", panel=p).panel_dataset()
    X, y = ds.X_train, ds.y_train
    log("X", X.shape, X.dtype, "C", X.flags["C_CONTIGUOUS"], "finite", bool(np.isfinite(X).all()))
    log("y", y.shape, y.dtype, "C", y.flags["C_CONTIGUOUS"], "finite", bool(np.isfinite(y).all()))
    if mode == "B":
        import xgboost as xgb
        log("xgboost", xgb.__version__)
        xgb.XGBRegressor(n_estimators=5, tree_method="hist", n_jobs=-1).fit(X, y)
        log("xgboost fit OK")
    import lightgbm as lgb
    log("lightgbm", lgb.__version__)
    lgb.LGBMRegressor(n_estimators=5, verbose=-1).fit(X, y)
    log("lightgbm fit OK")
except Exception as e:  # noqa: BLE001
    log("FAILED:", type(e).__name__, e)
    log(traceback.format_exc().splitlines()[-1])
