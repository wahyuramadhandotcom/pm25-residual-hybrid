"""Access to the pinned external code.

external/sag is the repository of the earlier pre-registered gating study (tag results-v1),
added as a git submodule with its own pinned submodule external/sag/external/arlrx (AR-LRX,
tag v1.0-dissertation). Both are imported unchanged:

    A  = experiments.arlrx      (make_stage1, run_arlrx, run_arlrx_segmented, GATE_GRID, ...)
    P  = experiments.protocol   (make_xgb, run_model, PanelDataset, SEED, ...)
    B  = experiments.baselines  (fp_lightgbm, GRID_LIGHTGBM)
    trace_arlrx, series_gate    (validation trace and per-series gate rules)

Set PM25L1_SAG to use a checkout elsewhere (for example during code tests).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from .config import REPO

SAG = Path(os.environ.get("PM25L1_SAG", REPO / "external" / "sag"))
if not (SAG / "src" / "sag").is_dir():
    raise ImportError(f"{SAG} does not hold the signal-aware-gating checkout; run "
                      "`git submodule update --init --recursive`.")
if str(SAG / "src") not in sys.path:
    sys.path.insert(0, str(SAG / "src"))

from sag import paths as _sag_paths  # noqa: E402

_sag_paths.ARLRX = SAG / "external" / "arlrx"
_sag_paths.use_arlrx()

from sag import series_gate  # noqa: E402
from sag.gates import r2res, r2res_uncentred  # noqa: E402
from sag.trace import A, P, trace_arlrx  # noqa: E402
from src.experiments import baselines as B  # noqa: E402

__all__ = ["A", "P", "B", "trace_arlrx", "series_gate", "r2res", "r2res_uncentred", "SAG"]
