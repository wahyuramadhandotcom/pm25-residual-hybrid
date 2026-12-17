"""Forecasting models for L1. Every runner takes a `Design` and returns a `Result`:
validation predictions from a fit on the training block (used for tuning), and test
predictions from one refit on training + validation with the selected configuration
(protocol C3, C6, C7). Test rows are predicted exactly once.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Result:
    model: str
    val_pred: np.ndarray
    test_pred: np.ndarray
    params: dict = field(default_factory=dict)
    runtime_s: float = 0.0
    extra: dict = field(default_factory=dict)      # arrays or scalars kept with the result

    def check(self, design) -> "Result":
        nv = int((design.frame["block"] == "validation").sum())
        nt = int((design.frame["block"] == "test").sum())
        if len(self.val_pred) != nv or len(self.test_pred) != nt:
            raise ValueError(f"{self.model}: prediction length {len(self.val_pred)}/{len(self.test_pred)} "
                             f"!= rows {nv}/{nt}")
        if not (np.all(np.isfinite(self.val_pred)) and np.all(np.isfinite(self.test_pred))):
            raise ValueError(f"{self.model}: non-finite predictions")
        return self


class Timer:
    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *a):
        self.s = round(time.time() - self.t0, 3)
