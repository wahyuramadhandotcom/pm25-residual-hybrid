"""Paths and configuration loading."""
from __future__ import annotations

from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs" / "data.yaml"
RAW = REPO / "data" / "raw"
INTERIM = REPO / "data" / "interim"
PROCESSED = REPO / "data" / "processed"
AUDIT = REPO / "reports" / "audit"


def load_config(path: Path | str = CONFIG) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)
