"""Canonical hourly panels built from the verified raw files.

Output (data/processed/):
  bj12_panel.parquet  12 Beijing stations, 2013-03-01 00:00 to 2017-02-28 23:00
  five_panel.parquet  Shanghai, Guangzhou (confirmation) and Chengdu (supplementary),
                      2013-01-01 00:00 to 2015-12-31 23:00

Rules (docs/decision_log.md):
  * complete hourly grid per site; gaps stay missing, nothing is imputed here (D10);
  * the target pm25 is never altered (D12); covariates outside physical bounds are set
    to missing and counted (D11);
  * derived columns use only the timestamp (season, heating season) or information
    within the same hour (run-length flag), so they carry no future information.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import raw
from .config import PROCESSED, load_config

KEY = ["dataset", "city", "site", "ts"]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _timestamp(df: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(df[["year", "month", "day", "hour"]])


def _grid(window: list[str]) -> pd.DatetimeIndex:
    return pd.date_range(window[0], window[1], freq="h", name="ts")


def season_columns(ts: pd.Series, cfg: dict) -> pd.DataFrame:
    month_to_code = {m: int(c) for c, ms in cfg["seasons"]["months"].items() for m in ms}
    code = ts.dt.month.map(month_to_code).astype("int8")
    year = ts.dt.year + (ts.dt.month == 12).astype(int)  # December joins next winter
    season_year = np.where(code == 4, year, ts.dt.year).astype("int16")
    names = cfg["seasons"]["codes"]
    label = [f"{y}-{names[int(c)]}" for y, c in zip(season_year, code)]
    return pd.DataFrame({"season": code.values, "season_year": season_year,
                         "season_label": label}, index=ts.index)


def heating_flag(ts: pd.Series, cfg: dict) -> pd.Series:
    (sm, sd), (em, ed) = cfg["beijing_heating_season"]["start_month_day"], cfg["beijing_heating_season"]["end_month_day"]
    md = ts.dt.month * 100 + ts.dt.day
    return ((md >= sm * 100 + sd) | (md <= em * 100 + ed)).astype("int8")


def run_length(s: pd.Series) -> pd.Series:
    """Length of the run of identical consecutive non-missing values containing each hour.

    The flag describes data quality for the audit; it is not used as a model feature.
    """
    v = s.to_numpy()
    out = np.zeros(len(v), dtype=np.int32)
    i = 0
    n = len(v)
    while i < n:
        if np.isnan(v[i]):
            i += 1
            continue
        j = i + 1
        while j < n and not np.isnan(v[j]) and v[j] == v[i]:
            j += 1
        out[i:j] = j - i
        i = j
    return pd.Series(out, index=s.index)


def apply_bounds(df: pd.DataFrame, bounds: dict) -> dict:
    counts = {}
    for col, (lo, hi) in bounds.items():
        bad = df[col].notna() & ((df[col] < lo) | (df[col] > hi))
        counts[col] = int(bad.sum())
        df.loc[bad, col] = np.nan
    return counts


def content_hash(df: pd.DataFrame) -> str:
    """Platform-independent digest of the panel content (values, not file bytes)."""
    h = pd.util.hash_pandas_object(df, index=False).to_numpy()
    cols = "|".join(f"{c}:{df[c].dtype}" for c in df.columns).encode()
    return hashlib.sha256(cols + h.tobytes()).hexdigest()


# ---------------------------------------------------------------------------
# Beijing multi-site (UCI 501)
# ---------------------------------------------------------------------------
def build_bj12(files: dict[str, Path], cfg: dict) -> tuple[pd.DataFrame, dict]:
    c = cfg["bj12"]
    grid = _grid(c["window"])
    covs = c["pollutant_covariates"] + c["met_covariates"]
    frames, log = [], {"out_of_bounds": {}, "rows_outside_window": 0}
    for name in sorted(files):
        d = pd.read_csv(files[name])
        stations = d["station"].unique()
        if len(stations) != 1:
            raise ValueError(f"{name}: more than one station")
        st = stations[0]
        if st not in c["stations"]:
            raise ValueError(f"{name}: station {st} not in config")
        d["ts"] = _timestamp(d)
        if d["ts"].duplicated().any():
            raise ValueError(f"{name}: duplicated timestamps")
        log["rows_outside_window"] += int((~d["ts"].isin(grid)).sum())
        d = d.set_index("ts").reindex(grid)
        d.index.name = "ts"
        d = d.reset_index()
        oob = apply_bounds(d, cfg["covariate_bounds"]["bj12"])
        log["out_of_bounds"][st] = oob
        out = pd.DataFrame({
            "dataset": "bj12", "city": "Beijing", "site": st, "site_type": "MEP",
            "role": c["role"], "ts": d["ts"], "pm25": d["PM2.5"].astype("float64"),
        })
        for col in covs:
            out[col] = d[col].astype("float64")
        for col in c["categorical_covariates"]:
            out[col] = d[col].astype("string")
        frames.append(out)
    panel = pd.concat(frames, ignore_index=True)
    return _finish(panel, cfg, heating=True), log


# ---------------------------------------------------------------------------
# Five cities (UCI 394)
# ---------------------------------------------------------------------------
def build_five(files: dict[str, Path], cfg: dict) -> tuple[pd.DataFrame, dict]:
    c = cfg["five"]
    grid = _grid(c["window"])
    frames, log = [], {"out_of_bounds": {}, "duplicate_check": {}}
    for city, spec in c["cities"].items():
        d = pd.read_csv(files[f"{city}PM20100101_20151231.csv"])
        d["ts"] = _timestamp(d)
        if d["ts"].duplicated().any():
            raise ValueError(f"{city}: duplicated timestamps")
        for dup, orig in spec.get("duplicate_columns_dropped", {}).items():
            a, b = d[dup], d[orig]
            same = bool(((a == b) | (a.isna() & b.isna())).all())
            log["duplicate_check"][f"{city}:{dup}=={orig}"] = same
            if not same:
                raise ValueError(f"{city}: {dup} is no longer identical to {orig}; revisit D6")
        d = d.set_index("ts").reindex(grid).reset_index()
        oob = apply_bounds(d, cfg["covariate_bounds"]["five"])
        log["out_of_bounds"][city] = oob
        for col_src, site in spec["sites"].items():
            out = pd.DataFrame({
                "dataset": "five", "city": city, "site": site,
                "site_type": "US_consulate" if site == "US Post" else "MEP",
                "role": spec["role"], "ts": d["ts"], "pm25": d[col_src].astype("float64"),
            })
            for col in c["met_covariates"]:
                out[col] = d[col].astype("float64")
            for col in c["categorical_covariates"]:
                out[col] = d[col].astype("string")
            frames.append(out)
    panel = pd.concat(frames, ignore_index=True)
    return _finish(panel, cfg, heating=False), log


def _finish(panel: pd.DataFrame, cfg: dict, heating: bool) -> pd.DataFrame:
    panel = panel.sort_values(["city", "site", "ts"], kind="mergesort").reset_index(drop=True)
    seas = season_columns(panel["ts"], cfg)
    panel = pd.concat([panel, seas], axis=1)
    if heating:
        panel["heating_season"] = heating_flag(panel["ts"], cfg)
    panel["pm25_run_len"] = (
        panel.groupby(["city", "site"], sort=False)["pm25"].transform(run_length).astype("int32")
    )
    for col in ("dataset", "city", "site", "site_type", "role", "season_label"):
        panel[col] = panel[col].astype("string")
    return panel


# ---------------------------------------------------------------------------
def build_all(cfg: dict | None = None, out_dir: Path = PROCESSED) -> dict:
    cfg = cfg or load_config()
    out_dir.mkdir(parents=True, exist_ok=True)
    bj_files = raw.extract_bj12(cfg["sources"]["bj12"])
    five_files = raw.extract_five(cfg["sources"]["five"])
    bj, bj_log = build_bj12(bj_files, cfg)
    five, five_log = build_five(five_files, cfg)
    manifest = {"pandas": pd.__version__, "numpy": np.__version__, "panels": {}}
    for name, df, lg in (("bj12_panel", bj, bj_log), ("five_panel", five, five_log)):
        path = out_dir / f"{name}.parquet"
        df.to_parquet(path, index=False)
        manifest["panels"][name] = {
            "rows": int(len(df)), "columns": list(df.columns),
            "sites": int(df.groupby(["city", "site"]).ngroups),
            "ts_min": str(df["ts"].min()), "ts_max": str(df["ts"].max()),
            "content_sha256": content_hash(df), "build_log": lg,
        }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
