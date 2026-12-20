"""Design matrices for one (dataset, horizon, split): the common input of every model.

Splits (D8, D19)
  main      70/15/15 of the study window (protocol C1-C8)
  o1..o4    seasonal origins of configs/data.yaml (`origins_proposal`); training = every
            target hour before the validation block (expanding window)
  pseudo    the training block of `main` re-split 70/15/15; used only for code checks and
            timing, so that nothing about the real validation or test blocks is seen.
  tpilot    timing split of configs/runs.yaml (D47), inside every real training block.

A row belongs to a block when its origin AND its target hour lie in that block's
[start, end] (horizon embargo, D13). Rows are ordered block, origin, site, so that the
chronological cross-fitting folds of AR-LRX are folds in time.

Key columns for the structural first stage (D21). The published AR-LRX code looks for
key columns by name, in the order ("Store", "DayOfWeek", "Promo") and falls back level by
level. The L1 keys are passed under those names, unchanged code, with this meaning:
    Store     -> site code
    DayOfWeek -> hour of the target time
    Promo     -> month of the target time
so the hierarchy is site x hour x month -> site x hour -> site -> global mean.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .config import PROCESSED, REPO, load_config
from .features import FrameSpec, make_direct_frame, split_bounds

KEY_ALIAS = {"Store": "site_code", "DayOfWeek": "target_hour", "Promo": "target_month"}
COMPASS16 = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
             "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
CBWD = {"NE": 45.0, "SE": 135.0, "SW": 225.0, "NW": 315.0}


def load_models_config(path: Path | str = REPO / "configs" / "models.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_panel(name: str, cities: tuple[str, ...] | None = None) -> pd.DataFrame:
    p = pd.read_parquet(PROCESSED / f"{name}_panel.parquet")
    if cities:
        p = p[p["city"].isin(cities)].reset_index(drop=True)
    return p


# ---------------------------------------------------------------------------- splits
def split_definitions(name: str, cfg: dict | None = None) -> dict[str, dict]:
    cfg = cfg or load_config()
    win = cfg[name]["window"]
    one_h = pd.Timedelta("1h")
    out = {}
    main = split_bounds(win[0], win[1], cfg["split_fractions"])
    out["main"] = {k: main[k] for k in ("train", "validation", "test")}
    for i, o in enumerate(cfg["origins_proposal"][name], start=1):
        v0, v1 = pd.Timestamp(o["validation"][0]), pd.Timestamp(o["validation"][1])
        t0, t1 = pd.Timestamp(o["test"][0]), pd.Timestamp(o["test"][1])
        out[f"o{i}"] = {"train": (pd.Timestamp(win[0]), v0 - one_h),
                        "validation": (v0, v1), "test": (t0, t1)}
    tr = main["train"]
    ps = split_bounds(str(tr[0]), str(tr[1]), cfg["split_fractions"])
    out["pseudo"] = {k: ps[k] for k in ("train", "validation", "test")}
    out.update(extra_splits(name))
    return out


RUNS_CONFIG = REPO / "configs" / "runs.yaml"


def extra_splits(name: str, path: Path | str = RUNS_CONFIG) -> dict[str, dict]:
    """Splits of configs/runs.yaml (Stage 3; the timing split `tpilot` of D47)."""
    path = Path(path)
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as fh:
        runs = yaml.safe_load(fh) or {}
    out = {}
    for split, per_ds in (runs.get("splits") or {}).items():
        if name in per_ds:
            out[split] = {p: (pd.Timestamp(per_ds[name][p][0]), pd.Timestamp(per_ds[name][p][1]))
                          for p in ("train", "validation", "test")}
    return out


def block_labels(frame: pd.DataFrame, bounds: dict) -> pd.Series:
    lab = pd.Series(pd.NA, index=frame.index, dtype="string")
    for part in ("train", "validation", "test"):
        lo, hi = bounds[part]
        inside = frame["origin"].between(lo, hi) & frame["target_ts"].between(lo, hi)
        lab[inside] = part
    return lab


# --------------------------------------------------------------------------- features
def _wind(values: pd.Series, kind: str) -> pd.DataFrame:
    v = values.astype("string")
    if kind == "wd":
        deg = v.map({k: i * 22.5 for i, k in enumerate(COMPASS16)}).astype(float)
        calm = pd.Series(0.0, index=v.index)
    else:
        deg = v.map(CBWD).astype(float)
        calm = (v == "cv").astype(float)
        deg = deg.where(calm == 0, np.nan)
    rad = np.deg2rad(deg)
    s, c = np.sin(rad), np.cos(rad)
    s = s.where(~((calm == 1) & s.isna()), 0.0)
    c = c.where(~((calm == 1) & c.isna()), 0.0)
    out = pd.DataFrame({"wind_sin": s, "wind_cos": c})
    if kind != "wd":
        out["wind_calm"] = calm.where(v.notna(), np.nan)
    return out


def _stage2b_inputs(fr: pd.DataFrame, panel: pd.DataFrame, name: str, f: dict) -> pd.DataFrame:
    """Optional Stage 2b inputs (D33): physical set F1 and the upwind PM2.5 mean. Both are
    off unless enabled in the feature configuration, so the D20 matrix is unchanged by
    default. Rows of `fr` follow the panel sorted by (city, site, ts), as in
    `make_direct_frame`."""
    phys = f.get("physical") or {}
    upw = f.get("upwind") or {}
    if not (phys.get("enabled") or upw.get("enabled")):
        return fr
    from .physical import physical_frame, upwind_frame
    p = panel.sort_values(["city", "site", "ts"], kind="mergesort").reset_index(drop=True)
    if not (p["ts"].to_numpy() == fr["origin"].to_numpy()).all():
        raise ValueError("feature frame and panel are not aligned")
    lim = f["forward_fill_limit_hours"]
    parts = [fr]
    if phys.get("enabled"):
        x = physical_frame(p, name, lim, rain_windows=tuple(phys.get("rain_windows", (6, 24))),
                           pres_lag=int(phys.get("pres_lag", 24)))
        parts.append(x.set_axis(fr.index))
    if upw.get("enabled"):
        coords = (upw.get("coordinates") or {}).get(name)
        if not coords:
            raise KeyError(f"upwind feature enabled but no site coordinates for {name} (D33)")
        x = upwind_frame(p, name, coords, lim, lag=int(upw.get("lag", 1)))
        parts.append(x.set_axis(fr.index))
    return pd.concat(parts, axis=1)


def feature_frame(panel: pd.DataFrame, name: str, h: int, mcfg: dict, cfg: dict) -> pd.DataFrame:
    f = mcfg["features"]
    rules = cfg["leakage"]
    wind_col = f["wind"][name]
    spec = FrameSpec(
        horizon=h, own_lags=tuple(f["own_lags"]), own_rolling=tuple(f["own_rolling"]),
        cross_lags=tuple(f["cross_lags"]), covariates=tuple(f["covariates"][name]),
        covariate_lags=tuple(f["covariate_lags"]), categorical=(wind_col,),
        forward_fill_limit=f["forward_fill_limit_hours"],
        rules={k: rules[k] for k in ("own_site_min_lag_hours", "cross_site_min_lag_hours",
                                     "covariate_min_lag_hours")})
    fr = make_direct_frame(panel, spec)
    w = _wind(fr.pop(f"{wind_col}_lag0"), wind_col)
    fr = pd.concat([fr, w], axis=1)
    fr = _stage2b_inputs(fr, panel, name, f)
    sites = sorted(panel[["city", "site"]].drop_duplicates().itertuples(index=False, name=None))
    code = {s: i for i, s in enumerate(sites)}
    fr["site_code"] = [code[(c, s)] for c, s in zip(fr["city"], fr["site"])]
    for i, (c, s) in enumerate(sites[1:], start=1):
        fr[f"site_d{i}"] = (fr["site_code"] == i).astype(float)
    hr = fr["target_ts"].dt.hour
    doy = fr["target_ts"].dt.dayofyear
    fr["target_hour_sin"], fr["target_hour_cos"] = np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)
    fr["target_doy_sin"], fr["target_doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    if name == "bj12":
        hs = cfg["beijing_heating_season"]
        md = fr["target_ts"].dt.month * 100 + fr["target_ts"].dt.day
        (sm, sd), (em, ed) = hs["start_month_day"], hs["end_month_day"]
        fr["target_heating"] = ((md >= sm * 100 + sd) | (md <= em * 100 + ed)).astype(float)
    excl = list(f.get("exclude") or [])        # sensitivity analyses only (D44 via configs/runs.yaml)
    missing = [c for c in excl if c not in fr.columns]
    if missing:
        raise KeyError(f"cannot exclude unknown feature columns {missing}")
    return fr.drop(columns=excl)


META = ["dataset", "city", "site", "site_code", "origin", "target_ts", "block", "y", "pm25_raw_t"]


@dataclass
class Design:
    name: str
    horizon: int
    split: str
    bounds: dict
    frame: pd.DataFrame                  # META + feature columns, ordered block/origin/site
    features: list                       # imputed tabular features (incl. indicators, keys)
    raw_features: list                   # before imputation
    medians: dict = field(default_factory=dict)
    i_train_end: int = 0
    i_val_end: int = 0
    n_dropped: dict = field(default_factory=dict)

    def panel_dataset(self):
        """AR-LRX PanelDataset: train | validation | test, key columns under their aliases."""
        from .ext import P
        fr = self.frame.copy()
        for alias, col in KEY_ALIAS.items():
            fr[alias] = fr[col].astype(float)
        names = [c for c in self.features if c not in KEY_ALIAS.values()] + list(KEY_ALIAS)
        return P.PanelDataset(name=f"{self.name}_h{self.horizon}_{self.split}",
                              feature_set="L1", feature_names=names, frame=fr,
                              i_train_end=self.i_train_end, i_val_end=self.i_val_end,
                              target_col="y", date_col="origin", lag_rule="fixed",
                              n_lags=0)

    def block(self, part: str) -> pd.DataFrame:
        return self.frame[self.frame["block"] == part]


def build_design(name: str, h: int, split: str, *, panel: pd.DataFrame | None = None,
                 cfg: dict | None = None, mcfg: dict | None = None,
                 cities: tuple[str, ...] | None = None) -> Design:
    cfg = cfg or load_config()
    mcfg = mcfg or load_models_config()
    panel = panel if panel is not None else load_panel(name, cities)
    bounds = split_definitions(name, cfg)[split]
    fr = feature_frame(panel, name, h, mcfg, cfg)
    fr["block"] = block_labels(fr, bounds)
    n0 = len(fr)
    fr = fr[fr["block"].notna()]
    n_block = len(fr)
    keep = fr["y"].notna() & fr["pm25_lag0"].notna()          # evaluation rows (D18)
    dropped = {"rows_outside_blocks": int(n0 - n_block),
               "target_missing": int(fr["y"].isna().sum()),
               "origin_value_missing_with_target": int((fr["y"].notna() & fr["pm25_lag0"].isna()).sum())}
    fr = fr[keep].copy()
    order = {"train": 0, "validation": 1, "test": 2}
    fr["_b"] = fr["block"].map(order).astype(int)
    fr = fr.sort_values(["_b", "origin", "site_code"], kind="mergesort").drop(columns="_b").reset_index(drop=True)

    raw = [c for c in fr.columns if c not in META]
    tr = fr["block"] == "train"
    med, feats = {}, []
    for c in raw:
        x = fr[c].astype(float)
        if x[tr].isna().any() or x.isna().any():
            m = float(np.nanmedian(x[tr])) if x[tr].notna().any() else 0.0
            med[c] = m
            if x[tr].isna().any():
                fr[f"{c}_isna"] = x.isna().astype(float)
                feats.append(f"{c}_isna")
            fr[c] = x.fillna(m)
        else:
            fr[c] = x
    features = raw + feats
    n_tr = int(tr.sum())
    n_va = int((fr["block"] == "validation").sum())
    return Design(name=name, horizon=h, split=split, bounds=bounds,
                  frame=fr[META + features], features=features, raw_features=raw,
                  medians=med, i_train_end=n_tr, i_val_end=n_tr + n_va, n_dropped=dropped)
