"""Stage 1 data audit: integrity, missingness, plausibility, duplication, time alignment,
leakage checks and feasibility counts.

Scope rule for the confirmation cities (D14): only data-quality quantities are computed
(missingness, ranges, sentinels, duplication, timestamp alignment, usable-origin counts).
No distributional summary of PM2.5 (levels, episode shares, seasonal profiles) is computed
for Shanghai, Guangzhou or Chengdu before the pre-registration is frozen.

All numbers in reports/audit/ come from this module; the Markdown report is rendered here.
"""
from __future__ import annotations

import itertools
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from . import raw
from .build import content_hash
from .config import AUDIT, INTERIM, PROCESSED, load_config
from .features import FrameSpec, LeakageError, make_direct_frame, split_bounds

GAP_BINS = [(1, 1), (2, 3), (4, 6), (7, 24), (25, 72), (73, 168), (169, 10**9)]


# ---------------------------------------------------------------------------
def gaps(s: pd.Series) -> list[tuple[pd.Timestamp, int]]:
    m = s.isna().to_numpy()
    out, i, n = [], 0, len(m)
    while i < n:
        if m[i]:
            j = i
            while j < n and m[j]:
                j += 1
            out.append((s.index[i], j - i))
            i = j
        else:
            i += 1
    return out


def gap_profile(s: pd.Series) -> dict:
    g = gaps(s)
    lengths = np.array([x[1] for x in g], dtype=int)
    prof = {"n_missing": int(s.isna().sum()), "pct_missing": round(float(s.isna().mean() * 100), 2),
            "n_gaps": int(len(g)), "longest_gap_h": int(lengths.max()) if len(g) else 0,
            "longest_gap_start": str(max(g, key=lambda x: x[1])[0]) if g else None}
    for lo, hi in GAP_BINS:
        key = f"hours_in_gaps_{lo}_{hi if hi < 10**9 else 'inf'}"
        prof[key] = int(lengths[(lengths >= lo) & (lengths <= hi)].sum()) if len(g) else 0
    return prof


def lagged_diff_corr(x: pd.Series, y: pd.Series, ks=range(-3, 4)) -> dict:
    """corr(dx_t, dy_{t+k}). A peak at k > 0 means y lags x by k hours."""
    dx, dy = x.diff(), y.diff()
    res = {}
    for k in ks:
        j = pd.concat([dx, dy.shift(-k)], axis=1).dropna()
        res[int(k)] = round(float(j.corr().iloc[0, 1]), 3) if len(j) > 100 else None
    return res


def md_table(df: pd.DataFrame, floatfmt: str = "{:.2f}") -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        cells = []
        for v in row.tolist():
            if isinstance(v, float) and not np.isnan(v):
                cells.append(floatfmt.format(v))
            elif v is None or (isinstance(v, float) and np.isnan(v)):
                cells.append("")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
def run_audit(cfg: dict | None = None, out_dir: Path = AUDIT) -> dict:
    cfg = cfg or load_config()
    out_dir.mkdir(parents=True, exist_ok=True)
    A: dict = {"environment": {"python": platform.python_version(), "platform": platform.platform(),
                               "pandas": pd.__version__, "numpy": np.__version__}}

    # 1. Integrity ----------------------------------------------------------
    integ = {}
    for key, src in cfg["sources"].items():
        p = raw.verify_archive(src)
        integ[key] = {"file": src["file"], "bytes": p.stat().st_size, "sha256": raw.sha256_file(p),
                      "sha256_matches_config": True, "licence": src["licence"], "doi": src["doi"],
                      "n_member_files_verified": len(src["members"])}
    bj_files = raw.extract_bj12(cfg["sources"]["bj12"])
    five_files = raw.extract_five(cfg["sources"]["five"])
    A["integrity"] = integ

    # Raw (pre-screening) frames for quality checks --------------------------
    bj_raw = pd.concat([pd.read_csv(f) for f in sorted(bj_files.values())], ignore_index=True)
    bj_raw["ts"] = pd.to_datetime(bj_raw[["year", "month", "day", "hour"]])
    five_raw = {}
    for name, f in five_files.items():
        d = pd.read_csv(f)
        d["ts"] = pd.to_datetime(d[["year", "month", "day", "hour"]])
        five_raw[name.split("PM")[0]] = d.set_index("ts")

    # 2. Structure ----------------------------------------------------------
    struct = []
    for st, g in bj_raw.groupby("station"):
        dts = g["ts"].sort_values().diff().dropna()
        struct.append({"dataset": "bj12", "city": "Beijing", "series": st, "rows": len(g),
                       "first": str(g["ts"].min()), "last": str(g["ts"].max()),
                       "duplicated_ts": int(g["ts"].duplicated().sum()),
                       "regular_hourly": bool((dts == pd.Timedelta("1h")).all())})
    for city, d in five_raw.items():
        dts = d.index.to_series().diff().dropna()
        for col in [c for c in d.columns if c.startswith("PM_")]:
            s = d[col]
            struct.append({"dataset": "five", "city": city, "series": col, "rows": len(d),
                           "first": str(s.first_valid_index()), "last": str(s.last_valid_index()),
                           "duplicated_ts": int(d.index.duplicated().sum()),
                           "regular_hourly": bool((dts == pd.Timedelta("1h")).all())})
    struct = pd.DataFrame(struct)
    struct.to_csv(out_dir / "structure.csv", index=False)
    A["structure"] = {"bj12_rows_total": int(len(bj_raw)),
                      "all_regular": bool(struct["regular_hourly"].all()),
                      "duplicated_ts_total": int(struct["duplicated_ts"].sum())}

    # 3. Duplication and sharing --------------------------------------------
    dup = []
    for city, d in five_raw.items():
        pm = [c for c in d.columns if c.startswith("PM_")]
        for a, b in itertools.combinations(pm, 2):
            both = d[a].notna() & d[b].notna()
            dup.append({"city": city, "a": a, "b": b, "n_both": int(both.sum()),
                        "identical_share": round(float((d.loc[both, a] == d.loc[both, b]).mean()), 4),
                        "same_missing_pattern": round(float((d[a].isna() == d[b].isna()).mean()), 4)})
    dup = pd.DataFrame(dup)
    dup.to_csv(out_dir / "five_column_duplication.csv", index=False)
    A["duplication"] = dup[dup["identical_share"] > 0.99].to_dict("records")

    met = cfg["bj12"]["met_covariates"] + ["wd"]
    X = {st: g.set_index("ts")[met] for st, g in bj_raw.groupby("station")}
    share_rows = []
    for year_start in pd.date_range("2013-03-01", "2016-03-01", freq="12MS"):
        lo, hi = year_start, year_start + pd.DateOffset(years=1) - pd.Timedelta("1h")
        for a, b in itertools.combinations(sorted(X), 2):
            x, y = X[a].loc[lo:hi], X[b].loc[lo:hi]
            ok = x.notna().all(axis=1) & y.notna().all(axis=1)
            eq = float((x[ok].to_numpy() == y[ok].to_numpy()).all(axis=1).mean())
            share_rows.append({"period": f"{lo.date()}..{hi.date()}", "a": a, "b": b, "identical_met_share": round(eq, 4)})
    met_share = pd.DataFrame(share_rows)
    met_share.to_csv(out_dir / "bj12_met_sharing.csv", index=False)
    clusters = {}
    for per, g in met_share.groupby("period"):
        G = {s: {s} for s in X}
        for _, r in g[g["identical_met_share"] >= 0.99].iterrows():
            merged = G[r["a"]] | G[r["b"]]
            for s in merged:
                G[s] = merged
        clusters[per] = sorted({tuple(sorted(v)) for v in G.values()}, key=lambda t: (-len(t), t))
    A["bj12_met_groups"] = {k: [list(c) for c in v] for k, v in clusters.items()}

    # 4. Time alignment ------------------------------------------------------
    align = {"cross_dataset": {}, "within_city": []}
    bjp = bj_raw.pivot(index="ts", columns="station", values="PM2.5")
    fb = five_raw["Beijing"]
    for st in ("Dongsi", "Nongzhanguan"):
        a = bjp[st]
        res = {}
        for k in (-1, 0, 1):
            b = fb[f"PM_{st}"].shift(k).reindex(a.index)
            ok = a.notna() & b.notna()
            res[k] = round(float((a[ok] == b[ok]).mean()), 4)
        align["cross_dataset"][st] = {"identical_share_by_shift_k (u501[t] vs u394[t-k])": res}
    for city, d in five_raw.items():
        pm = [c for c in d.columns if c.startswith("PM_") and c != "PM_City Station"]
        d = d.loc["2013-01-01":]
        for a, b in itertools.combinations(pm, 2):
            r = lagged_diff_corr(d[a], d[b])
            align["within_city"].append({"dataset": "five", "city": city, "a": a, "b": b,
                                         "peak_k": max((k for k in r if r[k] is not None), key=lambda k: r[k]), **{f"k{k}": v for k, v in r.items()}})
    for a, b in [("Dongsi", "Tiantan"), ("Dongsi", "Nongzhanguan"), ("Guanyuan", "Wanliu"), ("Changping", "Dingling")]:
        r = lagged_diff_corr(bjp[a], bjp[b])
        align["within_city"].append({"dataset": "bj12", "city": "Beijing", "a": a, "b": b,
                                     "peak_k": max(r, key=lambda k: r[k]), **{f"k{k}": v for k, v in r.items()}})
    pd.DataFrame(align["within_city"]).to_csv(out_dir / "time_alignment_within_city.csv", index=False)
    A["time_alignment"] = align

    # 5. Processed panels ------------------------------------------------------
    bj = pd.read_parquet(PROCESSED / "bj12_panel.parquet")
    five = pd.read_parquet(PROCESSED / "five_panel.parquet")
    manifest = json.loads((PROCESSED / "manifest.json").read_text(encoding="utf-8"))
    A["panel_hashes_match_manifest"] = {
        "bj12_panel": content_hash(bj) == manifest["panels"]["bj12_panel"]["content_sha256"],
        "five_panel": content_hash(five) == manifest["panels"]["five_panel"]["content_sha256"],
    }
    A["covariate_out_of_bounds"] = {k: v["build_log"]["out_of_bounds"] for k, v in manifest["panels"].items()}

    # 6. Missingness (in-window) ---------------------------------------------
    miss_rows = []
    for name, P in (("bj12", bj), ("five", five)):
        cov_cols = [c for c in P.columns if c not in
                    {"dataset", "city", "site", "site_type", "role", "ts", "pm25", "season",
                     "season_year", "season_label", "heating_season", "pm25_run_len"}]
        for (city, site), g in P.groupby(["city", "site"], sort=True):
            s = g.set_index("ts")["pm25"]
            row = {"dataset": name, "city": city, "site": site, "role": g["role"].iloc[0],
                   "hours": len(g), **gap_profile(s)}
            for c in cov_cols:
                row[f"miss_{c}_pct"] = round(float(g[c].isna().mean() * 100), 2)
            miss_rows.append(row)
    miss = pd.DataFrame(miss_rows)
    miss.to_csv(out_dir / "missingness_by_site.csv", index=False)
    A["missingness"] = miss.to_dict("records")

    monthly = []
    for name, P in (("bj12", bj), ("five", five)):
        m = P.assign(ym=P["ts"].dt.to_period("M").astype(str)).groupby(["city", "site", "ym"])["pm25"] \
            .apply(lambda s: s.isna().mean() * 100).rename("pct_missing").reset_index()
        m.insert(0, "dataset", name)
        monthly.append(m)
    monthly = pd.concat(monthly, ignore_index=True)
    monthly.to_csv(out_dir / "missingness_by_site_month.csv", index=False)
    A["site_months_over_20pct_missing"] = monthly[monthly["pct_missing"] > 20].round(1).to_dict("records")

    allmiss = {}
    for (name, city), g in pd.concat([bj, five]).groupby(["dataset", "city"]):
        w = g.pivot(index="ts", columns="site", values="pm25")
        allmiss[f"{name}:{city}"] = {"hours_all_sites_missing": int(w.isna().all(axis=1).sum()),
                                     "hours_any_site_missing": int(w.isna().any(axis=1).sum()),
                                     "hours": int(len(w))}
    A["simultaneous_missing"] = allmiss

    # 7. Plausibility of the target (flags only; target unchanged) -------------
    k = cfg["target_flags"]["stuck_run_hours"]
    plaus = []
    for name, P in (("bj12", bj), ("five", five)):
        for (city, site), g in P.groupby(["city", "site"], sort=True):
            runs = g.loc[g["pm25_run_len"] >= k]
            row = {"dataset": name, "city": city, "site": site,
                   f"hours_in_runs_ge_{k}h": int(len(runs)),
                   "longest_identical_run_h": int(g["pm25_run_len"].max()),
                   "min": float(g["pm25"].min()), "max": float(g["pm25"].max())}
            if name == "bj12":
                both = g["pm25"].notna() & g["PM10"].notna()
                row["pct_pm25_gt_pm10"] = round(float((g.loc[both, "pm25"] > g.loc[both, "PM10"]).mean() * 100), 2)
            plaus.append(row)
    plaus = pd.DataFrame(plaus)
    plaus.to_csv(out_dir / "target_plausibility.csv", index=False)
    A["target_plausibility"] = plaus.to_dict("records")
    ext = bj[bj["pm25"] >= 500].assign(date=bj["ts"].dt.date.astype(str))
    A["bj12_extreme_hours_ge500_by_date"] = ext.groupby("date").size().sort_values(ascending=False).head(10).to_dict()
    A["bj12_extreme_hours_ge500_total"] = int(len(ext))
    A["bj12_raw_o3_values_gt_1000"] = int((bj_raw["O3"] > 1000).sum())
    A["bj12_raw_o3_gt_1000_sites_months"] = bj_raw.loc[bj_raw["O3"] > 1000].assign(
        ym=lambda d: d["ts"].dt.to_period("M").astype(str)).groupby(["station", "ym"]).size().to_dict()
    A["bj12_raw_o3_gt_1000_sites_months"] = {f"{a}:{b}": int(v) for (a, b), v in A["bj12_raw_o3_gt_1000_sites_months"].items()}
    sent = {}
    for city, d in five_raw.items():
        for c in cfg["five"]["met_covariates"]:
            v = d[c].isin([-9999, 999990]).sum()
            if v:
                sent[f"{city}:{c}"] = int(v)
    A["five_sentinel_values"] = sent

    # 8. Episode frequency (Beijing only, D14) ----------------------------------
    thr = cfg["episode_threshold_ugm3"]
    ep = bj.dropna(subset=["pm25"]).groupby(["site", "season"])["pm25"].apply(lambda s: (s > thr).mean() * 100)
    ep = ep.unstack("season").rename(columns=cfg["seasons"]["codes"]).round(1)
    ep.to_csv(out_dir / "bj12_episode_share_by_site_season.csv")
    A["bj12_episode_share_pct_overall"] = round(float((bj["pm25"].dropna() > thr).mean() * 100), 2)

    # 9. Feasibility: split bounds and usable origins ---------------------------
    feas = {"splits": {}, "usable_origins": []}
    for name, win in (("bj12", cfg["bj12"]["window"]), ("five", cfg["five"]["window"])):
        b = split_bounds(win[0], win[1], cfg["split_fractions"])
        feas["splits"][name] = {k2: (v if k2 == "n_hours" else [str(v[0]), str(v[1])]) for k2, v in b.items()}
        P = bj if name == "bj12" else five
        lo, hi = b["test"]
        seasons_in_test = sorted(P.loc[P["ts"].between(lo, hi), "season_label"].unique().tolist())
        feas["splits"][name]["seasons_covered_by_test_block"] = seasons_in_test
        for (city, site), g in P.groupby(["city", "site"], sort=True):
            y = g["pm25"].to_numpy()
            row = {"dataset": name, "city": city, "site": site}
            for h in cfg["horizons_hours"]:
                ok = ~np.isnan(y[:-h]) & ~np.isnan(y[h:])
                row[f"usable_origins_h{h}"] = int(ok.sum())
                row[f"usable_pct_h{h}"] = round(float(ok.mean() * 100), 2)
            feas["usable_origins"].append(row)
    pd.DataFrame(feas["usable_origins"]).to_csv(out_dir / "usable_origins.csv", index=False)

    # Seasonal origins (proposal) and the site inclusion rule (D7, D8).
    rule = cfg["site_inclusion"]
    blk_rows = []
    for name, P in (("bj12", bj), ("five", five)):
        origins = cfg["origins_proposal"][name]
        first_val = pd.Timestamp(origins[0]["validation"][0])
        for (city, site), g in P.groupby(["city", "site"], sort=True):
            s = g.set_index("ts")["pm25"]
            row = {"dataset": name, "city": city, "site": site}
            worst = 0.0
            for i, o in enumerate(origins, start=1):
                for part in ("validation", "test"):
                    lo, hi = o[part]
                    v = round(float(s.loc[lo:hi].isna().mean() * 100), 2)
                    row[f"o{i}_{part[:3]}_miss_pct"] = v
                    worst = max(worst, v)
            train_months = round(float(s.loc[: first_val - pd.Timedelta("1h")].notna().sum() / 730), 1)
            row["worst_block_miss_pct"] = worst
            row["train_months_observed_first_origin"] = train_months
            row["included"] = bool(worst <= rule["max_block_missing_pct"] and train_months >= rule["min_train_months"])
            blk_rows.append(row)
    blk = pd.DataFrame(blk_rows)
    blk.to_csv(out_dir / "origin_blocks_missingness.csv", index=False)
    feas["origin_blocks"] = blk[["dataset", "city", "site", "worst_block_miss_pct",
                                 "train_months_observed_first_origin", "included"]].to_dict("records")
    feas["origin_test_seasons"] = {
        name: [sorted(P.loc[P["ts"].between(o["test"][0], o["test"][1]), "season_label"].unique().tolist())
               for o in cfg["origins_proposal"][name]]
        for name, P in (("bj12", bj), ("five", five))}
    A["feasibility"] = feas

    # 10. Leakage checks -------------------------------------------------------
    A["leakage_checks"] = leakage_checks(bj, cfg)

    (out_dir / "audit.json").write_text(json.dumps(A, indent=2, default=str), encoding="utf-8")
    render_report(A, out_dir, miss, plaus, ep, struct, dup, cfg)
    return A


def leakage_checks(panel: pd.DataFrame, cfg: dict) -> dict:
    """Perturbation tests on the real Beijing panel: values after the origin (and other
    sites' values at the origin hour) are replaced by noise; features at the origin must not change."""
    rules = cfg["leakage"]
    res = {}
    sub = panel[panel["ts"] < pd.Timestamp("2013-06-01")].copy()
    t0 = pd.Timestamp("2013-04-15 12:00")
    rng = np.random.default_rng(20261217)
    covs = tuple(cfg["bj12"]["pollutant_covariates"] + cfg["bj12"]["met_covariates"])
    for h in cfg["horizons_hours"]:
        spec = FrameSpec(horizon=h, covariates=covs, categorical=("wd",),
                         cross_lags=(1, 2), forward_fill_limit=rules["forward_fill_limit_hours"],
                         rules={k: rules[k] for k in ("own_site_min_lag_hours", "cross_site_min_lag_hours", "covariate_min_lag_hours")})
        base = make_direct_frame(sub, spec)
        pert = sub.copy()
        later = pert["ts"] > t0
        other_at_t0 = (pert["ts"] == t0) & (pert["site"] != "Dongsi")
        num = ["pm25", *covs]
        pert.loc[later, num] = rng.uniform(0, 999, size=(int(later.sum()), len(num)))
        pert.loc[other_at_t0, "pm25"] = rng.uniform(0, 999, size=int(other_at_t0.sum()))
        pert.loc[later, "wd"] = "ZZ"
        new = make_direct_frame(pert, spec)
        feat_cols = [c for c in base.columns if c not in ("y", "target_ts", "pm25_raw_t", "dataset", "city", "site", "origin")]
        mask = (base["origin"] == t0) & (base["site"] == "Dongsi")
        unchanged = bool(base.loc[mask, feat_cols].equals(new.loc[mask, feat_cols]))
        target_changed = bool(not np.allclose(base.loc[mask, "y"].to_numpy(), new.loc[mask, "y"].to_numpy(), equal_nan=True))
        res[f"h{h}"] = {"features_unchanged_after_perturbing_future": unchanged,
                        "target_does_change (sanity)": target_changed, "n_features": len(feat_cols)}
    try:
        FrameSpec(horizon=1, cross_lags=(0,)).validate()
        res["cross_site_lag0_rejected"] = False
    except LeakageError:
        res["cross_site_lag0_rejected"] = True
    try:
        FrameSpec(horizon=1, own_lags=(-1, 0)).validate()
        res["negative_own_lag_rejected"] = False
    except LeakageError:
        res["negative_own_lag_rejected"] = True
    return res


# ---------------------------------------------------------------------------
def render_report(A, out_dir, miss, plaus, ep, struct, dup, cfg) -> None:
    L = ["# Stage 1 data audit (generated)", "",
         "Generated by `python tools/build_data.py`. Do not edit by hand; every number comes from `audit.json` and the CSV files in this folder.", "",
         f"Environment: Python {A['environment']['python']}, pandas {A['environment']['pandas']}, numpy {A['environment']['numpy']}, {A['environment']['platform']}.", "",
         "## 1. Integrity", ""]
    L.append(md_table(pd.DataFrame([{"source": k, **v} for k, v in A["integrity"].items()])))
    L += ["", "Processed panel content hashes equal the build manifest: " + json.dumps(A["panel_hashes_match_manifest"]), "",
          "## 2. Structure", "",
          f"All series on a regular hourly grid: {A['structure']['all_regular']}; duplicated timestamps: {A['structure']['duplicated_ts_total']}; Beijing rows: {A['structure']['bj12_rows_total']}.", "",
          md_table(struct), "", "## 3. Duplicated columns and shared meteorology", "",
          "Pairs of PM2.5 columns in UCI 394 that are identical in more than 99% of jointly observed hours:", "",
          md_table(pd.DataFrame(A["duplication"])), "", "Beijing stations whose meteorology is identical (>= 99% of hours) within each year:", ""]
    for per, cl in A["bj12_met_groups"].items():
        L.append(f"- {per}: " + "; ".join("{" + ", ".join(c) + "}" for c in cl))
    L += ["", "## 4. Time alignment", "", "UCI 501 vs UCI 394 (same sites), share of identical values when the UCI 394 series is shifted by k hours:", ""]
    for st, v in A["time_alignment"]["cross_dataset"].items():
        L.append(f"- {st}: {json.dumps(list(v.values())[0])}")
    L += ["", "Within-city lagged correlation of hourly changes, corr(dx_t, dy_(t+k)):", "",
          md_table(pd.DataFrame(A["time_alignment"]["within_city"])), "",
          "## 5. Missingness of PM2.5 within the study windows", "",
          md_table(miss[["dataset", "city", "site", "role", "hours", "pct_missing", "n_gaps", "longest_gap_h",
                         "longest_gap_start", "hours_in_gaps_1_1", "hours_in_gaps_2_3", "hours_in_gaps_4_6",
                         "hours_in_gaps_7_24", "hours_in_gaps_25_72", "hours_in_gaps_73_168", "hours_in_gaps_169_inf"]]),
          "", "Covariate missingness (%):", "",
          md_table(miss[["city", "site"] + [c for c in miss.columns if c.startswith("miss_")]]), "",
          "Hours with all or any sites missing:", "",
          md_table(pd.DataFrame([{"panel": k, **v} for k, v in A["simultaneous_missing"].items()])), "",
          f"Site-months with more than 20% of PM2.5 missing: {len(A['site_months_over_20pct_missing'])} (listed in `audit.json`).", "",
          "## 6. Plausibility", "", "Covariate values set to missing by the bounds in `configs/data.yaml` (non-zero counts only; all others are 0):", "",
          "\n".join(f"- {p}: {site}, {col}: {n}" for p, d in A["covariate_out_of_bounds"].items()
                    for site, cols in d.items() for col, n in cols.items() if n) or "- none", "",
          f"Raw O3 values above 1000 ug/m3 in UCI 501: {A['bj12_raw_o3_values_gt_1000']} ({json.dumps(A['bj12_raw_o3_gt_1000_sites_months'])}).", "",
          f"Sentinel codes in UCI 394 meteorology: {json.dumps(A['five_sentinel_values'])}.", "",
          "Target flags (the target is not changed):", "", md_table(plaus), "",
          f"Beijing hours with PM2.5 >= 500 ug/m3: {A['bj12_extreme_hours_ge500_total']}; top dates: {json.dumps(A['bj12_extreme_hours_ge500_by_date'])}.", "",
          f"## 7. Beijing heavy-pollution share (PM2.5 > {cfg['episode_threshold_ugm3']} ug/m3), % of observed hours", "",
          f"Overall: {A['bj12_episode_share_pct_overall']}%. Not computed for the confirmation cities (D14).", "",
          md_table(ep.reset_index(), floatfmt="{:.1f}"), "", "## 8. Feasibility", ""]
    for name, s in A["feasibility"]["splits"].items():
        L.append(f"- {name}: {s['n_hours']} hours; train {s['train'][0]} to {s['train'][1]}; validation {s['validation'][0]} to {s['validation'][1]}; test {s['test'][0]} to {s['test'][1]}; seasons in the single test block: {', '.join(s['seasons_covered_by_test_block'])}.")
    L += ["", "Origins with both y(t) and y(t+h) observed (whole window):", "",
          md_table(pd.DataFrame(A["feasibility"]["usable_origins"])), "",
          "Seasonal origins (proposal, `origins_proposal` in the configuration). Seasons in each test block: "
          + json.dumps(A["feasibility"]["origin_test_seasons"]), "",
          f"Site inclusion rule: worst validation/test block missingness <= {cfg['site_inclusion']['max_block_missing_pct']}% and >= {cfg['site_inclusion']['min_train_months']} observed training months before the first origin (per-block values in `origin_blocks_missingness.csv`).", "",
          md_table(pd.DataFrame(A["feasibility"]["origin_blocks"]), floatfmt="{:.1f}"), "",
          "## 9. Leakage checks", "",
          "```json", json.dumps(A["leakage_checks"], indent=1), "```", ""]
    (out_dir / "audit_report.md").write_text("\n".join(L), encoding="utf-8")
