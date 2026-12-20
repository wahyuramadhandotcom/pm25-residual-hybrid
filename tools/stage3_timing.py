"""Timing pilot summary and budget extrapolation (decision D47). Reads run times, epochs,
row counts and file sizes from the manifest of the pilot run; computes no error measure.

    python tools/stage3_timing.py                      # results/stage3_pilot -> reports/stage3/
    python tools/stage3_timing.py --run smoke_cloud --out reports/stage3/smoke

Extrapolation (D47): cost on a target design = pilot cost x (training + validation hours x
sites of the target) / (the same for the pilot design), times 1.25. AR-LRX variants measured
at h = 6 only take the horizon profile of the linear plain variant; neural models use the
early-stopped run of part `neural` where it exists, otherwise time per epoch x (50 + 50).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pm25l1.config import PROCESSED, load_config  # noqa: E402
from pm25l1.design import split_definitions  # noqa: E402
from pm25l1.runner import RESULTS, Manifest, load_runs_config  # noqa: E402

SAFETY = 1.25
HORIZONS = (1, 6, 24)
TARGET_SPLITS = ("main", "o1", "o2", "o3", "o4")
UPPER_EPOCHS = 50 + 50


def hours(b) -> int:
    return int((b[1] - b[0]) / pd.Timedelta("1h")) + 1


def unit(name: str, split: str, n_sites: int) -> dict:
    sd = split_definitions(name, load_config())[split]
    return {"fit_units": (hours(sd["train"]) + hours(sd["validation"])) * n_sites,
            "pred_rows_upper": (hours(sd["validation"]) + hours(sd["test"])) * n_sites,
            "train_h": hours(sd["train"]), "val_h": hours(sd["validation"]),
            "test_h": hours(sd["test"]), "sites": n_sites}


def target_designs() -> dict:
    """Beijing pooled; UCI 394 one design per city (sites counted from the panel's site
    column only, D14)."""
    five = pd.read_parquet(PROCESSED / "five_panel.parquet", columns=["city", "site"]).drop_duplicates()
    out = {}
    for sp in TARGET_SPLITS:
        out[f"bj12__{sp}"] = unit("bj12", sp, 12)
        for city, g in five.groupby("city"):
            out[f"five-{city}__{sp}"] = unit("five", sp, int(g["site"].nunique()))
    return out


def neural_basis_d50(pilot_unit: dict) -> dict:
    """D50: neural cost per fit = mean run time of the site-epoch schedule over the D49 fits,
    scaled from the pseudo design to the pilot design (rule of D47)."""
    p = ROOT / "reports" / "stage3" / "neural_dev.json"
    if not p.exists():
        return {}
    j = json.loads(p.read_text(encoding="utf-8"))
    ps = unit("bj12", "pseudo", 12)
    f = pilot_unit["fit_units"] / ps["fit_units"]
    out = {}
    for m in ("lstm", "cnn_lstm"):
        t = [v["runtime_s"] for per_h in j["fits"].values() for k, v in per_h.items()
             if v["model"] == m and v["schedule"] == "S"]
        out[m] = float(np.mean(t)) * f
    return out


def plan_budget(plans, runs, cost, pilot_unit, bytes_per_row, out_dir) -> dict:
    """Hours of every plan on the reference machine (rule of D47, safety factor 1.25)."""
    from pm25l1.runner import expand_plan
    five = pd.read_parquet(PROCESSED / "five_panel.parquet", columns=["city", "site"]).drop_duplicates()
    n_sites = {c: int(g["site"].nunique()) for c, g in five.groupby("city")}
    nb = neural_basis_d50(pilot_unit)
    rows, L = {}, ["| plan | jobs | hours | predictions (GB) |", "|---|---|---|---|"]
    tot_h = tot_b = 0.0
    for name in plans:
        jobs = expand_plan(runs["plans"][name], runs)
        hrs = by = 0.0
        per_model = defaultdict(float)
        for j in jobs:
            ns = n_sites[j.cities[0]] if j.cities else 12
            u = unit(j.dataset, j.split, ns)
            k = j.model + (f"__{j.variant}" if j.model == "arlrx" else "")
            if j.model in nb:
                c = nb[j.model]
            elif j.model == "kang":
                c = cost.get("kang__xgboost+lstm", {}).get(j.horizon, 1.0)
            else:
                c = cost[k][j.horizon]
            hh = SAFETY * c * u["fit_units"] / pilot_unit["fit_units"] / 3600
            hrs += hh
            per_model[j.model] += hh
            bk = "kang__xgboost+lstm" if j.model == "kang" else k
            by += float(np.mean(bytes_per_row.get(bk, bytes_per_row["xgboost"]))) * u["pred_rows_upper"]
        rows[name] = {"jobs": len(jobs), "hours": round(hrs, 1), "pred_gb": round(by / 1e9, 2),
                      "hours_by_model": {m: round(v, 1) for m, v in sorted(per_model.items(), key=lambda x: -x[1])}}
        L.append(f"| {name} | {len(jobs)} | {hrs:.1f} | {by / 1e9:.2f} |")
        tot_h += hrs
        tot_b += by
    L.append(f"| total | {sum(r['jobs'] for r in rows.values())} | {tot_h:.1f} | {tot_b / 1e9:.2f} |")
    return {"rule": "D47 (cost x fit units / pilot fit units x 1.25); neural basis D50",
            "neural_basis_s_per_fit_at_pilot_scale": nb, "plans": rows,
            "total_hours": round(tot_h, 1), "total_pred_gb": round(tot_b / 1e9, 2), "markdown": "\n".join(L)}


def model_key(e: dict) -> str:
    return e["model"] + (f"__{e['variant']}" if e.get("variant") else "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="stage3_pilot")
    ap.add_argument("--out", default=str(ROOT / "reports" / "stage3"))
    ap.add_argument("--plans", default=None, help="comma-separated plans of configs/runs.yaml to budget")
    a = ap.parse_args()
    runs = load_runs_config()
    entries = list(Manifest(RESULTS / a.run / "manifest.jsonl").latest().values())
    if not entries:
        raise SystemExit(f"no finished jobs in results/{a.run}")
    env = entries[-1]["environment"]
    # ---- pilot measurements per (model key, horizon)
    meas = defaultdict(dict)          # key -> {"h": {...}}
    neural_full, neural_capped = {}, {}
    pilot_unit = None
    bytes_per_row = defaultdict(list)
    for e in entries:
        n_sites = len(e["sites"]) if e.get("sites") else 12
        u = unit(e["dataset"], e["split"], n_sites)
        if pilot_unit is None:
            pilot_unit = u
        elif u["fit_units"] != pilot_unit["fit_units"]:
            raise SystemExit("pilot jobs with different design sizes in one run")
        k = model_key(e)
        bytes_per_row[k].append(e["bytes"] / (e["n_val"] + e["n_test"]))
        opts = dict(e.get("options") or [])
        if e["model"] in ("lstm", "cnn_lstm"):
            p = e["params"]
            ep = p["epochs_run"] + max(p["best_epoch"], 1)
            rec = {"h": e["horizon"], "wall_s": e["wall_s"], "epochs_run": p["epochs_run"],
                   "best_epoch": p["best_epoch"], "epochs_total": ep, "s_per_epoch": e["wall_s"] / ep,
                   "max_epochs": p["max_epochs"]}
            (neural_capped if "max_epochs" in opts else neural_full)[e["model"]] = rec
            continue
        meas[k][e["horizon"]] = {"wall_s": e["wall_s"], "cpu_s": e["cpu_s"],
                                 "peak_rss_mb": e.get("peak_rss_mb")}
    # ---- cost per seed and horizon at pilot size (seconds)
    lin = meas.get("arlrx__linear", {})
    lin_prof = ({h: lin[h]["wall_s"] / lin[6]["wall_s"] for h in lin} if 6 in lin else {})
    cost = {}                         # key -> {h: seconds at pilot size}
    for k, per_h in meas.items():
        c = {}
        for h in HORIZONS:
            if h in per_h:
                c[h] = per_h[h]["wall_s"]
            elif k.startswith("arlrx") and 6 in per_h and h in lin_prof:
                c[h] = per_h[6]["wall_s"] * lin_prof[h]
            else:
                c[h] = float(np.mean([v["wall_s"] for v in per_h.values()]))
        cost[k] = c
    neural_basis = {}
    for m in ("lstm", "cnn_lstm"):
        if m in neural_full:
            r = neural_full[m]
            neural_basis[m] = {"basis": "early-stopped run (part neural)", "s": r["wall_s"],
                               "upper_s": r["s_per_epoch"] * UPPER_EPOCHS}
        elif m in neural_capped:
            r = neural_capped[m]
            neural_basis[m] = {"basis": "time per epoch x (50 + 50), upper bound", "s":
                               r["s_per_epoch"] * UPPER_EPOCHS, "upper_s": r["s_per_epoch"] * UPPER_EPOCHS}
        if m in neural_basis:
            cost[m] = {h: neural_basis[m]["s"] for h in HORIZONS}
    # ---- extrapolation to every target design (hours, Windows if the pilot ran there)
    targets = target_designs()
    per_design = {}
    for dk, u in targets.items():
        f = u["fit_units"] / pilot_unit["fit_units"]
        per_design[dk] = {"scale": round(f, 3), **u,
                          "hours_per_seed_and_horizon": {k: {h: round(SAFETY * f * c[h] / 3600, 4)
                                                             for h in HORIZONS} for k, c in cost.items()},
                          "bytes_per_job": {k: int(np.mean(v) * u["pred_rows_upper"])
                                            for k, v in bytes_per_row.items()}}
    # ---- the maximal plan (every model, every variant, D37 seeds, neural seeds, all designs)
    seeds = runs["seeds"]

    def n_seeds(k):
        if k.split("__")[0] in ("xgboost", "lightgbm", "arlrx"):
            return len(seeds["trees"])
        if k in ("lstm", "cnn_lstm"):
            return len(seeds["neural"])
        if k.startswith("kang"):
            return len(seeds["neural"])
        return 1

    comp = defaultdict(float)
    by_ds = defaultdict(float)
    disk = 0
    for dk, d in per_design.items():
        for k, per_h in d["hours_per_seed_and_horizon"].items():
            hrs = sum(per_h.values()) * n_seeds(k)
            comp[k] += hrs
            by_ds[dk.split("__")[0]] += hrs
            disk += d["bytes_per_job"][k] * len(HORIZONS) * n_seeds(k)
    rep = {"decision": "D47", "run": a.run, "environment": env, "safety_factor": SAFETY,
           "pilot_design": pilot_unit, "n_jobs": len(entries),
           "measured_s": {k: {str(h): v for h, v in d.items()} for k, d in meas.items()},
           "arlrx_horizon_profile_from_linear": lin_prof, "neural_capped": neural_capped,
           "neural_full": neural_full, "neural_basis": neural_basis,
           "per_design": per_design,
           "maximal_plan": {"description": "every model and AR-LRX variant; trees and AR-LRX x "
                                           f"{len(seeds['trees'])} seeds; neural and Kang x "
                                           f"{len(seeds['neural'])} seeds; 3 horizons; main + 4 origins; "
                                           "Beijing and three UCI 394 cities",
                            "hours_by_model": {k: round(v, 1) for k, v in sorted(comp.items(), key=lambda x: -x[1])},
                            "hours_by_dataset": {k: round(v, 1) for k, v in by_ds.items()},
                            "total_hours": round(sum(comp.values()), 1),
                            "disk_gb": round(disk / 1e9, 2)}}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.plans:
        budget = plan_budget(a.plans.split(","), runs, cost, pilot_unit, bytes_per_row, out)
        (out / "budget.json").write_text(json.dumps(budget, indent=1, default=str), encoding="utf-8",
                                         newline="\n")
        print(budget["markdown"])
        return 0
    (out / "timing.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8", newline="\n")
    # ---- short markdown table
    L = [f"# Timing pilot ({a.run})", "",
         f"Environment: Python {env['python']}, {env['platform']}, {env['cpu_count']} CPUs. "
         f"Pilot design: {pilot_unit['sites']} sites, {pilot_unit['train_h']} + {pilot_unit['val_h']} h "
         f"(training + validation). No error measure is computed (D46, D47).", "",
         "## Measured wall time per job (s)", "", "| model | h = 1 | h = 6 | h = 24 |", "|---|---|---|---|"]
    for k, d in sorted(meas.items()):
        L.append(f"| {k} | " + " | ".join(f"{d[h]['wall_s']:.1f}" if h in d else "" for h in HORIZONS) + " |")
    for m, r in {**{f"{k} (capped)": v for k, v in neural_capped.items()},
                 **{f"{k} (early stopping)": v for k, v in neural_full.items()}}.items():
        L.append(f"| {m}: {r['epochs_run']} epochs run, best {r['best_epoch']}, "
                 f"{r['s_per_epoch']:.1f} s/epoch | | {r['wall_s']:.1f} | |")
    L += ["", "## Maximal plan (hours on this machine, safety factor 1.25)", "",
          "| model | hours |", "|---|---|"]
    for k, v in rep["maximal_plan"]["hours_by_model"].items():
        L.append(f"| {k} | {v} |")
    L += ["", f"Total: {rep['maximal_plan']['total_hours']} h; by dataset: "
          + ", ".join(f"{k} {v} h" for k, v in rep["maximal_plan"]["hours_by_dataset"].items())
          + f"; predictions on disk about {rep['maximal_plan']['disk_gb']} GB.", ""]
    (out / "timing_report.md").write_text("\n".join(L), encoding="utf-8", newline="\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
