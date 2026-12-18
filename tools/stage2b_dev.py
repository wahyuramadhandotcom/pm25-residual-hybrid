"""Stage 2b development runs (decision D33): physical inputs, upwind input and log1p target,
tested on the Beijing pseudo split only, with the pre-stated acceptance rule.

    python tools/stage2b_dev.py --step A          # F1 against the D20 matrix
    python tools/stage2b_dev.py --step B          # upwind added to the winner of A
    python tools/stage2b_dev.py --step C          # log1p target on the winner of B
    python tools/stage2b_dev.py --step A --sites Dongsi,Huairou,Tiantan --horizons 6   # smoke run
    python tools/stage2b_dev.py --step B --seeds 42,1,2,3,4   # D37: step B over five seeds

Predictions of every (configuration, horizon, model) are cached under
reports/stage2b/cache (not committed), so a reference configuration is fitted once.
The decision of each step is written to reports/stage2b/step_<X>.json; the rule is applied
by code (`apply_rule`), not by hand. Nothing from the real validation or test blocks, the
seasonal origins or the UCI 394 cities is computed (D14, D19).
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
from pm25l1.models.arlrx_l1 import run_arlrx_l1  # noqa: E402
from pm25l1.target_scale import back_transform, log1p_design  # noqa: E402

OUT = ROOT / "reports" / "stage2b"
CACHE = OUT / "cache"
MODELS = ("linear_regression", "ridge", "xgboost", "lightgbm", "arlrx_linear_scalar")
HORIZONS = (1, 6, 24)
BLOCKS = ("validation", "test")
BOOT_SEED = 20261218
N_BOOT = 2000
BLOCK_HOURS = 168

# configuration = (physical, upwind, scale)
CONFIGS = {
    "D20": (False, False, "ugm3"),
    "F1": (True, False, "ugm3"),
    "D20+U": (False, True, "ugm3"),
    "F1+U": (True, True, "ugm3"),
}


def config_mcfg(mcfg: dict, physical: bool, upwind: bool) -> dict:
    m = copy.deepcopy(mcfg)
    m["features"]["physical"]["enabled"] = bool(physical)
    m["features"]["upwind"]["enabled"] = bool(upwind)
    return m


def run_models(design, mcfg, only=None) -> dict:
    """Validation and test predictions of the five decision-panel models (D33);
    `only` restricts the run to a subset (the seed-dependent models of D37)."""
    out = {}
    for name, fn in (("linear_regression", lambda: T.linear_regression(design)),
                     ("ridge", lambda: T.ridge(design, mcfg)),
                     ("xgboost", lambda: T.xgboost(design)),
                     ("lightgbm", lambda: T.lightgbm(design))):
        if only is not None and name not in only:
            continue
        t0 = time.time()
        r = fn()
        out[name] = {"val": r.val_pred, "test": r.test_pred, "params": r.params,
                     "runtime_s": round(time.time() - t0, 1)}
        print(f"    {name}: {out[name]['runtime_s']} s", flush=True)
    if only is not None and "arlrx_linear_scalar" not in only:
        return out
    t0 = time.time()
    ax = run_arlrx_l1(design, "linear", augmented=False, check=False)
    r = ax["arlrx_linear_scalar"]
    meta = ax["_meta"]
    out["arlrx_linear_scalar"] = {
        "val": r.val_pred, "test": r.test_pred, "params": r.params,
        "runtime_s": round(time.time() - t0, 1),
        "site_w": r.extra["site_w"], "w_panel": meta["w_panel"]}
    print(f"    arlrx_linear_scalar: {out['arlrx_linear_scalar']['runtime_s']} s", flush=True)
    return out


def cache_path(cfg_name: str, scale: str, h: int, tag: str) -> Path:
    return CACHE / f"{tag}__{cfg_name}__{scale}__h{h}.npz"


def get_predictions(cfg_name: str, scale: str, h: int, panel, mcfg, tag: str) -> dict:
    """Predictions in ug/m3 (after the back-transform for log1p) and the scored rows."""
    path = cache_path(cfg_name, scale, h, tag)
    meta_path = path.with_suffix(".json")
    if path.exists() and meta_path.exists():
        z = np.load(path, allow_pickle=False)
        return {"arrays": {k: z[k] for k in z.files}, "meta": json.loads(meta_path.read_text())}
    phys, upw, _ = CONFIGS[cfg_name]
    m = config_mcfg(mcfg, phys, upw)
    t0 = time.time()
    d = build_design("bj12", h, "pseudo", panel=panel, mcfg=m)
    fr = d.frame
    arrays = {
        "y_val": fr.loc[fr["block"] == "validation", "y"].to_numpy(float),
        "y_test": fr.loc[fr["block"] == "test", "y"].to_numpy(float),
        "site_val": fr.loc[fr["block"] == "validation", "site_code"].to_numpy(),
        "site_test": fr.loc[fr["block"] == "test", "site_code"].to_numpy(),
        "origin_val": (fr.loc[fr["block"] == "validation", "origin"].astype("int64") // 3_600_000_000_000).to_numpy(),
        "origin_test": (fr.loc[fr["block"] == "test", "origin"].astype("int64") // 3_600_000_000_000).to_numpy(),
    }
    meta = {"config": cfg_name, "scale": scale, "h": h, "n_features": len(d.features),
            "features_added": [c for c in d.features if c.startswith(
                ("pres_tend", "wind_u", "wind_v", "dewpt_dep", "rain_sum", "pm25_upwind"))],
            "rows": fr["block"].value_counts().to_dict(), "models": {}}
    design = d
    if scale == "log1p":
        design = log1p_design(d)
        meta["log_columns"] = design.log_columns
    res = run_models(design, m)
    for name, r in res.items():
        if scale == "log1p":
            y_val_log = design.frame.loc[design.frame["block"] == "validation", "y"].to_numpy(float)
            bt = back_transform(y_val_log, r["val"], r["test"])
            arrays[f"{name}__val"], arrays[f"{name}__test"] = bt["smearing"]
            arrays[f"{name}__val_naive"], arrays[f"{name}__test_naive"] = bt["naive"]
            extra = {"S_val_oof_mean": bt["S_val_oof_mean"], "S_test": bt["S_test"]}
        else:
            arrays[f"{name}__val"], arrays[f"{name}__test"] = r["val"], r["test"]
            extra = {}
        meta["models"][name] = {"params": r["params"], "runtime_s": r["runtime_s"], **extra,
                                **({"site_w": r["site_w"], "w_panel": r["w_panel"]} if "site_w" in r else {})}
    meta["build_and_fit_s"] = round(time.time() - t0, 1)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    meta_path.write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    return {"arrays": arrays, "meta": meta}


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def boot_blocks(origin: np.ndarray, rng, n_boot: int):
    """Indices of 168-hour blocks of origin time, shared by all sites (D13)."""
    b = (origin - origin.min()) // BLOCK_HOURS
    ids = np.unique(b)
    members = [np.nonzero(b == i)[0] for i in ids]
    for _ in range(n_boot):
        pick = rng.integers(0, len(ids), len(ids))
        yield np.concatenate([members[i] for i in pick])


def compare(ref: dict, cand: dict, h: int) -> dict:
    """d(m, h, b) per model, D(h, b) = median over models, bootstrap interval of D."""
    A, B = ref["arrays"], cand["arrays"]
    out = {}
    for blk in BLOCKS:
        k = "val" if blk == "validation" else "test"
        for key in ("y", "site", "origin"):
            if not np.array_equal(A[f"{key}_{k}"], B[f"{key}_{k}"]):
                raise AssertionError(f"scored rows differ between configurations ({key}, {blk})")
        y = A[f"y_{k}"]
        d = {}
        per_site = {}
        for m in MODELS:
            pa, pb = A[f"{m}__{k}"], B[f"{m}__{k}"]
            d[m] = rmse(y, pb) / rmse(y, pa) - 1.0
            s = A[f"site_{k}"]
            per_site[m] = int(sum(rmse(y[s == c], pb[s == c]) < rmse(y[s == c], pa[s == c])
                                  for c in np.unique(s)))
        D = float(np.median(list(d.values())))
        rng = np.random.default_rng(BOOT_SEED + h + (0 if blk == "validation" else 1000))
        reps = []
        sq = {m: ((y - A[f"{m}__{k}"]) ** 2, (y - B[f"{m}__{k}"]) ** 2) for m in MODELS}
        for idx in boot_blocks(A[f"origin_{k}"], rng, N_BOOT):
            reps.append(np.median([np.sqrt(sq[m][1][idx].mean()) / np.sqrt(sq[m][0][idx].mean()) - 1
                                   for m in MODELS]))
        lo, hi = np.percentile(reps, [5, 95])
        out[blk] = {"D_median_rel_change": D, "boot90": [float(lo), float(hi)],
                    "d_per_model": d, "sites_improved_of_12": per_site,
                    "rmse_ref": {m: rmse(y, A[f"{m}__{k}"]) for m in MODELS},
                    "rmse_cand": {m: rmse(y, B[f"{m}__{k}"]) for m in MODELS}}
        if any(f"{m}__{k}_naive" in B for m in MODELS):
            out[blk]["naive_backtransform"] = {
                "rmse": {m: rmse(y, B[f"{m}__{k}_naive"]) for m in MODELS},
                "mean_error": {m: float(np.mean(B[f"{m}__{k}_naive"] - y)) for m in MODELS}}
            out[blk]["smearing_mean_error"] = {m: float(np.mean(B[f"{m}__{k}"] - y)) for m in MODELS}
            out[blk]["reference_mean_error"] = {m: float(np.mean(A[f"{m}__{k}"] - y)) for m in MODELS}
    return out


def apply_rule(per_h: dict) -> dict:
    """D33: accepted when D(h, b) < 0 for >= 2 of 3 horizons on both blocks."""
    wins = {b: sum(per_h[h][b]["D_median_rel_change"] < 0 for h in per_h) for b in BLOCKS}
    need = 2 if len(per_h) == 3 else len(per_h)
    return {"horizons_won": wins, "required_per_block": need,
            "accepted": bool(all(w >= need for w in wins.values()))}


def winner(step: str) -> str:
    j = json.loads((OUT / f"step_{step}.json").read_text(encoding="utf-8"))
    return j["candidate"] if j["decision"]["accepted"] else j["reference"]


# ------------------------------------------------------------------ multi-seed (D37)
SEED_DEPENDENT = ("xgboost", "lightgbm", "arlrx_linear_scalar")
DETERMINISTIC = ("linear_regression", "ridge")
BASE_SEED = 42


def set_seed(seed: int) -> None:
    """As the earlier study's runner (sag.runner.set_seed): every tree learner reads
    protocol.SEED at call time; the published code is not changed."""
    from pm25l1.ext import P
    P.SEED = int(seed)
    P.set_global_seed(int(seed))


def seed_predictions(cfg_name: str, h: int, panel, mcfg, seed: int) -> dict:
    """ug/m3 predictions of the seed-dependent models for one seed (D37). Seed 42 is the
    D33 fit of the same configuration and is read from that cache."""
    if seed == BASE_SEED:
        return get_predictions(cfg_name, "ugm3", h, panel, mcfg, "full")["arrays"]
    path = CACHE / f"full__{cfg_name}__ugm3__h{h}__seed{seed}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=False)
        return {k: z[k] for k in z.files}
    phys, upw, _ = CONFIGS[cfg_name]
    m = config_mcfg(mcfg, phys, upw)
    d = build_design("bj12", h, "pseudo", panel=panel, mcfg=m)
    set_seed(seed)
    try:
        res = run_models(d, m, only=SEED_DEPENDENT)
    finally:
        set_seed(BASE_SEED)
    arrays = {}
    for name, r in res.items():
        arrays[f"{name}__val"], arrays[f"{name}__test"] = r["val"], r["test"]
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    (path.with_suffix(".json")).write_text(json.dumps(
        {"config": cfg_name, "h": h, "seed": seed,
         "models": {k: {"params": v["params"], "runtime_s": v["runtime_s"]} for k, v in res.items()}},
        indent=1, default=str), encoding="utf-8")
    return arrays


def compare_multiseed(ref: str, cand: str, h: int, panel, mcfg, seeds) -> dict:
    base_r = get_predictions(ref, "ugm3", h, panel, mcfg, "full")["arrays"]
    base_c = get_predictions(cand, "ugm3", h, panel, mcfg, "full")["arrays"]
    per_seed = {s: (seed_predictions(ref, h, panel, mcfg, s), seed_predictions(cand, h, panel, mcfg, s))
                for s in seeds}
    out = {}
    for blk in BLOCKS:
        k = "val" if blk == "validation" else "test"
        for key in ("y", "site", "origin"):
            if not np.array_equal(base_r[f"{key}_{k}"], base_c[f"{key}_{k}"]):
                raise AssertionError(f"scored rows differ ({key}, {blk})")
        y = base_r[f"y_{k}"]
        rm_ref, rm_cand, sd_ref, sd_cand, avgpred = {}, {}, {}, {}, {}
        sq = {}
        for m in DETERMINISTIC:
            rm_ref[m], rm_cand[m] = rmse(y, base_r[f"{m}__{k}"]), rmse(y, base_c[f"{m}__{k}"])
            sq[m] = [((y - base_r[f"{m}__{k}"]) ** 2, (y - base_c[f"{m}__{k}"]) ** 2)]
        for m in SEED_DEPENDENT:
            a = [rmse(y, per_seed[s][0][f"{m}__{k}"]) for s in seeds]
            b = [rmse(y, per_seed[s][1][f"{m}__{k}"]) for s in seeds]
            rm_ref[m], rm_cand[m] = float(np.mean(a)), float(np.mean(b))
            sd_ref[m], sd_cand[m] = float(np.std(a, ddof=1)), float(np.std(b, ddof=1))
            avgpred[m] = {"ref": rmse(y, np.mean([per_seed[s][0][f"{m}__{k}"] for s in seeds], axis=0)),
                          "cand": rmse(y, np.mean([per_seed[s][1][f"{m}__{k}"] for s in seeds], axis=0))}
            sq[m] = [((y - per_seed[s][0][f"{m}__{k}"]) ** 2, (y - per_seed[s][1][f"{m}__{k}"]) ** 2)
                     for s in seeds]
        d = {m: rm_cand[m] / rm_ref[m] - 1.0 for m in MODELS}
        D = float(np.median(list(d.values())))
        # per-seed D (descriptive)
        D_seed = {}
        for i, s in enumerate(seeds):
            ds_ = [rm_cand[m] / rm_ref[m] - 1.0 for m in DETERMINISTIC]
            ds_ += [np.sqrt(sq[m][i][1].mean()) / np.sqrt(sq[m][i][0].mean()) - 1.0 for m in SEED_DEPENDENT]
            D_seed[s] = float(np.median(ds_))
        rng = np.random.default_rng(BOOT_SEED + h + (0 if blk == "validation" else 1000))
        reps = []
        for idx in boot_blocks(base_r[f"origin_{k}"], rng, N_BOOT):
            reps.append(np.median([np.mean([np.sqrt(c[idx].mean()) for _, c in sq[m]]) /
                                   np.mean([np.sqrt(a[idx].mean()) for a, _ in sq[m]]) - 1 for m in MODELS]))
        lo, hi = np.percentile(reps, [5, 95])
        out[blk] = {"D_median_rel_change": D, "boot90": [float(lo), float(hi)], "d_per_model": d,
                    "rmse_ref": rm_ref, "rmse_cand": rm_cand, "seed_sd_ref": sd_ref, "seed_sd_cand": sd_cand,
                    "rmse_seed_averaged_prediction": avgpred, "D_per_seed": D_seed}
    return out


def main_multiseed(seeds) -> int:
    mcfg = load_models_config()
    panel = load_panel("bj12")
    ref, cand = "F1", "F1+U"
    rep = {"step": "B_multiseed", "decision_rule": "D37", "reference": ref, "candidate": cand,
           "seeds": list(seeds), "environment": {"python": platform.python_version(),
                                                "platform": platform.platform()}, "per_horizon": {}}
    t0 = time.time()
    for h in HORIZONS:
        print(f"h={h}", flush=True)
        rep["per_horizon"][h] = compare_multiseed(ref, cand, h, panel, mcfg, seeds)
    rep["decision"] = apply_rule(rep["per_horizon"])
    per_seed_decisions = {}
    for s in seeds:
        wins = {b: sum(rep["per_horizon"][h][b]["D_per_seed"][s] < 0 for h in HORIZONS) for b in BLOCKS}
        per_seed_decisions[s] = {"horizons_won": wins, "accepted": all(w >= 2 for w in wins.values())}
    rep["per_seed_decisions_descriptive"] = per_seed_decisions
    rep["total_s"] = round(time.time() - t0, 1)
    (OUT / "step_B_multiseed.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    for h, r in rep["per_horizon"].items():
        print(h, {b: (round(100 * r[b]["D_median_rel_change"], 3), [round(100 * x, 3) for x in r[b]["boot90"]])
                  for b in BLOCKS})
    print("per seed:", json.dumps(per_seed_decisions))
    print(json.dumps(rep["decision"]))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["A", "B", "C"], required=True)
    ap.add_argument("--sites", default="all")
    ap.add_argument("--horizons", default="1,6,24")
    ap.add_argument("--seeds", default=None,
                    help="comma-separated seeds; with --step B runs the D37 multi-seed re-test")
    a = ap.parse_args()
    if a.seeds:
        if a.step != "B":
            ap.error("--seeds is defined for step B only (D37)")
        return main_multiseed(tuple(int(x) for x in a.seeds.split(",")))
    hs = tuple(int(x) for x in a.horizons.split(","))
    smoke = a.sites != "all" or hs != HORIZONS
    tag = "smoke" if smoke else "full"
    mcfg = load_models_config()
    full = load_panel("bj12")
    panel = full if a.sites == "all" else full[full["site"].isin(a.sites.split(","))].reset_index(drop=True)
    if a.step == "A":
        ref, cand, rs, cs = "D20", "F1", "ugm3", "ugm3"
    elif a.step == "B":
        ref = "D20" if smoke else winner("A")
        cand, rs, cs = ref + "+U", "ugm3", "ugm3"
    else:
        ref = "D20" if smoke else winner("B")
        cand, rs, cs = ref, "ugm3", "log1p"
    rep = {"step": a.step, "reference": ref, "candidate": cand, "reference_scale": rs,
           "candidate_scale": cs, "sites": a.sites, "horizons": list(hs), "smoke": smoke,
           "environment": {"python": platform.python_version(), "platform": platform.platform()},
           "per_horizon": {}, "fits": {}}
    t_all = time.time()
    for h in hs:
        print(f"h={h}: reference {ref}/{rs}", flush=True)
        R = get_predictions(ref, rs, h, panel, mcfg, tag)
        print(f"h={h}: candidate {cand}/{cs}", flush=True)
        C = get_predictions(cand, cs, h, panel, mcfg, tag)
        rep["per_horizon"][h] = compare(R, C, h)
        rep["fits"][h] = {"reference": R["meta"], "candidate": C["meta"]}
    rep["decision"] = apply_rule(rep["per_horizon"])
    rep["total_s"] = round(time.time() - t_all, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"step_{a.step}" + ("_smoke" if smoke else "")
    (OUT / f"{name}.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    for h, r in rep["per_horizon"].items():
        print(h, {b: (round(100 * r[b]["D_median_rel_change"], 3), [round(100 * x, 3) for x in r[b]["boot90"]])
                  for b in BLOCKS})
    print(json.dumps(rep["decision"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
