"""Neural training schedule check (decision D49), Beijing pseudo split only.

    python tools/stage3_neural_dev.py                       # 24 fits; resumable (cache per fit)
    python tools/stage3_neural_dev.py --sites Dongsi,Huairou,Tiantan --horizons 6 --max-checks 2 --tag smoke

Schedules: P = published (check after every epoch), S = site-epoch (check every
ceil(n_fit / (n_sites x batch)) batches). Models LSTM and CNN-LSTM, seeds 42 and 123,
h = 1, 6, 24. Each fit is cached under reports/stage3/neural_cache (not committed); the rule
of D49 is applied by code (`apply_rule`) and written to reports/stage3/neural_dev.json.
Nothing from the real validation or test blocks or the UCI 394 cities is computed (D14, D19).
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

import pm25l1  # noqa: E402,F401  (D32)
from pm25l1.design import build_design, load_models_config, load_panel  # noqa: E402
from pm25l1.models.neural import run_neural  # noqa: E402

OUT = ROOT / "reports" / "stage3"
CACHE = OUT / "neural_cache"
MODELS = ("lstm", "cnn_lstm")
SCHEDULES = {"P": "epoch", "S": "site_epoch"}
SEEDS = (42, 123)
HORIZONS = (1, 6, 24)
BLOCKS = ("validation", "test")


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def fit(design, panel, mcfg, model, sched, seed, h, tag, max_checks):
    path = CACHE / f"{tag}__{model}__{sched}__h{h}__s{seed}.npz"
    meta_p = path.with_suffix(".json")
    if path.exists() and meta_p.exists():
        z = np.load(path, allow_pickle=False)
        return {"val": z["val"], "test": z["test"], "meta": json.loads(meta_p.read_text(encoding="utf-8"))}
    m = copy.deepcopy(mcfg)
    m["models"][model]["schedule"] = SCHEDULES[sched]
    if max_checks:
        m["models"][model]["max_epochs"] = int(max_checks)
    t0 = time.time()
    r = run_neural(design, panel, m, model, seeds=[seed])
    ps = r.extra["per_seed"][seed]
    meta = {"model": model, "schedule": sched, "seed": seed, "h": h, "runtime_s": round(time.time() - t0, 1),
            "best": int(ps["best_epoch"]), "checks_run": len(ps["val_curve"]),
            "val_curve_mse_std_units": [float(x) for x in ps["val_curve"]],
            "batches_per_check": ps.get("batches_per_check"),
            "batches_per_check_refit": ps.get("batches_per_check_refit"),
            "max": int(m["models"][model]["max_epochs"])}
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, val=ps["val"], test=ps["test"])
    meta_p.write_text(json.dumps(meta, indent=1), encoding="utf-8", newline="\n")
    print(f"    {model} {sched} h={h} seed={seed}: {meta['runtime_s']} s, best {meta['best']} of "
          f"{meta['checks_run']}", flush=True)
    return {"val": ps["val"], "test": ps["test"], "meta": meta}


def apply_rule(per_h: dict) -> dict:
    """D49: S adopted when D(h, b) < 0 for >= 2 of 3 horizons on both blocks."""
    wins = {b: sum(per_h[h][b]["D_mean_rel_change"] < 0 for h in per_h) for b in BLOCKS}
    need = 2 if len(per_h) == 3 else len(per_h)
    return {"horizons_won": wins, "required_per_block": need,
            "adopt_S": bool(all(w >= need for w in wins.values()))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", default="all")
    ap.add_argument("--horizons", default="1,6,24")
    ap.add_argument("--max-checks", type=int, default=None, help="code checks only")
    ap.add_argument("--tag", default="full")
    a = ap.parse_args()
    hs = tuple(int(x) for x in a.horizons.split(","))
    smoke = a.sites != "all" or hs != HORIZONS or a.max_checks is not None
    if smoke and a.tag == "full":
        a.tag = "smoke"
    mcfg = load_models_config()
    panel = load_panel("bj12")
    if a.sites != "all":
        panel = panel[panel["site"].isin(a.sites.split(","))].reset_index(drop=True)
    rep = {"decision_rule": "D49", "split": "pseudo", "sites": a.sites, "horizons": list(hs),
           "seeds": list(SEEDS), "smoke": smoke, "max_checks_override": a.max_checks,
           "environment": {"python": platform.python_version(), "platform": platform.platform()},
           "per_horizon": {}, "fits": {}}
    t_all = time.time()
    for h in hs:
        print(f"h={h}", flush=True)
        d = build_design("bj12", h, "pseudo", panel=panel, mcfg=mcfg)
        fr = d.frame
        y = {b: fr.loc[fr["block"] == b, "y"].to_numpy(float) for b in BLOCKS}
        res = {(m, s, sd): fit(d, panel, mcfg, m, s, sd, h, a.tag, a.max_checks)
               for m in MODELS for s in SCHEDULES for sd in SEEDS}
        out = {}
        for b in BLOCKS:
            k = "val" if b == "validation" else "test"
            r = {m: {s: float(np.mean([rmse(y[b], res[(m, s, sd)][k]) for sd in SEEDS])) for s in SCHEDULES}
                 for m in MODELS}
            dm = {m: r[m]["S"] / r[m]["P"] - 1.0 for m in MODELS}
            per_seed = {sd: float(np.mean([rmse(y[b], res[(m, "S", sd)][k]) / rmse(y[b], res[(m, "P", sd)][k]) - 1
                                           for m in MODELS])) for sd in SEEDS}
            out[b] = {"D_mean_rel_change": float(np.mean(list(dm.values()))), "d_per_model": dm,
                      "rmse_seed_mean": r, "D_per_seed": per_seed}
        rep["per_horizon"][h] = out
        rep["fits"][h] = {f"{m}__{s}__s{sd}": v["meta"] for (m, s, sd), v in res.items()}
    rep["decision"] = apply_rule(rep["per_horizon"])
    rep["total_s_this_session"] = round(time.time() - t_all, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    name = "neural_dev" + ("_smoke" if smoke else "")
    (OUT / f"{name}.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8", newline="\n")
    for h, r in rep["per_horizon"].items():
        print(h, {b: round(100 * r[b]["D_mean_rel_change"], 3) for b in BLOCKS})
    print(json.dumps(rep["decision"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
