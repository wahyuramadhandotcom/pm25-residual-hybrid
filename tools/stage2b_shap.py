"""Stage 2b item 2b-5 (decision D43): TreeSHAP of the AR-LRX second-stage correction on the
Beijing pseudo split, D34 matrix (D20 + F1), ug/m3; AR-LRX with linear first stage, plain,
scalar gate per site; five seeds {42, 1, 2, 3, 4}.

For every horizon and seed the AR-LRX trace and the per-site gates are computed as in D38;
the second stage with the selected hyper-parameters is then refitted on the same rows and
targets and must reproduce the traced corrections exactly (D43 check 1). TreeSHAP values
come from XGBoost itself (pred_contribs). Output: reports/stage2b/shap.json; per-row
arrays in reports/stage2b/cache (not committed).

    python tools/stage2b_shap.py                                    # full run (D43)
    python tools/stage2b_shap.py --sites Dongsi,Huairou,Tiantan --horizons 6 --seeds 42,1
                                                                    # smoke run (code check)
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from pm25l1.config import load_config  # noqa: E402
from pm25l1.design import build_design, load_models_config, load_panel  # noqa: E402
from pm25l1.explain import (GROUPS, STABLE_TAU, group_matrix, rank_stability,  # noqa: E402
                            seed_aggregate, summarize, tree_shap)
from pm25l1.models.arlrx_l1 import run_arlrx_l1, site_gates  # noqa: E402
from stage2b_dev import BASE_SEED, CACHE, OUT, config_mcfg, set_seed  # noqa: E402

HORIZONS = (1, 6, 24)
SEEDS = (42, 1, 2, 3, 4)
STAGE1 = "linear"
RULE = "scalar"
SEASON = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
          6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}


def strata(fr_block: pd.DataFrame, cfg: dict, thr: float) -> dict:
    """Strata of D43, all by information at the origin (D15)."""
    o = fr_block["origin"]
    md = (o.dt.month * 100 + o.dt.day).to_numpy()
    hs = cfg["beijing_heating_season"]
    (sm, sd), (em, ed) = hs["start_month_day"], hs["end_month_day"]
    season = o.dt.month.map(SEASON).to_numpy()
    heat = (md >= sm * 100 + sd) | (md <= em * 100 + ed)
    epi = fr_block["pm25_lag0"].to_numpy(float) > thr
    return {"season": {s: season == s for s in ("winter", "spring", "summer", "autumn")},
            "heating": {"heating": heat, "non_heating": ~heat},
            "origin_regime": {"episode": epi, "normal": ~epi}}


def cached_gated(h: int, seed: int):
    name = f"full__F1__ugm3__h{h}.npz" if seed == BASE_SEED else f"full__F1__ugm3__h{h}__seed{seed}.npz"
    p = CACHE / name
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=False)
    return z["arlrx_linear_scalar__val"], z["arlrx_linear_scalar__test"]


def one_seed(design, ds, seed: int, check_published: bool) -> dict:
    from pm25l1.ext import A, P, trace_arlrx
    t0 = time.time()
    set_seed(seed)
    try:
        tr = trace_arlrx(ds, STAGE1, A.GRID_XGB_ARLRX)
        weights, gate_rows = site_gates(design, tr)
        g = tr["g_best"]
        params = tr["grid"][g]
        stage1 = A.make_stage1(STAGE1, ds.feature_names)
        k = A.N_CROSS_FIT_FOLDS
        # validation model: S2 on the cross-fitted residuals of the training block
        s1_tr = A._cross_fitted_stage1(stage1, ds.X_train, ds.y_train, k)
        m_val = P.make_xgb(params).fit(ds.X_train, ds.y_train - s1_tr)
        # final model: S2 on the cross-fitted residuals of training + validation
        s1_tv = A._cross_fitted_stage1(stage1, ds.X_trainval, ds.y_trainval, k)
        m_te = P.make_xgb(params).fit(ds.X_trainval, ds.y_trainval - s1_tv)
        c_val = np.asarray(m_val.predict(ds.X_val), float)
        c_te = np.asarray(m_te.predict(ds.X_test), float)
        checks = {"refit_max_abs_diff_val": float(np.max(np.abs(c_val - tr["corrections_val"][g]))),
                  "refit_max_abs_diff_test": float(np.max(np.abs(c_te - tr["correction_test"])))}
        if not (np.array_equal(c_val, tr["corrections_val"][g]) and np.array_equal(c_te, tr["correction_test"])):
            raise AssertionError(f"seed {seed}: refitted S2 does not reproduce the traced correction (D43 check 1)")
        fr = design.frame
        sv = fr.loc[fr["block"] == "validation", "site_code"].to_numpy()
        st = fr.loc[fr["block"] == "test", "site_code"].to_numpy()
        wv = np.array([weights[int(c)][RULE] for c in sv])
        wt = np.array([weights[int(c)][RULE] for c in st])
        # gated predictions with the arithmetic of run_arlrx_l1 (plain variant: float32 product)
        pv = np.maximum(tr["s1_val"] + wv.astype(np.float32) * c_val.astype(np.float32), 0.0)
        pt = np.maximum(tr["s1_test"] + wt.astype(np.float32) * c_te.astype(np.float32), 0.0)
        if check_published:
            ax = run_arlrx_l1(design, STAGE1, augmented=False, check=False)
            r = ax[f"arlrx_{STAGE1}_{RULE}"]
            same = bool(np.array_equal(r.val_pred, pv) and np.array_equal(r.test_pred, pt))
            checks["published_run_arlrx_l1_identical"] = same
            if not same:
                raise AssertionError(f"seed {seed}: rebuilt gated predictions differ from run_arlrx_l1 (D43 check 2)")
        cached = cached_gated(design.horizon, seed) if len(np.unique(fr["site_code"])) == 12 else None
        if cached is not None:
            same = bool(np.array_equal(cached[0], pv) and np.array_equal(cached[1], pt))
            checks["cache_identical"] = same
            if not same:
                raise AssertionError(f"seed {seed}: rebuilt gated predictions differ from the 2b-3/2b-4 cache "
                                     "of this platform (D43 check 3)")
        else:
            checks["cache_identical"] = "no cache of this platform and seed"
        phi_v, b_v, e_v = tree_shap(m_val, ds.X_val)
        phi_t, b_t, e_t = tree_shap(m_te, ds.X_test)
        checks["additivity_max_err_val"], checks["additivity_max_err_test"] = e_v, e_t
    finally:
        set_seed(BASE_SEED)
    return {"params": params, "g_best": int(g), "w_panel": float(tr["w_best"]),
            "site_w": {int(c): weights[c][RULE] for c in weights}, "gates": gate_rows,
            "checks": checks, "val": (phi_v, b_v, c_val, wv, sv), "test": (phi_t, b_t, c_te, wt, st),
            "runtime_s": round(time.time() - t0, 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--horizons", default="1,6,24")
    ap.add_argument("--sites", default="all")
    ap.add_argument("--no-published-check", action="store_true",
                    help="skip D43 check 2 (run_arlrx_l1 once, first horizon and seed)")
    a = ap.parse_args()
    seeds = tuple(int(x) for x in a.seeds.split(","))
    hs = tuple(int(x) for x in a.horizons.split(","))
    smoke = a.sites != "all" or hs != HORIZONS or seeds != SEEDS
    cfg = load_config()
    thr = float(cfg["episode_threshold_ugm3"])
    mcfg = config_mcfg(load_models_config(), True, False)          # D34 matrix
    full = load_panel("bj12")
    panel = full if a.sites == "all" else full[full["site"].isin(a.sites.split(","))].reset_index(drop=True)
    names_site = {}
    rep = {"decision": "D43", "matrix": "D34 (D20 + F1)", "model": "AR-LRX, linear first stage, plain, "
           "scalar gate per site", "seeds": list(seeds), "horizons": list(hs), "sites": a.sites,
           "smoke": smoke, "episode_threshold_ugm3": thr, "groups": list(GROUPS),
           "environment": {"python": platform.python_version(), "platform": platform.platform(),
                           "xgboost": __import__("xgboost").__version__,
                           "numpy": np.__version__},
           "per_horizon": {}}
    t_all = time.time()
    first = True
    for h in hs:
        print(f"h={h}", flush=True)
        d = build_design("bj12", h, "pseudo", panel=panel, mcfg=mcfg)
        ds = d.panel_dataset()
        names = list(ds.feature_names)
        fr = d.frame
        blk = {"validation": fr[fr["block"] == "validation"], "test": fr[fr["block"] == "test"]}
        site_name = dict(zip(fr["site_code"], fr["site"]))
        names_site.update({int(k): v for k, v in site_name.items()})
        st = {b: strata(blk[b], cfg, thr) for b in blk}
        res = {"n_rows": {b: int(len(v)) for b, v in blk.items()},
               "origin_span": {b: [str(v["origin"].min()), str(v["origin"].max())] for b, v in blk.items()},
               "features": names, "fits": {}, "blocks": {"test": {"per_seed": {}}, "validation": {"per_seed": {}}}}
        for s in seeds:
            print(f"  seed {s}", flush=True)
            r = one_seed(d, ds, s, check_published=first and not a.no_published_check)
            first = False
            res["fits"][s] = {k: r[k] for k in ("params", "g_best", "w_panel", "site_w", "gates", "checks", "runtime_s")}
            print(f"    {r['runtime_s']} s; checks {r['checks']}", flush=True)
            arrays = {"names": np.array(names)}
            for b, key in (("validation", "val"), ("test", "test")):
                phi, phi0, c, w, sites = r[key]
                res["blocks"][b]["per_seed"][s] = summarize(
                    phi, names, c, w, st[b], sites=np.array([site_name[int(x)] for x in sites]))
                arrays[f"phi_group_{key}"] = (phi @ group_matrix(names)).astype(np.float32)
                arrays[f"phi0_{key}"], arrays[f"c_{key}"], arrays[f"w_{key}"] = phi0, c, w
                if key == "test":
                    arrays["phi_test"] = phi.astype(np.float32)
            CACHE.mkdir(parents=True, exist_ok=True)
            tag = "smoke" if smoke else "full"
            np.savez_compressed(CACHE / f"shap__{tag}__h{h}__seed{s}.npz", **arrays)
        for b in ("test", "validation"):
            ps = res["blocks"][b]["per_seed"]
            res["blocks"][b]["seed_aggregate"] = seed_aggregate([ps[s] for s in seeds])
            if len(seeds) >= 2:
                stab = {"groups": rank_stability({s: ps[s]["all"]["I_group"] for s in seeds}),
                        "groups_applied": rank_stability({s: ps[s]["all"]["I_group_applied"] for s in seeds}),
                        "features": rank_stability({s: ps[s]["all"]["I_feature"] for s in seeds})}
                for k in ("groups", "groups_applied"):
                    stab[k]["seed_stable_D43"] = bool(stab[k]["kendall_tau_b"]["min"] >= STABLE_TAU)
                res["blocks"][b]["stability"] = stab
        rep["per_horizon"][h] = res
    rep["site_names"] = names_site
    rep["total_s"] = round(time.time() - t_all, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / ("shap_smoke.json" if smoke else "shap.json")
    out.write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    print(f"written {out} ({rep['total_s']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
