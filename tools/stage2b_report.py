"""Write reports/stage2b/stage2b_report.md from the step files of tools/stage2b_dev.py.
Numbers are copied by code from the JSON files; nothing is typed by hand.

Layout (D37): reports/stage2b/cloud/step_{A,B,C}.json and reports/stage2b/windows/step_{A,B,C}.json
are the two seed-42 records; reports/stage2b/step_B_multiseed.json is the five-seed re-test of
step B. Step files written by a new run of stage2b_dev.py land in reports/stage2b/ itself."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "stage2b"
sys.path.insert(0, str(ROOT / "src"))
RECORDS = (("cloud", "cloud test machine, Linux, Python 3.13"),
           ("windows", "Windows record, Python 3.10.11"))
LABEL = {"linear_regression": "LR", "ridge": "Ridge", "xgboost": "XGBoost", "lightgbm": "LightGBM",
         "arlrx_linear_scalar": "AR-LRX (linear, scalar gate)"}
TITLE = {"A": "Step A: physical set F1 against the D20 matrix (2b-1)",
         "B": "Step B: upwind PM2.5 added to the winner of A (2b-1 option)",
         "C": "Step C: log1p target against ug/m3 (2b-2)"}
BLOCKS = ("validation", "test")


def pct(x: float) -> str:
    return f"{100 * x:+.2f}%"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def d_table(j: dict) -> list[str]:
    L = ["| Horizon | Pseudo-validation | Pseudo-test |", "|---|---|---|"]
    for h, r in j["per_horizon"].items():
        cells = [f"{pct(r[b]['D_median_rel_change'])} [{pct(r[b]['boot90'][0])}, {pct(r[b]['boot90'][1])}]"
                 for b in BLOCKS]
        L.append(f"| h = {h} | {cells[0]} | {cells[1]} |")
    dec = j["decision"]
    L += ["", f"Horizons with D < 0: validation {dec['horizons_won']['validation']}/3, "
              f"test {dec['horizons_won']['test']}/3. **Decision: "
              f"{'accepted' if dec['accepted'] else 'not accepted'}.**", ""]
    return L


def model_table(j: dict) -> list[str]:
    L = ["| h | Model | d validation | d test | RMSE test ref -> cand | Sites improved (val / test) |",
         "|---|---|---|---|---|---|"]
    for h, r in j["per_horizon"].items():
        v, t = r["validation"], r["test"]
        for m, lab in LABEL.items():
            L.append(f"| {h} | {lab} | {pct(v['d_per_model'][m])} | {pct(t['d_per_model'][m])} | "
                     f"{t['rmse_ref'][m]:.3f} -> {t['rmse_cand'][m]:.3f} | "
                     f"{v['sites_improved_of_12'][m]} / {t['sites_improved_of_12'][m]} |")
    return L + [""]


def retransform_table(j: dict) -> list[str]:
    first = next(iter(j["per_horizon"].values()))["test"]
    if "naive_backtransform" not in first:
        return []
    L = ["Retransformation (pseudo-test): RMSE and mean error (prediction - observation, ug/m3) of the "
         "naive expm1 and the smearing back-transform, and mean error of the ug/m3 reference:", "",
         "| h | Model | RMSE naive | RMSE smearing | ME naive | ME smearing | ME reference | S (test) |",
         "|---|---|---|---|---|---|---|---|"]
    for h, r in j["per_horizon"].items():
        t = r["test"]
        fits = j["fits"][str(h)]["candidate"]["models"]
        for m, lab in LABEL.items():
            L.append(f"| {h} | {lab} | {t['naive_backtransform']['rmse'][m]:.3f} | {t['rmse_cand'][m]:.3f} | "
                     f"{t['naive_backtransform']['mean_error'][m]:+.2f} | {t['smearing_mean_error'][m]:+.2f} | "
                     f"{t['reference_mean_error'][m]:+.2f} | {fits[m]['S_test']:.4f} |")
    return L + [""]


def multiseed_section(j: dict) -> list[str]:
    seeds = j["seeds"]
    L = ["## Step B re-tested over five seeds (D37)", "",
         f"Reference `{j['reference']}`, candidate `{j['candidate']}`; seeds {seeds}; "
         f"{j['environment']['platform']}, Python {j['environment']['python']}; run time "
         f"{j['total_s'] / 60:.1f} min. For XGBoost, LightGBM and AR-LRX the RMSE is the mean over "
         "the seeds of the per-seed RMSE; LR and Ridge are deterministic. Median relative change D "
         "with the descriptive 90% block-bootstrap interval:", ""]
    L += d_table(j)
    L += ["D for each seed separately (descriptive; the decision uses the seed mean):", "",
          "| h | Block | " + " | ".join(f"seed {s}" for s in seeds) + " |",
          "|---|---|" + "---|" * len(seeds)]
    for h, r in j["per_horizon"].items():
        for b in BLOCKS:
            L.append(f"| {h} | {b} | " + " | ".join(pct(r[b]["D_per_seed"][str(s)]) for s in seeds) + " |")
    L += ["", "Decision of the D33 rule for each seed alone (descriptive): " + "; ".join(
        f"seed {s}: {'accepted' if v['accepted'] else 'not accepted'} "
        f"({v['horizons_won']['validation']}/3, {v['horizons_won']['test']}/3)"
        for s, v in j["per_seed_decisions_descriptive"].items()) + ".", "",
          "Per-model RMSE on the pseudo-test block (ug/m3): seed mean (seed SD), reference -> candidate, "
          "and the RMSE of the seed-averaged prediction:", "",
          "| h | Model | d validation | d test | RMSE test ref -> cand | Seed-averaged prediction ref -> cand |",
          "|---|---|---|---|---|---|"]
    for h, r in j["per_horizon"].items():
        v, t = r["validation"], r["test"]
        for m, lab in LABEL.items():
            sd_r = t["seed_sd_ref"].get(m)
            sd_c = t["seed_sd_cand"].get(m)
            ref = f"{t['rmse_ref'][m]:.3f}" + (f" ({sd_r:.3f})" if sd_r is not None else "")
            cand = f"{t['rmse_cand'][m]:.3f}" + (f" ({sd_c:.3f})" if sd_c is not None else "")
            avg = t["rmse_seed_averaged_prediction"].get(m)
            avg_s = f"{avg['ref']:.3f} -> {avg['cand']:.3f}" if avg else "deterministic"
            L.append(f"| {h} | {lab} | {pct(v['d_per_model'][m])} | {pct(t['d_per_model'][m])} | "
                     f"{ref} -> {cand} | {avg_s} |")
    return L + [""]


CLAB = {"persistence": "Persistence", **LABEL}


def conformal_section(j: dict) -> list[str]:
    def f(v, k, d=3):
        x = v[k]
        return f"{x['mean']:.{d}f}" if abs(x["max"] - x["min"]) < 10 ** -d else \
            f"{x['mean']:.{d}f} ({x['min']:.{d}f}-{x['max']:.{d}f})"
    L = ["## Prediction intervals by split conformal prediction (2b-3, D39)", "",
         f"Matrix {j['matrix']}; calibration on the pseudo-validation block, evaluation on the "
         f"pseudo-test block; method A per site and horizon, method B per site, horizon and origin "
         f"regime (PM2.5 at the origin > {j['episode_threshold_ugm3']:.0f} ug/m3). Tree models: mean "
         f"over seeds {j['seeds']} with the range in parentheses when it is not zero. Width and "
         "interval score in ug/m3. Descriptive; no decision is taken from these numbers (D39).", ""]
    for h, r in j["per_horizon"].items():
        L += [f"### h = {h}", "",
              f"Calibration rows {r['n_calibration']}, test rows {r['n_test']}; share of episode "
              f"origins {100 * r['calibration_episode_share']:.1f}% (calibration) and "
              f"{100 * r['test_origin_episode_share']:.1f}% (test).", "",
              "| Model | Coverage 80% A / B | Coverage 95% A / B | Width 95% A / B | Interval score 95% A / B "
              "| Coverage 95% at episode origins A / B | Coverage 95% at normal origins A / B |",
              "|---|---|---|---|---|---|---|"]
        for m, v in r["models"].items():
            a8, a9 = v["0.2"], v["0.05"]
            L.append(
                f"| {CLAB[m]} | {f(a8['A']['overall'], 'coverage')} / {f(a8['B']['overall'], 'coverage')} | "
                f"{f(a9['A']['overall'], 'coverage')} / {f(a9['B']['overall'], 'coverage')} | "
                f"{f(a9['A']['overall'], 'mean_width', 1)} / {f(a9['B']['overall'], 'mean_width', 1)} | "
                f"{f(a9['A']['overall'], 'interval_score', 1)} / {f(a9['B']['overall'], 'interval_score', 1)} | "
                f"{f(a9['A']['origin_episode']['True'], 'coverage')} / {f(a9['B']['origin_episode']['True'], 'coverage')} | "
                f"{f(a9['A']['origin_episode']['False'], 'coverage')} / {f(a9['B']['origin_episode']['False'], 'coverage')} |")
        L.append("")
    L += ["Coverage by site, season, heating season and by the regime of the observed target "
          "(conditioned on the outcome, descriptive only) is in `reports/stage2b/conformal.json`.", ""]
    return L


def warning_section(j: dict) -> list[str]:
    def f(x, d=3):
        v = x["mean"]
        if v != v:
            return "-"
        return f"{v:.{d}f}" if abs(x["max"] - x["min"]) < 10 ** -d else f"{v:.{d}f} ({x['min']:.{d}f}-{x['max']:.{d}f})"
    L = ["## Warning evaluation (2b-4, D41)", "",
         f"Matrix {j['matrix']}; probabilities P(PM2.5 > c) from the split conformal predictive system "
         f"of method B (site x origin regime, calibration on the pseudo-validation block); warning when "
         f"P >= 0.5. Tree models: mean over seeds {j['seeds']}, range in parentheses when not zero. BSS "
         "against the site climatology of the calibration rows. Onset = origins with PM2.5 at the origin "
         "<= c. Descriptive; no decision is taken from these numbers (D41). The point-forecast warning, "
         "the Murphy decomposition, the reliability bins and the seasonal strata are in "
         "`reports/stage2b/warning.json`.", "",
         "Caution (D42): within the onset stratum the BSS reference is the unconditional site "
         "climatology, far above the onset base rate, so the onset BSS overstates skill; compare "
         "models there by the Brier score.", ""]
    for h, r in j["per_horizon"].items():
        for c, rc in r.items():
            L += [f"### h = {h}, c = {c} ug/m3", "",
                  f"Base rate of the event: {100 * rc['base_rate_test']:.1f}% (pseudo-test), "
                  f"{100 * rc['base_rate_calibration']:.1f}% (calibration).", ""]
            for st in ("all", "onset (origin <= c)"):
                first = rc["models"]["persistence"][st]
                L += [f"{'All origins' if st == 'all' else 'Onset origins'} (n = {first['n']['mean']:.0f}, "
                      f"base rate {100 * first['base_rate']['mean']:.1f}%):", "",
                      "| Model | Brier | BSS | POD | FAR | POFD | PSS |", "|---|---|---|---|---|---|---|"]
                for m, v in rc["models"].items():
                    e, w = v[st], v[st]["warn_p_ge_0.5"]
                    L.append(f"| {CLAB[m]} | {f(e['brier'], 4)} | {f(e['bss'])} | {f(w['POD'])} | {f(w['FAR'])} | "
                             f"{f(w['POFD'])} | {f(w['PSS'])} |")
                L.append("")
    return L


def shap_section(j: dict) -> list[str]:
    from pm25l1.explain import GROUP_LABELS, GROUPS

    def m(x, d=1, scale=1.0):
        return f"{scale * x['mean']:.{d}f} ({scale * x['min']:.{d}f}-{scale * x['max']:.{d}f})"
    L = ["## Explanation of the second-stage correction by TreeSHAP (2b-5, D43)", "",
         f"Model {j['model']}; matrix {j['matrix']}; seeds {j['seeds']}. Path-dependent TreeSHAP of the "
         "S2 output c (XGBoost pred_contribs). Shares are of mean |group attribution|, seed mean "
         "(min-max over seeds). The applied correction is w_s c. Descriptive; no decision is taken from "
         "these numbers (D43). Strata with fewer than 1,000 rows are marked with *.", ""]
    for h, r in j["per_horizon"].items():
        for blk, desc in (("test", "pseudo-test block, final S2"),
                          ("validation", "pseudo-validation block, selection S2 (gates and hyper-parameters chosen here)")):
            b = r["blocks"][blk]
            agg = b["seed_aggregate"]
            L += [f"### h = {h}, {desc}", "",
                  f"Rows {r['n_rows'][blk]:,}; mean |c| {m(agg['all']['mean_abs_c'])} ug/m3; mean |w_s c| "
                  f"{m(agg['all']['mean_abs_applied'])} ug/m3; missingness indicators "
                  f"{m(agg['all']['indicator_share'], 1, 100)}% of total mean |phi|.", "",
                  "| Stratum | n | " + " | ".join(GROUP_LABELS[g].split(" ", 1)[0] for g in GROUPS) + " |",
                  "|---|---:|" + "---:|" * len(GROUPS)]
            cells = [("all", agg["all"])]
            for key in ("season", "heating", "origin_regime"):
                cells += [(f"{key}: {lab}", st) for lab, st in agg[key].items()]
            for lab, st in cells:
                n = st["n"]["mean"] if isinstance(st["n"], dict) else st["n"]
                if not n:
                    continue
                star = "*" if n < 1000 else ""
                L.append(f"| {lab}{star} | {int(n):,} | " +
                         " | ".join(f"{100 * st['share_group'][g]['mean']:.1f}" for g in GROUPS) + " |")
            L.append("")
            if "stability" in b:
                s = b["stability"]
                L += [f"Seed stability: group ranking Kendall tau-b median {s['groups']['kendall_tau_b']['median']:.2f}, "
                      f"min {s['groups']['kendall_tau_b']['min']:.2f} (seed-stable by D43: {s['groups']['seed_stable_D43']}); "
                      f"applied: min {s['groups_applied']['kendall_tau_b']['min']:.2f}; columns: tau-b median "
                      f"{s['features']['kendall_tau_b']['median']:.2f}, min {s['features']['kendall_tau_b']['min']:.2f}. "
                      f"In the top 10 for all seeds: {', '.join(s['features']['in_top_k_all_seeds']) or 'none'}.", ""]
    L += ["Group codes: " + "; ".join(f"{GROUP_LABELS[g]}" for g in GROUPS) + ".", ""]
    return L


def main() -> int:
    L = ["# Stage 2b development report (Beijing, pseudo split)", "",
         "Generated by `tools/stage2b_report.py` from the step files. Protocol and acceptance rule: "
         "D33 in `docs/decision_log.md`, written before the runs; seed re-test of step B: D37. Only "
         "the pseudo split of the Beijing training block is used (D19); the real validation and "
         "test blocks, the seasonal-origin test blocks and the UCI 394 cities are untouched (D14). "
         "Decision panel: LR, Ridge, XGBoost, LightGBM, AR-LRX (linear first stage, scalar gate per "
         "site). Two seed-42 records exist (cloud and Windows); they are two seed realizations of "
         "the tree models (D37). Bootstrap intervals and per-model numbers are descriptive.", ""]
    for s in ("A", "B", "C"):
        recs = [(name, desc, load(OUT / name / f"step_{s}.json")) for name, desc in RECORDS]
        recs = [r for r in recs if r[2] is not None]
        if not recs:
            continue
        L += [f"## {TITLE[s]}", ""]
        for name, desc, j in recs:
            L += [f"### {desc}", "",
                  f"Reference `{j['reference']}` ({j['reference_scale']}), candidate `{j['candidate']}` "
                  f"({j['candidate_scale']}). Run time {j['total_s'] / 60:.1f} min.", ""]
            L += d_table(j) + model_table(j) + retransform_table(j)
    ms = load(OUT / "step_B_multiseed.json")
    if ms:
        L += multiseed_section(ms)
    cf = load(OUT / "conformal.json")
    if cf:
        L += conformal_section(cf)
    wj = load(OUT / "warning.json")
    if wj:
        L += warning_section(wj)
    sj = load(OUT / "shap.json")
    if sj:
        L += shap_section(sj)
    (OUT / "stage2b_report.md").write_text("\n".join(L), encoding="utf-8", newline="\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
