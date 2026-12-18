"""Draft figures of 2b-5 (D43, D45), drawn from reports/stage2b/shap.json only. The
pseudo-split numbers never enter a manuscript; D45 fixes the figure designs that Stage 6
fills with the results of the real test blocks.

    python tools/stage2b_shap_figures.py [--in reports/stage2b/shap.json]

Main-text candidates
  fig_main_shap_magnitude   mean |group attribution| in ug/m3 of the applied correction
                            (bar, seed mean, whisker = seed range) and of the second-stage
                            output before the gate (open circle), one panel per horizon
  fig_main_shap_regime      episode minus normal origins, group share in percentage points,
                            per horizon; two blocks as replication, whisker = seed range
Supplementary candidates
  fig_supp_shap_seasons     group shares (%) by horizon and season, one heat map per block
  fig_supp_shap_applied_by_site   S2 output and applied correction by site, with gates

Identity is carried by position and labels, not by colour: groups are named on the axis,
and the two marks of each figure differ in shape and fill (filled bar or square, open
circle). Colours are Okabe-Ito blue and vermilion; the heat map uses one blue hue, light to
dark, with the values printed. All figures stay legible in greyscale.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pm25l1.explain import GROUPS  # noqa: E402

COLOURS = ["#0072B2", "#D55E00"]          # Okabe-Ito blue, vermilion
INK, MUTED = "#222222", "#666666"
SEASONS = ("winter", "spring", "summer", "autumn")


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": MUTED,
        "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
        "hatch.linewidth": 0.6, "hatch.color": "white", "savefig.dpi": 300})


def share(stats, applied=False):
    key = "share_group_applied" if applied else "share_group"
    return {g: stats[key][g]["mean"] for g in GROUPS}


GROUP_SHORT = {"own_pm25": "Own PM2.5 history", "other_sites": "Other sites (city)",
               "co_pollutants": "Co-pollutants", "meteorology": "Meteorology at t",
               "physical_F1": "Physical inputs (F1)", "calendar": "Calendar",
               "site": "Site identity"}
BLUE, VERMILION = COLOURS


def span(rep, blk):
    """Origin dates of a block over all horizons, read from the result file."""
    import pandas as pd
    lo = min(pd.Timestamp(r["origin_span"][blk][0]) for r in rep["per_horizon"].values())
    hi = max(pd.Timestamp(r["origin_span"][blk][1]) for r in rep["per_horizon"].values())
    return f"{lo.day} {lo:%b %Y} to {hi.day} {hi:%b %Y}"


def _spines(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def fig_main_magnitude(rep, out):
    """Main-text candidate: size of each group's attribution, in ug/m3, of the applied
    correction (filled bar, seed mean, whisker = seed range) and of the second-stage output
    before the gate (open circle). Shared axis, so the horizons compare directly."""
    hs = list(rep["per_horizon"])
    fig, axes = plt.subplots(1, len(hs), figsize=(7.0, 3.0), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    y = np.arange(len(GROUPS))[::-1]
    for ax, h in zip(axes, hs):
        a = rep["per_horizon"][h]["blocks"]["test"]["seed_aggregate"]["all"]
        app = np.array([a["I_group_applied"][g]["mean"] for g in GROUPS])
        lo = np.array([a["I_group_applied"][g]["min"] for g in GROUPS])
        hi = np.array([a["I_group_applied"][g]["max"] for g in GROUPS])
        raw = np.array([a["I_group"][g]["mean"] for g in GROUPS])
        ax.barh(y, app, height=0.55, color=BLUE, label="applied correction (gate weight x correction)")
        ax.errorbar(app, y, xerr=[app - lo, hi - app], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
        ax.plot(raw, y, "o", mfc="white", mec=VERMILION, mew=1.2, ms=5,
                label="second-stage output before the gate")
        for yi, v in zip(y, app):
            ax.text(v + 0.35, yi - 0.32, f"{v:.1f}", fontsize=7, color=INK, va="center")
        w = a["mean_abs_applied"]["mean"]
        ax.set_title(f"h = {h} h\nmean |applied| {w:.1f} \u00b5g/m\u00b3", loc="left", fontsize=8)
        ax.set_yticks(y, [GROUP_SHORT[g] for g in GROUPS])
        ax.xaxis.grid(True, color="#E5E5E5", lw=0.6)
        ax.set_axisbelow(True)
        _spines(ax)
    axes[len(axes) // 2].set_xlabel("mean |group attribution| (\u00b5g/m\u00b3)")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_[::-1], l_[::-1], loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_main_shap_magnitude.{ext}", bbox_inches="tight")
    plt.close(fig)


def _regime_diff(rep, h, blk):
    """Episode minus normal origins: group share difference in percentage points, per seed."""
    ps = rep["per_horizon"][h]["blocks"][blk]["per_seed"]
    d = np.array([[100 * (ps[s]["origin_regime"]["episode"]["share_group"][g]
                          - ps[s]["origin_regime"]["normal"]["share_group"][g]) for g in GROUPS]
                  for s in ps])
    return d.mean(axis=0), d.min(axis=0), d.max(axis=0)


def fig_main_regime(rep, out):
    """Main-text candidate: how the composition changes at episode origins (PM2.5 at the origin
    > 150 ug/m3) against normal origins. Filled = pseudo-test block; open = pseudo-validation
    block (replication); whiskers = range over seeds."""
    hs = list(rep["per_horizon"])
    fig, axes = plt.subplots(1, len(hs), figsize=(7.0, 3.0), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    y = np.arange(len(GROUPS))[::-1]
    for ax, h in zip(axes, hs):
        ax.axvline(0, color=MUTED, lw=0.8)
        for blk, dy, mk, col, lab in (("test", 0.14, "s", BLUE, "pseudo-test block"),
                                      ("validation", -0.14, "o", VERMILION, "pseudo-validation block")):
            m, lo, hi = _regime_diff(rep, h, blk)
            ax.errorbar(m, y + dy, xerr=[m - lo, hi - m], fmt=mk, ms=4.5, color=col,
                        mfc=col if blk == "test" else "white", mec=col, elinewidth=0.8, capsize=2, label=lab)
        ax.set_title(f"h = {h} h", loc="left", fontsize=8)
        ax.set_yticks(y, [GROUP_SHORT[g] for g in GROUPS])
        ax.xaxis.grid(True, color="#E5E5E5", lw=0.6)
        ax.set_axisbelow(True)
        _spines(ax)
    axes[len(axes) // 2].set_xlabel("share at episode origins minus share at normal origins (percentage points)")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_main_shap_regime.{ext}", bbox_inches="tight")
    plt.close(fig)


def fig_supp_seasons(rep, out):
    """Supplementary candidate: group shares (%) by horizon and season of the origin, one
    heat map per block, single-hue sequential scale with printed values."""
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", ["#F7FBFF", "#9ECAE1", "#2171B5", "#08306B"])
    hs = list(rep["per_horizon"])
    blocks = (("test", "(a) Pseudo-test block, final second stage"),
              ("validation", "(b) Pseudo-validation block, selection second stage"))
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 6.4), gridspec_kw={"hspace": 0.55})
    for ax, (blk, title) in zip(axes, blocks):
        cols, M = [], []
        for h in hs:
            agg = rep["per_horizon"][h]["blocks"][blk]["seed_aggregate"]["season"]
            for s in SEASONS:
                st = agg[s]
                n = st["n"]["mean"] if isinstance(st["n"], dict) else st["n"]
                if n >= 1000:
                    cols.append(f"h={h}\n{s}\n{int(n):,}")
                    M.append([100 * st["share_group"][g]["mean"] for g in GROUPS])
        M = np.array(M).T
        im = ax.imshow(M, cmap=cmap, vmin=0, vmax=45, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if M[i, j] > 25 else INK)
        ax.set_yticks(range(len(GROUPS)), [GROUP_SHORT[g] for g in GROUPS])
        ax.set_xticks(range(len(cols)), cols, fontsize=7)
        ax.set_title(f"{title} (origins {span(rep, blk)})", loc="left", fontsize=8)
        for k in range(1, len(hs)):
            ax.axvline(sum(1 for c in cols if int(c.split("\n")[0][2:]) in [int(x) for x in hs[:k]]) - 0.5,
                       color="white", lw=2)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("share of mean |group attribution| (%)")
    cb.outline.set_visible(False)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_supp_shap_seasons.{ext}", bbox_inches="tight")
    plt.close(fig)


def fig_sites(rep, out):
    hs = list(rep["per_horizon"])
    fig, axes = plt.subplots(1, len(hs), figsize=(2.4 * len(hs) + 0.6, 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, h in zip(axes, hs):
        site = rep["per_horizon"][h]["blocks"]["test"]["seed_aggregate"]["site"]
        sites = sorted(site)
        y = np.arange(len(sites))[::-1]
        raw = np.array([site[s]["mean_abs_c"]["mean"] for s in sites])
        app = np.array([site[s]["mean_abs_applied"]["mean"] for s in sites])
        w = np.array([site[s]["w"]["mean"] for s in sites])
        ax.hlines(y, app, raw, color="#BBBBBB", lw=1)
        ax.plot(raw, y, "o", mfc="white", mec=BLUE, ms=6, label="second-stage output before the gate")
        ax.plot(app, y, "s", color=VERMILION, ms=6, label="applied correction")
        for yi, wi, xi in zip(y, w, raw):
            ax.text(xi + 0.04 * max(raw.max(), 1), yi, f"w = {wi:.2f}", fontsize=7, color=MUTED, va="center")
        ax.set_yticks(y, sites)
        ax.set_title(f"h = {h}", loc="left")
        ax.set_xlabel("mean absolute correction (\u00b5g/m\u00b3)")
        ax.set_xlim(0, raw.max() * 1.45)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_supp_shap_applied_by_site.{ext}", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", default=str(ROOT / "reports" / "stage2b" / "shap.json"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "stage2b" / "figures"))
    a = ap.parse_args()
    rep = json.loads(Path(a.src).read_text(encoding="utf-8"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    style()
    fig_main_magnitude(rep, out)
    fig_main_regime(rep, out)
    fig_supp_seasons(rep, out)
    fig_sites(rep, out)
    print(f"figures written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
