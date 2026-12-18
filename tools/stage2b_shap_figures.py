"""Draft figures of 2b-5 (D43), drawn from reports/stage2b/shap.json only. Drafts are not
placed in any manuscript before the first author approves them.

    python tools/stage2b_shap_figures.py [--in reports/stage2b/shap.json]

Colours: Okabe-Ito (blue, orange, bluish green, vermilion, sky blue, reddish purple) plus
the wine of Tol's muted set for the seventh group, in an order that passes the CVD check of
the colour validator (adjacent pairs: deutan dE >= 9.6, normal vision dE >= 16.4). Orange and
sky blue have < 3:1 contrast on white, so every segment also carries a hatch pattern and a
legend, and shares >= 8% are printed in the bar; the figures stay legible in greyscale.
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
from pm25l1.explain import GROUP_LABELS, GROUPS  # noqa: E402

COLOURS = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#56B4E9", "#CC79A7", "#882255"]
HATCH = ["", "//", "..", "\\\\", "xx", "--", "oo"]
INK, MUTED = "#222222", "#666666"
SEASONS = ("winter", "spring", "summer", "autumn")


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": MUTED,
        "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
        "hatch.linewidth": 0.6, "hatch.color": "white", "savefig.dpi": 300})


def stacked(ax, rows, labels, title):
    """rows: list of {group: share}; 100% horizontal bars, 2 pt white gaps between segments."""
    y = np.arange(len(rows))[::-1]
    left = np.zeros(len(rows))
    for k, g in enumerate(GROUPS):
        v = np.array([r[g] for r in rows])
        ax.barh(y, v, left=left, height=0.62, color=COLOURS[k], hatch=HATCH[k],
                edgecolor="white", linewidth=1.0, label=GROUP_LABELS[g])
        for yi, li, vi in zip(y, left, v):
            if vi >= 0.08:
                ax.text(li + vi / 2, yi, f"{100 * vi:.0f}", ha="center", va="center", fontsize=7,
                        color=INK, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
        left += v
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25", "50", "75", "100"])
    ax.set_xlabel("share of mean |group attribution| (%)")
    ax.set_title(title, loc="left", color=INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def share(stats, applied=False):
    key = "share_group_applied" if applied else "share_group"
    return {g: stats[key][g]["mean"] for g in GROUPS}


def legend_below(fig, ax):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0))


def span(rep, blk):
    """Origin dates of a block over all horizons, read from the result file."""
    import pandas as pd
    lo = min(pd.Timestamp(r["origin_span"][blk][0]) for r in rep["per_horizon"].values())
    hi = max(pd.Timestamp(r["origin_span"][blk][1]) for r in rep["per_horizon"].values())
    return f"{lo.day} {lo:%B %Y} to {hi.day} {hi:%B %Y}"


def fig_seasons(rep, out):
    hs = list(rep["per_horizon"])
    panels = []
    titles = {"test": "(a) Pseudo-test block, final S2", "validation": "(b) Pseudo-validation block, selection S2"}
    for blk, title in ((b, f"{titles[b]} (origins {span(rep, b)})") for b in ("test", "validation")):
        rows, labels = [], []
        for h in hs:
            agg = rep["per_horizon"][h]["blocks"][blk]["seed_aggregate"]
            for s in SEASONS:
                st = agg["season"][s]
                n = st["n"]["mean"] if isinstance(st["n"], dict) else st["n"]
                if n >= 1000:
                    rows.append(share(st))
                    labels.append(f"h = {h}, {s} (n = {int(n):,})")
        panels.append((rows, labels, title))
    heights = [max(len(p[0]), 1) for p in panels]
    fig, axes = plt.subplots(2, 1, figsize=(6.3, 0.32 * sum(heights) + 2.4),
                             gridspec_kw={"height_ratios": heights})
    for ax, (rows, labels, title) in zip(axes, panels):
        stacked(ax, rows, labels, title)
    axes[0].set_xlabel("")
    legend_below(fig, axes[0])
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(out / "fig_shap_groups_by_season.png", bbox_inches="tight")
    fig.savefig(out / "fig_shap_groups_by_season.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_regime(rep, out):
    hs = list(rep["per_horizon"])
    fig, ax = plt.subplots(figsize=(6.3, 0.32 * 2 * len(hs) + 1.9))
    rows, labels = [], []
    for h in hs:
        agg = rep["per_horizon"][h]["blocks"]["test"]["seed_aggregate"]["origin_regime"]
        for r, lab in (("normal", "PM2.5(t) \u2264 150 \u00b5g/m\u00b3"), ("episode", "PM2.5(t) > 150 \u00b5g/m\u00b3")):
            n = agg[r]["n"]["mean"] if isinstance(agg[r]["n"], dict) else agg[r]["n"]
            rows.append(share(agg[r]))
            labels.append(f"h = {h}, {lab} (n = {int(n):,})")
    stacked(ax, rows, labels, "Group shares by origin regime, pseudo-test block")
    legend_below(fig, ax)
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.savefig(out / "fig_shap_groups_by_regime.png", bbox_inches="tight")
    fig.savefig(out / "fig_shap_groups_by_regime.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_sites(rep, out):
    hs = list(rep["per_horizon"])
    names = rep["site_names"]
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
        ax.plot(raw, y, "o", mfc="white", mec=COLOURS[0], ms=6, label="|c|, S2 output")
        ax.plot(app, y, "s", color=COLOURS[3], ms=6, label="|w_s c|, applied")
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
    fig.savefig(out / "fig_shap_applied_by_site.png", bbox_inches="tight")
    fig.savefig(out / "fig_shap_applied_by_site.pdf", bbox_inches="tight")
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
    fig_seasons(rep, out)
    fig_regime(rep, out)
    fig_sites(rep, out)
    print(f"figures written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
