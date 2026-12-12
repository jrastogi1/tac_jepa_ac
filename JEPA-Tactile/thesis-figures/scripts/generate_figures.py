#!/usr/bin/env python3
"""Render thesis figures from normalized, artifact-derived CSV tables.

CSV columns: figure_id,panel,kind,series,category,x,y,lower,upper,n,source
Kinds: bars, lines, forest, scatter, distribution. Missing measurements are
omitted; confidence intervals are shown only when both bounds are present.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


FIGURES = {
    "01": ("main", "main_imitation_comparison", "bars", "Matched-budget imitation comparison"),
    "02": ("main", "paired_performance_differences", "forest", "Paired performance differences"),
    "03": ("main", "predictive_planning_ablation", "bars", "LeWAM Best-of-K performance"),
    "04": ("main", "manipulation_accuracy", "bars", "Manipulation accuracy"),
    "05": ("main", "generalization_across_banks", "lines", "Generalization across evaluation banks"),
    "06": ("main", "curriculum_representation_ablation", "bars", "Progressive masking ablation"),
    "07": ("supplementary", "encoder_vs_planner", "bars", "Encoder versus planner"),
    "08": ("supplementary", "flow_matching_dagger_ablation", "lines", "Action architecture and expert supervision"),
    "09": ("supplementary", "contact_initialization", "bars", "Initial tactile contact"),
    "10": ("supplementary", "action_budget_ablation", "lines", "Additional action budget"),
    "11": ("supplementary", "curriculum_training_curves", "lines", "Curriculum schedule and validation learning"),
    "12": ("supplementary", "teacher_modality_ablation", "bars", "Teacher modality ablation"),
    "13": ("supplementary", "inference_cost", "scatter", "Performance versus inference cost"),
    "14": ("supplementary", "training_compute", "bars", "Training compute"),
    "15": ("supplementary", "evaluation_bank_distributions", "distribution", "Evaluation bank distributions"),
    "17": ("supplementary", "updated_matched_budget", "bars", "26k downstream optimizer updates"),
    "16": ("supplementary", "analytical_pusher_cost", "bars", "Analytical pusher-cost diagnostic"),
}

COLORS = {
    "curriculum": "#168C83", "lewam": "#168C83", "fast-lewm": "#45A69E",
    "bc": "#2878B5", "standard bc": "#2878B5", "dagger": "#8053A6",
    "teacher": "#777777", "visual": "#9A9A9A", "abrupt": "#D88728",
    "flow": "#D88728", "random": "#555555",
}
SAFE_CYCLE = ("#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#444444")
FIELDS = ("figure_id", "panel", "kind", "series", "category", "x", "y", "lower", "upper", "n", "source")


def color(label: str, index: int) -> str:
    low = label.lower()
    for key, shade in {"lewam direct": "#68AA9A", "lewam best-of-k": "#168C83",
                       "lewam gradient": "#005A54", "standard bc 12k": "#79AAD0",
                       "dagger": "#8053A6", "bc-flow": "#4A84B2"}.items():
        if key in low:
            return shade
    return next((v for k, v in COLORS.items() if k in low), SAFE_CYCLE[index % len(SAFE_CYCLE)])


def num(row, key):
    value = row.get(key, "")
    if value in (None, "", "NA", "nan"):
        return None
    try:
        out = float(value)
        return out if math.isfinite(out) else None
    except (TypeError, ValueError):
        return None


def read_rows(path: Path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = set(FIELDS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")
        return list(reader)


def style(ax):
    ax.set_facecolor("white")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#D9DEE5", linewidth=.55, alpha=.65)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=8, length=2)


def draw_panel(ax, rows, kind, sort_bars=True):
    style(ax)
    rows = [r for r in rows if num(r, "y") is not None or kind == "distribution"]
    if not rows:
        ax.text(.5, .5, "No verified source rows", transform=ax.transAxes,
                ha="center", va="center", color="#666", fontsize=9)
        return
    series = list(dict.fromkeys(r["series"] for r in rows))
    if kind in ("bars", "lines", "points"):
        cats = list(dict.fromkeys(r["category"] for r in rows if r["category"]))
        if kind == "bars":
            # Rank each category by its first available series; lower costs are better.
            if sort_bars:
                panel = rows[0].get("panel", "").lower()
                lower_better = any(term in panel for term in ("latency", "inference", "gpu", "compute", "cost", "error")) and not any(term in panel for term in ("success", "official"))
                def category_value(category):
                    vals = [num(r, "y") for r in rows if r["category"] == category and num(r, "y") is not None]
                    return vals[0] if vals else float("inf") if lower_better else -float("inf")
                cats.sort(key=category_value, reverse=not lower_better)
            unique = all(r["series"] == r["category"] for r in rows)
            width = .68 if unique else .8 / max(1, len(series))
            for si, name in enumerate(series):
                vals = {r["category"]: r for r in rows if r["series"] == name}
                pos = np.arange(len(cats)) + (0 if unique else (si - (len(series)-1)/2) * width)
                yy = [num(vals[c], "y") if c in vals else np.nan for c in cats]
                bars = ax.bar(pos, yy, width, color=color(name, si), label=name, edgecolor="white", linewidth=.4)
                panel = rows[0].get("panel", "").lower()
                if "%" in panel or "success" in panel or "official" in panel or "object-only" in panel:
                    ax.bar_label(bars, labels=[f"{v:g}%" if np.isfinite(v) else "" for v in yy], padding=2, fontsize=6)
                for j, c in enumerate(cats):
                    r = vals.get(c)
                    lo, hi = (num(r, "lower"), num(r, "upper")) if r else (None, None)
                    if lo is not None and hi is not None:
                        ax.errorbar(pos[j], yy[j], yerr=[[yy[j]-lo], [hi-yy[j]]], fmt="none", ecolor="#333", capsize=2, lw=.8)
            ax.set_xticks(np.arange(len(cats)), cats, rotation=25, ha="right")
        else:
            for si, name in enumerate(series):
                subset = [r for r in rows if r["series"] == name and num(r, "x") is not None]
                subset.sort(key=lambda r: num(r, "x"))
                xs, ys = [num(r, "x") for r in subset], [num(r, "y") for r in subset]
                ax.plot(xs, ys, marker="o", ms=3.5, lw=0 if kind == "points" else 1.4, color=color(name, si), label=name)
            if any("action" in (r.get("category", "").lower()) for r in rows):
                ax.axvline(50, color="#555", ls="--", lw=1)
    elif kind == "forest":
        rows.sort(key=lambda r: num(r, "y") if num(r, "y") is not None else 0)
        for i, r in enumerate(rows):
            y, lo, hi = num(r, "y"), num(r, "lower"), num(r, "upper")
            if y is None: continue
            c = "#168C83" if lo is not None and (lo > 0 or hi < 0) else "#777777"
            if lo is not None and hi is not None:
                ax.plot([lo, hi], [i, i], color=c, lw=1.8)
                ax.plot([lo, hi], [i, i], "|", color=c, ms=7)
            ax.scatter(y, i, color=c, s=24, zorder=3)
        ax.set_yticks(range(len(rows)), [r["category"] or r["series"] for r in rows])
        ax.axvline(0, color="#333", lw=1, ls="--")
    elif kind in ("scatter", "map"):
        for si, name in enumerate(series):
            subset = [r for r in rows if r["series"] == name and num(r, "x") is not None]
            ax.scatter([num(r,"x") for r in subset], [num(r,"y") for r in subset],
                       s=34, color=color(name, si), label=name)
            for r in subset:
                if r["category"]:
                    ax.annotate(r["category"], (num(r,"x"), num(r,"y")), xytext=(4,4), textcoords="offset points", fontsize=7)
        if kind == "scatter":
            ax.set_xscale("log")
            frontier = []
            for point in sorted(rows, key=lambda row: (num(row,"x"), -num(row,"y"))):
                xy = num(point,"x"), num(point,"y")
                if not frontier or xy[1] > frontier[-1][1]:
                    frontier.append(xy)
            ax.plot(*zip(*frontier), "--", color="#777", lw=.9, zorder=0)
    elif kind == "schematic":
        ax.set_axis_off()
        for i, row in enumerate(rows):
            y = .94 - .31*i
            ax.text(.03,y,row["series"],fontweight="bold",transform=ax.transAxes,va="top")
            ax.text(.03,y-.072,row["category"],transform=ax.transAxes,va="top",fontsize=9)
        return
    elif kind == "box":
        values = [[num(r,"y") for r in rows if r["series"] == name] for name in series]
        boxes = ax.boxplot(values, showmeans=True, patch_artist=True, widths=.65)
        for i, box in enumerate(boxes["boxes"]):
            box.set_facecolor(color(series[i],i))
            box.set_alpha(.65)
        ax.set_xticks(range(1,len(series)+1), series, rotation=28, ha="right")
    elif kind == "distribution":
        for si, name in enumerate(series):
            values = [num(r, "y") for r in rows if r["series"] == name]
            values = [v for v in values if v is not None]
            if values:
                ax.hist(values, bins="auto", alpha=.45, color=color(name, si), label=name)
    if kind == "forest": ax.set_xlabel("Difference (percentage points)")
    elif kind == "scatter": ax.set_ylabel("Official success (%)")
    elif kind == "map": ax.set(xlabel="Goal x (px)", ylabel="Goal y (px)", aspect="equal")
    elif kind == "distribution": ax.set_xlabel("Observed value"); ax.set_ylabel("Episodes")
    if (len(series) > 1 and kind not in ("box", "scatter") and not (kind == "bars" and unique)) or kind == "distribution":
        ax.legend(frameon=False, fontsize=7, loc="best")


def generate(data_path: Path, out: Path):
    rows = read_rows(data_path)
    # Show Best-of-K only when comparing LeWAM inference modes.
    import re
    rows = [r for r in rows if not re.search(r'lewam\s+(?:direct|gradient)', (r['series']+' '+r['category']).lower())
            and not (r['figure_id']=='05' and 'gain over direct' in r['panel'].lower())]
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for fid, (folder, stem, kind, title) in FIGURES.items():
        selected = [r for r in rows if r["figure_id"].zfill(2) == fid]
        if not selected:
            manifest.append(f"Figure {fid}: skipped; no verified rows in {data_path.name}.")
            continue
        panels = list(dict.fromkeys(r["panel"] or "A" for r in selected))
        cols = 2 if len(panels) > 1 and fid != "11" else 1
        nrows = math.ceil(len(panels) / cols)
        fig, axes = plt.subplots(nrows, cols, figsize=(6.7*cols, 3.8*nrows), squeeze=False,
                                 layout="constrained", facecolor="white")
        for i, panel in enumerate(panels):
            subset = [r for r in selected if (r["panel"] or "A") == panel]
            pkind = next((r["kind"] for r in subset if r["kind"]), kind)
            ax = axes.flat[i]
            draw_panel(ax, subset, pkind, sort_bars=(fid != "06"))
            ax.set_title(f"{chr(65+i)}  {panel}" if len(panels)>1 else panel,
                         loc="left", fontweight="bold", fontsize=10)
            if "(%)" in panel and pkind not in ("points",):
                ax.set_ylim(0, 20 if fid == "10" else (110 if pkind == "bars" else 100))
            if fid == "05" and i == 2:
                ax.axhline(0,color="#555",lw=.8)
            if fid == "11":
                for boundary in (1800,3600,5400,7200,9000):
                    ax.axvline(boundary,color="#aaa",lw=.6,ls=":")
                ax.axvspan(9000,12000,color="#168C83",alpha=.09)
                ax.set_xlim(0,12000)
            if fid in ("08","10") and pkind == "lines":
                ax.set_xlabel("Optimizer updates" if fid == "08" else "Executed actions")
            if pkind == "points":
                ax.set(xlabel="Additional online expert queries",ylim=(0,100))
            if fid == "13":
                ax.set(xlabel="Mean invocation latency (ms)" if i == 0 else "Mean inference per episode (s)",ylim=(0,70))
            if fid == "07":
                ax.axhline((28,59)[i],color="#2878B5",ls="--",lw=1)
            if fid == "03" and pkind == "bars":
                for y in ((48,39) if i == 0 else (39.0625,29.6875)):
                    ax.axhline(y,color="#666",ls="--",lw=.7)
        for ax in list(axes.flat)[len(panels):]: ax.remove()
        fig.suptitle(title, fontsize=12)
        dest = out / folder
        dest.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "svg", "png"):
            fig.savefig(dest / f"{stem}.{ext}", dpi=300 if ext == "png" else None,
                        facecolor="white", bbox_inches="tight")
        plt.close(fig)
        sources = sorted({r["source"] for r in selected if r["source"]})
        manifest.append(f"Figure {fid}: rendered from {len(selected)} rows; sources: {', '.join(sources) if sources else 'unspecified'}.")
    (out / "GENERATION_MANIFEST.md").write_text("\n".join(manifest) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "figure_data.csv")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    generate(args.data, args.output)


if __name__ == "__main__":
    main()
