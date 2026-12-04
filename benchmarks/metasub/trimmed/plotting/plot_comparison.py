"""Supplementary figure: held-out accuracy per configuration, original vs adapter-trimmed reads.

Uses the model order, labels and colours of the manuscript's Fig. 2 (plot_benchmark.py).
Original preprocessing = open marker, adapter-first rerun = filled marker, joined by a line.
"""
import argparse
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # benchmarks/metasub/plot_benchmark.py
from plot_benchmark import LABELS, ORDER, PRIMARY, BASELINE  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rerun", type=Path, help="trimmed/output directory containing comparison/ and figures/")
    args = parser.parse_args()
    with (args.rerun / "comparison" / "metrics_comparison.csv").open(newline="") as handle:
        rows = {r["model"]: r for r in csv.DictReader(handle)}
    if set(rows) != set(ORDER):
        raise ValueError("comparison does not cover every configuration")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "savefig.facecolor": "white"})
    fig, ax = plt.subplots(figsize=(170 / 25.4, 3.9))
    fig.subplots_adjust(left=.39, right=.94, top=.90, bottom=.15)
    out = []
    for y, model in enumerate(ORDER):
        r = rows[model]
        old, new = 100 * float(r["old_accuracy"]), 100 * float(r["new_accuracy"])
        colour = "#b77133" if model.startswith("counts") else "#2d5790"
        marker = "s" if model.startswith("counts") else "o"
        size = 36 if model in (PRIMARY, BASELINE) else 25
        ax.plot([old, new], [y, y], color=colour, lw=1.4, alpha=.55, zorder=2)
        ax.scatter(old, y, s=size, marker=marker, facecolor="white", edgecolor=colour, linewidth=1.2, zorder=3)
        ax.scatter(new, y, s=size, marker=marker, color=colour, edgecolor="white", linewidth=.6, zorder=4)
        right = max(old, new)
        ax.annotate(f"{r['old_correct']} → {r['new_correct']}/64", (right, y), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=7.4, color="#333333")
        out.append({"model": model, "original_correct": r["old_correct"], "trimmed_correct": r["new_correct"],
                    "original_accuracy": r["old_accuracy"], "trimmed_accuracy": r["new_accuracy"]})
    ax.axvline(25, color="0.48", linewidth=.9, ls="--", zorder=0)
    ax.axhline(3.5, color="#cfcfcf", lw=.7)
    ax.axhline(7.5, color="#cfcfcf", lw=.7)
    ax.set_xlim(0, 101)
    ax.set_yticks(range(len(ORDER)), [LABELS[m] for m in ORDER])
    ax.invert_yaxis()
    ax.set_xlabel("Correct city predictions (%)")
    ax.xaxis.set_major_locator(MultipleLocator(25))
    ax.grid(axis="x", color="#dddddd", linewidth=.5, zorder=0)
    legend = [Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor="0.3", label="Original reads"),
              Line2D([], [], marker="o", ls="", color="0.3", label="Adapter-trimmed reads")]
    ax.legend(handles=legend, ncol=2, frameon=False, fontsize=7.6, loc="lower left", bbox_to_anchor=(0, 1.0))
    figures = args.rerun / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    name = "Fig-S2-accuracy-original-vs-trimmed"
    fig.savefig(figures / f"{name}.tif", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(figures / f"{name}.png", dpi=200)
    with (figures / f"{name}.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)


if __name__ == "__main__":
    main()
