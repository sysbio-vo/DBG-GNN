#!/usr/bin/env python3
"""Plot held-out performance and recorded training losses for the four-city benchmark."""
import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

PRIMARY = "gcn_k4_s2"
BASELINE = "counts_5mer"
ORDER = ["counts_4mer", BASELINE, "counts_6mer", "gcn_unit_k4_s2"] + [
    f"{architecture}_k{k}_s{s}" for architecture in ("gcn", "gat") for k in (4, 5) for s in (1, 2)
]
LABELS = {"gcn_unit_k4_s2": "GCN 4 / 2, unit weights"}
for k in (4, 5, 6):
    LABELS[f"counts_{k}mer"] = f"Logistic regression, {k}-mers"
for arch in ("gcn", "gat"):
    for k in (4, 5):
        for s in (1, 2):
            LABELS[f"{arch}_k{k}_s{s}"] = f"{arch.upper()} {k} / {s}"

def read_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))

def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        out = csv.DictWriter(handle, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)

def save(fig, destination, name, rows):
    fig.savefig(destination / f"{name}.tif", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    write_rows(destination / f"{name}.csv", rows)

def create_figures(result_dir, destination):
    predictions = read_rows(result_dir / "predictions.csv")
    indexed = defaultdict(dict)
    for row in predictions:
        swab, model = row["run_id"], row["model"]
        if swab in indexed[model]:
            raise ValueError(f"Duplicate held-out prediction for {model}, {swab}")
        indexed[model][swab] = row
    if set(indexed) != set(ORDER):
        raise ValueError("Missing or unexpected configurations; need the completed benchmark")
    reference = indexed[PRIMARY]
    swabs = set(reference)
    city_sizes = Counter(r["city"] for r in reference.values())
    if len(city_sizes) != 4 or set(city_sizes.values()) != {16}:
        raise ValueError(f"Expected four cities with 16 held-out swabs each, found {city_sizes}")
    for model, rows in indexed.items():
        if set(rows) != swabs or any(tuple(r[c] for c in ("city", "fold", "site")) !=
                tuple(reference[s][c] for c in ("city", "fold", "site")) for s, r in rows.items()):
            raise ValueError(f"Unpaired predictions for {model}")
        if any(r["predicted"] not in city_sizes for r in rows.values()):
            raise ValueError(f"Unexpected class prediction in {model}")

    destination.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "savefig.facecolor": "white"})
    cities = sorted(city_sizes)
    cells = defaultdict(Counter)
    for run, graph_row in reference.items():
        city = graph_row["city"]
        graph_correct = graph_row["predicted"] == city
        counts_correct = indexed[BASELINE][run]["predicted"] == city
        cells[city][graph_correct, counts_correct] += 1
    outcomes = [("both_correct", (True, True), "Both correct", "#426c6d"),
        ("gcn_only", (True, False), "GCN only", "#2d5790"),
        ("counts_only", (False, True), "5-mer counts only", "#b77133"),
        ("both_incorrect", (False, False), "Both incorrect", "#e2e3e0")]
    fig, ax = plt.subplots(figsize=(6.45, 2.63))
    fig.subplots_adjust(left=.19, right=.97, top=.97, bottom=.33)
    figdata = []
    for y, city in enumerate(cities):
        row, left = {"city": city}, 0
        for key, status, label, colour in outcomes:
            value = cells[city][status]
            row[key] = value
            ax.barh(y, value, left=left, height=.69, color=colour, label=label if y == 0 else None)
            if value:
                ax.text(left + value/2, y, str(value), ha="center", va="center", fontsize=8,
                        color="#222222" if key == "both_incorrect" else "white")
            left += value
        figdata.append(row)
    ax.set_yticks(range(4), cities)
    ax.invert_yaxis()
    ax.set_xlim(0, 16)
    ax.xaxis.set_major_locator(MultipleLocator(4))
    ax.set_xlabel("Held-out swabs")
    ax.legend(loc="upper center", bbox_to_anchor=(.46, -.37), ncol=4, frameon=False,
              fontsize=7.8, handlelength=.9, columnspacing=1)
    save(fig, destination, "Fig-1-paired-city-predictions", figdata)

    fig, ax = plt.subplots(figsize=(6.45, 3.78))
    fig.subplots_adjust(left=.39, right=.94, top=.98, bottom=.16)
    figdata = []
    for y, key in enumerate(ORDER):
        rows = list(indexed[key].values())
        correct = sum(r["predicted"] == r["city"] for r in rows)
        p = 100 * correct / len(rows)
        figdata.append(dict(model=key, correct=correct, n=len(rows), accuracy=correct/len(rows)))
        ax.scatter(p, y, s=36 if key in (PRIMARY, BASELINE) else 23, zorder=3,
                   marker="s" if key.startswith("counts") else "o",
                   color="#b77133" if key.startswith("counts") else "#2d5790")
        ax.annotate(f"{correct}/{len(rows)}", (p, y), xytext=(-5 if p > 85 else 5, 0),
                    textcoords="offset points", va="center", ha="right" if p > 85 else "left", fontsize=7.4)
    ax.axvline(25, color="0.48", linewidth=.9, ls="--", zorder=0)
    ax.axhline(3.5, color="#cfcfcf", lw=.7)
    ax.axhline(7.5, color="#cfcfcf", lw=.7)
    ax.set_xlim(0, 101)
    ax.set_yticks(range(len(ORDER)), [LABELS[m] for m in ORDER])
    ax.invert_yaxis()
    ax.set_xlabel("Correct city predictions (%)")
    ax.xaxis.set_major_locator(MultipleLocator(25))
    ax.grid(axis="x", color="#dddddd", linewidth=.5, zorder=0)
    save(fig, destination, "Fig-2-model-accuracy", figdata)

    epochs = [r for r in read_rows(result_dir / "epochs.csv") if r["model"] == PRIMARY]
    folds = sorted({r["fold"] for r in epochs}, key=int)
    if len(folds) != 5:
        raise ValueError(f"Expected loss traces from five folds, found {folds}")
    fig, ax = plt.subplots(figsize=(6.45, 3.0))
    fig.subplots_adjust(left=.13, right=.97, top=.96, bottom=.20)
    for fold, style, colour in zip(folds, ["-", "--", "-.", ":", "-"], ["#244e75", "#ba6426", "#216f65", "#34363c", "#824b77"]):
        trace = sorted((r for r in epochs if r["fold"] == fold), key=lambda r: int(r["epoch"]))
        epoch = [int(r["epoch"]) for r in trace]
        loss = [float(r["train_loss"]) for r in trace]
        if len(epoch) != 500 or len(set(epoch)) != 500 or any(not math.isfinite(v) or v < 0 for v in loss):
            raise ValueError(f"Invalid or incomplete primary training trace in fold {fold}")
        ax.plot(epoch, loss, style, color=colour, alpha=.9, label=f"Fold {fold}", lw=1.1)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training cross-entropy")
    ax.legend(ncol=5, frameon=False, fontsize=7.3)
    ax.grid(axis="y", color="#dddddd", linewidth=.5)
    save(fig, destination, "Fig-S1-primary-training-loss", epochs)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("figures", type=Path)
    args = parser.parse_args()
    create_figures(args.results, args.figures)
