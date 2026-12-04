"""Batch-free check: Sacramento vs Santiago within the one flowcell that holds both (H75CGCCXY).

In the 64-swab benchmark, flowcell is nearly confounded with city (Berlin is on one flowcell,
New York's three flowcells hold no other city). On H75CGCCXY, 16 Sacramento and 11 Santiago swabs
were sequenced together, so separating them cannot rest on sequencing batch.

Same protocol as the main analyses: the paper's location folds restricted to these 27 swabs,
binary kernel L2 logistic regression, C chosen by inner location-fold CV on the training swabs.
Kernels are re-used per outer fold: step-3 kernels from large_k_baselines/kernels.npz, and the
pooled k = 31 graph kernels rebuilt from pooled_dbg's cached per-fold counts. Both were built
with that outer fold's training swabs only (all cities), never with held-out swabs.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from large_k_baselines import fit_klr, paired_contrast, predict_klr, save_csv, select_C

FLOWCELL, CITIES = "H75CGCCXY", ("Sacramento", "Santiago")
STEP3 = ("counts_6", "counts_12", "presence_12", "cosine_21", "jaccard_21")
POOLED = ("kmer31", "unitig", "random_groups", "sgc_r1", "sgc_perm_r1", "sgc_r4", "sgc_perm_r4",
          "component", "component_rand")
CONTRASTS = {
    "unitig vs random_groups": ("unitig", "random_groups"),
    "unitig vs kmer31": ("unitig", "kmer31"),
    "sgc_r1 vs sgc_perm_r1": ("sgc_r1", "sgc_perm_r1"),
    "sgc_r4 vs sgc_perm_r4": ("sgc_r4", "sgc_perm_r4"),
    "component vs component_rand": ("component", "component_rand"),
    "presence_12 vs counts_12": ("presence_12", "counts_12"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--step3", type=Path, required=True, help="large_k_baselines output folder")
    ap.add_argument("--pooled", type=Path, help="pooled_dbg output folder (with fold*_counts.npz)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader((args.data / "cohort.csv").open(newline="")))
    sub = np.array([i for i, r in enumerate(rows) if r["flowcell"] == FLOWCELL and r["city"] in CITIES])
    srows = [rows[i] for i in sub]
    labels = np.array([CITIES.index(r["city"]) for r in srows])
    folds = np.array([int(r["fold"]) for r in srows])
    print(f"{len(sub)} swabs: " + ", ".join(f"{c} {int((labels == k).sum())}" for k, c in enumerate(CITIES)), flush=True)

    step3 = np.load(args.step3 / "kernels.npz")
    pooled = {}
    if args.pooled:
        from pooled_dbg import count_fold, fold_kernels
        for f in range(5):
            if (args.pooled / f"fold{f}_counts.npz").exists():
                kern, _ = fold_kernels(count_fold(f, rows, args.data, args.pooled, args.pooled / "tmp"), rows)
                pooled.update({f"{n}__fold{f}": kern[n] for n in POOLED})
                print(f"pooled kernels for fold {f} ready", flush=True)

    predictions, choices = [], []
    names = [n for n in STEP3] + [n for n in POOLED if all(f"{n}__fold{f}" in pooled for f in range(5))]
    for name in names:
        for f in range(5):
            K = (step3 if name in STEP3 else pooled)[f"{name}__fold{f}"][np.ix_(sub, sub)]
            train, held = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
            C, _ = select_C(K, labels, folds, train, 2)
            prob = predict_klr(K[np.ix_(held, train)], fit_klr(K[np.ix_(train, train)], labels[train], C, 2))
            choices.append({"model": name, "fold": f, "C": C})
            for j, i in enumerate(held):
                predictions.append({"model": name, "fold": f, "run_id": srows[i]["run_id"], "city": srows[i]["city"],
                                    "site": srows[i]["site"], "p_Santiago": float(prob[j, 1])})
    metrics, correct = [], {}
    for name in names:
        recs = [p for p in predictions if p["model"] == name]
        y = np.array([CITIES.index(p["city"]) for p in recs])
        p1 = np.clip(np.array([p["p_Santiago"] for p in recs]), 1e-15, 1 - 1e-15)
        ok = (p1 > 0.5).astype(int) == y
        correct[name] = {p["run_id"]: int(o) for p, o in zip(recs, ok)}
        metrics.append({"model": name, "correct": int(ok.sum()), "n": len(recs),
                        "balanced_accuracy": float(np.mean([ok[y == k].mean() for k in (0, 1)])),
                        "log_loss": float(-np.mean(y * np.log(p1) + (1 - y) * np.log(1 - p1))),
                        **{f"correct_{c}": int(ok[y == k].sum()) for k, c in enumerate(CITIES)}})
    contrasts = {label: {"a": a, "b": b, **paired_contrast(srows, correct[a], correct[b])}
                 for label, (a, b) in CONTRASTS.items() if a in correct and b in correct}
    save_csv(args.out / "predictions.csv", predictions)
    save_csv(args.out / "metrics.csv", metrics)
    save_csv(args.out / "choices.csv", choices)
    (args.out / "summary.json").write_text(json.dumps({"flowcell": FLOWCELL, "n": int(len(sub)),
                                                       "contrasts": contrasts}, indent=2) + "\n")
    for r in metrics:
        print(f"{r['model']:16s} {r['correct']:2d}/{r['n']}  bal-acc {r['balanced_accuracy']:.2f}  "
              f"log-loss {r['log_loss']:.3f}", flush=True)
    for label, v in contrasts.items():
        print(f"{label}: {100 * v['diff']:+.1f} pp [{100 * v['ci_low']:+.1f}, {100 * v['ci_high']:+.1f}]", flush=True)


if __name__ == "__main__":
    main()
