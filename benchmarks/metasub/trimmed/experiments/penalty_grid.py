"""Penalty-grid boundary check.

Several tuned kernel logistic-regression models chose C = 1e5, the largest value of
large_k_baselines.C_GRID. Here the same out-of-fold evaluation is repeated with the grid widened
by three decades (1e-2 ... 1e8) on the saved kernels: step-3 baselines (large_k_baselines/kernels.npz),
the full 31-mer kernel (pooled_dbg/fold*_kmer31_full_kernel.npy) and the shared-graph kernels
(rebuilt from pooled_dbg count caches). Evaluated on the 64-swab benchmark and within flowcell
H75CGCCXY, reporting accuracy, log-loss and the chosen C under both grids.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

import large_k_baselines as lkb
from kmer31_full import FLOWCELL, PAIR, evaluate, scores

OLD = (1e-2, 1e-1, 1, 10, 100, 1e3, 1e4, 1e5)
WIDE = OLD + (1e6, 1e7, 1e8)
STEP3 = ("counts_4", "counts_5", "counts_6", "counts_8", "counts_10", "counts_12", "presence_10",
         "presence_12", "counts_12+presence_12", "jaccard_21", "cosine_21")
POOLED = ("unitig", "random_groups", "kmer31", "sgc_r1", "sgc_perm_r1", "component", "component_rand")


def pooled_kernels(rows, data, pooled):
    cache = pooled / "penalty_grid_kernels.npz"
    if cache.exists():
        z = np.load(cache)
        return {name: [z[f"{name}__fold{f}"] for f in range(5)] for name in POOLED}
    from pooled_dbg import count_fold, fold_kernels
    out = {name: [] for name in POOLED}
    for f in range(5):
        kern, _ = fold_kernels(count_fold(f, rows, data, pooled, pooled / "tmp"), rows)
        for name in POOLED:
            out[name].append(kern[name])
        print(f"pooled kernels fold {f} ready", flush=True)
    np.savez_compressed(cache, **{f"{n}__fold{f}": out[n][f] for n in POOLED for f in range(5)})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--step3", type=Path, required=True, help="large_k_baselines output folder")
    ap.add_argument("--pooled", type=Path, required=True, help="pooled_dbg output folder")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader((args.data / "cohort.csv").open(newline="")))
    cities = sorted({r["city"] for r in rows})
    labels = np.array([cities.index(r["city"]) for r in rows])
    folds = np.array([int(r["fold"]) for r in rows])
    truth = {r["run_id"]: labels[i] for i, r in enumerate(rows)}
    sub = np.array([i for i, r in enumerate(rows) if r["flowcell"] == FLOWCELL and r["city"] in PAIR])
    slabels = np.array([PAIR.index(rows[i]["city"]) for i in sub])
    sfolds = folds[sub]
    struth = {rows[i]["run_id"]: slabels[j] for j, i in enumerate(sub)}

    z = np.load(args.step3 / "kernels.npz")
    kernels = {name: [z[f"{name}__fold{f}"] for f in range(5)] for name in STEP3}
    kernels["kmer31_full"] = [np.load(args.pooled / f"fold{f}_kmer31_full_kernel.npy") for f in range(5)]
    kernels |= {f"pooled_{n}": v for n, v in pooled_kernels(rows, args.data, args.pooled).items()}

    records, preds = [], []
    for name, ks in kernels.items():
        rec = {"model": name}
        for grid_name, grid in (("old", OLD), ("wide", WIDE)):
            lkb.C_GRID = grid
            for task, idx, lab, fo, tr, m in (("benchmark", np.arange(len(rows)), labels, folds, truth, len(cities)),
                                              ("flowcell", sub, slabels, sfolds, struth, 2)):
                prob, chosen = evaluate(rows, idx, lab, fo, ks, m)
                _, n_ok, ll = scores(prob, tr)
                rec |= {f"{task}_{grid_name}_correct": n_ok, f"{task}_{grid_name}_logloss": round(ll, 4),
                        f"{task}_{grid_name}_C": "|".join(f"{c:g}" for c in chosen)}
                if grid_name == "wide":
                    for rid, p in prob.items():
                        preds.append({"model": name, "task": task, "run_id": rid,
                                      **{f"p_{c}": float(v) for c, v in zip(cities if m > 2 else PAIR, p)}})
        records.append(rec)
        print(f"{name:24s} bench {rec['benchmark_old_correct']}->{rec['benchmark_wide_correct']} "
              f"ll {rec['benchmark_old_logloss']}->{rec['benchmark_wide_logloss']} C {rec['benchmark_wide_C']} | "
              f"flowcell {rec['flowcell_old_correct']}->{rec['flowcell_wide_correct']} "
              f"ll {rec['flowcell_old_logloss']}->{rec['flowcell_wide_logloss']} C {rec['flowcell_wide_C']}", flush=True)
        lkb.save_csv(args.out / "metrics.csv", records)
    lkb.save_csv(args.out / "predictions_wide.csv", preds)
    (args.out / "summary.json").write_text(json.dumps(
        {"old_grid": OLD, "wide_grid": WIDE, "models": records,
         "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}, indent=2) + "\n")


if __name__ == "__main__":
    main()
