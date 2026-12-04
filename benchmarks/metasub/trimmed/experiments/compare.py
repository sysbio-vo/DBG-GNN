"""Compare original and adapter-first rerun without changing the manuscript."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def save_csv(path, values):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)


def asymmetry(counts, k):
    lookup = []
    for i in range(4**k):
        value, reverse = i, 0
        for _ in range(k):
            reverse = 4 * reverse + (3 - value % 4)
            value //= 4
        lookup.append(reverse)
    p = counts / counts.sum()
    return float(np.abs(p - p[lookup]).sum() / 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("old-data", "old-results", "new-data", "new-results", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cohort = rows(args.old_data / "cohort.csv")
    rerun = rows(args.new_data / "cohort.csv")
    assert len(cohort) == len(rerun) == 64
    assert [(r["run_id"], r["city"], r["site"], r["fold"]) for r in cohort] == [
        (r["run_id"], r["city"], r["site"], r["fold"]) for r in rerun]
    quality = []
    for row in cohort:
        run = row["run_id"]
        log = json.loads((args.new_data / "logs" / f"{run}.json").read_text())
        old_graph, new_graph = (directory / "graphs" / f"{run}.npz" for directory in (args.old_data, args.new_data))
        with np.load(old_graph) as old, np.load(new_graph) as new:
            assert int(old["pairs"]) == int(new["pairs"]) == log["retained_pairs"] == 100_000
            for graph in (old, new):
                assert all(np.array_equal(graph[f"edges_{k}"], graph[f"counts_{k+1}"]) for k in (4, 5))
            quality.append({"run_id": run, "city": row["city"], "fold": row["fold"],
                            "candidate_pairs_screened": log["screened_pairs"],
                            "fastp_passing_pairs": sum(b["fastp_passing_pairs"] for b in log["batches"]),
                            "host_and_fastp_passing_pairs": log["passed_pairs"],
                            "retained_pairs": log["retained_pairs"],
                            "adapter_trimmed_reads": sum(b["adapter_trimmed_reads"] for b in log["batches"]),
                            "old_5mer_strand_asymmetry": asymmetry(old["counts_5"], 5),
                            "new_5mer_strand_asymmetry": asymmetry(new["counts_5"], 5)})
    save_csv(args.out / "quality_by_run.csv", quality)
    old_metrics = {r["model"]: r for r in rows(args.old_results / "metrics.csv")}
    new_metrics = {r["model"]: r for r in rows(args.new_results / "metrics.csv")}
    assert set(old_metrics) == set(new_metrics)
    metrics = []
    for model in old_metrics:
        old, new = old_metrics[model], new_metrics[model]
        assert int(old["n"]) == int(new["n"]) == 64
        metrics.append({"model": model, "old_correct": old["correct"], "new_correct": new["correct"],
                        "old_accuracy": old["accuracy"], "new_accuracy": new["accuracy"],
                        "old_macro_f1": old["macro_f1"], "new_macro_f1": new["macro_f1"]})
    save_csv(args.out / "metrics_comparison.csv", metrics)
    old_predictions = {(r["model"], r["run_id"]): r for r in rows(args.old_results / "predictions.csv")}
    new_predictions = {(r["model"], r["run_id"]): r for r in rows(args.new_results / "predictions.csv")}
    assert set(old_predictions) == set(new_predictions)
    summary = {"n_swabs": len(cohort), "retained_pairs_per_swab": 100_000,
               "candidate_pairs_screened": sum(int(r["candidate_pairs_screened"]) for r in quality),
               "fastp_passing_pairs": sum(int(r["fastp_passing_pairs"]) for r in quality),
               "host_and_fastp_passing_pairs": sum(int(r["host_and_fastp_passing_pairs"]) for r in quality),
               "median_old_5mer_asymmetry": float(np.median([r["old_5mer_strand_asymmetry"] for r in quality])),
               "median_new_5mer_asymmetry": float(np.median([r["new_5mer_strand_asymmetry"] for r in quality])),
               "old_primary": json.loads((args.old_results / "primary.json").read_text()),
               "new_primary": json.loads((args.new_results / "primary.json").read_text())}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
