"""Depth curve: does k = 11 de Bruijn topology become informative with more reads?

For each swab the 100k retained pairs are put in a fixed random order (seed 2020 + swab index);
depth d uses the first d pairs. At each depth:
  * topology agreement: the k = 11 graph's edge set (= set of 12-mers present) is compared, as
    Jaccard index, between two disjoint halves of the same swab (d/2 pairs each), and between
    half-swabs of different swabs from the same city and from different cities. If topology carried
    city signal beyond sampling noise, same-city overlap should rise above different-city overlap
    and approach the same-swab overlap as depth grows.
  * classification on the paper's location folds (kernel L2 logistic regression, C by inner CV):
    counts_6, counts_12 (k = 11 edge weights) and presence_12 (k = 11 topology).
"""
import argparse
import csv
import gzip
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from large_k_baselines import (ENC, codes, fit_klr, normalise, paired_contrast, predict_klr, save_csv,
                               select_C, standardized_kernel)

SEED, DEPTHS = 2020, (12_500, 25_000, 50_000, 100_000)


def read_pairs(r1, r2):
    out = []
    for path in (r1, r2):
        with gzip.open(path, "rb") as handle:
            out.append([line.rstrip(b"\r\n") for i, line in enumerate(handle) if i % 4 == 1])
    assert len(out[0]) == len(out[1])
    return out


def kmer_counts(pairs, idx, k):
    seqs = [pairs[0][i] for i in idx] + [pairs[1][i] for i in idx]
    return np.bincount(codes(ENC[np.frombuffer(b"N".join(seqs), dtype=np.uint8)], k).astype(np.int64),
                       minlength=4 ** k)


def jaccard(a, b):
    inter = int(np.bitwise_count(a & b).sum())
    return inter / (int(np.bitwise_count(a).sum()) + int(np.bitwise_count(b).sum()) - inter)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader((args.data / "cohort.csv").open(newline="")))
    cities = sorted({r["city"] for r in rows})
    labels = np.array([cities.index(r["city"]) for r in rows])
    folds = np.array([int(r["fold"]) for r in rows])
    n = len(rows)
    orders = [np.random.default_rng(SEED + i).permutation(100_000) for i in range(n)]
    agreement, metrics, predictions = [], [], []
    for depth in DEPTHS:
        t = time.monotonic()
        X12 = np.zeros((n, 4 ** 12), dtype=np.float32)
        X6 = np.zeros((n, 4 ** 6), dtype=np.float32)
        halfA, within = [], []
        for i, r in enumerate(rows):
            pairs = read_pairs(args.data / r["r1"], args.data / r["r2"])
            assert len(pairs[0]) == 100_000
            idx = orders[i][:depth]
            a = kmer_counts(pairs, idx[:depth // 2], 12)
            b = kmer_counts(pairs, idx[depth // 2:], 12)
            X12[i] = a + b
            X6[i] = kmer_counts(pairs, idx, 6)
            pa, pb = np.packbits(a > 0), np.packbits(b > 0)
            within.append(jaccard(pa, pb))
            halfA.append(pa)
        same, diff = [], []
        for i in range(n):
            for j in range(i + 1, n):
                (same if labels[i] == labels[j] else diff).append(jaccard(halfA[i], halfA[j]))
        rec = {"pairs_per_swab": depth, "distinct_12mers_median": float(np.median((X12 > 0).sum(1))),
               "fraction_of_all_12mers_median": float(np.median((X12 > 0).mean(1))),
               "jaccard_same_swab_median": float(np.median(within)),
               "jaccard_same_city_median": float(np.median(same)),
               "jaccard_diff_city_median": float(np.median(diff)),
               "jaccard_same_city_mean": float(np.mean(same)), "jaccard_diff_city_mean": float(np.mean(diff))}
        rec["city_gap"] = rec["jaccard_same_city_mean"] - rec["jaccard_diff_city_mean"]
        rec["noise_gap"] = float(np.mean(within)) - rec["jaccard_same_city_mean"]
        del halfA
        print(f"depth {depth}: agreement {rec} ({time.monotonic() - t:.0f}s)", flush=True)

        reps = {"counts_6": lambda tr: normalise(standardized_kernel(X6, "counts", tr), tr),
                "counts_12": lambda tr: normalise(standardized_kernel(X12, "counts", tr), tr),
                "presence_12": lambda tr: normalise(standardized_kernel(X12, "presence", tr), tr)}
        correct = {}
        for name, build in reps.items():
            ok = {}
            for fold in range(5):
                train, held = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
                K = build(train)
                C, _ = select_C(K, labels, folds, train, len(cities))
                prob = predict_klr(K[np.ix_(held, train)], fit_klr(K[np.ix_(train, train)], labels[train], C, len(cities)))
                for j, i in enumerate(held):
                    ok[rows[i]["run_id"]] = int(prob[j].argmax() == labels[i])
                    predictions.append({"pairs_per_swab": depth, "model": name, "fold": fold, "C": C,
                                        "run_id": rows[i]["run_id"], "city": rows[i]["city"],
                                        **{f"p_{c}": float(p) for c, p in zip(cities, prob[j])}})
            correct[name] = ok
            metrics.append({"pairs_per_swab": depth, "model": name, "correct": sum(ok.values()), "n": n})
            print(f"depth {depth} {name}: {sum(ok.values())}/64", flush=True)
        c = paired_contrast(rows, correct["presence_12"], correct["counts_12"])
        rec |= {"presence_vs_counts_12_pp": 100 * c["diff"], "ci_low_pp": 100 * c["ci_low"], "ci_high_pp": 100 * c["ci_high"]}
        agreement.append(rec)
        del X12
        save_csv(args.out / "agreement.csv", agreement)
        save_csv(args.out / "metrics.csv", metrics)
        save_csv(args.out / "predictions.csv", predictions)
    (args.out / "summary.json").write_text(json.dumps(
        {"depths": DEPTHS, "agreement": agreement, "metrics": metrics, "seed": SEED,
         "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}, indent=2) + "\n")


if __name__ == "__main__":
    main()
