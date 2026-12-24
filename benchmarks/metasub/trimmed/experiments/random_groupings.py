"""Unitigs against many random groupings of the same 31-mers.

pooled_dbg.py used one random grouping per fold. Here every 31-mer hit of every swab is located once per fold,
and then regrouped by 20 new random assignments with exactly the unitig sizes. Grouping "orig" repeats the
published assignment. Unitig and "orig" counts must equal the cached ones, or the run stops.
Classifier, tuning, folds and the within-flowcell test are those of pooled_dbg.py and within_flowcell.py.
"""
import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from kmer31_full import evaluate
from large_k_baselines import codes, read_bases, save_csv
from pooled_dbg import K, SEED, canonical, parse_unitigs, unitig_index
from review_stats import bootstrap, contrast, mcnemar, per_sample

N_GROUPINGS, BLOCK = 20, 1 << 18
FLOWCELL, PAIR = "H75CGCCXY", ("Sacramento", "Santiago")
_KMERS = None


def locate(paths):
    """Sorted unique canonical 31-mers of one swab -> (index in the graph, count), and all 31-mers read."""
    q = canonical(codes(read_bases(*paths), K), K)
    total = q.size
    q, c = np.unique(q, return_counts=True)
    pos = np.searchsorted(_KMERS, q)
    pos[pos == _KMERS.size] = 0
    hit = _KMERS[pos] == q
    return pos[hit].astype(np.uint32), c[hit].astype(np.int32), total


def group_counts(assign, hits, n):
    return np.stack([np.bincount(assign[u], weights=c, minlength=n).astype(np.int32) for u, c, _ in hits])


def kernel(N, nk, depth):
    """Cosine kernel of log1p mean coverage per group (pooled_dbg.cosine_log)."""
    G = np.zeros((len(N), len(N)))
    for a in range(0, N.shape[1], BLOCK):
        L = np.log1p((N[:, a:a + BLOCK].astype(np.float32) / nk[a:a + BLOCK] * depth).astype(np.float64))
        G += L @ L.T
    d = np.sqrt(np.diag(G))
    return G / np.outer(d, d)


def fold_kernels(fold, rows, data, pooled, out, workers):
    global _KMERS
    names = ["unitig", "orig"] + [f"g{g:02d}" for g in range(N_GROUPINGS)]
    cache = out / f"kernels_fold{fold}.npz"
    done = dict(np.load(cache)) if cache.exists() else {}
    if all(n in done for n in names):
        return done
    t = time.monotonic()
    seqs, lengths, _, _ = parse_unitigs(pooled / f"fold{fold}.fa.lz4")
    _KMERS, unit = unitig_index(seqs, lengths)
    del seqs
    print(f"fold {fold}: index of {_KMERS.size:,} 31-mers ({time.monotonic() - t:.0f}s)", flush=True)
    with mp.get_context("fork").Pool(workers) as pool:
        hits = pool.map(locate, [(data / r["r1"], data / r["r2"]) for r in rows], chunksize=1)
    _KMERS = None
    print(f"fold {fold}: located all swabs ({time.monotonic() - t:.0f}s)", flush=True)
    totals = np.array([h[2] for h in hits])
    depth = (totals.mean() / totals).astype(np.float32)[:, None]
    nk = (lengths - K + 1).astype(np.float32)
    for name in names:
        if name in done:
            continue
        if name == "unitig":
            assign = unit
        elif name == "orig":
            assign = np.random.default_rng(SEED + fold).permutation(unit)
        else:
            assign = np.random.default_rng([SEED, fold, int(name[1:])]).permutation(unit)
        N = group_counts(assign, hits, nk.size)
        if name in ("unitig", "orig"):
            with np.load(pooled / f"fold{fold}_counts.npz") as z:
                assert np.array_equal(z["totals"], totals), "31-mer totals differ from the published run"
                assert np.array_equal(z["N" if name == "unitig" else "R"], N), f"{name}: counts differ"
            print(f"fold {fold}: {name} counts identical to the published run", flush=True)
        done[name] = kernel(N, nk, depth)
        tmp = cache.with_suffix(".tmp.npz")
        np.savez(tmp, **done)
        tmp.replace(cache)
    print(f"fold {fold}: {len(names)} kernels ({time.monotonic() - t:.0f}s)", flush=True)
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--pooled", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader((args.data / "cohort.csv").open(newline="")))
    per_fold = [fold_kernels(f, rows, args.data, args.pooled, args.out, args.workers) for f in range(5)]
    sub = np.array([i for i, r in enumerate(rows) if r["flowcell"] == FLOWCELL and r["city"] in PAIR])
    result, table = {}, []
    for task, idx, cities in (("benchmark", np.arange(len(rows)), sorted({r["city"] for r in rows})),
                              ("within_flowcell", sub, PAIR)):
        srows = [rows[i] for i in idx]
        labels = np.array([list(cities).index(r["city"]) for r in srows])
        folds = np.array([int(r["fold"]) for r in srows])
        prob = {}
        for name in per_fold[0]:
            prob[name], _ = evaluate(rows, idx, labels, folds, [k[name] for k in per_fold], len(cities))
            ok, ll = per_sample(srows, prob[name], cities)
            table.append({"task": task, "model": name, "correct": int(ok.sum()), "n": len(srows),
                          "log_loss": float(ll.mean())})
        random = [n for n in prob if n.startswith("g")]
        ok_u, ll_u = per_sample(srows, prob["unitig"], cities)
        scored = {n: per_sample(srows, prob[n], cities) for n in random}
        right = np.array([scored[n][0].sum() for n in random])
        loss = np.array([scored[n][1].mean() for n in random])
        result[task] = {
            "unitig": {"correct": int(ok_u.sum()), "log_loss": float(ll_u.mean())},
            "random": {"n_groupings": len(random), "correct": right.tolist(), "log_loss": loss.tolist()},
            "log_loss_unitig_minus_mean_random": bootstrap(srows, ll_u - np.mean([scored[n][1] for n in random], 0)),
            "accuracy_unitig_minus_mean_random": bootstrap(srows, ok_u - np.mean([scored[n][0] for n in random], 0)),
            "groupings_with_accuracy_at_least_unitig": int((right >= ok_u.sum()).sum()),
            "groupings_with_log_loss_at_most_unitig": int((loss <= ll_u.mean()).sum()),
            "mcnemar_p_per_grouping": [mcnemar(ok_u, scored[n][0])["p_exact"] for n in random],
            "unitig_vs_published_grouping": contrast(srows, prob["unitig"], prob["orig"], cities)}
        save_csv(args.out / f"predictions_{task}.csv",
                 [{"model": n, "run_id": r, **{f"p_{c}": float(v) for c, v in zip(cities, p)}}
                  for n in prob for r, p in prob[n].items()])
    save_csv(args.out / "metrics.csv", table)
    result["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
