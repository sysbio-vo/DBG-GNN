"""Full (unsubsampled) 31-mer baseline for the shared-graph experiment (pooled_dbg.py).

pooled_dbg's kmer31 used a 1/20 FracMinHash subsample of the graph's 31-mers, whereas unitig
coverage aggregates all of them. Here every solid 31-mer of the fold's training graph is a feature:
depth-normalised counts, log1p, cosine kernel, kernel L2 logistic regression with C by inner
location-fold CV (as in pooled_dbg.py). Evaluated on the 64-swab benchmark and within flowcell
H75CGCCXY (Sacramento vs Santiago, as in within_flowcell.py), with paired contrasts against
pooled_dbg's unitig, random_groups and subsampled kmer31 predictions.
"""
import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from large_k_baselines import codes, fit_klr, paired_contrast, predict_klr, read_bases, save_csv, select_C
from pooled_dbg import K, build_graph, canonical, parse_unitigs, unitig_index

FLOWCELL, PAIR = "H75CGCCXY", ("Sacramento", "Santiago")
BLOCK = 1 << 22
_KMERS = None


def _count(paths):
    q = canonical(codes(read_bases(*paths), K), K)
    pos = np.searchsorted(_KMERS, q)
    pos[pos == _KMERS.size] = 0
    hit = pos[_KMERS[pos] == q]
    u, c = np.unique(hit, return_counts=True)
    return u.astype(np.uint32), np.minimum(c, 65535).astype(np.uint16), int(q.size)


def fold_kernel(fold, rows, data, pooled, workers):
    cache = pooled / f"fold{fold}_kmer31_full_kernel.npy"
    if cache.exists():
        return np.load(cache)
    global _KMERS
    t = time.monotonic()
    fa = pooled / f"fold{fold}.fa.lz4"
    build_graph(pooled / f"train_fold{fold}.list", fa, pooled / "tmp")
    seqs, lengths, _, _ = parse_unitigs(fa)
    _KMERS, _ = unitig_index(seqs, lengths)
    del seqs
    n_kmers = _KMERS.size
    assert n_kmers < 2 ** 32
    with mp.get_context("fork").Pool(workers) as pool:
        res = pool.map(_count, [(data / r["r1"], data / r["r2"]) for r in rows], chunksize=1)
    _KMERS = None
    totals = np.array([r[2] for r in res], dtype=np.float64)
    depth = totals.mean() / totals
    G = np.zeros((len(rows), len(rows)))
    for a in range(0, n_kmers, BLOCK):
        Xb = np.zeros((len(rows), min(BLOCK, n_kmers - a)), dtype=np.float32)
        for i, (u, c, _) in enumerate(res):
            lo, hi = np.searchsorted(u, [a, a + BLOCK])
            Xb[i, u[lo:hi].astype(np.int64) - a] = np.log1p(c[lo:hi] * depth[i])
        G += Xb.astype(np.float64) @ Xb.T.astype(np.float64)
    d = np.sqrt(np.diag(G))
    Kn = G / np.outer(d, d)
    np.save(cache, Kn)
    print(f"fold {fold}: {n_kmers:,} 31-mers, median distinct per swab {int(np.median([r[0].size for r in res])):,} "
          f"({time.monotonic() - t:.0f}s)", flush=True)
    return Kn


def evaluate(rows, idx, labels, folds, kernels, m):
    """Out-of-fold probabilities for samples idx (into rows), kernels per outer fold over all 64."""
    out, chosen = {}, []
    for f in range(5):
        Kf = kernels[f][np.ix_(idx, idx)]
        train, held = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        C, _ = select_C(Kf, labels, folds, train, m)
        prob = predict_klr(Kf[np.ix_(held, train)], fit_klr(Kf[np.ix_(train, train)], labels[train], C, m))
        chosen.append(C)
        for j, i in enumerate(held):
            out[rows[idx[i]]["run_id"]] = prob[j]
    return out, chosen


def scores(prob, truth):
    ids = list(prob)
    P = np.array([prob[k] for k in ids])
    y = np.array([truth[k] for k in ids])
    ok = P.argmax(1) == y
    ll = float(-np.mean(np.log(np.clip(P[np.arange(len(y)), y], 1e-15, None))))
    return {k: int(o) for k, o in zip(ids, ok)}, int(ok.sum()), ll


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--pooled", type=Path, required=True, help="pooled_dbg output folder")
    ap.add_argument("--within", type=Path, required=True, help="within_flowcell output folder")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader((args.data / "cohort.csv").open(newline="")))
    cities = sorted({r["city"] for r in rows})
    kernels = [fold_kernel(f, rows, args.data, args.pooled, args.workers) for f in range(5)]

    result = {}
    # 64-swab benchmark
    labels = np.array([cities.index(r["city"]) for r in rows])
    folds = np.array([int(r["fold"]) for r in rows])
    prob, chosen = evaluate(rows, np.arange(len(rows)), labels, folds, kernels, len(cities))
    truth = {r["run_id"]: labels[i] for i, r in enumerate(rows)}
    ok_full, n_ok, ll = scores(prob, truth)
    result["benchmark"] = {"kmer31_full": {"correct": n_ok, "n": len(rows), "log_loss": ll, "C": chosen}}
    ref = {}
    for p in csv.DictReader((args.pooled / "predictions.csv").open(newline="")):
        if p["model"] in ("unitig", "random_groups", "kmer31"):
            ref.setdefault(p["model"], {})[p["run_id"]] = np.array([float(p[f"p_{c}"]) for c in cities])
    for name, pr in ref.items():
        ok, n_ok_r, ll_r = scores(pr, truth)
        result["benchmark"][name] = {"correct": n_ok_r, "log_loss": ll_r}
        result["benchmark"][f"{name} vs kmer31_full"] = paired_contrast(rows, ok, ok_full)
    save_csv(args.out / "predictions_benchmark.csv",
             [{"run_id": k, **{f"p_{c}": float(v) for c, v in zip(cities, prob[k])}} for k in prob])

    # within flowcell H75CGCCXY, binary
    sub = np.array([i for i, r in enumerate(rows) if r["flowcell"] == FLOWCELL and r["city"] in PAIR])
    srows = [rows[i] for i in sub]
    slabels = np.array([PAIR.index(r["city"]) for r in srows])
    sfolds = np.array([int(r["fold"]) for r in srows])
    sprob, schosen = evaluate(rows, sub, slabels, sfolds, kernels, 2)
    struth = {r["run_id"]: slabels[i] for i, r in enumerate(srows)}
    sok_full, sn, sll = scores(sprob, struth)
    result["within_flowcell"] = {"kmer31_full": {"correct": sn, "n": len(sub), "log_loss": sll, "C": schosen}}
    wref = {}
    for p in csv.DictReader((args.within / "predictions.csv").open(newline="")):
        if p["model"] in ("unitig", "random_groups", "kmer31"):
            ps = float(p["p_Santiago"])
            wref.setdefault(p["model"], {})[p["run_id"]] = np.array([1 - ps, ps])
    for name, pr in wref.items():
        ok, n_ok_r, ll_r = scores(pr, struth)
        result["within_flowcell"][name] = {"correct": n_ok_r, "log_loss": ll_r}
        result["within_flowcell"][f"{name} vs kmer31_full"] = paired_contrast(srows, ok, sok_full)
    result["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (args.out / "summary.json").write_text(json.dumps(result, indent=2, default=float) + "\n")
    print(json.dumps(result, indent=2, default=float), flush=True)


if __name__ == "__main__":
    main()
