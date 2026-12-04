"""Is a *shared* (pooled, compacted, k = 31) de Bruijn graph useful for city prediction?

Per-swab small-k graphs failed: at k = 4-5 they are saturated (every edge present), and at k = 11
the swab-specific topology is mostly sampling noise. Here the graph plays a different role: it is
a reference structure built once per outer fold from the TRAINING swabs only (ggcat, k = 31,
k-mers seen >= 2 times in the pooled training reads, maximal unitigs + links). Every swab, held out
or not, is then a signal on that fixed graph: the number of its read 31-mers (canonical) that fall
in each unitig. Held-out reads never influence the graph.

Representations (all depth-normalised, log1p, cosine kernel; kernel L2 logistic regression with C
chosen by inner location-fold CV, exactly as in large_k_baselines.py):
  kmer31          - counts of the graph's own 31-mers, FracMinHash-subsampled (1/20), no graph used
  unitig          - per-unitig mean coverage: compaction defines the features
  random_groups   - control: the same 31-mers grouped at random into groups of the unitig sizes
  sgc_r{1,2,4,8}  - unitig coverage smoothed r times over the unitig graph, S = D^-1/2 (A + I) D^-1/2
                    (Simplified Graph Convolution: a linear GNN with fixed propagation)
  sgc_perm_r{..}  - control: identical, on the unitig graph with node labels permuted (same degrees)
  sgc_cv / sgc_perm_cv - r in {0, 1, 2, 4, 8} chosen by inner CV together with C
  component       - coverage summed per connected component of the unitig graph
  component_rand  - control: unitigs assigned to random groups with the component size distribution
Pre-declared contrasts are listed in CONTRASTS. Held-out swabs are never used for any choice.
"""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from large_k_baselines import (codes, fit_klr, mix, paired_contrast, predict_klr, read_bases,
                               save_csv, select_C)

SEED, K, MIN_MULT, KMER_SCALED = 2020, 31, 2, 20
RS = (1, 2, 4, 8)
GGCAT = os.environ.get("GGCAT", "ggcat")  # ggcat 2.2.0 on PATH, or its path in $GGCAT
LZ4 = os.environ.get("LZ4", "lz4")
CHUNK = 1 << 24


def revcomp(x, k):
    x = ~x
    for shift, mask in ((2, 0x3333333333333333), (4, 0x0F0F0F0F0F0F0F0F),
                        (8, 0x00FF00FF00FF00FF), (16, 0x0000FFFF0000FFFF)):
        s, m = np.uint64(shift), np.uint64(mask)
        x = ((x >> s) & m) | ((x & m) << s)
    x = (x >> np.uint64(32)) | (x << np.uint64(32))
    return x >> np.uint64(64 - 2 * k)


def canonical(fwd, k):
    out = np.empty_like(fwd)
    for a in range(0, fwd.size, CHUNK):
        f = fwd[a:a + CHUNK]
        out[a:a + CHUNK] = np.minimum(f, revcomp(f, k))
    return out


def build_graph(list_file, out_fa, tmp):
    if not out_fa.exists():
        subprocess.run([str(GGCAT), "build", "-k", str(K), "-s", str(MIN_MULT), "-e", "-j", "16", "-m", "8",
                        "-t", str(tmp), "-l", str(list_file), "-o", str(out_fa)],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def parse_unitigs(fa):
    text = subprocess.run([str(LZ4), "-dc", str(fa)], check=True, capture_output=True).stdout
    lines = text.split(b"\n")
    headers, seqs = lines[0:-1:2], lines[1::2]
    src, dst = [], []
    for h in headers:
        parts = h.split()
        i = int(parts[0][1:])
        for p in parts[2:]:
            src.append(i)
            dst.append(int(p.split(b":")[2]))
    ids = np.array([int(h.split(None, 1)[0][1:]) for h in headers])
    assert np.array_equal(ids, np.arange(ids.size)), "unitig ids are not 0..n-1 in order"
    lengths = np.array([len(s) for s in seqs])
    return seqs, lengths, np.array(src), np.array(dst)


def unitig_index(seqs, lengths):
    from large_k_baselines import ENC
    fwd = codes(ENC[np.frombuffer(b"N".join(seqs), dtype=np.uint8)], K)
    nk = lengths - K + 1
    assert fwd.size == nk.sum()
    unit = np.repeat(np.arange(len(seqs), dtype=np.int32), nk)
    kmers = canonical(fwd, K)
    del fwd
    order = np.argsort(kmers, kind="stable")
    kmers, unit = kmers[order], unit[order]
    assert np.all(kmers[1:] != kmers[:-1]), "duplicate canonical k-mers across unitigs"
    return kmers, unit


def count_fold(fold, rows, data, out, tmp):
    cache = out / f"fold{fold}_counts.npz"
    if cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    t = time.monotonic()
    fa = out / f"fold{fold}.fa.lz4"
    build_graph(out / f"train_fold{fold}.list", fa, tmp)
    seqs, lengths, src, dst = parse_unitigs(fa)
    kmers, unit = unitig_index(seqs, lengths)
    del seqs
    n_unit = lengths.size
    rng = np.random.default_rng(SEED + fold)
    rand_unit = rng.permutation(unit)                      # same group sizes, random membership
    sampled = mix(kmers) < np.uint64(np.iinfo(np.uint64).max // KMER_SCALED)
    sample_col = np.cumsum(sampled) - 1
    print(f"fold {fold}: {n_unit:,} unitigs, {kmers.size:,} solid 31-mers, {src.size:,} links "
          f"({time.monotonic() - t:.0f}s)", flush=True)
    N = np.zeros((len(rows), n_unit), dtype=np.int32)
    R = np.zeros((len(rows), n_unit), dtype=np.int32)
    km_rows, km_cols, km_vals, totals, mapped = [], [], [], [], []
    for i, r in enumerate(rows):
        q = canonical(codes(read_bases(data / r["r1"], data / r["r2"]), K), K)
        pos = np.searchsorted(kmers, q)
        pos[pos == kmers.size] = 0
        hit = pos[kmers[pos] == q]
        N[i] = np.bincount(unit[hit], minlength=n_unit)
        R[i] = np.bincount(rand_unit[hit], minlength=n_unit)
        cols, vals = np.unique(sample_col[hit[sampled[hit]]], return_counts=True)
        km_rows.append(np.full(cols.size, i)), km_cols.append(cols), km_vals.append(vals)
        totals.append(q.size), mapped.append(hit.size)
    res = dict(N=N, R=R, lengths=lengths, src=src, dst=dst, totals=np.array(totals), mapped=np.array(mapped),
               km_rows=np.concatenate(km_rows), km_cols=np.concatenate(km_cols), km_vals=np.concatenate(km_vals),
               n_sampled=np.array(int(sampled.sum())), n_kmers=np.array(kmers.size))
    np.savez(cache, **res)
    print(f"fold {fold}: counted 64 swabs ({time.monotonic() - t:.0f}s); median mapped fraction "
          f"{np.median(res['mapped'] / res['totals']):.3f}", flush=True)
    return res


def cosine_log(X):
    """X: (n, d) non-negative abundances, already depth-normalised. Cosine kernel of log1p."""
    if sp.issparse(X):
        L = X.copy()
        L.data = np.log1p(L.data)
        K_ = (L @ L.T).toarray()
    else:
        K_ = np.zeros((X.shape[0], X.shape[0]))
        for a in range(0, X.shape[1], 1 << 20):
            L = np.log1p(X[:, a:a + (1 << 20)].astype(np.float64))
            K_ += L @ L.T
    d = np.sqrt(np.diag(K_))
    return K_ / np.outer(d, d)


def propagation(n, src, dst):
    A = sp.coo_matrix((np.ones(src.size), (src, dst)), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(np.float32)
    A.setdiag(0)
    A.eliminate_zeros()
    A = A + sp.identity(n, dtype=np.float32, format="csr")
    d = np.asarray(A.sum(1)).ravel()
    Dm = sp.diags((1 / np.sqrt(d)).astype(np.float32))
    return (Dm @ A @ Dm).tocsr()


def fold_kernels(c, rows):
    n = len(rows)
    depth = (c["totals"].mean() / c["totals"]).astype(np.float32)[:, None]
    nk = (c["lengths"] - K + 1).astype(np.float32)
    kernels = {}
    km = sp.csr_matrix((c["km_vals"].astype(np.float64), (c["km_rows"], c["km_cols"])),
                       shape=(n, int(c["n_sampled"])))
    kernels["kmer31"] = cosine_log(sp.diags(depth.ravel().astype(np.float64)) @ km)
    cov = c["N"].astype(np.float32) / nk * depth            # mean k-mer coverage per unitig
    kernels["unitig"] = cosine_log(cov)
    kernels["random_groups"] = cosine_log(c["R"].astype(np.float32) / nk * depth)
    S = propagation(nk.size, c["src"], c["dst"])
    perm = np.random.default_rng(SEED).permutation(nk.size)
    inv = np.argsort(perm)
    H, Hp = cov.T.copy(), cov.T[perm].copy()                # nodes x swabs; Hp lives on permuted labels
    done = 0
    for r in RS:
        while done < r:
            H, Hp = S @ H, S @ Hp
            done += 1
        kernels[f"sgc_r{r}"] = cosine_log(np.ascontiguousarray(H.T))
        kernels[f"sgc_perm_r{r}"] = cosine_log(np.ascontiguousarray(Hp[inv].T))
    n_comp, comp = connected_components(S, directed=False)
    sizes = np.bincount(comp)
    rand_comp = np.random.default_rng(SEED + 1).permutation(comp)
    G = sp.csr_matrix((np.ones(nk.size, dtype=np.float32), (np.arange(nk.size), comp)))
    Gr = sp.csr_matrix((np.ones(nk.size, dtype=np.float32), (np.arange(nk.size), rand_comp)))
    reads = c["N"].astype(np.float32) * depth
    kernels["component"] = cosine_log(np.asarray((G.T @ reads.T).T))
    kernels["component_rand"] = cosine_log(np.asarray((Gr.T @ reads.T).T))
    stats = {"unitigs": int(nk.size), "solid_kmers": int(c["n_kmers"]), "links": int(S.nnz - nk.size),
             "components": int(n_comp), "largest_component_unitigs": int(sizes.max()),
             "unitigs_in_singletons": int((sizes == 1).sum()),
             "median_mapped_fraction": float(np.median(c["mapped"] / c["totals"]))}
    return kernels, stats


CONTRASTS = {
    "unitig vs kmer31 (compaction vs its own 31-mers)": ("unitig", "kmer31"),
    "unitig vs random_groups (real unitigs vs random same-size groups)": ("unitig", "random_groups"),
    "sgc_cv vs sgc_perm_cv (smoothing on the real vs a permuted graph)": ("sgc_cv", "sgc_perm_cv"),
    "sgc_cv vs unitig (does smoothing add to unitig coverage?)": ("sgc_cv", "unitig"),
    "component vs component_rand (graph components vs random groups)": ("component", "component_rand"),
    "component vs unitig": ("component", "unitig"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reference", type=Path, help="large_k_baselines predictions.csv for comparison")
    args = ap.parse_args()
    rows = list(csv.DictReader((args.data / "cohort.csv").open(newline="")))
    cities = sorted({r["city"] for r in rows})
    labels = np.array([cities.index(r["city"]) for r in rows])
    folds = np.array([int(r["fold"]) for r in rows])
    tmp = args.out / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    for f in range(5):
        lst = args.out / f"train_fold{f}.list"
        if not lst.exists():
            lst.write_text("".join(f"{(args.data / r[m]).resolve()}\n" for r in rows if int(r["fold"]) != f
                                   for m in ("r1", "r2")))
    predictions, choices, graph_stats = [], [], {}
    for fold in range(5):
        t = time.monotonic()
        counts = count_fold(fold, rows, args.data, args.out, tmp)
        kernels, graph_stats[fold] = fold_kernels(counts, rows)
        del counts
        train, held = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        fitted = {}
        for name, K_ in kernels.items():
            C, scores = select_C(K_, labels, folds, train, len(cities))
            fitted[name] = (C, scores[C], K_)
        for tag in ("sgc", "sgc_perm"):
            cands = {"unitig": fitted["unitig"]} | {f"{tag}_r{r}": fitted[f"{tag}_r{r}"] for r in RS}
            best = min(cands, key=lambda k: cands[k][1])
            fitted[f"{tag}_cv"] = cands[best]
            choices.append({"fold": fold, "model": f"{tag}_cv", "chosen": best})
        for name, (C, ce, K_) in fitted.items():
            prob = predict_klr(K_[np.ix_(held, train)], fit_klr(K_[np.ix_(train, train)], labels[train], C, len(cities)))
            choices.append({"fold": fold, "model": name, "C": C, "inner_ce": ce})
            for j, i in enumerate(held):
                predictions.append({"model": name, "fold": fold, "run_id": rows[i]["run_id"], "city": rows[i]["city"],
                                    "site": rows[i]["site"], **{f"p_{c}": float(p) for c, p in zip(cities, prob[j])}})
        print(f"fold {fold} done ({time.monotonic() - t:.0f}s): {graph_stats[fold]}", flush=True)
        print("  " + ", ".join(f"{c['model']}->{c['chosen']}" for c in choices if c["fold"] == fold and "chosen" in c), flush=True)

    if args.reference and args.reference.exists():
        for p in csv.DictReader(args.reference.open(newline="")):
            if p["model"] in ("counts_6", "counts_5", "cosine_21"):
                predictions.append({k: p[k] for k in ("model", "fold", "run_id", "city", "site")} |
                                   {f"p_{c}": float(p[f"p_{c}"]) for c in cities} | {"model": "ref_" + p["model"]})
    truth = {r["run_id"]: labels[i] for i, r in enumerate(rows)}
    metrics, correct = [], {}
    for name in dict.fromkeys(p["model"] for p in predictions):
        recs = [p for p in predictions if p["model"] == name]
        P = np.array([[p[f"p_{c}"] for c in cities] for p in recs])
        y = np.array([truth[p["run_id"]] for p in recs])
        ok = P.argmax(1) == y
        correct[name] = {p["run_id"]: int(o) for p, o in zip(recs, ok)}
        metrics.append({"model": name, "correct": int(ok.sum()), "n": len(recs),
                        "log_loss": float(-np.mean(np.log(np.clip(P[np.arange(len(y)), y], 1e-15, None)))),
                        "brier": float(np.mean(((P - np.eye(len(cities))[y]) ** 2).sum(1))),
                        **{f"correct_{c}": int(ok[y == k].sum()) for k, c in enumerate(cities)}})
    out = {label: {"a": a, "b": b, **paired_contrast(rows, correct[a], correct[b])}
           for label, (a, b) in CONTRASTS.items()}
    for ref in ("ref_counts_6", "ref_cosine_21"):
        for a in ("unitig", "sgc_cv", "component"):
            if ref in correct:
                out[f"{a} vs {ref}"] = {"a": a, "b": ref, **paired_contrast(rows, correct[a], correct[ref])}
    save_csv(args.out / "predictions.csv", predictions)
    save_csv(args.out / "metrics.csv", metrics)
    save_csv(args.out / "choices.csv", choices)
    (args.out / "summary.json").write_text(json.dumps(
        {"contrasts": out, "graph_stats": graph_stats, "k": K, "min_multiplicity": MIN_MULT,
         "kmer_scaled": KMER_SCALED, "rs": RS,
         "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}, indent=2) + "\n")
    for r in metrics:
        print(f"{r['model']:16s} {r['correct']:2d}/64  log-loss {r['log_loss']:.3f}  brier {r['brier']:.3f}", flush=True)
    for label, v in out.items():
        print(f"{label}: {100 * v['diff']:+.1f} pp [{100 * v['ci_low']:+.1f}, {100 * v['ci_high']:+.1f}]", flush=True)


if __name__ == "__main__":
    main()
