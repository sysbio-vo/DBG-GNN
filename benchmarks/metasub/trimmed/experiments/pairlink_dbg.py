"""Message passing over unitigs linked by shared DNA fragments (read pairs), not only by k-1 overlap.

In the shared k = 31 graph (pooled_dbg.py) about 70% of unitigs had no neighbour, and smoothing
over the graph added nothing. Here we add physical linkage, as assemblers do for scaffolding: two
unitigs are linked if both are hit by the same read pair (one fragment, a few hundred bases), which
implies they come from the same genome. Links are counted over the fold's TRAINING swabs only and
kept if seen >= 2 times (pre-declared); the graph is their union with the de Bruijn links.
Node signal is the cached unitig coverage from pooled_dbg (fold*_counts.npz) for all swabs.

Second edge type, coverage links: unitigs covered in >= 10 training swabs (at most 1,000,000, most
prevalent first) are linked to their 10 most correlated unitigs (Pearson correlation of log coverage
across the training swabs only), if the correlation is >= 0.5 (all pre-declared).

Graphs: pairlink (fragment + de Bruijn links), covlink (coverage links), both (equal-weight average of
the two normalised propagation operators: a linear relational GNN). For each graph G:
G_r{1,2,4,8} smoothing by S^r with S = D^-1/2 (A+I) D^-1/2, G_perm_r{..} the same graph with node labels
permuted, and G_cv / G_perm_cv with r in {0,1,2,4,8} chosen by inner CV. Evaluated on the 64-swab
benchmark and within flowcell H75CGCCXY (Sacramento vs Santiago).
Pre-declared success criterion, per graph: G_cv beats G_perm_cv on log-loss in both evaluations.
Caveat: covlink edges use all outer-training swabs, including inner-CV held-out ones (unsupervised).
"""
import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from large_k_baselines import ENC, fit_klr, paired_contrast, predict_klr, save_csv, select_C
from pooled_dbg import K, SEED, canonical, cosine_log, parse_unitigs, propagation, unitig_index
from kmer31_full import FLOWCELL, PAIR, scores

RS, MIN_LINK = (1, 2, 4, 8), 2
COV_MIN_PREV, COV_CAP, COV_K, COV_MIN_R = 10, 1_000_000, 10, 0.5
GRAPHS = ("pairlink", "covlink", "both")
_KMERS = _UNIT = None


def read_seqs(path):
    import gzip
    with gzip.open(path, "rb") as handle:
        return [line.rstrip(b"\r\n") for i, line in enumerate(handle) if i % 4 == 1]


def _links(paths):
    r1, r2 = read_seqs(paths[0]), read_seqs(paths[1])
    n = len(r1)
    seqs = r1 + r2
    bases = ENC[np.frombuffer(b"N".join(seqs), dtype=np.uint8)]
    starts = np.cumsum([0] + [len(s) + 1 for s in seqs[:-1]])
    size = bases.size - K + 1
    fwd = np.zeros(size, dtype=np.uint64)
    bad = np.zeros(size, dtype=bool)
    for off in range(K):
        digit = bases[off:off + size]
        fwd = (fwd << np.uint64(2)) | (digit & 3).astype(np.uint64)
        bad |= digit > 3
    pos = np.flatnonzero(~bad)
    q = canonical(fwd[pos], K)
    idx = np.searchsorted(_KMERS, q)
    idx[idx == _KMERS.size] = 0
    hit = _KMERS[idx] == q
    pos, unit = pos[hit], _UNIT[idx[hit]]
    pair = (np.searchsorted(starts, pos, side="right") - 1) % n
    order = np.lexsort((pos, pair))                     # by fragment, then position (R1 before R2)
    pair, unit = pair[order], unit[order]
    keep = np.ones(unit.size, dtype=bool)
    keep[1:] = (pair[1:] != pair[:-1]) | (unit[1:] != unit[:-1])
    pair, unit = pair[keep], unit[keep]
    same = pair[1:] == pair[:-1]
    a, b = unit[:-1][same].astype(np.int64), unit[1:][same].astype(np.int64)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    key = lo[lo != hi] * (1 << 32) + hi[lo != hi]
    return np.unique(key)                               # each link counted once per swab


def fold_graph(fold, rows, folds, pooled, workers):
    cache = pooled / f"fold{fold}_pairlinks.npz"
    if cache.exists():
        z = np.load(cache)
        return z["src"], z["dst"]
    global _KMERS, _UNIT
    t = time.monotonic()
    seqs, lengths, _, _ = parse_unitigs(pooled / f"fold{fold}.fa.lz4")
    _KMERS, _UNIT = unitig_index(seqs, lengths)
    del seqs
    train = [rows[i] for i in np.flatnonzero(folds != fold)]
    with mp.get_context("fork").Pool(workers) as pool:
        keys = pool.map(_links, [(pooled.parent / "data" / r["r1"], pooled.parent / "data" / r["r2"]) for r in train],
                        chunksize=1)
    _KMERS = _UNIT = None
    u, c = np.unique(np.concatenate(keys), return_counts=True)
    u = u[c >= MIN_LINK]
    src, dst = (u >> 32).astype(np.int64), (u & 0xFFFFFFFF).astype(np.int64)
    np.savez(cache, src=src, dst=dst)
    print(f"fold {fold}: {u.size:,} fragment links seen in >= {MIN_LINK} training swabs "
          f"({time.monotonic() - t:.0f}s)", flush=True)
    return src, dst


def coverage_links(cov, present, train):
    import torch
    prev = present[train].sum(0)
    elig = np.flatnonzero(prev >= COV_MIN_PREV)
    if elig.size > COV_CAP:
        order = np.lexsort((-cov[train][:, elig].mean(0), -prev[elig]))
        elig = np.sort(elig[order[:COV_CAP]])
    P = np.log1p(cov[np.ix_(train, elig)]).T.astype(np.float32)
    P -= P.mean(1, keepdims=True)
    norm = np.linalg.norm(P, axis=1)
    ok = norm > 0
    elig, P = elig[ok], P[ok] / norm[ok, None]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Pt = torch.from_numpy(P).to(dev)
    src, dst = [], []
    for a in range(0, Pt.shape[0], 1024):
        sim = Pt[a:a + 1024] @ Pt.T
        sim[torch.arange(sim.shape[0]), torch.arange(a, a + sim.shape[0])] = -2
        val, idx = sim.topk(COV_K, dim=1)
        keep = (val >= COV_MIN_R).cpu().numpy()
        rows = np.repeat(np.arange(a, a + sim.shape[0]), COV_K).reshape(-1, COV_K)
        src.append(elig[rows[keep]]), dst.append(elig[idx.cpu().numpy()[keep]])
    del Pt
    return np.concatenate(src), np.concatenate(dst), int(elig.size)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--pooled", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    assert (args.pooled.parent / "data").resolve() == args.data.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader((args.data / "cohort.csv").open(newline="")))
    cities = sorted({r["city"] for r in rows})
    labels = np.array([cities.index(r["city"]) for r in rows])
    folds = np.array([int(r["fold"]) for r in rows])
    sub = np.array([i for i, r in enumerate(rows) if r["flowcell"] == FLOWCELL and r["city"] in PAIR])
    slabels = np.array([PAIR.index(rows[i]["city"]) for i in sub])
    names = ["unitig"] + [f"{g}{p}_r{r}" for g in GRAPHS for p in ("", "_perm") for r in RS]
    cvs = [f"{g}{p}_cv" for g in GRAPHS for p in ("", "_perm")]
    prob = {e: {n: {} for n in names + cvs} for e in ("benchmark", "flowcell")}
    stats, choices = {}, []
    for fold in range(5):
        t = time.monotonic()
        psrc, pdst = fold_graph(fold, rows, folds, args.pooled, args.workers)
        z = np.load(args.pooled / f"fold{fold}_counts.npz")
        n_unit = z["lengths"].size
        depth = (z["totals"].mean() / z["totals"]).astype(np.float32)[:, None]
        cov = z["N"].astype(np.float32) / (z["lengths"] - K + 1).astype(np.float32) * depth
        S_link = propagation(n_unit, np.concatenate([z["src"], psrc]), np.concatenate([z["dst"], pdst]))
        csrc, cdst, n_elig = coverage_links(cov, z["N"] > 0, np.flatnonzero(folds != fold))
        S_cov = propagation(n_unit, csrc, cdst)
        deg = np.diff(S_link.indptr) - 1
        cdeg = np.diff(S_cov.indptr) - 1
        stats[fold] = {"unitigs": int(n_unit), "fragment_links": int(psrc.size),
                       "isolated_fraction": float(np.mean(deg == 0)), "median_degree": float(np.median(deg)),
                       "coverage_eligible": n_elig, "coverage_links": int(csrc.size),
                       "coverage_linked_fraction": float(np.mean(cdeg > 0))}
        print(f"fold {fold} graphs: {stats[fold]}", flush=True)
        kern = {"unitig": cosine_log(cov)}
        perm = np.random.default_rng(SEED).permutation(n_unit)
        inv = np.argsort(perm)
        ops = {"pairlink": S_link, "covlink": S_cov, "both": ((S_link + S_cov) * 0.5).tocsr()}
        for g, S in ops.items():
            H, Hp, done = cov.T.copy(), cov.T[perm].copy(), 0
            for r in RS:
                while done < r:
                    H, Hp = S @ H, S @ Hp
                    done += 1
                kern[f"{g}_r{r}"] = cosine_log(np.ascontiguousarray(H.T))
                kern[f"{g}_perm_r{r}"] = cosine_log(np.ascontiguousarray(Hp[inv].T))
            del H, Hp
        del ops, S_link, S_cov, cov, z
        for ev, idx, lab, m in (("benchmark", np.arange(len(rows)), labels, len(cities)),
                                ("flowcell", sub, slabels, 2)):
            fl = folds[idx]
            train, held = np.flatnonzero(fl != fold), np.flatnonzero(fl == fold)
            fitted = {}
            for name in names:
                Kf = kern[name][np.ix_(idx, idx)]
                C, sc = select_C(Kf, lab, fl, train, m)
                fitted[name] = (C, sc[C], Kf)
            for tag in [f"{g}{p}" for g in GRAPHS for p in ("", "_perm")]:
                cands = ["unitig"] + [f"{tag}_r{r}" for r in RS]
                best = min(cands, key=lambda k: fitted[k][1])
                fitted[f"{tag}_cv"] = fitted[best]
                choices.append({"evaluation": ev, "fold": fold, "model": f"{tag}_cv", "chosen": best})
            for name, (C, _, Kf) in fitted.items():
                p = predict_klr(Kf[np.ix_(held, train)], fit_klr(Kf[np.ix_(train, train)], lab[train], C, m))
                for j, i in enumerate(held):
                    prob[ev][name][rows[idx[i]]["run_id"]] = p[j]
        print(f"fold {fold} done ({time.monotonic() - t:.0f}s): {stats[fold]}; " +
              ", ".join(f"{c['evaluation']}:{c['model']}->{c['chosen']}" for c in choices if c["fold"] == fold), flush=True)

    result = {"graph_stats": stats, "min_link": MIN_LINK}
    for ev, rws, truth in (("benchmark", rows, {r["run_id"]: labels[i] for i, r in enumerate(rows)}),
                           ("flowcell", [rows[i] for i in sub], {rows[i]["run_id"]: slabels[j] for j, i in enumerate(sub)})):
        ok = {}
        result[ev] = {}
        for name, pr in prob[ev].items():
            ok[name], n_ok, ll = scores(pr, truth)
            result[ev][name] = {"correct": n_ok, "n": len(pr), "log_loss": ll}
        for a, b in [(f"{g}_cv", f"{g}_perm_cv") for g in GRAPHS] + [(f"{g}_cv", "unitig") for g in GRAPHS]:
            result[ev][f"{a} vs {b}"] = paired_contrast(rws, ok[a], ok[b])
    result["criterion_met"] = {g: all(result[ev][f"{g}_cv"]["log_loss"] < result[ev][f"{g}_perm_cv"]["log_loss"]
                                      for ev in ("benchmark", "flowcell")) for g in GRAPHS}
    result["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    save_csv(args.out / "choices.csv", choices)
    (args.out / "summary.json").write_text(json.dumps(result, indent=2, default=float) + "\n")
    for ev in ("benchmark", "flowcell"):
        for name, v in result[ev].items():
            if "correct" in v and "vs" not in name:
                print(f"{ev:9s} {name:20s} {v['correct']:2d}/{v['n']}  log-loss {v['log_loss']:.3f}", flush=True)
    print(json.dumps({ev: {k: v for k, v in result[ev].items() if " vs " in k} for ev in ("benchmark", "flowcell")},
                     indent=1, default=float))
    print("criterion met:", result["criterion_met"], flush=True)


if __name__ == "__main__":
    main()
