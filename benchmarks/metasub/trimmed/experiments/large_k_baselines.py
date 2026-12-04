"""Step 3: does de Bruijn topology at k = 9-11 carry city signal beyond k-mer counts?

A de Bruijn graph with k-mer nodes is a function of its (k+1)-mer count vector; its topology
is the support (presence/absence) of that vector. So, on the 64 adapter-trimmed swabs and the
paper's five location-held-out folds, we compare classifiers given
  * counts_j      : depth-normalised log counts of all j-mers (j = 12 are the k = 11 graph's edge weights)
  * presence_j    : binary j-mer presence, i.e. exactly the k = j-1 graph's topology
  * counts+presence at j = 12
  * jaccard_21 / cosine_21: Mash/sourmash-style FracMinHash similarity of 21-mer sets / abundances
  * paper_counts_5/6: the paper's count models (max-scaled, C = 1) as an implementation anchor.

The classifier is multinomial L2 logistic regression solved exactly in its kernel (dual) form
(representer theorem), which is identical to sklearn's primal model but lets 16.7M-feature
inputs train in seconds with n = 64. For tuned models C is chosen by inner cross-validation over
the remaining four location folds (minimum held-out cross-entropy). Standardisation uses
training-fold statistics only. Paired contrasts use the paper's site-within-city bootstrap.
"""
import argparse
import csv
import gzip
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

SEED = 2020
ENC = np.full(256, 4, dtype=np.uint8)
for _i, _b in enumerate(b"ACGT"):
    ENC[_b] = _i
COUNT_KS = (4, 5, 6, 8, 10, 12)
SKETCH_K, SCALED = 21, 50
C_GRID = (1e-2, 1e-1, 1, 10, 100, 1e3, 1e4, 1e5)
MAX_HASH = np.uint64(np.iinfo(np.uint64).max // SCALED)


# ---------------------------------------------------------------- counting
def read_bases(r1, r2):
    seqs = []
    for path in (r1, r2):
        with gzip.open(path, "rb") as handle:
            seqs.extend(line.rstrip(b"\r\n") for i, line in enumerate(handle) if i % 4 == 1)
    # Sentinel between reads: no word spans two reads or two mates (as in metasub_graphs.count_batch).
    return ENC[np.frombuffer(b"N".join(seqs), dtype=np.uint8)]


def codes(bases, k):
    size = bases.size - k + 1
    out = np.zeros(size, dtype=np.uint64)
    bad = np.zeros(size, dtype=bool)
    for off in range(k):
        digit = bases[off:off + size]
        out = (out << np.uint64(2)) | (digit & 3).astype(np.uint64)
        bad |= digit > 3
    return out[~bad]


def mix(x):
    """splitmix64 finaliser: a fixed 64-bit hash for FracMinHash."""
    x = x + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def featurise(data, rows, cache):
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    n = len(rows)
    feats = {f"counts_{k}": np.zeros((n, 4 ** k), dtype=np.float32) for k in COUNT_KS}
    sketches = []
    for i, row in enumerate(rows):
        t = time.monotonic()
        with np.errstate(over="ignore"):
            bases = read_bases(data / row["r1"], data / row["r2"])
            for k in COUNT_KS:
                feats[f"counts_{k}"][i] = np.bincount(codes(bases, k).astype(np.int64), minlength=4 ** k)
            h = mix(codes(bases, SKETCH_K))
        h, c = np.unique(h[h < MAX_HASH], return_counts=True)
        sketches.append((h, c))
        print(f"{row['run_id']}: counted in {time.monotonic() - t:.1f}s; sketch {h.size:,} hashes", flush=True)
    # Exact Jaccard and abundance cosine between FracMinHash sketches (both are PSD kernels).
    jac, cos = np.eye(n), np.eye(n)
    logc = [np.log1p(c) for _, c in sketches]
    norms = [np.sqrt((v ** 2).sum()) for v in logc]
    for i in range(n):
        for j in range(i + 1, n):
            shared, ia, ib = np.intersect1d(sketches[i][0], sketches[j][0], assume_unique=True, return_indices=True)
            union = sketches[i][0].size + sketches[j][0].size - shared.size
            jac[i, j] = jac[j, i] = shared.size / union
            cos[i, j] = cos[j, i] = (logc[i][ia] * logc[j][ib]).sum() / (norms[i] * norms[j])
    feats["kernel_jaccard_21"], feats["kernel_cosine_21"] = jac, cos
    feats["sketch_sizes"] = np.array([h.size for h, _ in sketches])
    np.savez(cache, **feats)
    return feats


# ---------------------------------------------------------------- kernels
def transform(block, name, totals):
    if name == "presence":
        return (block > 0).astype(np.float64)
    if name == "counts":
        return np.log1p(block.astype(np.float64) * (totals.mean() / totals)[:, None])
    raise ValueError(name)


def standardized_kernel(X, kind, train, chunk=1 << 20):
    totals = X.sum(1)
    K = np.zeros((X.shape[0], X.shape[0]))
    for start in range(0, X.shape[1], chunk):
        Z = transform(X[:, start:start + chunk], kind, totals)
        mu, sd = Z[train].mean(0), Z[train].std(0)
        keep = sd > 0
        Z = (Z[:, keep] - mu[keep]) / sd[keep]
        K += Z @ Z.T
    return K


def normalise(K, train):
    return K / np.mean(np.diag(K)[train])


# ---------------------------------------------------------------- classifier
def fit_klr(K, y, C, m):
    """min_A,b  C * sum_i CE(K_i A + b, y_i) + 0.5 tr(A^T K A)  == sklearn L2 multinomial LR."""
    n = K.shape[0]
    Y = np.eye(m)[y]

    def objective(theta):
        A, b = theta[:n * m].reshape(n, m), theta[n * m:]
        KA = K @ A
        Z = KA + b
        lse = logsumexp(Z, axis=1)
        P = np.exp(Z - lse[:, None])
        loss = C * (lse - (Z * Y).sum(1)).sum() + 0.5 * (A * KA).sum()
        G = C * (P - Y)
        return loss, np.concatenate([(K @ G + KA).ravel(), G.sum(0)])

    res = minimize(objective, np.zeros(n * m + m), jac=True, method="L-BFGS-B",
                   options={"maxiter": 20000, "gtol": 1e-9, "ftol": 1e-14})
    return res.x[:n * m].reshape(n, m), res.x[n * m:]


def predict_klr(K_test_train, model):
    A, b = model
    Z = K_test_train @ A + b
    return np.exp(Z - logsumexp(Z, axis=1, keepdims=True))


def select_C(K, labels, folds, train, m):
    """Inner CV over the outer-training location folds; minimum pooled held-out cross-entropy."""
    inner = sorted(set(folds[train]))
    scores = {}
    for C in C_GRID:
        ce = []
        for g in inner:
            tr, te = train[folds[train] != g], train[folds[train] == g]
            prob = predict_klr(K[np.ix_(te, tr)], fit_klr(K[np.ix_(tr, tr)], labels[tr], C, m))
            ce.extend(-np.log(np.clip(prob[np.arange(len(te)), labels[te]], 1e-300, None)))
        scores[C] = float(np.mean(ce))
    return min(scores, key=scores.get), scores


# ---------------------------------------------------------------- statistics
def paired_contrast(rows, correct_a, correct_b, n_boot=10_000):
    """The paper's percentile bootstrap: resample sites within each city, fixed city weights."""
    d = np.array([correct_a[r["run_id"]] - correct_b[r["run_id"]] for r in rows])
    rng = np.random.default_rng(SEED)
    boot = np.zeros(n_boot)
    for city in sorted({r["city"] for r in rows}):
        ids = [i for i, r in enumerate(rows) if r["city"] == city]
        sites = sorted({rows[i]["site"] for i in ids})
        groups = [d[[i for i in ids if rows[i]["site"] == s]] for s in sites]
        draw = rng.integers(len(sites), size=(n_boot, len(sites)))
        total = np.array([g.sum() for g in groups])[draw].sum(1)
        cnt = np.array([len(g) for g in groups])[draw].sum(1)
        boot += (len(ids) / len(rows)) * total / cnt
    lo, hi = np.quantile(boot, (0.025, 0.975))
    return {"diff": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "a_only_correct": int((d == 1).sum()), "b_only_correct": int((d == -1).sum())}


def save_csv(path, records):
    with path.open("w", newline="") as handle:
        fields = list(dict.fromkeys(key for record in records for key in record))
        w = csv.DictWriter(handle, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(records)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True, help="trimmed benchmark results (anchor check)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader((args.data / "cohort.csv").open(newline="")))
    cities = sorted({r["city"] for r in rows})
    labels = np.array([cities.index(r["city"]) for r in rows])
    folds = np.array([int(r["fold"]) for r in rows])
    m = len(cities)
    feats = featurise(args.data, rows, args.out / "features.npz")

    # name -> (function(train) -> full 64x64 kernel, tuned?)
    def linear(key, scale):
        def build(train):
            X = feats[key].astype(np.float64)
            if scale == "max":
                X = X / X.max(1, keepdims=True)
            return X @ X.T
        return build
    reps = {"paper_counts_5": (linear("counts_5", "max"), False),
            "paper_counts_6": (linear("counts_6", "max"), False)}
    for k in COUNT_KS:
        reps[f"counts_{k}"] = (lambda train, k=k: normalise(standardized_kernel(feats[f"counts_{k}"], "counts", train), train), True)
    for k in (10, 12):
        reps[f"presence_{k}"] = (lambda train, k=k: normalise(standardized_kernel(feats[f"counts_{k}"], "presence", train), train), True)
    reps["counts_12+presence_12"] = (None, True)  # assembled from the two kernels below
    reps["jaccard_21"] = (lambda train: feats["kernel_jaccard_21"], True)
    reps["cosine_21"] = (lambda train: feats["kernel_cosine_21"], True)

    predictions, chosen, kernels = [], [], {}
    for fold in range(5):
        train, held = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        fold_k = {}
        for name, (build, tuned) in reps.items():
            t = time.monotonic()
            if name == "counts_12+presence_12":
                K = normalise(fold_k["counts_12"] + fold_k["presence_12"], train)
            else:
                K = build(train)
            fold_k[name] = K
            kernels[f"{name}__fold{fold}"] = K
            if tuned:
                C, scores = select_C(K, labels, folds, train, m)
            else:
                C, scores = 1.0, {}
            prob = predict_klr(K[np.ix_(held, train)], fit_klr(K[np.ix_(train, train)], labels[train], C, m))
            # 1-nearest neighbour on the same kernel (cosine-normalised similarity).
            d = np.sqrt(np.diag(K))
            sim = K[np.ix_(held, train)] / np.outer(d[held], d[train])
            nn = labels[train][sim.argmax(1)]
            chosen.append({"model": name, "fold": fold, "C": C,
                           **{f"inner_ce_C{c:g}": v for c, v in scores.items()}})
            for j, i in enumerate(held):
                rec = {"model": name, "fold": fold, "run_id": rows[i]["run_id"], "city": rows[i]["city"],
                       "site": rows[i]["site"], "predicted": cities[int(prob[j].argmax())],
                       "nn1_predicted": cities[int(nn[j])]}
                rec.update({f"p_{c}": float(p) for c, p in zip(cities, prob[j])})
                predictions.append(rec)
            print(f"fold {fold} {name}: C={C:g} ({time.monotonic() - t:.1f}s)", flush=True)

    metrics, correct = [], {}
    for name in reps:
        for clf, col in (("klr", "predicted"), ("1nn", "nn1_predicted")):
            if name.startswith("paper_") and clf == "1nn":
                continue
            recs = [p for p in predictions if p["model"] == name]
            ok = {p["run_id"]: int(p[col] == p["city"]) for p in recs}
            correct[f"{name}/{clf}"] = ok
            per_city = {c: sum(ok[p["run_id"]] for p in recs if p["city"] == c) for c in cities}
            metrics.append({"model": name, "classifier": clf, "correct": sum(ok.values()), "n": len(recs),
                            "accuracy": sum(ok.values()) / len(recs), **{f"correct_{c}": v for c, v in per_city.items()}})

    # Anchor: the paper's count models must reproduce the trimmed benchmark's out-of-fold predictions.
    bench = {(r["model"], r["run_id"]): r["predicted"] for r in csv.DictReader((args.results / "predictions.csv").open())}
    anchor = {}
    for k in (5, 6):
        mine = {p["run_id"]: p["predicted"] for p in predictions if p["model"] == f"paper_counts_{k}"}
        anchor[f"counts_{k}mer"] = sum(mine[r] == bench[(f"counts_{k}mer", r)] for r in mine)
    contrasts = {
        "presence_12 vs counts_12 (k=11 topology vs its edge weights)": ("presence_12/klr", "counts_12/klr"),
        "counts_12+presence_12 vs counts_12 (topology added to counts)": ("counts_12+presence_12/klr", "counts_12/klr"),
        "presence_10 vs counts_10 (k=9 topology vs its edge weights)": ("presence_10/klr", "counts_10/klr"),
        "counts_12 vs counts_6 (k=11 edge weights vs 6-mers)": ("counts_12/klr", "counts_6/klr"),
        "counts_6 tuned vs paper_counts_6": ("counts_6/klr", "paper_counts_6/klr"),
        "jaccard_21 vs counts_6": ("jaccard_21/klr", "counts_6/klr"),
        "cosine_21 vs counts_6": ("cosine_21/klr", "counts_6/klr"),
    }
    contrast_out = {label: {"a": a, "b": b, **paired_contrast(rows, correct[a], correct[b])}
                    for label, (a, b) in contrasts.items()}
    save_csv(args.out / "predictions.csv", predictions)
    save_csv(args.out / "metrics.csv", metrics)
    save_csv(args.out / "chosen_C.csv", chosen)
    np.savez_compressed(args.out / "kernels.npz", **kernels)
    summary = {"anchor_matching_predictions_of_64": anchor, "contrasts": contrast_out,
               "sketch": {"k": SKETCH_K, "scaled": SCALED, "median_hashes": float(np.median(feats["sketch_sizes"]))},
               "C_grid": C_GRID, "seed": SEED,
               "cohort_sha256": hashlib.sha256((args.data / "cohort.csv").read_bytes()).hexdigest(),
               "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    for r in metrics:
        print(f"{r['model']:24s} {r['classifier']:4s} {r['correct']:2d}/64", flush=True)


if __name__ == "__main__":
    main()
