"""A trained GCN on the connected part of the shared k = 31 graph.

pooled_dbg.py tested fixed linear smoothing on this graph. Here a GCN is trained on it. Nodes are all unitigs of the
fold's training-swab graph that have at least one neighbour; a swab is the signal log1p(depth-normalised mean
coverage) on these nodes, scaled to unit length (the input of the unitig regression).
Every unitig has a learned embedding, multiplied by its coverage in the swab, so without edges the network has the
per-unitig capacity of the regression. Three residual graph-convolution layers (width 32) follow, then sum and max
pooling and a small classifier.
Wirings, trained and tuned identically and separately:
  real   - the graph's own links
  perm   - the same links with node labels permuted (one fixed permutation per fold)
  noedge - self-loops only
Graph layers have no bias, so a node with no covered unitig within three steps stays exactly zero. Each swab is
therefore computed on its covered unitigs and their 3-step neighbourhood, with full-graph degrees: the result is that
of the whole graph (--check compares the two). Reference: kernel regression on the same unitigs.
"""
import argparse
import csv
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F

from kmer31_full import evaluate
from large_k_baselines import save_csv
from pooled_dbg import K, SEED, cosine_log, propagation
from review_stats import contrast, per_sample

WIRINGS = ("real", "perm", "noedge")
HIDDEN, LAYERS, BATCH, MICRO = 32, 3, 8, 2      # MICRO: swabs held on the GPU at once; gradients are summed over a batch
GRID = [dict(lr=lr, wd=wd, dropout=0.5) for lr, wd in itertools.product((0.01, 0.003), (0.01, 1.0))]
EPOCHS, FINAL_SEEDS = (3, 5, 10, 20), 3


class UnitigGCN(nn.Module):
    def __init__(self, n_nodes, n_classes, dropout, seed, device):
        super().__init__()
        gen = torch.Generator(device).manual_seed(seed)
        torch.manual_seed(seed)
        self.embed = nn.Parameter(0.1 * torch.randn(n_nodes, HIDDEN, device=device, generator=gen))
        self.convs = nn.ModuleList(nn.Linear(HIDDEN, HIDDEN, bias=False) for _ in range(LAYERS)).to(device)
        self.norm = nn.LayerNorm(2 * HIDDEN, device=device)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * HIDDEN, HIDDEN), nn.ReLU(),
                                  nn.Linear(HIDDEN, n_classes)).to(device)

    def forward(self, batch):
        S, nodes, x, owner, n = batch
        h = F.embedding(nodes, self.embed) * x[:, None]
        for conv in self.convs:
            h = h + torch.sparse.mm(S, conv(h)).relu()
        total = h.new_zeros(n, HIDDEN).index_add(0, owner, h)
        top = h.new_zeros(n, HIDDEN).scatter_reduce(0, owner[:, None].expand(-1, HIDDEN), h, "amax", include_self=True)
        return self.head(self.norm(torch.cat([total, top], 1)))


def fold_data(fold, pooled):
    """Connected part of the fold's graph and every swab's signal on it."""
    with np.load(pooled / f"fold{fold}_counts.npz") as z:
        lengths, src, dst, totals = z["lengths"], z["src"], z["dst"], z["totals"]
        S = propagation(lengths.size, src, dst)
        keep = np.flatnonzero(np.diff(S.indptr) > 1)          # more than the self-loop
        N = z["N"][:, keep]
    nk = (lengths[keep] - K + 1).astype(np.float32)
    cov = N.astype(np.float32) / nk * (totals.mean() / totals).astype(np.float32)[:, None]
    S = S[keep][:, keep].tocsr()                               # degrees unchanged: dropped nodes had no links
    kernel = cosine_log(cov)
    X = sp.csr_matrix(np.log1p(cov))
    X = sp.diags(1 / np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel())) @ X
    return S, X.tocsr().astype(np.float32), kernel


def wire(S, wiring, fold):
    n = S.shape[0]
    if wiring == "real":
        return S
    if wiring == "noedge":
        return sp.identity(n, dtype=np.float32, format="csr")
    p = np.random.default_rng([SEED, fold]).permutation(n)
    return S[p][:, p].tocsr()


def local(S, X, whole=False):
    """Per swab: operator on the covered nodes and their LAYERS-step neighbourhood, node ids, signal."""
    out, A = [], S.astype(bool)
    for i in range(X.shape[0]):
        reach = np.zeros(S.shape[0], dtype=bool)
        reach[X[i].indices] = True
        for _ in range(LAYERS):
            reach |= A @ reach
        nodes = np.arange(S.shape[0]) if whole else np.flatnonzero(reach)
        x = np.zeros(S.shape[0], dtype=np.float32)
        x[X[i].indices] = X[i].data
        out.append((S[nodes][:, nodes].tocsr(), nodes, x[nodes]))
    return out


def collate(items, device):
    S = sp.block_diag([s for s, *_ in items], format="csr")
    S.sort_indices()
    S = torch.sparse_csr_tensor(torch.from_numpy(S.indptr.astype(np.int32)), torch.from_numpy(S.indices.astype(np.int32)),
                                torch.from_numpy(S.data.astype(np.float32)), S.shape, device=device)
    sizes = torch.tensor([len(n) for _, n, _ in items], device=device)
    return (S, torch.from_numpy(np.concatenate([n for _, n, _ in items]).astype(np.int64)).to(device),
            torch.from_numpy(np.concatenate([x for *_, x in items])).to(device),
            torch.repeat_interleave(torch.arange(len(items), device=device), sizes), len(items))


def fit(items, labels, train, held, n_nodes, n_classes, seed, cfg, epochs, device):
    model = UnitigGCN(n_nodes, n_classes, cfg["dropout"], seed, device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"], fused=True)
    rng, out = np.random.default_rng(seed), {}
    # fixed random mini-batches, built once per fit and visited in a new order every epoch
    batches = [[(collate([items[i] for i in q], device), torch.tensor(labels[q], device=device), len(q) / len(p))
                for q in np.array_split(p, int(np.ceil(len(p) / MICRO)))]
               for p in np.array_split(rng.permutation(train), int(np.ceil(len(train) / BATCH)))]
    test = [collate([items[i] for i in p], device) for p in np.array_split(held, int(np.ceil(len(held) / MICRO)))]
    for epoch in range(1, max(epochs) + 1):
        model.train()
        for b in rng.permutation(len(batches)):
            opt.zero_grad(set_to_none=True)
            for part, y, share in batches[b]:
                (share * F.cross_entropy(model(part), y)).backward()
            opt.step()
        if epoch in epochs:
            model.eval()
            with torch.no_grad():
                logits = [(model(part), y) for batch in batches for part, y, _ in batch]
                acc = float(torch.cat([lg.argmax(1) == y for lg, y in logits]).float().mean())
                loss = float(torch.cat([F.cross_entropy(lg, y, reduction="none") for lg, y in logits]).mean())
                p = torch.cat([model(b).softmax(1) for b in test]).cpu().numpy()
            out[epoch] = (p.tolist(), loss, acc)
    return out


def choose(recs, w, f, labels, folds):
    best = None
    for g, e in itertools.product(range(len(GRID)), EPOCHS):
        ll = []
        for h in sorted(set(range(5)) - {f}):
            held = np.flatnonzero(folds == h)
            P = np.array(recs[f"inner|{w}|{f}|{h}|{g}"]["out"][str(e)][0])
            ll.extend(-np.log(np.clip(P[np.arange(len(held)), labels[held]], 1e-15, None)))
        if best is None or np.mean(ll) < best[0]:
            best = (float(np.mean(ll)), g, e)
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--pooled", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--check", action="store_true", help="compare the 3-step neighbourhood with the whole graph; time a fit")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader((args.data / "cohort.csv").open(newline="")))
    cities = sorted({r["city"] for r in rows})
    labels = np.array([cities.index(r["city"]) for r in rows])
    folds = np.array([int(r["fold"]) for r in rows])
    fits, recs = args.out / "fits.jsonl", {}
    if fits.exists():
        for line in fits.open():
            try:
                r = json.loads(line)
                recs[r["key"]] = r
            except json.JSONDecodeError:                      # line cut off by an interruption
                continue

    if args.check:
        S, X, _ = fold_data(0, args.pooled)
        print(f"{S.shape[0]:,} nodes, {(S.nnz - S.shape[0]) // 2:,} links", flush=True)
        for w in WIRINGS:
            t = time.monotonic()
            Sw = wire(S, w, 0)
            few = local(Sw, X[:16])
            build = (time.monotonic() - t) / 16 * 64
            model = UnitigGCN(S.shape[0], len(cities), 0.5, 1, args.device).eval()
            with torch.no_grad():
                a = model(collate(few[:2], args.device))
                b = torch.cat([model(collate(local(Sw, X[i:i + 1], whole=True), args.device)) for i in range(2)])
            y = labels.copy()
            torch.cuda.reset_peak_memory_stats()
            t = time.monotonic()
            fit(few, y, np.arange(8), np.arange(8, 16), S.shape[0], len(cities), 1, GRID[0], (10,), args.device)
            print(f"{w}: neighbourhood vs whole graph, max |logit difference| {(a - b).abs().max():.1e}; median nodes per swab "
                  f"{int(np.median([len(n) for _, n, _ in few])):,}; set-up {build:.0f}s per fold; {(time.monotonic() - t) / 10:.3f}s per "
                  f"step; peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        return

    kernels = []
    with fits.open("a") as log:
        for f in range(5):
            cache = args.out / f"kernel_fold{f}.npy"
            keys = [f"inner|{w}|{f}|{h}|{g}" for w in WIRINGS for h in range(5) if h != f for g in range(len(GRID))] + \
                   [f"final|{w}|{f}|{s}" for w in WIRINGS for s in range(FINAL_SEEDS)]
            if cache.exists() and all(k in recs for k in keys):
                kernels.append(np.load(cache))
                continue
            S, X, kern = fold_data(f, args.pooled)
            np.save(cache, kern)
            kernels.append(kern)
            print(f"fold {f}: {S.shape[0]:,} nodes, {(S.nnz - S.shape[0]) // 2:,} links", flush=True)
            for w in WIRINGS:
                items = local(wire(S, w, f), X)

                def run(key, train, held, g, epochs, seed):
                    if key in recs:
                        return
                    t = time.monotonic()
                    out = fit(items, labels, train, held, S.shape[0], len(cities), seed, GRID[g], epochs, args.device)
                    recs[key] = {"key": key, "setting": GRID[g], "runs": [rows[i]["run_id"] for i in held],
                                 "out": {str(e): v for e, v in out.items()}}
                    log.write(json.dumps(recs[key]) + "\n")
                    log.flush()
                    print(f"{key}: train loss {out[max(epochs)][1]:.3f}, train acc {out[max(epochs)][2]:.2f} "
                          f"({time.monotonic() - t:.0f}s)", flush=True)

                for h in range(5):
                    if h != f:
                        for g in range(len(GRID)):
                            run(f"inner|{w}|{f}|{h}|{g}", np.flatnonzero((folds != f) & (folds != h)),
                                np.flatnonzero(folds == h), g, EPOCHS, SEED + f)
                _, g, e = choose(recs, w, f, labels, folds)
                for s in range(FINAL_SEEDS):
                    run(f"final|{w}|{f}|{s}", np.flatnonzero(folds != f), np.flatnonzero(folds == f), g, (e,), SEED + 100 * s + f)
                del items

    models, chosen = {}, {}
    for w in WIRINGS:
        P, seeds = {}, [{} for _ in range(FINAL_SEEDS)]
        for f in range(5):
            ll, g, e = choose(recs, w, f, labels, folds)
            accs = [recs[f"final|{w}|{f}|{s}"]["out"][str(e)][2] for s in range(FINAL_SEEDS)]
            chosen[f"{w}|fold{f}"] = {**GRID[g], "epochs": e, "inner_log_loss": ll, "final_train_accuracy": accs}
            for s in range(FINAL_SEEDS):
                r = recs[f"final|{w}|{f}|{s}"]
                for run_id, p in zip(r["runs"], r["out"][str(e)][0]):
                    P.setdefault(run_id, []).append(p)
                    seeds[s][run_id] = p
        models[w] = {k: np.mean(v, 0) for k, v in P.items()}
        chosen[f"{w}|per_seed_correct"] = [int(per_sample(rows, s, cities)[0].sum()) for s in seeds]
    models["regression"], C = evaluate(rows, np.arange(len(rows)), labels, folds, kernels, len(cities))
    save_csv(args.out / "predictions.csv", [{"model": m, "run_id": r["run_id"], "city": r["city"],
             **{f"p_{c}": float(x) for c, x in zip(cities, prob[r["run_id"]])}} for m, prob in models.items() for r in rows])
    res = {"grid": GRID, "epochs": EPOCHS, "chosen": chosen, "regression_C": C,
           "contrasts": {f"{a} vs {b}": contrast(rows, models[a], models[b], cities)
                         for a, b in (("real", "perm"), ("real", "noedge"), ("real", "regression"), ("noedge", "regression"))},
           "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.out / "summary.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
