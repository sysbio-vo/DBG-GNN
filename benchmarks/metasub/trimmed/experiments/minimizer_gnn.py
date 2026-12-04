"""Does read-level minimizer adjacency help a GCN predict the city? (64 trimmed swabs, 5 location folds)

Graphs come from minimizer_graphs.py. Every swab's graph uses the same node set U (minimizers
seen in any swab). Node input: the swab's depth-normalised log abundance of that minimizer,
standardised per node with training-fold statistics (the "training fix": sample-specific signal
lives on the nodes, not only in edge weights), plus the minimizer's 2-mer composition.
Edges: minimizer adjacencies seen >= 2 times in the swab (pre-declared), weight log1p(count).

Configurations (identical model and training; only the wiring differs):
  gcn_real      - the swab's own adjacency
  gcn_shuffled  - same edge weights, endpoints relabelled by one fixed permutation of U
  gcn_noedge    - no edges (self-loops only): a per-node MLP with the same readout
Kernel logistic-regression baselines (C by inner location-fold CV, as in large_k_baselines.py):
  nodes_std     - standardised log minimizer counts
  nodes_cos / edges_cos / edges2_cos - cosine kernel on log counts of nodes / all edges / edges seen >= 2
Hyper-parameters are fixed in advance; held-out swabs are never used for any choice.
"""
import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GCNConv, global_max_pool, global_mean_pool

from large_k_baselines import fit_klr, paired_contrast, predict_klr, save_csv, select_C

SEED = 2020
M = 9  # overwritten from the graph files
IDENTITY = False
HIDDEN, LAYERS, EPOCHS, LR, WD, DROPOUT, GRAPHS_PER_STEP, N_SEEDS = 32, 3, 200, 1e-3, 1e-4, 0.5, 8, 3
CONFIGS = ("gcn_real", "gcn_shuffled", "gcn_noedge")


class MinimizerGCN(nn.Module):
    """identity=True adds a learned embedding per minimizer (node identity), giving the GCN the
    per-feature capacity of a linear count model; message passing then adds adjacency."""
    def __init__(self, n_in, n_classes, n_nodes=None, identity=False):
        super().__init__()
        self.inp = nn.Linear(n_in, HIDDEN)
        self.identity = nn.Embedding(n_nodes, HIDDEN) if identity else None
        if identity:
            nn.init.normal_(self.identity.weight, std=0.1)
        self.convs = nn.ModuleList(GCNConv(HIDDEN, HIDDEN) for _ in range(LAYERS))
        self.norms = nn.ModuleList(nn.LayerNorm(HIDDEN) for _ in range(LAYERS))
        self.head = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(2 * HIDDEN, HIDDEN), nn.ReLU(),
                                  nn.Linear(HIDDEN, n_classes))

    def forward(self, x, edge_index, edge_weight, batch):
        h = self.inp(x)
        if self.identity is not None:
            # identity embedding scaled by the node's standardised abundance (column 0)
            ids = torch.arange(x.shape[0], device=x.device) % self.identity.num_embeddings
            h = h + x[:, :1] * self.identity(ids)
        h = F.relu(h)
        for conv, norm in zip(self.convs, self.norms):
            h = norm(h + F.relu(conv(h, edge_index, edge_weight)))
        return self.head(torch.cat([global_mean_pool(h, batch), global_max_pool(h, batch)], 1))


def composition(ids):
    digits = np.stack([(ids >> (2 * (M - 1 - j))) & 3 for j in range(M)], 1)
    out = np.zeros((len(ids), 16), dtype=np.float32)
    for j in range(M - 1):
        np.add.at(out, (np.arange(len(ids)), digits[:, j] * 4 + digits[:, j + 1]), 1)
    return out / (M - 1)


def load(graph_dir, rows):
    global M
    graphs = [dict(np.load(graph_dir / f"{r['run_id']}.npz")) for r in rows]
    M = int(graphs[0]["m"])
    counts = np.stack([g["node_counts"] for g in graphs]).astype(np.float64)
    universe = np.flatnonzero(counts.sum(0) > 0)
    totals = counts.sum(1, keepdims=True)
    logab = np.log1p(counts[:, universe] * totals.mean() / totals).astype(np.float32)
    return graphs, universe, logab


def edge_sets(graphs, universe, permutation):
    index = np.full(4 ** M, -1, dtype=np.int64)
    index[universe] = np.arange(universe.size)
    out = {c: [] for c in CONFIGS}
    for g in graphs:
        keep = g["edge_counts"] >= 2
        src, dst = index[g["src"][keep]], index[g["dst"][keep]]
        w = torch.from_numpy(np.log1p(g["edge_counts"][keep]).astype(np.float32))
        real = torch.from_numpy(np.stack([src, dst]))
        out["gcn_real"].append((real, w))
        out["gcn_shuffled"].append((torch.from_numpy(np.stack([permutation[src], permutation[dst]])), w))
        out["gcn_noedge"].append((torch.zeros((2, 0), dtype=torch.long), torch.zeros(0)))
    return out


def gpu_edges(edges, n_nodes, device):
    """Pre-load every graph's edges on the device; all graphs share the node set U."""
    return [(e.to(device), w.to(device)) for e, w in edges]


def make_batch(x_dev, edges_dev, idx, n_nodes):
    x = x_dev[idx].reshape(-1, x_dev.shape[2])
    ei = torch.cat([edges_dev[i][0] + j * n_nodes for j, i in enumerate(idx)], 1)
    ew = torch.cat([edges_dev[i][1] for i in idx])
    batch = torch.arange(len(idx), device=x.device).repeat_interleave(n_nodes)
    return x, ei, ew, batch


def train_eval(x_dev, edges_dev, labels, train, held, n_classes, seed, device):
    torch.manual_seed(seed)
    n_nodes = x_dev.shape[1]
    model = MinimizerGCN(x_dev.shape[2], n_classes, n_nodes, IDENTITY).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    y = torch.tensor(labels, device=device)
    rng = np.random.default_rng(seed)
    trace = []
    for epoch in range(EPOCHS):
        model.train()
        order = rng.permutation(train)
        total, right = 0.0, 0
        for start in range(0, len(order), GRAPHS_PER_STEP):
            idx = order[start:start + GRAPHS_PER_STEP]
            logits = model(*make_batch(x_dev, edges_dev, idx, n_nodes))
            loss = F.cross_entropy(logits, y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
            right += int((logits.argmax(1) == y[idx]).sum())
        trace.append((total / len(order), right / len(order)))
    model.eval()
    probs = []
    with torch.no_grad():
        for start in range(0, len(held), GRAPHS_PER_STEP):
            idx = held[start:start + GRAPHS_PER_STEP]
            probs.append(model(*make_batch(x_dev, edges_dev, idx, n_nodes)).softmax(1).cpu().numpy())
    return np.concatenate(probs), trace


def sparse_log_counts(keys_per_sample, counts_per_sample):
    allkeys = np.concatenate(keys_per_sample)
    _, col = np.unique(allkeys, return_inverse=True)
    rowi = np.repeat(np.arange(len(keys_per_sample)), [k.size for k in keys_per_sample])
    X = sp.csr_matrix((np.log1p(np.concatenate(counts_per_sample)).astype(np.float64), (rowi, col)))
    K = (X @ X.T).toarray()
    d = np.sqrt(np.diag(K))
    return K / np.outer(d, d)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--graphs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--identity", action="store_true", help="add a learned per-minimizer embedding")
    ap.add_argument("--skip-gnn", action="store_true", help="kernel baselines only")
    args = ap.parse_args()
    global M, IDENTITY
    IDENTITY = args.identity
    (args.out / "folds").mkdir(parents=True, exist_ok=True)
    torch.use_deterministic_algorithms(True, warn_only=True)
    rows = list(csv.DictReader((args.data / "cohort.csv").open(newline="")))
    cities = sorted({r["city"] for r in rows})
    labels = np.array([cities.index(r["city"]) for r in rows])
    folds = np.array([int(r["fold"]) for r in rows])
    graphs, universe, logab = load(args.graphs, rows)
    permutation = np.random.default_rng(SEED).permutation(universe.size)
    edges = edge_sets(graphs, universe, permutation)
    comp = composition(universe)
    print(f"|U| = {universe.size:,} minimizers; median edges (>=2) per swab "
          f"{int(np.median([e[1].numel() for e in edges['gcn_real']])):,}", flush=True)

    # ---- kernel baselines
    t = time.monotonic()
    kern = {"nodes_cos": sparse_log_counts([np.flatnonzero(g["node_counts"]) for g in graphs],
                                           [g["node_counts"][g["node_counts"] > 0] for g in graphs]),
            "edges_cos": sparse_log_counts([g["src"].astype(np.int64) * 4 ** M + g["dst"] for g in graphs],
                                           [g["edge_counts"] for g in graphs]),
            "edges2_cos": sparse_log_counts([(g["src"].astype(np.int64) * 4 ** M + g["dst"])[g["edge_counts"] >= 2] for g in graphs],
                                            [g["edge_counts"][g["edge_counts"] >= 2] for g in graphs])}
    print(f"kernels built in {time.monotonic() - t:.0f}s", flush=True)
    predictions, train_log = [], []
    for fold in range(5):
        train, held = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        mu, sd = logab[train].mean(0), logab[train].std(0)
        z = np.where(sd > 0, (logab - mu) / np.where(sd > 0, sd, 1), 0).astype(np.float32)
        z = np.clip(z, -10, 10)
        Zs = z[:, sd > 0].astype(np.float64)
        kern["nodes_std"] = Zs @ Zs.T / np.mean(np.einsum("ij,ij->i", Zs[train], Zs[train]))
        for name in ("nodes_std", "nodes_cos", "edges_cos", "edges2_cos"):
            K = kern[name]
            C, _ = select_C(K, labels, folds, train, len(cities))
            prob = predict_klr(K[np.ix_(held, train)], fit_klr(K[np.ix_(train, train)], labels[train], C, len(cities)))
            for j, i in enumerate(held):
                predictions.append({"model": name, "seed": "", "fold": fold, "run_id": rows[i]["run_id"],
                                    "city": rows[i]["city"], "site": rows[i]["site"],
                                    **{f"p_{c}": float(p) for c, p in zip(cities, prob[j])}})
            print(f"fold {fold} {name}: C={C:g}", flush=True)
        x_dev = torch.from_numpy(np.concatenate([z[:, :, None], np.broadcast_to(comp, (len(rows),) + comp.shape)], 2)).to(args.device)
        for config in () if args.skip_gnn else CONFIGS:
            edges_dev = gpu_edges(edges[config], universe.size, args.device)
            for s in range(N_SEEDS):
                shard = args.out / "folds" / f"{config}__seed{s}__fold{fold}.json"
                if shard.exists():
                    rec = json.loads(shard.read_text())
                else:
                    t = time.monotonic()
                    prob, trace = train_eval(x_dev, edges_dev, labels, train, held, len(cities),
                                             SEED + 100 * s + fold, args.device)
                    rec = {"prob": prob.tolist(), "trace": trace, "seconds": time.monotonic() - t}
                    shard.write_text(json.dumps(rec))
                    print(f"fold {fold} {config} seed {s}: final train loss {trace[-1][0]:.3f}, "
                          f"train acc {trace[-1][1]:.2f}, {rec['seconds']:.0f}s", flush=True)
                train_log.append({"model": config, "seed": s, "fold": fold, "final_train_loss": rec["trace"][-1][0],
                                  "final_train_acc": rec["trace"][-1][1], "seconds": rec["seconds"]})
                for j, i in enumerate(held):
                    predictions.append({"model": config, "seed": s, "fold": fold, "run_id": rows[i]["run_id"],
                                        "city": rows[i]["city"], "site": rows[i]["site"],
                                        **{f"p_{c}": float(p) for c, p in zip(cities, rec["prob"][j])}})

    # ---- metrics: GCNs per seed and as a 3-seed probability-averaged ensemble
    metrics, correct = [], {}
    def score(name, recs):
        by = {}
        for r in recs:
            by.setdefault(r["run_id"], []).append([r[f"p_{c}"] for c in cities])
        truth = {r["run_id"]: r["city"] for r in rows}
        ok = {k: int(cities[int(np.mean(v, 0).argmax())] == truth[k]) for k, v in by.items()}
        assert len(ok) == len(rows)
        correct[name] = ok
        per_city = {c: sum(ok[r["run_id"]] for r in rows if r["city"] == c) for c in cities}
        metrics.append({"model": name, "correct": sum(ok.values()), "n": len(ok), **{f"correct_{c}": v for c, v in per_city.items()}})
    for name in ("nodes_std", "nodes_cos", "edges_cos", "edges2_cos"):
        score(name, [p for p in predictions if p["model"] == name])
    for config in () if args.skip_gnn else CONFIGS:
        for s in range(N_SEEDS):
            score(f"{config}/seed{s}", [p for p in predictions if p["model"] == config and p["seed"] == s])
        score(f"{config}/ensemble", [p for p in predictions if p["model"] == config])
    contrasts = {
        "gcn_real vs gcn_shuffled (does true adjacency help?)": ("gcn_real/ensemble", "gcn_shuffled/ensemble"),
        "gcn_real vs gcn_noedge (do edges help at all?)": ("gcn_real/ensemble", "gcn_noedge/ensemble"),
        "gcn_real vs nodes_std (GCN vs linear model on the same node signal)": ("gcn_real/ensemble", "nodes_std"),
        "edges_cos vs nodes_cos (adjacency counts vs node counts, linear)": ("edges_cos", "nodes_cos"),
        "edges2_cos vs nodes_cos": ("edges2_cos", "nodes_cos"),
    }
    out = {label: {"a": a, "b": b, **paired_contrast(rows, correct[a], correct[b])}
           for label, (a, b) in contrasts.items() if a in correct and b in correct}
    save_csv(args.out / "predictions.csv", predictions)
    save_csv(args.out / "metrics.csv", metrics)
    save_csv(args.out / "training.csv", train_log)
    summary = {"contrasts": out, "universe": int(universe.size),
               "hyperparameters": dict(hidden=HIDDEN, layers=LAYERS, epochs=EPOCHS, lr=LR, weight_decay=WD,
                                       dropout=DROPOUT, graphs_per_step=GRAPHS_PER_STEP, seeds=N_SEEDS,
                                       min_edge_count=2, m=M, w=int(graphs[0]["w"]), identity=IDENTITY),
               "torch": torch.__version__, "device": torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
               "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for r in metrics:
        print(f"{r['model']:24s} {r['correct']:2d}/64", flush=True)
    for label, v in out.items():
        print(f"{label}: {100 * v['diff']:+.1f} pp [{100 * v['ci_low']:+.1f}, {100 * v['ci_high']:+.1f}]", flush=True)


if __name__ == "__main__":
    main()
