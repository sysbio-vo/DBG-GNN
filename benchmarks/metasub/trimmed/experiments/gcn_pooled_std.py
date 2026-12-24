"""Pooled-standardisation GCN (fixed_gcn.py, branch pooled-standardisation) with edge controls, on this benchmark's graphs.

That variant standardises the pooled graph vector (batch normalisation, training-fold statistics at prediction) and chooses
dropout (0.5, 0) and edge scaling (maximum 1, mean 1) by inner-fold accuracy, ties to the earlier setting; Adam 0.01, 500 epochs.
Conditions, each tuned separately (3 seeds per inner fit) and refitted with 10 seeds:
  edges_real, edges_perm  - its own inputs: sub-2-mer node features, sample signal in the edge weights only. Without edges
                            this network would receive nothing that differs between samples, hence:
  full_real, full_perm, full_noedge - the same network with the standardised node inputs of dbg_gcn_fixed.py.
perm = the same edges with node labels permuted (one fixed permutation). Models are trained as stacked parameters
(gcn_tuned.Stack); --check compares this with fixed_gcn.py's own network trained alone. Resumable.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch_geometric.data import Batch, Data

import gcn_tuned as G
from large_k_baselines import save_csv
from review_stats import contrast, per_sample

CONDITIONS = ("edges_real", "edges_perm", "full_real", "full_perm", "full_noedge")
GRID = [(0.5, "max"), (0.5, "mean1"), (0.0, "max"), (0.0, "mean1")]
EPOCHS, INNER_SEEDS, FINAL_SEEDS = 500, 3, 10


class NormStack(G.Stack):
    def __init__(self, n_in, n_classes, seeds, dropout, device):
        super().__init__(n_in, n_classes, seeds, [dict(lr=0.01, wd=0.0, dropout=p) for p in dropout], device)
        dtype = next(iter(self.P.values())).dtype
        for name, value in (("norm.weight", 1.0), ("norm.bias", 0.0)):
            self.P[name] = torch.full((self.M, 32), value, device=device, dtype=dtype, requires_grad=True)
            self.m[name], self.v[name] = (torch.zeros_like(self.P[name]) for _ in range(2))

    def embed(self, S, x, n_graphs):
        H = x[:, None, :].expand(-1, self.M, -1)
        H = self.conv(S, H, 1).relu()
        H = self.conv(S, H, 2).relu()
        H = self.conv(S, H, 3)
        return H.view(n_graphs, -1, self.M, H.shape[2]).mean(1).transpose(0, 1)      # model x graph x hidden

    def head(self, H, mean, var, train):
        H = (H - mean) / (var + 1e-5).sqrt() * self.P["norm.weight"][:, None] + self.P["norm.bias"][:, None]
        if train:
            keep = (1 - self.drop[:, None, None]).to(H.dtype)
            H = H * (torch.rand(H.shape, device=H.device, generator=self.gen) < keep) / keep
        for i in (1, 2, 3, 4):
            H = torch.baddbmm(self.P[f"lin_layer{i}.bias"][:, None], H, self.P[f"lin_layer{i}.weight"].transpose(1, 2))
            H = H.relu() if i < 4 else H
        return H


def fit(tr, te, y, n_train, n_test, n_classes, seeds, dropout, device, epochs=EPOCHS):
    st = NormStack(tr[1].shape[1], n_classes, seeds, dropout, device)
    for _ in range(epochs):
        H = st.embed(*tr, n_train)
        logits = st.head(H, H.mean(1, keepdim=True), H.var(1, unbiased=False, keepdim=True), True)
        st.step(F.cross_entropy(logits.reshape(-1, n_classes), y.repeat(st.M), reduction="none").view(st.M, -1).mean(1).sum())
    with torch.no_grad():
        H = st.embed(*tr, n_train)
        mean, var = H.mean(1, keepdim=True), H.var(1, unbiased=True, keepdim=True)    # as BatchNorm1d stores them
        acc = (st.head(H, mean, var, False).argmax(2) == y).float().mean(1)
        return st.head(st.embed(*te, n_test), mean, var, False).softmax(2).cpu().numpy(), acc.cpu().numpy()


def graphs(samples, k, train, condition, scale):
    """Graphs of G.build for this condition with fixed_gcn.py's edge scaling; edges_* keep its raw sub-2-mer features only."""
    kind, wiring = condition.split("_")
    out = []
    for g in G.build(samples, k, train)[f"gcn_{wiring}"]:
        w = g.edge_weight / g.edge_weight.mean() if scale == "mean1" and wiring != "noedge" else g.edge_weight
        x = g.x if kind == "full" else torch.from_numpy(G.features(k, G.SUB_K).astype(np.float32))
        out.append(Data(x=x, edge_index=g.edge_index, edge_weight=w))
    return out


def tensors(gs, ids, device):
    b = Batch.from_data_list([gs[i] for i in ids]).to(device)
    return b, (G.operator(b, device), b.x)


def check(samples, k, labels, folds, n_classes, device, epochs=40):
    import model_zoo
    from torch_geometric.nn import global_mean_pool

    class FixedGCN(model_zoo.GCN_MLP):                         # copied from fixed_gcn.py, dropout 0
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.norm = torch.nn.BatchNorm1d(32)

        def embed(self, x, ei, ew, b):
            x = self.conv1(x, ei, ew).relu()
            x = self.conv2(x, ei, ew).relu()
            return global_mean_pool(self.conv3(x, ei, ew), b)

        def forward(self, x, ei, ew, b):
            h = self.norm(self.embed(x, ei, ew, b))
            for layer in (self.lin_layer1, self.lin_layer2, self.lin_layer3):
                h = layer(h).relu()
            return self.lin_layer4(h)

    train, held = np.flatnonzero(folds != 0), np.flatnonzero(folds == 0)
    y = torch.tensor(labels[train], device=device)
    for cond in CONDITIONS:
        gs = graphs(samples, k, train, cond, "mean1")
        trb, teb = tensors(gs, train, device)[0], tensors(gs, held, device)[0]
        D = torch.float64
        S64 = []                                               # edge normalisation in float64 too: training amplifies rounding
        for z in (trb, teb):
            ei, w = G.gcn_norm(z.edge_index, z.edge_weight.to(D), z.num_nodes, add_self_loops=True, dtype=D)
            S64.append((torch.sparse_coo_tensor(torch.stack([ei[1], ei[0]]), w, (z.num_nodes,) * 2, device=device).coalesce().to_sparse_csr(), z.x.to(D)))
        torch.set_default_dtype(D)
        got, _ = fit(*S64, y, len(train), len(held), n_classes, [2020, 2120], [0.0, 0.0], device, epochs)
        m = FixedGCN(trb.x.shape[1], n_classes, seed=2120).to(device)
        opt = torch.optim.Adam(m.parameters(), lr=0.01)
        a, b = [(z.x.to(D), z.edge_index, z.edge_weight.to(D), z.batch) for z in (trb, teb)]
        m.train()
        for _ in range(epochs):
            opt.zero_grad()
            F.cross_entropy(m(*a), y).backward()
            opt.step()
        with torch.no_grad():
            m.norm.momentum = 1.0
            m.norm(m.embed(*a))
            m.eval()
            p = m(*b).softmax(1).cpu().numpy()
        torch.set_default_dtype(torch.float32)
        print(f"check k={k} {cond}: max |difference in probability| after {epochs} epochs {np.abs(p - got[1]).max():.1e}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for a in ("--data", "--step3", "--out"):
        ap.add_argument(a, type=Path, required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    k, dev = args.k, args.device
    rows = list(csv.DictReader((args.data / "cohort.csv").open(newline="")))
    cities = sorted({r["city"] for r in rows})
    labels = np.array([cities.index(r["city"]) for r in rows])
    folds = np.array([int(r["fold"]) for r in rows])
    samples = []
    for r in rows:
        with np.load(args.data / "graphs" / f"{r['run_id']}.npz") as z:
            samples.append({key: z[key] for key in (f"counts_{k}", f"edges_{k}")})
    if args.check:
        check(samples, k, labels, folds, len(cities), dev)
        return
    path = args.out / f"fits_k{k}.jsonl"
    recs = {}
    if path.exists():
        for line in path.open():
            try:
                r = json.loads(line)
                recs[r["key"]] = r
            except json.JSONDecodeError:
                continue
    models, chosen = {}, {}
    with path.open("a") as log:
        def run(key, cond, scale, train, held, seeds, dropout):
            if key not in recs:
                t = time.monotonic()
                gs = graphs(samples, k, train, cond, scale)
                tr, te = tensors(gs, train, dev)[1], tensors(gs, held, dev)[1]
                p, acc = fit(tr, te, torch.tensor(labels[train], device=dev), len(train), len(held), len(cities), seeds, dropout, dev)
                recs[key] = {"key": key, "p": p.tolist(), "train_acc": acc.tolist()}
                log.write(json.dumps(recs[key]) + "\n")
                log.flush()
                print(f"{key}: train acc {np.median(acc):.2f} ({time.monotonic() - t:.0f}s)", flush=True)
            return np.array(recs[key]["p"])

        for cond in CONDITIONS:
            for f in range(5):
                correct = np.zeros(len(GRID), dtype=int)
                for h in [x for x in range(5) if x != f]:
                    train, held = np.flatnonzero((folds != f) & (folds != h)), np.flatnonzero(folds == h)
                    for scale in ("max",) if cond.endswith("noedge") else ("max", "mean1"):
                        P = run(f"inner|{k}|{cond}|{f}|{h}|{scale}", cond, scale, train, held,
                                [7000 + f + 100 * s for s in range(INNER_SEEDS)] * 2, [0.5] * INNER_SEEDS + [0.0] * INNER_SEEDS)
                        for j, p in enumerate((0.5, 0.0)):
                            correct[GRID.index((p, scale))] += (P[j * INNER_SEEDS:(j + 1) * INNER_SEEDS].mean(0).argmax(1) == labels[held]).sum()
                p, scale = GRID[int(np.argmax(correct))]
                chosen[f"{cond}|fold{f}"] = {"dropout": p, "scale": scale, "inner_correct": correct.tolist()}
                train, held = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
                models.setdefault(cond, {})[f] = run(f"final|{k}|{cond}|{f}|{p}|{scale}", cond, scale, train, held,
                                                     [2020 + 100 * s + f for s in range(FINAL_SEEDS)], [p] * FINAL_SEEDS)
    seeds = {c: [int(sum((P[f][s].argmax(1) == labels[folds == f]).sum() for f in range(5))) for s in range(FINAL_SEEDS)] for c, P in models.items()}
    prob = {c: {rows[i]["run_id"]: P[f].mean(0)[j] for f in range(5) for j, i in enumerate(np.flatnonzero(folds == f))} for c, P in models.items()}
    for m in (f"counts_{k}", f"counts_{k + 1}"):
        prob[m] = {p["run_id"]: np.array([float(p[f"p_{c}"]) for c in cities])
                   for p in csv.DictReader((args.step3 / "predictions.csv").open()) if p["model"] == m}
    save_csv(args.out / f"predictions_k{k}.csv", [{"model": m, "run_id": r["run_id"], "city": r["city"],
             **{f"p_{c}": float(x) for c, x in zip(cities, q[r["run_id"]])}} for m, q in prob.items() for r in rows])
    pairs = [("edges_real", "edges_perm"), ("full_real", "full_perm"), ("full_real", "full_noedge"), ("edges_real", "full_noedge"),
             *((a, m) for a in ("edges_real", "full_real", "full_noedge") for m in (f"counts_{k}", f"counts_{k + 1}"))]
    res = {"k": k, "chosen": chosen, "per_seed_correct": seeds, "mean_correct": {c: float(np.mean(s)) for c, s in seeds.items()},
           "ensemble_correct": {m: int(per_sample(rows, q, cities)[0].sum()) for m, q in prob.items()},
           "contrasts": {f"{a} vs {b}": contrast(rows, prob[a], prob[b], cities) for a, b in pairs}}
    (args.out / f"summary_k{k}.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({x: res[x] for x in ("mean_correct", "ensemble_correct")}), flush=True)


if __name__ == "__main__":
    main()
