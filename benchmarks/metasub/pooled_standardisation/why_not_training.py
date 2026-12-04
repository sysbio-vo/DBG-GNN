"""Why does the primary GCN (k=4, sub-k=2) not fit its training folds?

Uses the repository's GCN_MLP and graph construction. Each variant changes one thing.
    python benchmarks/metasub/pooled_standardisation/why_not_training.py benchmarks/metasub/pooled_standardisation/data src
"""
import sys
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch
from torch_geometric.nn import global_add_pool, global_mean_pool

DATA, SRC = sys.argv[1], sys.argv[2]
sys.path.insert(0, SRC)
import model_zoo  # noqa: E402
from metasub_benchmark import features, make_graph, validate_folds  # noqa: E402
from metasub_graphs import read_cohort  # noqa: E402
from pathlib import Path  # noqa: E402

dev = "cuda"
rows = read_cohort(Path(DATA))
folds, labels, cities = validate_folds(rows)
samples = [dict(np.load(f"{DATA}/graphs/{r['run_id']}.npz")) for r in rows]
X = features(4, 2)


def graphs(weights="max"):
    out = []
    for s in samples:
        g = make_graph(s, 4, X)
        if weights == "mean1":      # same counts, scaled so the average edge weight is 1 instead of the maximum
            g.edge_weight = g.edge_weight / g.edge_weight.mean()
        out.append(g)
    return out


class Net(model_zoo.GCN_MLP):
    """Repository model with switches for dropout, pooled-vector normalisation and pooling."""
    def __init__(self, *a, p=0.5, norm=False, pool="mean", self_loops=True, **k):
        super().__init__(*a, **k)
        self.p, self.pool = p, pool
        self.norm = torch.nn.BatchNorm1d(32) if norm else None
        if not self_loops:
            for c in (self.conv1, self.conv2, self.conv3):
                c.add_self_loops = False

    def embed(self, x, ei, ew, b):
        x = self.conv1(x, ei, ew).relu()
        x = self.conv2(x, ei, ew).relu()
        x = self.conv3(x, ei, ew)
        return (global_add_pool if self.pool == "sum" else global_mean_pool)(x, b)

    def forward(self, x, ei, ew, b):
        h = self.embed(x, ei, ew, b)
        if self.norm is not None:
            h = self.norm(h)
        h = F.dropout(h, p=self.p, training=self.training)
        h = self.relu(self.lin_layer1(h)); h = self.relu(self.lin_layer2(h)); h = self.relu(self.lin_layer3(h))
        return self.lin_layer4(h)


def run(name, weights="max", epochs=500, lr=0.01, seeds=3, **kw):
    gs = graphs(weights)
    held_total, train_acc, loss_end = [], [], []
    for s in range(seeds):
        correct = 0
        for fold in range(5):
            tr, te = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
            bt = Batch.from_data_list([gs[i] for i in tr]).to(dev); be = Batch.from_data_list([gs[i] for i in te]).to(dev)
            y = torch.tensor(labels[tr], device=dev)
            m = Net(16, 4, seed=2020 + 100 * s + fold, **kw).to(dev)
            opt = torch.optim.Adam(m.parameters(), lr=lr)
            for _ in range(epochs):
                m.train(); opt.zero_grad()
                loss = F.cross_entropy(m(bt.x, bt.edge_index, bt.edge_weight, bt.batch), y); loss.backward(); opt.step()
            m.eval()
            with torch.no_grad():
                out = m(bt.x, bt.edge_index, bt.edge_weight, bt.batch)
                train_acc.append(float((out.argmax(1) == y).float().mean())); loss_end.append(float(F.cross_entropy(out, y)))
                correct += int((m(be.x, be.edge_index, be.edge_weight, be.batch).argmax(1).cpu().numpy() == labels[te]).sum())
        held_total.append(correct)
    print(f"{name:58s} train acc {np.mean(train_acc):.2f} (min {min(train_acc):.2f})  train loss {np.mean(loss_end):.2f}  held-out {held_total} of 64", flush=True)


# 1. How much of the vector that reaches the classifier differs between samples?
gs = graphs(); b = Batch.from_data_list(gs).to(dev)
m = Net(16, 4, seed=2020).to(dev).eval()
with torch.no_grad():
    h = m.embed(b.x, b.edge_index, b.edge_weight, b.batch)
print(f"pooled vector at initialisation: mean |value| {float(h.abs().mean()):.3f}; "
      f"spread between the 64 samples (std) {float(h.std(0).mean()):.4f}; ratio {float(h.std(0).mean() / h.abs().mean()):.4f}")
w = torch.stack([g.edge_weight for g in gs])
print(f"edge weights: median {float(w.median()):.3f}; a node's 4 incoming edges sum to {float(w.view(64, 4, 256).sum(1).median()):.2f} (self-loop = 1.00); "
      f"between-sample std of an edge weight, median {float(w.std(0).median()):.3f}")

run("as published")
run("no dropout", p=0.0)
run("pooled vector standardised (batch norm), dropout 0.5", norm=True)
run("pooled vector standardised, no dropout", norm=True, p=0.0)
run("edge weights scaled to mean 1 (not max 1)", weights="mean1")
run("edge weights mean 1 + pooled vector standardised", weights="mean1", norm=True)
run("edge weights mean 1 + standardised, no dropout", weights="mean1", norm=True, p=0.0)
run("as published, 5000 epochs", epochs=5000, seeds=1)
run("as published, learning rate 0.001, 5000 epochs", epochs=5000, lr=0.001, seeds=1)
