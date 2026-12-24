"""Three fast checks of whether the fixed GCN (k=4 by default, sub-k=2) has potential beyond the counts.

1. Shuffled wiring: does the de Bruijn structure matter?
2. Learning curve: does the gap to the regression close with more training swabs?
3. Abundance on the nodes: was the GCN held back by how the information is fed in?

The fixed GCN and its per-fold settings (dropout, edge scaling) and the regression's per-fold C
are those of fixed_gcn.py, read from data/results_fixed/summary_k<K>.json. They were
chosen inside the training folds. Nothing is re-tuned here.

    python benchmarks/metasub/pooled_standardisation/gcn_potential.py benchmarks/metasub/pooled_standardisation/data src [K] [canon] [shuffle] [abundance] [curve]
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Batch
from torch_geometric.nn import global_mean_pool

warnings.filterwarnings("ignore")
DATA, SRC = Path(sys.argv[1]), sys.argv[2]
sys.path.insert(0, SRC)
import model_zoo  # noqa: E402
from metasub_benchmark import features, make_graph, validate_folds  # noqa: E402
from metasub_graphs import read_cohort  # noqa: E402

K, dev = (int(sys.argv[3]) if len(sys.argv) > 3 else 4), "cuda"
OPTS = sys.argv[4:]
CANON = "canon" in OPTS
PARTS = [o for o in OPTS if o in ("shuffle", "abundance", "curve")] or ["shuffle", "abundance", "curve"]
TAG = "_canon" if CANON else ""
rows = read_cohort(DATA)
folds, labels, cities = validate_folds(rows)
samples = [dict(np.load(DATA / "graphs" / f"{r['run_id']}.npz")) for r in rows]


def revcomp_index(m):
    import itertools
    words = ["".join(w) for w in itertools.product("ACGT", repeat=m)]
    index = {w: i for i, w in enumerate(words)}
    return np.array([index[w.translate(str.maketrans("ACGT", "TGCA"))[::-1]] for w in words])


if CANON:
    for s in samples:
        for key, m in ((f"counts_{K}", K), (f"counts_{K + 1}", K + 1), (f"edges_{K}", K + 1)):
            s[key] = s[key] + s[key][revcomp_index(m)]
X = features(K, 2)
summary = json.loads((DATA / "results_fixed" / f"summary_k{K}{TAG}.json").read_text())
CHOICE, LR_C = [tuple(c) for c in summary["choice"]], summary["lr_C"]
OUT = {}


class FixedGCN(model_zoo.GCN_MLP):
    def __init__(self, *a, p=0.5, **k):
        super().__init__(*a, **k)
        self.p = p
        self.norm = torch.nn.BatchNorm1d(32)

    def embed(self, x, ei, ew, b):
        x = self.conv1(x, ei, ew).relu()
        x = self.conv2(x, ei, ew).relu()
        return global_mean_pool(self.conv3(x, ei, ew), b)

    def forward(self, x, ei, ew, b):
        h = F.dropout(self.norm(self.embed(x, ei, ew, b)), p=self.p, training=self.training)
        h = self.relu(self.lin_layer1(h)); h = self.relu(self.lin_layer2(h)); h = self.relu(self.lin_layer3(h))
        return self.lin_layer4(h)


def base_graph(i, scale):
    g = make_graph(samples[i], K, X)
    if scale == "mean1":
        g.edge_weight = g.edge_weight / g.edge_weight.mean()
    return g


def fit(train_graphs, y_train, test_graphs, seed, p):
    bt, be = Batch.from_data_list(train_graphs).to(dev), Batch.from_data_list(test_graphs).to(dev)
    y = torch.tensor(y_train, device=dev)
    m = FixedGCN(train_graphs[0].num_node_features, len(cities), seed=seed, p=p).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=0.01)
    m.train()
    for _ in range(500):
        opt.zero_grad()
        F.cross_entropy(m(bt.x, bt.edge_index, bt.edge_weight, bt.batch), y).backward()
        opt.step()
    with torch.no_grad():
        m.norm.momentum = 1.0
        m.norm(m.embed(bt.x, bt.edge_index, bt.edge_weight, bt.batch))
        m.eval()
        return m(be.x, be.edge_index, be.edge_weight, be.batch).argmax(1).cpu().numpy()


def run_cv(name, change=None, seeds=range(10), node_extra=None):
    """Five-fold run of the fixed GCN. `change(graph)` alters each graph; `node_extra(train_idx)` adds node features."""
    totals = []
    for s in seeds:
        correct = 0
        for fold in range(5):
            p, scale = CHOICE[fold]
            tr, te = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
            extra = node_extra(tr) if node_extra else None
            def build(i):
                g = base_graph(i, scale)
                if extra is not None:
                    g.x = torch.cat([g.x, torch.from_numpy(extra[i]).float()[:, None]], 1)
                return change(g) if change else g
            pred = fit([build(i) for i in tr], labels[tr], [build(i) for i in te], 2020 + 100 * s + fold, p)
            correct += int((pred == labels[te]).sum())
        totals.append(correct)
    OUT[name] = totals
    print(f"{name:58s} {totals}  mean {np.mean(totals):.1f}/64 ({np.mean(totals) / 64:.0%})", flush=True)
    return totals


print(f"settings per fold (dropout, edge scaling): {CHOICE}; regression C per fold: {LR_C}\n")
if "shuffle" in PARTS:
    print("1. SHUFFLED WIRING (ten runs each: for the shuffles, two random shuffles x five seeds)")
    run_cv("true de Bruijn wiring (reference)")
n_edges, n_nodes = 4 ** (K + 1), 4 ** K
for label, maker in () if "shuffle" not in PARTS else (
    ("edge weights moved to random edges", lambda rng: (lambda perm: lambda g: setattr(g, "edge_weight", g.edge_weight[perm]) or g)(torch.from_numpy(rng.permutation(n_edges)))),
    ("edges rewired to random target nodes", lambda rng: (lambda sig: lambda g: setattr(g, "edge_index", torch.stack([g.edge_index[0], sig[g.edge_index[1]]])) or g)(torch.from_numpy(rng.permutation(n_nodes)))),
    ("node features moved to random nodes", lambda rng: (lambda tau: lambda g: setattr(g, "x", g.x[tau]) or g)(torch.from_numpy(rng.permutation(n_nodes)))),
    ("all node features identical (no k-mer identity)", lambda rng: lambda g: setattr(g, "x", torch.ones_like(g.x)) or g),
):
    tot = []
    for shuffle in range(2):
        change = maker(np.random.default_rng(100 + shuffle))
        tot += run_cv(f"   {label}, shuffle {shuffle + 1}", change, seeds=range(5))
    OUT[label] = tot
    print(f"{label:58s} mean {np.mean(tot):.1f}/64 ({np.mean(tot) / 64:.0%}), range {min(tot)}-{max(tot)}\n", flush=True)

abund = np.stack([s[f"counts_{K}"].astype(np.float64) for s in samples])
rel = abund / abund.mean(1, keepdims=True)                       # each node's k-mer abundance, mean 1 within a sample
if "abundance" in PARTS:
    print("3. ABUNDANCE ON THE NODES (ten seeds each)")
    run_cv("node feature added: k-mer abundance (mean 1)", node_extra=lambda tr: rel)
logr = np.log(abund / abund.sum(1, keepdims=True)); clr = logr - logr.mean(1, keepdims=True)
if "abundance" in PARTS:
    run_cv("node feature added: abundance, log-ratio standardised", node_extra=lambda tr: (clr - clr[tr].mean(0)) / clr[tr].std(0))

if "curve" in PARTS:
    print("\n2. LEARNING CURVE (training swabs drawn at random, equal numbers per city; five draws per size)")
counts5 = np.stack([s[f"counts_{K + 1}"].astype(np.float64) for s in samples])
if CANON:
    counts5 = counts5[:, np.arange(4 ** (K + 1)) <= revcomp_index(K + 1)]
P5 = counts5 / counts5.sum(1, keepdims=True); CLR5 = np.log(P5) - np.log(P5).mean(1, keepdims=True)
curve = {}
for per_city in (4, 8, 12) if "curve" in PARTS else ():
    g_tot, r_tot = [], []
    for draw in range(5):
        rng = np.random.default_rng(500 + draw); g_ok = r_ok = 0
        for fold in range(5):
            p, scale = CHOICE[fold]
            te = np.flatnonzero(folds == fold)
            tr = np.concatenate([rng.choice(np.flatnonzero((folds != fold) & (labels == c)), per_city, replace=False) for c in range(4)])
            pred = fit([base_graph(i, scale) for i in tr], labels[tr], [base_graph(i, scale) for i in te], 2020 + 100 * draw + fold, p)
            g_ok += int((pred == labels[te]).sum())
            lr = make_pipeline(StandardScaler(), LogisticRegression(C=LR_C[fold], max_iter=5000)).fit(CLR5[tr], labels[tr])
            r_ok += int((lr.predict(CLR5[te]) == labels[te]).sum())
        g_tot.append(g_ok); r_tot.append(r_ok)
    curve[4 * per_city] = {"gcn": g_tot, "regression": r_tot}
    print(f"   {4 * per_city:2d} training swabs: fixed GCN {g_tot} mean {np.mean(g_tot):.1f}/64 ({np.mean(g_tot) / 64:.0%});  "
          f"tuned regression {r_tot} mean {np.mean(r_tot):.1f}/64 ({np.mean(r_tot) / 64:.0%});  gap {np.mean(g_tot) - np.mean(r_tot):+.1f}", flush=True)
if "curve" in PARTS:
  print(f"   all (~51) training swabs: fixed GCN mean {np.mean(summary['gcn_correct_per_seed']):.1f}/64; tuned regression {summary['tuned_lr_correct']}/64;  "
      f"gap {np.mean(summary['gcn_correct_per_seed']) - summary['tuned_lr_correct']:+.1f}")
OUT["learning_curve"] = curve
name = f"gcn_potential_k{K}{TAG}" + ("" if len(PARTS) == 3 else "_" + "_".join(PARTS)) + ".json"
json.dump(OUT, open(DATA / "results_fixed" / name, "w"), indent=1)
print(f"\nsaved data/results_fixed/{name}")
