"""Fixed GCN versus count baselines, with all choices made inside the training folds.

Fix (declared before running): the pooled vector is standardised with training-fold statistics
before the classifier head. Two settings are selected per outer fold by inner cross-validation
over the four remaining station-grouped folds: dropout (0.5 as published, or 0) and edge-weight
scaling (maximum 1 as published, or mean 1). Everything else is as published: repository
GCN_MLP, Adam, learning rate 0.01, 500 epochs, full batch, final-epoch predictions.

    python benchmarks/metasub/pooled_standardisation/fixed_gcn.py benchmarks/metasub/pooled_standardisation/data src K [canon] [log]
"""
import csv
import itertools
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
DATA, SRC, K = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
WITH_LOG = "log" in sys.argv[4:]        # also offer log-scaled edge weights to the inner CV
CANON = "canon" in sys.argv[4:]         # count both strands: a word and its reverse complement share one count
TAG = ("_canon" if CANON else "") + ("_withlog" if WITH_LOG else "")
SEEDS = 10
sys.path.insert(0, SRC)
import model_zoo  # noqa: E402
from metasub_benchmark import features, make_graph, validate_folds  # noqa: E402
from metasub_graphs import read_cohort  # noqa: E402

dev = "cuda"
rows = read_cohort(DATA)
folds, labels, cities = validate_folds(rows)
runs = [r["run_id"] for r in rows]
samples = [dict(np.load(DATA / "graphs" / f"{r}.npz")) for r in runs]


def revcomp_index(m):
    words = ["".join(w) for w in itertools.product("ACGT", repeat=m)]
    index = {w: i for i, w in enumerate(words)}
    return np.array([index[w.translate(str.maketrans("ACGT", "TGCA"))[::-1]] for w in words])


if CANON:      # same graph, edge weights and counts symmetrised over the two strands
    for s in samples:
        for key, m in ((f"counts_{K}", K), (f"counts_{K + 1}", K + 1), (f"edges_{K}", K + 1)):
            s[key] = s[key] + s[key][revcomp_index(m)]
X = features(K, 2)
GRID = [(0.5, "max"), (0.5, "mean1"), (0.0, "max"), (0.0, "mean1")]   # published settings first; ties go to the earlier entry
if WITH_LOG:
    GRID += [(0.5, "log"), (0.0, "log")]
OUT = DATA / "results_fixed"
OUT.mkdir(exist_ok=True)


def graphs(scale):
    out = []
    for s in samples:
        g = make_graph(s, K, X)
        if scale == "mean1":
            g.edge_weight = g.edge_weight / g.edge_weight.mean()
        if scale == "log":          # log of the count, rescaled to mean 1; stays positive, as edge weights must
            w = torch.log(torch.from_numpy(s[f"edges_{K}"][np.flatnonzero(s[f"edges_{K}"])].astype(np.float32)))
            g.edge_weight = w / w.mean()
        out.append(g)
    return out


GRAPHS = {scale: graphs(scale) for scale in sorted({c[1] for c in GRID})}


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


def fit(tr, te, seed, p, scale):
    gs = GRAPHS[scale]
    bt = Batch.from_data_list([gs[i] for i in tr]).to(dev)
    be = Batch.from_data_list([gs[i] for i in te]).to(dev)
    y = torch.tensor(labels[tr], device=dev)
    m = FixedGCN(X.shape[1], len(cities), seed=seed, p=p).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=0.01)
    m.train()
    for _ in range(500):
        opt.zero_grad()
        F.cross_entropy(m(bt.x, bt.edge_index, bt.edge_weight, bt.batch), y).backward()
        opt.step()
    with torch.no_grad():                      # set the normalisation to the exact training-fold statistics
        m.norm.momentum = 1.0
        m.norm(m.embed(bt.x, bt.edge_index, bt.edge_weight, bt.batch))
        m.eval()
        train_acc = float((m(bt.x, bt.edge_index, bt.edge_weight, bt.batch).argmax(1) == y).float().mean())
        prob = m(be.x, be.edge_index, be.edge_weight, be.batch).softmax(1).cpu().numpy()
    return train_acc, prob


def inner_score(outer, candidates, score):
    """Station-grouped inner CV over the four folds that are not held out."""
    inner = [f for f in range(5) if f != outer]
    totals = []
    for cand in candidates:
        correct = 0
        for v in inner:
            tr = np.flatnonzero((folds != outer) & (folds != v)); va = np.flatnonzero(folds == v)
            correct += score(cand, tr, va)
        totals.append(correct)
    return totals


# ---- count baseline with scaling fixed and C chosen inside the training folds
counts = np.stack([s[f"counts_{K + 1}"].astype(float) for s in samples])
if CANON:      # one feature per word/reverse-complement pair
    counts = counts[:, np.arange(4 ** (K + 1)) <= revcomp_index(K + 1)]
P = counts / counts.sum(1, keepdims=True)
CLR = np.log(P) - np.log(P).mean(1, keepdims=True)
CS = [0.001, 0.01, 0.1, 1.0]
lr_model = lambda C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
lr_prob = np.zeros((64, 4)); lr_choice = []
for outer in range(5):
    tot = inner_score(outer, CS, lambda C, tr, va: int((lr_model(C).fit(CLR[tr], labels[tr]).predict(CLR[va]) == labels[va]).sum()))
    C = CS[int(np.argmax(tot))]; lr_choice.append(C)
    tr, te = np.flatnonzero(folds != outer), np.flatnonzero(folds == outer)
    lr_prob[te] = lr_model(C).fit(CLR[tr], labels[tr]).predict_proba(CLR[te])
lr_ok = lr_prob.argmax(1) == labels
print(f"k={K}{TAG}: tuned {K + 1}-mer regression ({counts.shape[1]} features): C per fold {lr_choice}; held-out {int(lr_ok.sum())}/64", flush=True)

pub = {(p["model"], p["run_id"]): p["city"] == p["predicted"] for p in csv.DictReader(open(DATA / "results" / "predictions.csv"))}
pub_lr = np.array([pub[(f"counts_{K + 1}mer", r)] for r in runs])
pub_gcn = np.array([pub[(f"gcn_k{K}_s2", r)] for r in runs])
print(f"k={K}: as published on clean reads: {K + 1}-mer regression {int(pub_lr.sum())}/64, GCN {int(pub_gcn.sum())}/64", flush=True)

# ---- fixed GCN: choose dropout and edge scaling per outer fold, then ten seeds
choice = []
for outer in range(5):
    tot = inner_score(outer, GRID, lambda c, tr, va: int((fit(tr, va, 7000 + outer, *c)[1].argmax(1) == labels[va]).sum()))
    choice.append(GRID[int(np.argmax(tot))])
    print(f"k={K}: outer fold {outer}: inner-CV correct for {GRID} = {tot} -> chosen {choice[-1]}", flush=True)

prob = np.zeros((SEEDS, 64, 4)); train_acc = np.zeros((SEEDS, 5))
for s in range(SEEDS):
    for outer in range(5):
        tr, te = np.flatnonzero(folds != outer), np.flatnonzero(folds == outer)
        train_acc[s, outer], prob[s, te] = fit(tr, te, 2020 + 100 * s + outer, *choice[outer])
    print(f"k={K}: seed {s}: held-out {int((prob[s].argmax(1) == labels).sum())}/64, training accuracy {train_acc[s].mean():.2f}", flush=True)
ok = prob.argmax(2) == labels                       # seeds x swabs
np.save(OUT / f"fixed_gcn_k{K}{TAG}_prob.npy", prob); np.save(OUT / f"tuned_lr_{K + 1}mer{TAG}_prob.npy", lr_prob)

# ---- summary
acc = ok.sum(1)
print(f"\nk={K}{TAG} SUMMARY")
print(f"fixed GCN held-out over {SEEDS} seeds: {acc.tolist()}  mean {acc.mean():.1f}/64 ({acc.mean() / 64:.1%}), sd {acc.std(ddof=1):.1f}; training accuracy mean {train_acc.mean():.2f}, min fold {train_acc.min():.2f}")
ens = prob.mean(0).argmax(1) == labels
print(f"fixed GCN, seeds averaged into one prediction: {int(ens.sum())}/64; per city {[int(ens[labels == c].sum()) for c in range(4)]} ({cities})")
print(f"tuned regression per city {[int(lr_ok[labels == c].sum()) for c in range(4)]}")


def boot(diff):
    rng = np.random.default_rng(2020); total = np.zeros(10000)
    for city in sorted({r["city"] for r in rows}):
        ids = [i for i, r in enumerate(rows) if r["city"] == city]; sites = sorted({rows[i]["site"] for i in ids})
        groups = [diff[[i for i in ids if rows[i]["site"] == site]] for site in sites]
        draw = rng.integers(len(sites), size=(10000, len(sites)))
        total += (len(ids) / 64) * np.array([g.sum() for g in groups])[draw].sum(1) / np.array([len(g) for g in groups])[draw].sum(1)
    return np.quantile(total, (0.025, 0.975))


for name, ref in ((f"{K + 1}-mer regression as published", pub_lr), (f"{K + 1}-mer regression, tuned", lr_ok)):
    only_g = (ok & ~ref).sum(1); only_r = (~ok & ref).sum(1)
    diff = ok.mean(0) - ref; lo, hi = boot(diff)
    print(f"\nversus {name} ({int(ref.sum())}/64):")
    print(f"  mean difference {diff.mean() * 100:+.1f} points (95% interval {lo * 100:+.1f} to {hi * 100:+.1f}, stations resampled, seeds averaged)")
    print(f"  GCN-only correct per seed {only_g.tolist()} (mean {only_g.mean():.1f}); regression-only correct per seed {only_r.tolist()} (mean {only_r.mean():.1f})")
    print(f"  expected GCN-only if the two models erred independently: {64 * ok.mean() * (1 - ref.mean()):.1f}")
    stable = np.flatnonzero((~ref) & (ok.mean(0) >= 0.8)); stable_r = np.flatnonzero(ref & (ok.mean(0) <= 0.2))
    print(f"  swabs the regression misses and the GCN gets right in at least 8 of {SEEDS} seeds: {len(stable)}: {[(runs[i], rows[i]['city']) for i in stable]}")
    print(f"  swabs the regression gets right and the GCN misses in at least 8 of {SEEDS} seeds: {len(stable_r)}")
    both = ((prob.mean(0) + (lr_prob if ref is lr_ok else 0)) .argmax(1) == labels) if ref is lr_ok else None
    if both is not None:
        print(f"  averaging the two models' probabilities: {int(both.sum())}/64 (regression alone {int(ref.sum())}, GCN alone {int(ens.sum())})")

first = ["SRR27257729", "SRR27258019", "SRR27257677", "SRR27257710", "SRR27257766", "SRR27257535", "SRR27257938"]
if K == 4:
    print("\nthe seven GCN-only swabs of the first run (seeds correct out of 10; tuned regression correct?):")
    print("  ", [(r, int(ok[:, runs.index(r)].sum()), bool(lr_ok[runs.index(r)])) for r in first])
clean = [runs[i] for i in np.flatnonzero(pub_gcn & ~pub_lr)]
print(f"the {len(clean)} GCN-only swabs of the published model on clean reads (seeds correct out of 10; tuned regression correct?):")
print("  ", [(r, int(ok[:, runs.index(r)].sum()), bool(lr_ok[runs.index(r)])) for r in clean])
json.dump({"k": K, "choice": choice, "lr_C": lr_choice, "gcn_correct_per_seed": acc.tolist(), "train_accuracy": train_acc.tolist(),
           "tuned_lr_correct": int(lr_ok.sum()), "published_lr_correct": int(pub_lr.sum()), "published_gcn_correct": int(pub_gcn.sum())},
          open(OUT / f"summary_k{K}{TAG}.json", "w"), indent=1)
