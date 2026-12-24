"""The standardised-input GCN tuned like the regression.

Inputs, edges, controls and architecture are those of dbg_gcn_fixed.py. Every wiring (real, permuted, no edges) is
tuned separately: for each outer fold, each setting is trained on three inner folds and scored on the fourth;
the setting and epoch count with the lowest pooled inner log-loss (mean probability of 3 seeds) are refitted on the
outer-training swabs with 10 seeds. All settings and seeds of one data split are trained side by side as stacked
parameters (independent losses, own learning rate, L2 and dropout masks); --check compares this with the original
GCN_MLP trained alone. Splits are resumable.
"""
import argparse
import csv
import hashlib
import itertools
import json
import os
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch.nn import functional as F
from torch_geometric.data import Batch, Data
from torch_geometric.nn.conv.gcn_conv import gcn_norm

from dbg_gcn_fixed import SEED, SUB_K, VARIANTS, edges_of
from large_k_baselines import save_csv
from review_stats import contrast, per_sample
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import model_zoo  # noqa: E402
from metasub_benchmark import features  # noqa: E402

GRID = [dict(lr=lr, wd=wd, dropout=p) for lr, wd, p in itertools.product((0.01, 0.003, 0.001), (0.0, 1e-3), (0.5, 0.2))]
EPOCHS, INNER_SEEDS, FINAL_SEEDS = (50, 100, 200, 350, 500), 3, 10


class TunableGCN(model_zoo.GCN_MLP):
    """GCN_MLP with the dropout rate exposed (fixed at 0.5 in the original); otherwise identical."""
    def __init__(self, n_in, n_classes, seed, dropout):
        super().__init__(n_in, n_classes, seed=seed, convolution="gcn")
        self.p = dropout

    def forward(self, x, edge_index, edge_weight, batch):
        x = self.conv1(x, edge_index, edge_weight).relu()
        x = self.conv2(x, edge_index, edge_weight).relu()
        x = self.conv3(x, edge_index, edge_weight)
        x = F.dropout(model_zoo.global_mean_pool(x, batch), p=self.p, training=self.training)
        for layer in (self.lin_layer1, self.lin_layer2, self.lin_layer3):
            x = layer(x).relu()
        return self.lin_layer4(x)


def operator(batch, device):
    """GCNConv's normalised adjacency (self-loops, symmetric degree scaling) as one sparse matrix."""
    n = batch.num_nodes
    ei, w = gcn_norm(batch.edge_index, batch.edge_weight, n, add_self_loops=True, dtype=torch.float32)
    return torch.sparse_coo_tensor(torch.stack([ei[1], ei[0]]), w, (n, n), device=device).coalesce().to_sparse_csr()


class Stack:
    """M independent GCN_MLP models with parameters stacked along dimension 0."""
    def __init__(self, n_in, n_classes, seeds, cfgs, device):
        models = [TunableGCN(n_in, n_classes, seed, c["dropout"]) for seed, c in zip(seeds, cfgs)]
        names = [n for n, _ in models[0].named_parameters()]
        self.P = {n: torch.stack([dict(m.named_parameters())[n].detach() for m in models]).to(device).requires_grad_()
                  for n in names}
        self.M = len(models)
        self.lr, self.wd, self.drop = (torch.tensor([c[x] for c in cfgs], device=device) for x in ("lr", "wd", "dropout"))
        self.m = {n: torch.zeros_like(p) for n, p in self.P.items()}
        self.v = {n: torch.zeros_like(p) for n, p in self.P.items()}
        self.t, self.gen = 0, torch.Generator(device).manual_seed(int(seeds[0]))

    def conv(self, S, H, i):
        W, b = self.P[f"conv{i}.lin.weight"], self.P[f"conv{i}.bias"]
        H = torch.einsum("nmh,moh->nmo", H, W)
        n, m, o = H.shape
        return torch.sparse.mm(S, H.reshape(n, m * o)).view(n, m, o) + b

    def forward(self, S, x, n_graphs, train):
        H = x[:, None, :].expand(-1, self.M, -1)
        H = self.conv(S, H, 1).relu()
        H = self.conv(S, H, 2).relu()
        H = self.conv(S, H, 3)
        H = H.view(n_graphs, -1, self.M, H.shape[2]).mean(1).transpose(0, 1)        # model x graph x hidden
        if train:
            keep = 1 - self.drop[:, None, None]
            H = H * (torch.rand(H.shape, device=H.device, generator=self.gen) < keep) / keep
        for i in (1, 2, 3, 4):
            H = torch.baddbmm(self.P[f"lin_layer{i}.bias"][:, None], H, self.P[f"lin_layer{i}.weight"].transpose(1, 2))
            H = H.relu() if i < 4 else H
        return H

    def step(self, loss):
        """torch.optim.Adam with a separate learning rate and L2 weight per model."""
        names = list(self.P)
        grads = torch.autograd.grad(loss, [self.P[n] for n in names])
        self.t += 1
        with torch.no_grad():
            for n, g in zip(names, grads):
                shape = (-1,) + (1,) * (g.dim() - 1)
                g = g + self.wd.view(shape) * self.P[n]
                self.m[n].mul_(0.9).add_(g, alpha=0.1)
                self.v[n].mul_(0.999).addcmul_(g, g, value=0.001)
                denom = (self.v[n] / (1 - 0.999 ** self.t)).sqrt() + 1e-8
                self.P[n] -= self.lr.view(shape) / (1 - 0.9 ** self.t) * self.m[n] / denom


def fit(tr, te, y, n_train, n_test, n_classes, seeds, cfgs, epochs, device):
    """tr, te: (operator, x). Test probabilities (model x swab x class), loss and training accuracy per epoch count."""
    stack, out = Stack(tr[1].shape[1], n_classes, seeds, cfgs, device), {}
    for epoch in range(1, max(epochs) + 1):
        logits = stack.forward(*tr, n_train, True)
        loss = F.cross_entropy(logits.reshape(-1, n_classes), y.repeat(stack.M), reduction="none").view(stack.M, -1).mean(1)
        stack.step(loss.sum())
        if epoch in epochs:
            with torch.no_grad():
                acc = (stack.forward(*tr, n_train, False).argmax(2) == y).float().mean(1)
                p = stack.forward(*te, n_test, False).softmax(2)
            out[epoch] = (p.cpu().numpy(), loss.detach().cpu().numpy(), acc.cpu().numpy())
    return out


def check(tr, te, y, trb, teb, n_classes, device, epochs=60):
    """Stacked training must follow the original model trained alone (dropout off, one learning rate and L2 each)."""
    cfgs = [dict(lr=0.01, wd=0.0, dropout=0.0), dict(lr=0.001, wd=1e-3, dropout=0.0)]
    seeds = [SEED, SEED + 100]
    got = fit(tr, te, y, len(y), teb.num_graphs, n_classes, seeds, cfgs, (1, epochs), device)
    for j, (seed, c) in enumerate(zip(seeds, cfgs)):
        model = TunableGCN(trb.x.shape[1], n_classes, seed, 0.0).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=c["lr"], weight_decay=c["wd"])
        for epoch in range(1, epochs + 1):
            opt.zero_grad()
            F.cross_entropy(model(trb.x, trb.edge_index, trb.edge_weight, trb.batch), y).backward()
            opt.step()
            if epoch in (1, epochs):
                with torch.no_grad():
                    p = model(teb.x, teb.edge_index, teb.edge_weight, teb.batch).softmax(1).cpu().numpy()
                print(f"check model {j} epoch {epoch}: max |difference in probability| {np.abs(p - got[epoch][0][j]).max():.2e}", flush=True)


def build(samples, k, train):
    comp = features(k, SUB_K).astype(np.float32)
    comp = (comp - comp.mean(0)) / np.where(comp.std(0) > 0, comp.std(0), 1)
    counts = np.stack([s[f"counts_{k}"] for s in samples]).astype(np.float64)
    logab = np.log1p(counts * counts.sum(1).mean() / counts.sum(1, keepdims=True))
    perm = np.random.default_rng(SEED).permutation(4 ** k)
    mu, sd = logab[train].mean(0), logab[train].std(0)
    z = ((logab - mu) / np.where(sd > 0, sd, 1)).astype(np.float32)
    graphs = {v: [] for v in VARIANTS}
    for i, s in enumerate(samples):
        x = torch.from_numpy(np.concatenate([z[i][:, None], comp], 1))
        ei, w = edges_of(s[f"edges_{k}"], k)
        w = torch.from_numpy(w)
        graphs["gcn_real"].append(Data(x=x, edge_index=torch.from_numpy(ei), edge_weight=w))
        graphs["gcn_perm"].append(Data(x=x, edge_index=torch.from_numpy(perm[ei]), edge_weight=w))
        graphs["gcn_noedge"].append(Data(x=x, edge_index=torch.empty(2, 0, dtype=torch.long), edge_weight=torch.empty(0)))
    return graphs


def read_records(out):
    recs = {}
    for path in sorted(out.glob("fits_*.jsonl")):
        for line in path.open():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:       # a line cut off by an interruption: that fit is repeated
                continue
            recs[r["key"]] = r
    return recs


def choose(recs, k, v, f, labels, folds):
    """Setting and epoch count with the lowest pooled inner log-loss."""
    best = None
    for g in range(len(GRID)):
        for e in EPOCHS:
            ll = []
            for h in sorted(set(range(5)) - {f}):
                held = np.flatnonzero(folds == h)
                P = np.mean([recs[f"inner|{k}|{v}|{f}|{h}|{g}|{s}"]["out"][str(e)][0] for s in range(INNER_SEEDS)], 0)
                ll.extend(-np.log(np.clip(P[np.arange(len(held)), labels[held]], 1e-15, None)))
            score = float(np.mean(ll))
            if best is None or score < best[0]:
                best = (score, g, e)
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--step3", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--stage", choices=("inner", "final", "summary"), required=True)
    ap.add_argument("--check", action="store_true", help="compare stacked training with the original model and stop")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.use_deterministic_algorithms(True, warn_only=True)
    k = args.k
    rows = list(csv.DictReader((args.data / "cohort.csv").open(newline="")))
    cities = sorted({r["city"] for r in rows})
    labels = np.array([cities.index(r["city"]) for r in rows])
    folds = np.array([int(r["fold"]) for r in rows])
    recs = read_records(args.out)

    if args.stage != "summary":
        samples = []
        for r in rows:
            with np.load(args.data / "graphs" / f"{r['run_id']}.npz") as z:
                samples.append({key: z[key] for key in (f"counts_{k}", f"edges_{k}")})
        splits = [(f, v, h) for f in range(5) for v in VARIANTS
                  for h in ([x for x in range(5) if x != f] if args.stage == "inner" else [None])]
        with (args.out / f"fits_{args.stage}_k{k}.jsonl").open("a") as log:
            for f, v, h in splits:
                if h is not None:
                    runs = [(g, s, f"inner|{k}|{v}|{f}|{h}|{g}|{s}") for g in range(len(GRID)) for s in range(INNER_SEEDS)]
                    epochs = EPOCHS
                else:
                    _, g, e = choose(recs, k, v, f, labels, folds)
                    runs, epochs = [(g, s, f"final|{k}|{v}|{f}|{s}") for s in range(FINAL_SEEDS)], (e,)
                if all(key in recs for *_, key in runs) and not args.check:
                    continue
                t = time.monotonic()
                held = folds == (f if h is None else h)
                train, held = np.flatnonzero((folds != f) & ~held), np.flatnonzero(held)
                graphs = build(samples, k, train)[v]          # scaling uses only the swabs this fit is trained on
                trb = Batch.from_data_list([graphs[i] for i in train]).to(args.device)
                teb = Batch.from_data_list([graphs[i] for i in held]).to(args.device)
                tr, te = (operator(trb, args.device), trb.x), (operator(teb, args.device), teb.x)
                y = torch.tensor(labels[train], dtype=torch.long, device=args.device)
                if args.check:
                    print(v, flush=True)
                    check(tr, te, y, trb, teb, len(cities), args.device)
                    if v == VARIANTS[-1]:
                        return
                    continue
                out = fit(tr, te, y, len(train), len(held), len(cities), [SEED + 100 * s + f for _, s, _ in runs],
                          [GRID[g] for g, *_ in runs], epochs, args.device)
                for j, (g, s, key) in enumerate(runs):
                    log.write(json.dumps({"key": key, "setting": GRID[g], "runs": [rows[i]["run_id"] for i in held],
                                          "out": {str(e): (p[j].tolist(), float(l[j]), float(a[j]))
                                                  for e, (p, l, a) in out.items()}}) + "\n")
                log.flush()
                print(f"{args.stage} k={k} fold {f} {v} inner {h}: {len(runs)} fits in {time.monotonic() - t:.1f}s, median "
                      f"train acc {np.median(out[max(epochs)][2]):.2f}", flush=True)
        return

    models, chosen, preds = {}, {}, []
    for v in VARIANTS:
        P, seeds = {}, [{} for _ in range(FINAL_SEEDS)]
        for f in range(5):
            score, g, e = choose(recs, k, v, f, labels, folds)
            chosen[f"{v}|fold{f}"] = {**GRID[g], "epochs": e, "inner_log_loss": score}
            for s in range(FINAL_SEEDS):
                r = recs[f"final|{k}|{v}|{f}|{s}"]
                for run, p in zip(r["runs"], r["out"][str(e)][0]):
                    P.setdefault(run, []).append(p)
                    seeds[s][run] = p
        models[v] = {run: np.mean(p, 0) for run, p in P.items()}
        chosen[f"{v}|per_seed_correct"] = [int(per_sample(rows, s, cities)[0].sum()) for s in seeds]
    models["regression"] = {p["run_id"]: [float(p[f"p_{c}"]) for c in cities]
                            for p in csv.DictReader((args.step3 / "predictions.csv").open()) if p["model"] == f"counts_{k}"}
    for name, prob in models.items():
        preds += [{"model": name, "run_id": r["run_id"], "city": r["city"],
                   **{f"p_{c}": float(x) for c, x in zip(cities, prob[r["run_id"]])}} for r in rows]
    save_csv(args.out / f"predictions_k{k}.csv", preds)
    res = {"k": k, "grid": GRID, "epochs": EPOCHS, "chosen": chosen,
           "contrasts": {f"{a} vs {b}": contrast(rows, models[a], models[b], cities)
                         for a, b in (("gcn_real", "gcn_noedge"), ("gcn_real", "gcn_perm"), ("gcn_real", "regression"),
                                      ("gcn_noedge", "regression"))},
           "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.out / f"summary_k{k}.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
