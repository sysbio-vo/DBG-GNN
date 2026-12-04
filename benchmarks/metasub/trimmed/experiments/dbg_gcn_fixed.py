"""Primary de Bruijn GCN with standardised inputs ("training fix"), with graph controls.

The published GCN (src/metasub_benchmark.py, gcn_k{4,5}_s2) did not train: its node features are the
same in every sample (sub-2-mer composition of each k-mer) and sample-specific signal enters only as
max-scaled edge weights, which are small next to GCNConv's unit self-loops. A colleague reported
that standardising the inputs lets the GCN train (about 79% at k = 5); their code is not available, so
the fix is reimplemented here and fixed before the run:

  * node features: [z-scored log1p depth-normalised k-mer count (mean/sd from the outer-training swabs),
    sub-2-mer composition of the k-mer, z-scored over nodes];
  * edges and their weights: as published (max-scaled (k+1)-mer counts);
  * architecture, optimiser (Adam, lr 0.01), 500 full-batch epochs: as published; 10 seeds per fold.

Graph controls, trained identically:
  * gcn_perm   - edge endpoints relabelled by one fixed permutation of the k-mers (same in all swabs),
  * gcn_noedge - no edges (self-loops only, so the convolutions act per node).
Reference: tuned kernel logistic regression on the same k-mer counts (large_k_baselines counts_k).
"""
import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch_geometric.data import Batch, Data

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
import model_zoo  # noqa: E402
from metasub_benchmark import features  # noqa: E402
from large_k_baselines import paired_contrast, save_csv  # noqa: E402

SEED, KS, SUB_K, N_SEEDS, EPOCHS, LR = 2020, (4, 5), 2, 10, 500, 0.01
VARIANTS = ("gcn_real", "gcn_perm", "gcn_noedge")


def edges_of(edge_counts, k):
    transitions = np.flatnonzero(edge_counts)
    src, dst = transitions // 4, transitions % (4 ** k)
    return np.stack([src, dst]), (edge_counts[transitions] / edge_counts.max()).astype(np.float32)


def fit(graphs, labels, train, held, n_classes, seed, device):
    batch = Batch.from_data_list([graphs[i] for i in train]).to(device)
    y = torch.tensor(labels[train], dtype=torch.long, device=device)
    model = model_zoo.GCN_MLP(graphs[0].num_node_features, n_classes, seed=seed, convolution="gcn").to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    model.train()
    for _ in range(EPOCHS):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(batch.x, batch.edge_index, batch.edge_weight, batch.batch), y)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        train_acc = float((model(batch.x, batch.edge_index, batch.edge_weight, batch.batch).argmax(1) == y).float().mean())
        test = Batch.from_data_list([graphs[i] for i in held]).to(device)
        prob = model(test.x, test.edge_index, test.edge_weight, test.batch).softmax(1).cpu().numpy()
    return prob, float(loss), train_acc


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--step3", type=Path, required=True, help="large_k_baselines output (tuned counts)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.use_deterministic_algorithms(True, warn_only=True)
    rows = list(csv.DictReader((args.data / "cohort.csv").open(newline="")))
    cities = sorted({r["city"] for r in rows})
    labels = np.array([cities.index(r["city"]) for r in rows])
    folds = np.array([int(r["fold"]) for r in rows])
    samples = []
    for r in rows:
        with np.load(args.data / "graphs" / f"{r['run_id']}.npz") as z:
            samples.append({key: z[key] for key in z.files if key.startswith(("counts_", "edges_"))})

    shard = args.out / "predictions.csv"
    preds = list(csv.DictReader(shard.open())) if shard.exists() else []
    done = {(p["model"], p["fold"], p["seed"]) for p in preds}
    for k in KS:
        comp = features(k, SUB_K).astype(np.float32)
        comp = (comp - comp.mean(0)) / np.where(comp.std(0) > 0, comp.std(0), 1)
        counts = np.stack([s[f"counts_{k}"] for s in samples]).astype(np.float64)
        logab = np.log1p(counts * counts.sum(1).mean() / counts.sum(1, keepdims=True))
        perm = np.random.default_rng(SEED).permutation(4 ** k)
        for fold in range(5):
            train, held = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
            mu, sd = logab[train].mean(0), logab[train].std(0)
            z = ((logab - mu) / np.where(sd > 0, sd, 1)).astype(np.float32)
            graphs = {v: [] for v in VARIANTS}
            for i, s in enumerate(samples):
                x = torch.from_numpy(np.concatenate([z[i][:, None], comp], 1))
                ei, w = edges_of(s[f"edges_{k}"], k)
                w = torch.from_numpy(w)
                graphs["gcn_real"].append(Data(x=x, edge_index=torch.from_numpy(ei), edge_weight=w))
                graphs["gcn_perm"].append(Data(x=x, edge_index=torch.from_numpy(perm[ei]), edge_weight=w))
                graphs["gcn_noedge"].append(Data(x=x, edge_index=torch.empty(2, 0, dtype=torch.long),
                                                 edge_weight=torch.empty(0)))
            for v in VARIANTS:
                name = f"{v}_k{k}"
                for s in range(N_SEEDS):
                    if (name, str(fold), str(s)) in done:
                        continue
                    t = time.monotonic()
                    prob, loss, tacc = fit(graphs[v], labels, train, held, len(cities), SEED + 100 * s + fold, args.device)
                    for j, i in enumerate(held):
                        preds.append({"model": name, "fold": str(fold), "seed": str(s), "run_id": rows[i]["run_id"],
                                      "city": rows[i]["city"], "final_train_loss": loss, "train_accuracy": tacc,
                                      **{f"p_{c}": float(p) for c, p in zip(cities, prob[j])}})
                    print(f"{name} fold {fold} seed {s}: loss {loss:.3f} train acc {tacc:.2f} "
                          f"({time.monotonic() - t:.1f}s)", flush=True)
                save_csv(shard, preds)

    truth = {r["run_id"]: r["city"] for r in rows}
    summary, correct = {}, {}
    for name in sorted({p["model"] for p in preds}):
        recs = [p for p in preds if p["model"] == name]
        P = {}
        per_seed = []
        for s in range(N_SEEDS):
            rs = [p for p in recs if p["seed"] == str(s)]
            per_seed.append(sum(cities[int(np.argmax([float(p[f"p_{c}"]) for c in cities]))] == p["city"] for p in rs))
            for p in rs:
                P.setdefault(p["run_id"], []).append([float(p[f"p_{c}"]) for c in cities])
        ens = {rid: np.mean(v, 0) for rid, v in P.items()}
        ok = {rid: int(cities[int(p.argmax())] == truth[rid]) for rid, p in ens.items()}
        ll = float(-np.mean([np.log(max(ens[rid][cities.index(truth[rid])], 1e-15)) for rid in ens]))
        correct[name] = ok
        summary[name] = {"per_seed_correct": per_seed, "mean_correct": float(np.mean(per_seed)),
                         "ensemble_correct": sum(ok.values()), "ensemble_log_loss": ll,
                         "median_final_train_loss": float(np.median([float(p["final_train_loss"]) for p in recs])),
                         "median_train_accuracy": float(np.median([float(p["train_accuracy"]) for p in recs]))}
    ref = {}
    for p in csv.DictReader((args.step3 / "predictions.csv").open()):
        if p["model"] in (f"counts_{k}" for k in KS):
            ref.setdefault(p["model"], {})[p["run_id"]] = int(p["predicted"] == p["city"])
    contrasts = {}
    for k in KS:
        summary[f"counts_{k} (tuned regression)"] = {"correct": sum(ref[f"counts_{k}"].values())}
        for a, b in ((f"gcn_real_k{k}", f"gcn_perm_k{k}"), (f"gcn_real_k{k}", f"gcn_noedge_k{k}"),
                     (f"gcn_real_k{k}", f"counts_{k}")):
            cb = correct.get(b, ref.get(b))
            if a in correct and cb is not None:
                contrasts[f"{a} vs {b}"] = paired_contrast(rows, correct[a], cb)
    out = {"summary": summary, "contrasts": contrasts,
           "settings": {"ks": KS, "sub_k": SUB_K, "seeds": N_SEEDS, "epochs": EPOCHS, "lr": LR},
           "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.out / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
