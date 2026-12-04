"""Run the fixed city-prediction benchmark using grouped folds from cohort.csv."""
import argparse
import csv
import hashlib
import io
import itertools
import json
import os
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import sklearn
import torch
import torch_geometric
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
from torch.nn import functional as F
from torch_geometric.data import Batch, Data

import model_zoo
from metasub_graphs import DEPTH, KS, atomic_save, digest, read_cohort
from node_embedding_methods.sub_k_mer_freq import subkmer_frequencies_in_kmer


SEED = 2020
MODELS = [f"counts_{length}mer" for length in (4, 5, 6)]
MODELS += [f"{conv}_k{k}_s{s}" for conv, k, s in itertools.product(("gcn", "gat"), KS, (1, 2))]
MODELS += ["gcn_unit_k4_s2"]
PRIMARY = ("gcn_k4_s2", "counts_5mer")


def json_save(path, obj):
    atomic_save(path, lambda handle: handle.write(json.dumps(obj, allow_nan=False, indent=2).encode()))


def csv_save(path, records):
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
    atomic_save(path, lambda handle: handle.write(text.getvalue().encode()))


def features(k, sub_k):
    words = itertools.product("ACGT", repeat=k)
    return np.stack([subkmer_frequencies_in_kmer("".join(word), sub_k, normalize=False)
                     for word in words])


def max_scaled(counts):
    if counts.max() == 0:
        raise ValueError("empty count vector")
    return counts.astype(np.float32) / np.float32(counts.max())


def make_graph(sample, k, all_features, unit=False):
    observed_nodes = np.flatnonzero(sample[f"counts_{k}"])
    edges = sample[f"edges_{k}"]
    if not np.array_equal(edges, sample[f"counts_{k + 1}"]):
        raise ValueError("persisted graph/spectrum mismatch")
    transitions = np.flatnonzero(edges)
    # A base-4 (k+1)-mer has a k-mer prefix and a k-mer suffix.
    src, dst = transitions // 4, transitions % (4**k)
    endpoints = np.stack([src, dst])
    ids = np.searchsorted(observed_nodes, endpoints)
    if not np.array_equal(observed_nodes[ids], endpoints):
        raise ValueError("edge refers to an absent k-mer")
    weights = np.ones(len(transitions), dtype=np.float32) if unit else max_scaled(edges)[transitions]
    return Data(x=torch.from_numpy(all_features[observed_nodes]),
                edge_index=torch.from_numpy(ids), edge_weight=torch.from_numpy(weights))


def validate_folds(rows, allowed=5):
    folds = np.array([int(r["fold"]) for r in rows])
    cities = sorted({r["city"] for r in rows})
    if set(folds) != set(range(allowed)):
        raise ValueError(f"expected folds 0..{allowed-1}")
    labels = np.array([cities.index(r["city"]) for r in rows])
    for fold in range(allowed):
        for part in (labels[folds == fold], labels[folds != fold]):
            if len(np.unique(part)) != len(cities):
                raise ValueError(f"city absent in fold {fold}")
    return folds, labels, cities


def graph_inputs(samples, model_id):
    _, k_str, s_str = model_id.rsplit("_", 2)
    k, sub_k = int(k_str[1:]), int(s_str[1:])
    x = features(k, sub_k)
    return [make_graph(sample, k, x, unit="_unit_" in model_id) for sample in samples]


def graph_fit(graphs, labels, train, held, num_classes, model_id, seed, epochs, device):
    batch = Batch.from_data_list([graphs[i] for i in train]).to(device)
    y = torch.tensor(labels[train], dtype=torch.long, device=device)
    model = model_zoo.GCN_MLP(
        graphs[0].num_node_features, num_classes, seed=seed, convolution=model_id.split("_")[0]
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    curves = []
    model.train()
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch.x, batch.edge_index, batch.edge_weight, batch.batch)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        optimizer.step()
        stats = torch.stack((loss.detach(), (logits.detach().argmax(1) == y).float().mean()))
        curves.append(stats)
    values = torch.stack(curves).cpu().numpy()
    if not np.isfinite(values).all():
        raise FloatingPointError("nonfinite training curve")
    test = Batch.from_data_list([graphs[i] for i in held]).to(device)
    model.eval()
    with torch.no_grad():
        logits, emb = model(test.x, test.edge_index, test.edge_weight, test.batch, return_embedding=True)
        prob = logits.softmax(1).cpu().numpy()
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    return prob, emb.cpu().numpy(), values, state


def classify_counts(samples, labels, train, held, model_id):
    import warnings
    length = int(model_id.split("_")[1].removesuffix("mer"))
    x = np.stack([max_scaled(sample[f"counts_{length}"]) for sample in samples])
    estimator = LogisticRegression(C=1.0, max_iter=5000, tol=1e-6, solver="lbfgs", random_state=SEED)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        estimator.fit(x[train], labels[train])
    return estimator.predict_proba(x[held])


def predict_fold(samples, graphs, rows, labels, cities, train, held, fold, name, args, signature):
    seed = SEED + fold
    stem = f"{name}__fold{fold}"
    shard = args.out / "folds" / (stem + ".json")
    statefile = args.out / "folds" / (stem + ".pt")
    if shard.exists():
        data = json.loads(shard.read_text())
        if data["signature"] != signature:
            raise ValueError(f"inputs or protocol changed, choose a fresh output directory: {shard}")
        if name.startswith("counts_") or (statefile.exists() and digest(statefile) == data["state_sha256"]):
            return data
    start = time.monotonic()
    if name.startswith("counts_"):
        prob = classify_counts(samples, labels, train, held, name)
        embedding, curves, state_hash = [], [], None
    else:
        prob, emb, trace, state = graph_fit(
            graphs, labels, train, held, len(cities), name, seed, args.epochs, args.device)
        atomic_save(statefile, lambda f: torch.save(state, f))
        state_hash = digest(statefile)
        embedding = emb.tolist()
        curves = [{"model": name, "fold": fold, "epoch": e, "train_loss": float(loss),
                   "train_accuracy": float(acc)} for e, (loss, acc) in enumerate(trace, start=1)]
    if not np.isfinite(prob).all() or not np.allclose(prob.sum(1), 1, atol=1e-5):
        raise FloatingPointError(f"invalid probabilities in {stem}")
    preds = []
    for i, p in zip(held, prob, strict=True):
        row = rows[i]
        pred = {"model": name, "fold": fold, "run_id": row["run_id"], "city": row["city"],
                "site": row["site"], "predicted": cities[int(np.argmax(p))]}
        pred.update({f"p_{city}": float(v) for city, v in zip(cities, p, strict=True)})
        preds.append(pred)
    data = {"signature": signature, "model": name, "fold": fold, "seed": seed,
            "seconds": time.monotonic() - start, "predictions": preds, "curves": curves,
            "embedding": embedding, "state_sha256": state_hash}
    json_save(shard, data)
    print(f"{stem}: finished in {data['seconds']:.1f} seconds", flush=True)
    return data


def paired_contrast(rows, predictions, n_boot=10_000):
    pairs = [{p["run_id"]: int(p["city"] == p["predicted"]) for p in predictions if p["model"] == model}
             for model in PRIMARY]
    differences = np.array([pairs[0][r["run_id"]] - pairs[1][r["run_id"]] for r in rows])
    rng = np.random.default_rng(SEED)
    bootstrap = np.zeros(n_boot)
    for city in sorted({r["city"] for r in rows}):
        city_ids = [i for i, r in enumerate(rows) if r["city"] == city]
        sites = sorted({rows[i]["site"] for i in city_ids})
        groups = [differences[[i for i in city_ids if rows[i]["site"] == site]] for site in sites]
        draw = rng.integers(len(sites), size=(n_boot, len(sites)))
        total = np.array([group.sum() for group in groups])[draw].sum(1)
        n = np.array([len(group) for group in groups])[draw].sum(1)
        bootstrap += (len(city_ids) / len(rows)) * total / n
    lo, hi = np.quantile(bootstrap, (0.025, 0.975))
    return {"model": PRIMARY[0], "reference": PRIMARY[1], "diff": float(differences.mean()),
            "ci_low": float(lo), "ci_high": float(hi), "model_only_correct": int((differences == 1).sum()),
            "reference_only_correct": int((differences == -1).sum()), "n": len(rows),
            "resamples": n_boot, "seed": SEED, "unit": "site within city", "interval": "percentile"}


def aggregate(rows, cities, fits, out):
    predictions = [item for fit in fits for item in fit["predictions"]]
    curves = [item for fit in fits for item in fit["curves"]]
    metrics, per_city, embeddings, timings = [], [], [], []
    for name in MODELS:
        records = [p for p in predictions if p["model"] == name]
        if len(records) != len(rows) or {p["run_id"] for p in records} != {r["run_id"] for r in rows}:
            raise RuntimeError(f"incomplete out-of-fold predictions for {name}")
        truth = [p["city"] for p in records]
        pred = [p["predicted"] for p in records]
        cm = confusion_matrix(truth, pred, labels=cities)
        metrics.append({"model": name, "correct": int(cm.trace()), "n": len(rows),
                        "accuracy": float(cm.trace()/len(rows)), "macro_f1": f1_score(truth, pred, average="macro"),
                        "balanced_accuracy": balanced_accuracy_score(truth, pred)})
        for i, city in enumerate(cities):
            n = int(cm[i].sum())
            per_city.append({"model": name, "city": city, "correct": int(cm[i, i]), "n": n,
                             "recall": float(cm[i, i]/n)})
    for fit in fits:
        timings.append({key: fit[key] for key in ("model", "fold", "seed", "seconds")})
        for p, vector in zip(fit["predictions"], fit["embedding"]):
            record = {key: p[key] for key in ("model", "fold", "run_id", "city")}
            record.update({f"dim_{i+1}": v for i, v in enumerate(vector)})
            embeddings.append(record)
    for name, records in (("predictions", predictions), ("epochs", curves), ("metrics", metrics),
                          ("per_city", per_city), ("embeddings", embeddings), ("timings", timings)):
        csv_save(out / f"{name}.csv", records)
    json_save(out / "primary.json", paired_contrast(rows, predictions))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--pilot-run", help="exercise a cohort sample on both architectures and exit")
    args = parser.parse_args()
    if args.epochs < 1 or (args.device == "cuda" and not torch.cuda.is_available()):
        parser.error("requested device unavailable or epoch count not positive")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    rows = read_cohort(args.data)
    folds, labels, cities = validate_folds(rows)
    paths = [args.data / "graphs" / (r["run_id"] + ".npz") for r in rows]
    if args.pilot_run:
        i = next(i for i, r in enumerate(rows) if r["run_id"] == args.pilot_run)
        with np.load(paths[i]) as sample:
            pilot = []
            for name in ("gcn_k4_s2", "gat_k5_s2"):
                graphs = graph_inputs([sample], name)
                start = time.monotonic()
                prob, _, losses, _ = graph_fit(graphs, labels[i:i+1], [0], [0], len(cities),
                                                name, SEED, 1, args.device)
                pilot.append({"model": name, "accession": args.pilot_run, "seconds": time.monotonic()-start,
                              "loss": float(losses[0, 0]), "device": args.device,
                              "probability_sum": float(prob.sum())})
        json_save(args.out / f"pilot_{args.pilot_run}.json", pilot)
        print(pilot, flush=True)
        return
    samples = []
    for path in paths:
        with np.load(path) as data:
            if int(data["pairs"]) != DEPTH:
                raise ValueError(f"depth mismatch in {path}")
            samples.append({key: data[key] for key in ("counts_4", "counts_5", "counts_6", "edges_4", "edges_5")})
    support = []
    for row, sample in zip(rows, samples, strict=True):
        for k in KS:
            nnodes = np.count_nonzero(sample[f"counts_{k}"])
            nedges = np.count_nonzero(sample[f"edges_{k}"])
            support.append({"run_id": row["run_id"], "city": row["city"], "k": k, "nodes": nnodes,
                            "edges": nedges, "possible_edges": 4**(k+1), "edge_support": nedges/4**(k+1)})
    provenance = {
        "cohort_sha256": digest(args.data / "cohort.csv"), "graph_sha256": {p.name: digest(p) for p in paths},
        **({"preprocessing_protocol_sha256": digest(args.data / "preprocessing_protocol.json")}
           if (args.data / "preprocessing_protocol.json").exists() else {}),
        "source_sha256": {p.name: digest(p) for p in (Path(__file__), Path(model_zoo.__file__),
            Path(__file__).with_name("metasub_graphs.py"), Path(__file__).parent / "node_embedding_methods/sub_k_mer_freq.py")},
        "seed": SEED, "epochs": args.epochs, "device": args.device,
        "device_name": torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
        "torch": str(torch.__version__), "pyg": torch_geometric.__version__, "sklearn": sklearn.__version__,
        "numpy": np.__version__, "classes": cities, "models": MODELS, "lr": 0.01,
        "batch": "entire training fold", "optimizer": "Adam", "loss": "unweighted cross entropy",
        "hidden": 32, "mlp_hidden": 64, "head_dropout": 0.5, "classifier_C": 1.0, "scale": "per-sample maximum"}
    signature = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    protocol_file = args.out / "protocol.json"
    if protocol_file.exists() and json.loads(protocol_file.read_text()) != provenance:
        raise ValueError("output directory belongs to a different protocol or cohort")
    json_save(protocol_file, provenance)
    csv_save(args.out / "graph_support.csv", support)
    fits = []
    with threadpool_limits(limits=2):
        for name in MODELS:
            graphs = None if name.startswith("counts_") else graph_inputs(samples, name)
            for fold in range(5):
                train, held = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
                fits.append(predict_fold(samples, graphs, rows, labels, cities, train, held, fold, name, args, signature))
    aggregate(rows, cities, fits, args.out)


if __name__ == "__main__":
    main()
