"""Does training beyond 500 epochs change the tuned GCN? (see PLAN.md)

The grid of gcn_tuned.py is trained for 2,000 epochs and scored on the inner folds at 1,000 and 2,000 epochs. Those scores
are added to the saved ones (50-500 epochs), the accuracy rule of gcn_tuned_accuracy.py is applied to all seven epoch
counts, and the choice is refitted with 10 seeds (existing refits of the same setting are reused). Resumable.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch

import gcn_tuned as G
import gcn_tuned_accuracy as A
from large_k_baselines import save_csv
from review_stats import contrast, per_sample

SHORT, LONG = G.EPOCHS, (1000, 2000)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for a in ("--data", "--step3", "--inner", "--accuracy", "--out"):
        ap.add_argument(a, type=Path, required=True)
    ap.add_argument("--k", type=int, required=True)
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
    recs = G.read_records(args.out)

    def train_fit(v, train, held, runs, epochs):
        graphs = G.build(samples, k, train)[v]
        trb, teb = (Batch.from_data_list([graphs[i] for i in ix]).to(dev) for ix in (train, held))
        y = torch.tensor(labels[train], dtype=torch.long, device=dev)
        return G.fit((G.operator(trb, dev), trb.x), (G.operator(teb, dev), teb.x), y, len(train), len(held), len(cities),
                     [s for _, s in runs], [G.GRID[g] for g, _ in runs], epochs, dev)

    with (args.out / f"fits_inner_k{k}.jsonl").open("a") as log:
        for f in range(5):
            for v in G.VARIANTS:
                for h in [x for x in range(5) if x != f]:
                    runs = [(g, s, f"inner|{k}|{v}|{f}|{h}|{g}|{s}") for g in range(len(G.GRID)) for s in range(G.INNER_SEEDS)]
                    if all(key in recs for *_, key in runs):
                        continue
                    t = time.monotonic()
                    train, held = np.flatnonzero((folds != f) & (folds != h)), np.flatnonzero(folds == h)
                    out = train_fit(v, train, held, [(g, G.SEED + 100 * s + f) for g, s, _ in runs], LONG)
                    for j, (*_, key) in enumerate(runs):
                        recs[key] = {"key": key, "out": {str(e): (p[j].tolist(), float(l[j]), float(a[j])) for e, (p, l, a) in out.items()}}
                        log.write(json.dumps(recs[key]) + "\n")
                    log.flush()
                    print(f"inner k={k} fold {f} {v} inner {h}: {time.monotonic() - t:.0f}s, median train acc "
                          f"{np.median(out[LONG[-1]][2]):.2f}", flush=True)

    short, reuse = G.read_records(args.inner), G.read_records(args.accuracy)
    merged = {key: {"out": {**short[key]["out"], **r["out"]}} for key, r in recs.items() if key.startswith(f"inner|{k}|")}
    G.EPOCHS = SHORT + LONG                                   # both selection functions now see all seven epoch counts
    chosen, models = {}, {}
    with (args.out / f"fits_final_k{k}.jsonl").open("a") as log:
        for f in range(5):
            train, held = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
            for v in G.VARIANTS:
                (ok, ll), g, e, n = A.choose(merged, k, v, f, labels, folds)
                pll, pg, pe = G.choose(merged, k, v, f, labels, folds)
                chosen[f"{v}|fold{f}"] = {**G.GRID[g], "epochs": e, "inner_correct": -ok, "inner_n": n, "inner_log_loss": ll,
                                          "log_loss_rule": {**G.GRID[pg], "epochs": pe, "inner_log_loss": pll}}
                key = f"final|{k}|{v}|{f}|{g}|{e}"
                rec = recs.get(key) or reuse.get(key)
                if rec is None:
                    t = time.monotonic()
                    p, _, acc = train_fit(v, train, held, [(g, G.SEED + 100 * s + f) for s in range(G.FINAL_SEEDS)], (e,))[e]
                    rec = {"key": key, "p": p.tolist(), "train_acc": acc.tolist()}
                    log.write(json.dumps(rec) + "\n")
                    log.flush()
                    print(f"{key}: train acc {np.median(acc):.2f} ({time.monotonic() - t:.0f}s)", flush=True)
                models.setdefault(v, {})[f] = np.array(rec["p"])
    where = {f: np.flatnonzero(folds == f) for f in range(5)}
    seeds = {v: [int(sum((P[f][s].argmax(1) == labels[where[f]]).sum() for f in range(5))) for s in range(G.FINAL_SEEDS)]
             for v, P in models.items()}
    prob = {v: {rows[i]["run_id"]: P[f].mean(0)[j] for f in range(5) for j, i in enumerate(where[f])} for v, P in models.items()}
    prob["regression"] = {p["run_id"]: np.array([float(p[f"p_{c}"]) for c in cities])
                          for p in csv.DictReader((args.step3 / "predictions.csv").open()) if p["model"] == f"counts_{k}"}
    save_csv(args.out / f"predictions_k{k}.csv", [{"model": m, "run_id": r["run_id"], "city": r["city"],
             **{f"p_{c}": float(x) for c, x in zip(cities, q[r["run_id"]])}} for m, q in prob.items() for r in rows])
    res = {"k": k, "epochs": G.EPOCHS, "chosen": chosen, "per_seed_correct": seeds,
           "ensemble_correct": {m: int(per_sample(rows, q, cities)[0].sum()) for m, q in prob.items()},
           "contrasts": {f"{a} vs {b}": contrast(rows, prob[a], prob[b], cities) for a, b in
                         (("gcn_real", "gcn_noedge"), ("gcn_real", "gcn_perm"), ("gcn_real", "regression"), ("gcn_noedge", "regression"))}}
    (args.out / f"summary_k{k}.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res["ensemble_correct"]), flush=True)


if __name__ == "__main__":
    main()
