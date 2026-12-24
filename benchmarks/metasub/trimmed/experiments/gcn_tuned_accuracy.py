"""Sensitivity analysis: gcn_tuned.py with settings chosen by inner accuracy.

Added after the planned rule (lowest inner log-loss) was seen to choose barely trained networks; see PLAN.md. The inner
fits are those of gcn_tuned.py. Rule: highest pooled inner accuracy, ties broken by lower inner log-loss. The published
settings (Adam 0.01, no L2, dropout 0.5, 500 epochs) are refitted with the same code as a check. Resumable.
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
from large_k_baselines import save_csv
from review_stats import contrast, per_sample

PUBLISHED = (G.GRID.index(dict(lr=0.01, wd=0.0, dropout=0.5)), 500)


def choose(recs, k, v, f, labels, folds):
    best = None
    for g in range(len(G.GRID)):
        for e in G.EPOCHS:
            ok, ll = [], []
            for h in sorted(set(range(5)) - {f}):
                held = np.flatnonzero(folds == h)
                P = np.mean([recs[f"inner|{k}|{v}|{f}|{h}|{g}|{s}"]["out"][str(e)][0] for s in range(G.INNER_SEEDS)], 0)
                ok.extend(P.argmax(1) == labels[held])
                ll.extend(-np.log(np.clip(P[np.arange(len(held)), labels[held]], 1e-15, None)))
            score = (-int(np.sum(ok)), float(np.mean(ll)))
            if best is None or score < best[0]:
                best = (score, g, e, len(ok))
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for a in ("--data", "--step3", "--inner", "--out"):
        ap.add_argument(a, type=Path, required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    k = args.k
    rows = list(csv.DictReader((args.data / "cohort.csv").open(newline="")))
    cities = sorted({r["city"] for r in rows})
    labels = np.array([cities.index(r["city"]) for r in rows])
    folds = np.array([int(r["fold"]) for r in rows])
    inner, recs = G.read_records(args.inner), G.read_records(args.out)
    samples = []
    for r in rows:
        with np.load(args.data / "graphs" / f"{r['run_id']}.npz") as z:
            samples.append({key: z[key] for key in (f"counts_{k}", f"edges_{k}")})
    chosen, models = {}, {}
    with (args.out / f"fits_final_k{k}.jsonl").open("a") as log:
        for f in range(5):
            train, held = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
            graphs, y = G.build(samples, k, train), torch.tensor(labels[train], dtype=torch.long, device=args.device)
            for v in G.VARIANTS:
                (ok, ll), g, e, n = choose(inner, k, v, f, labels, folds)
                chosen[f"{v}|fold{f}"] = {**G.GRID[g], "epochs": e, "inner_correct": -ok, "inner_n": n, "inner_log_loss": ll}
                todo = {(g, e)} | {PUBLISHED}
                for gg, ee in sorted(todo):
                    key = f"final|{k}|{v}|{f}|{gg}|{ee}"
                    if key not in recs:
                        t = time.monotonic()
                        trb, teb = (Batch.from_data_list([graphs[v][i] for i in ix]).to(args.device) for ix in (train, held))
                        out = G.fit((G.operator(trb, args.device), trb.x), (G.operator(teb, args.device), teb.x), y, len(train),
                                    len(held), len(cities), [G.SEED + 100 * s + f for s in range(G.FINAL_SEEDS)],
                                    [G.GRID[gg]] * G.FINAL_SEEDS, (ee,), args.device)[ee]
                        recs[key] = {"key": key, "p": out[0].tolist(), "train_acc": out[2].tolist()}
                        log.write(json.dumps(recs[key]) + "\n")
                        log.flush()
                        print(f"{key}: train acc {np.median(out[2]):.2f} ({time.monotonic() - t:.0f}s)", flush=True)
                    for name, use in ((f"{v}", (gg, ee) == (g, e)), (f"{v}_published", (gg, ee) == PUBLISHED)):
                        if use:
                            models.setdefault(name, {})[f] = np.array(recs[key]["p"])
    seeds = {n: [int(sum((P[f][s].argmax(1) == labels[folds == f]).sum() for f in range(5))) for s in range(G.FINAL_SEEDS)]
             for n, P in models.items()}
    prob = {n: {rows[i]["run_id"]: P[f].mean(0)[j] for f in range(5) for j, i in enumerate(np.flatnonzero(folds == f))}
            for n, P in models.items()}
    prob["regression"] = {p["run_id"]: np.array([float(p[f"p_{c}"]) for c in cities])
                          for p in csv.DictReader((args.step3 / "predictions.csv").open()) if p["model"] == f"counts_{k}"}
    save_csv(args.out / f"predictions_k{k}.csv", [{"model": m, "run_id": r["run_id"], "city": r["city"],
             **{f"p_{c}": float(x) for c, x in zip(cities, q[r["run_id"]])}} for m, q in prob.items() for r in rows])
    pairs = [("gcn_real", "gcn_noedge"), ("gcn_real", "gcn_perm"), ("gcn_real", "regression"), ("gcn_noedge", "regression")]
    res = {"k": k, "rule": "highest inner accuracy, ties by log-loss (post hoc)", "chosen": chosen, "per_seed_correct": seeds,
           "ensemble_correct": {n: int(per_sample(rows, q, cities)[0].sum()) for n, q in prob.items()},
           "contrasts": {f"{a} vs {b}": contrast(rows, prob[a], prob[b], cities) for a, b in pairs}}
    (args.out / f"summary_k{k}.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
