"""Sensitivity analysis: k31_gcn.py with settings chosen by inner accuracy (see PLAN.md).

Same inner fits. Rule: highest pooled inner accuracy, ties broken by lower inner log-loss. Final fits are reused where both
rules agree and repeated with the same seeds where they do not.
"""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

import k31_gcn as K
from large_k_baselines import save_csv
from review_stats import contrast, per_sample


def choose(recs, w, f, labels, folds):
    best = None
    for g, e in itertools.product(range(len(K.GRID)), K.EPOCHS):
        ok, ll = 0, []
        for h in sorted(set(range(5)) - {f}):
            held = np.flatnonzero(folds == h)
            P = np.array(recs[f"inner|{w}|{f}|{h}|{g}"]["out"][str(e)][0])
            ok += int((P.argmax(1) == labels[held]).sum())
            ll.extend(-np.log(np.clip(P[np.arange(len(held)), labels[held]], 1e-15, None)))
        if best is None or (-ok, np.mean(ll)) < best[:2]:
            best = (-ok, float(np.mean(ll)), g, e)
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for a in ("--data", "--pooled", "--planned", "--out"):
        ap.add_argument(a, type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader((args.data / "cohort.csv").open(newline="")))
    cities = sorted({r["city"] for r in rows})
    labels = np.array([cities.index(r["city"]) for r in rows])
    folds = np.array([int(r["fold"]) for r in rows])
    recs = {r["key"]: r for r in map(json.loads, (args.planned / "fits.jsonl").open())}
    chosen, prob, seeds = {}, {w: {} for w in K.WIRINGS}, {w: [{} for _ in range(K.FINAL_SEEDS)] for w in K.WIRINGS}
    for f in range(5):
        data = None
        for w in K.WIRINGS:
            ok, ll, g, e = choose(recs, w, f, labels, folds)
            _, g0, e0 = K.choose(recs, w, f, labels, folds)
            same = (g, e) == (g0, e0)
            chosen[f"{w}|fold{f}"] = {**K.GRID[g], "epochs": e, "inner_correct": -ok, "inner_log_loss": ll, "same_as_planned": same}
            train, held = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
            if not same:
                data = data or K.fold_data(f, args.pooled)[:2]
                items = K.local(K.wire(data[0], w, f), data[1])
            P = []
            for s in range(K.FINAL_SEEDS):
                p = recs[f"final|{w}|{f}|{s}"]["out"][str(e0)][0] if same else \
                    K.fit(items, labels, train, held, data[0].shape[0], len(cities), K.SEED + 100 * s + f, K.GRID[g], (e,), args.device)[e][0]
                P.append(p)
                seeds[w][s].update({rows[i]["run_id"]: q for i, q in zip(held, p)})
            prob[w].update({rows[i]["run_id"]: q for i, q in zip(held, np.mean(P, 0))})
            print(f"fold {f} {w}: {chosen[f'{w}|fold{f}']}", flush=True)
    prob["regression"] = {p["run_id"]: np.array([float(p[f"p_{c}"]) for c in cities])
                          for p in csv.DictReader((args.planned / "predictions.csv").open()) if p["model"] == "regression"}
    save_csv(args.out / "predictions.csv", [{"model": m, "run_id": r["run_id"], "city": r["city"],
             **{f"p_{c}": float(x) for c, x in zip(cities, q[r["run_id"]])}} for m, q in prob.items() for r in rows])
    res = {"rule": "highest inner accuracy, ties by log-loss", "chosen": chosen,
           "per_seed_correct": {w: [int(per_sample(rows, s, cities)[0].sum()) for s in seeds[w]] for w in K.WIRINGS},
           "contrasts": {f"{a} vs {b}": contrast(rows, prob[a], prob[b], cities)
                         for a, b in (("real", "perm"), ("real", "noedge"), ("real", "regression"), ("noedge", "regression"))}}
    (args.out / "summary.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res["per_seed_correct"]))
    for n, c in res["contrasts"].items():
        print(n, c["correct_a"], c["correct_b"], c["mcnemar"], c["accuracy"], c["log_loss"])


if __name__ == "__main__":
    main()
