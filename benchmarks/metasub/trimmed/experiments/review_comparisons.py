"""Every paired comparison quoted in the paper, with exact McNemar p-values, from saved predictions only.

Usage: review_comparisons.py RESULTS_DIR REVISION_DIR   ->   REVISION_DIR/comparisons.csv
"""
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from review_stats import bootstrap, contrast, mcnemar

R, V = Path(sys.argv[1]), Path(sys.argv[2])
rows = list(csv.DictReader((R / "data/cohort.csv").open(newline="")))
CITIES = sorted({r["city"] for r in rows})
PAIR = ["Sacramento", "Santiago"]


def load(path, model=None, cities=CITIES):
    """run_id -> probabilities, averaged over seeds where a model has several."""
    P = {}
    for r in csv.DictReader(open(path, newline="")):
        if model is None or r["model"] == model:
            p = [float(r[f"p_{c}"]) for c in cities] if f"p_{cities[0]}" in r else [1 - float(r["p_Santiago"]), float(r["p_Santiago"])]
            P.setdefault(r["run_id"], []).append(p)
    assert P, (path, model)
    return {k: np.mean(v, 0) for k, v in P.items()}


big, mini, pool = R / "large_k_baselines/predictions.csv", R / "minimizer_gnn_m6w10_identity/predictions.csv", R / "pooled_dbg/predictions.csv"
fixed, prim, k31 = R / "dbg_gcn_fixed/predictions.csv", R / "results/predictions.csv", V / "k31_gcn/predictions.csv"
M = {"primary GCN": load(prim, "gcn_k4_s2"), "5-mers, fixed penalty": load(prim, "counts_5mer"),
     "4-mers": load(big, "counts_4"), "5-mers": load(big, "counts_5"), "6-mers": load(big, "counts_6"),
     "12-mer counts": load(big, "counts_12"), "12-mer presence": load(big, "presence_12"),
     "21-mer cosine": load(big, "cosine_21"), "21-mer Jaccard": load(big, "jaccard_21"),
     **{f"GCN k={k} {n}, published settings": load(fixed, f"gcn_{v}_k{k}") for k in (5, 4) for n, v in (("real", "real"), ("permuted", "perm"), ("no edges", "noedge"))},
     "minimiser linear": load(mini, "nodes_std"), "minimiser GCN real": load(mini, "gcn_real"),
     "minimiser GCN permuted": load(mini, "gcn_shuffled"), "minimiser GCN no edges": load(mini, "gcn_noedge"),
     "all 31-mers": load(pool, "kmer31"), "unitigs": load(pool, "unitig"), "random groups": load(pool, "random_groups"),
     "components": load(pool, "component"), "random groups of component size": load(pool, "component_rand"),
     "k=31 GCN real": load(k31, "real"), "k=31 GCN permuted": load(k31, "perm"), "k=31 GCN no edges": load(k31, "noedge"),
     "connected unitigs, regression": load(k31, "regression")}
for tag, folder in (("tuned by log-loss", "gcn_tuned"), ("tuned by accuracy", "gcn_tuned_accuracy"), ("tuned to 2,000 epochs", "gcn_tuned_long")):
    for k in (5, 4):
        if (V / folder / f"predictions_k{k}.csv").exists():
            for n, v in (("real", "gcn_real"), ("permuted", "gcn_perm"), ("no edges", "gcn_noedge")):
                M[f"GCN k={k} {n}, {tag}"] = load(V / folder / f"predictions_k{k}.csv", v)

PS, GP = V / "pooled_standardisation/results_fixed", V / "gcn_pooled_std"
for k in (4, 5):
    if (GP / f"predictions_k{k}.csv").exists():
        for n, v in (("weights only, real", "edges_real"), ("weights only, permuted", "edges_perm"), ("node abundances, real", "full_real"),
                     ("node abundances, permuted", "full_perm"), ("node abundances, no edges", "full_noedge")):
            M[f"pooled-std GCN k={k} {n}"] = load(GP / f"predictions_k{k}.csv", v)
        # fixed_gcn.py unmodified: ten seeds x swab x city, swabs in cohort order; and its regression (log-ratio counts, C by accuracy)
        M[f"fixed_gcn.py k={k}"] = dict(zip([r["run_id"] for r in rows], np.load(PS / f"fixed_gcn_k{k}_prob.npy").mean(0)))
        M[f"{k + 1}-mers, log-ratio, C by accuracy"] = dict(zip([r["run_id"] for r in rows], np.load(PS / f"tuned_lr_{k + 1}mer_prob.npy")))

pairs = [("primary GCN", "5-mers, fixed penalty"), ("12-mer presence", "12-mer counts"),
         ("minimiser GCN real", "minimiser GCN no edges"), ("minimiser GCN real", "minimiser GCN permuted"),
         ("minimiser linear", "minimiser GCN real"), ("unitigs", "random groups"), ("unitigs", "all 31-mers"), ("unitigs", "6-mers"),
         ("components", "random groups of component size"), ("k=31 GCN real", "k=31 GCN permuted"), ("k=31 GCN real", "k=31 GCN no edges"),
         ("k=31 GCN real", "connected unitigs, regression"), ("connected unitigs, regression", "unitigs")]
for name in list(M):
    if name.startswith("GCN k=") and " real, " in name:
        k = name[6]
        pairs += [(name, name.replace("real", "no edges")), (name, name.replace("real", "permuted")), (name, f"{k}-mers" if k == "4" else "5-mers")]
for k in (4, 5):
    g = f"pooled-std GCN k={k}"
    if f"{g} weights only, real" in M:
        pairs += [(f"{g} weights only, real", f"{g} weights only, permuted"), (f"{g} node abundances, real", f"{g} node abundances, permuted"),
                  (f"{g} node abundances, real", f"{g} node abundances, no edges"), (f"{g} weights only, real", f"{k + 1}-mers"),
                  (f"{g} weights only, real", f"{k + 1}-mers, log-ratio, C by accuracy"), (f"fixed_gcn.py k={k}", f"{k + 1}-mers, log-ratio, C by accuracy"),
                  (f"fixed_gcn.py k={k}", f"{k + 1}-mers"), (f"{g} weights only, real", f"GCN k={k} real, published settings"),
                  (f"{k + 1}-mers, log-ratio, C by accuracy", f"{k + 1}-mers")]
out = []
for a, b in pairs:
    c = contrast(rows, M[a], M[b], CITIES)
    out.append({"task": "benchmark", "a": a, "b": b, "correct_a": c["correct_a"], "correct_b": c["correct_b"], "a_only": c["mcnemar"]["a_only"],
                "b_only": c["mcnemar"]["b_only"], "p_mcnemar": c["mcnemar"]["p_exact"], **{f"acc_{k}": v for k, v in c["accuracy"].items()},
                **{f"logloss_{k}": v for k, v in c["log_loss"].items()}})
# flowcell label alone: commonest training city of the flowcell (of all training swabs if the flowcell is new)
label = []
for r in rows:
    tr = [q for q in rows if q["fold"] != r["fold"]]
    c = Counter(q["city"] for q in tr if q["flowcell"] == r["flowcell"]) or Counter(q["city"] for q in tr)
    label.append(c.most_common(1)[0][0] == r["city"])
label = np.array(label)
for a in M:
    ok = np.array([CITIES[int(np.argmax(M[a][r["run_id"]]))] == r["city"] for r in rows])
    m = mcnemar(ok, label)
    out.append({"task": "benchmark", "a": a, "b": "flowcell label", "correct_a": int(ok.sum()), "correct_b": int(label.sum()), "a_only": m["a_only"],
                "b_only": m["b_only"], "p_mcnemar": m["p_exact"], **{f"acc_{k}": v for k, v in bootstrap(rows, ok.astype(float) - label).items()}})
sub = [r for r in rows if r["flowcell"] == next(q["flowcell"] for q in rows if q["city"] == "Sacramento")]
W = {n: load(R / "within_flowcell/predictions.csv", m, PAIR) for n, m in (("6-mers", "counts_6"), ("12-mer counts", "counts_12"), ("12-mer presence", "presence_12"),
     ("21-mer cosine", "cosine_21"), ("21-mer Jaccard", "jaccard_21"), ("all 31-mers", "kmer31"), ("unitigs", "unitig"), ("random groups", "random_groups"),
     ("components", "component"), ("random groups of component size", "component_rand"))}
base = np.array([r["city"] == "Sacramento" for r in sub])
for a, b in (("unitigs", "random groups"), ("unitigs", "6-mers"), ("unitigs", "all 31-mers"), ("6-mers", "21-mer cosine"), ("components", "random groups of component size")):
    c = contrast(sub, W[a], W[b], PAIR)
    out.append({"task": "within flowcell", "a": a, "b": b, "correct_a": c["correct_a"], "correct_b": c["correct_b"], "a_only": c["mcnemar"]["a_only"],
                "b_only": c["mcnemar"]["b_only"], "p_mcnemar": c["mcnemar"]["p_exact"], **{f"acc_{k}": v for k, v in c["accuracy"].items()},
                **{f"logloss_{k}": v for k, v in c["log_loss"].items()}})
for a in W:
    ok = np.array([PAIR[int(np.argmax(W[a][r["run_id"]]))] == r["city"] for r in sub])
    m = mcnemar(ok, base)
    out.append({"task": "within flowcell", "a": a, "b": "flowcell label (always Sacramento)", "correct_a": int(ok.sum()), "correct_b": int(base.sum()),
                "a_only": m["a_only"], "b_only": m["b_only"], "p_mcnemar": m["p_exact"]})
with (V / "comparisons.csv").open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
for o in out:
    f = lambda t: "" if f"{t}_diff" not in o else f"{t} {o[t + '_diff']:+.3f} [{o[t + '_ci_low']:+.3f}, {o[t + '_ci_high']:+.3f}]"
    print(f"{o['task'][:6]} | {o['a']} {o['correct_a']} vs {o['b']} {o['correct_b']} | {o['a_only']}:{o['b_only']} p={o['p_mcnemar']:.3g} | {f('acc')} | {f('logloss')}")
