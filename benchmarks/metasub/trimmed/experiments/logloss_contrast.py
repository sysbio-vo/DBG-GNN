"""Paired site-within-city bootstrap of per-sample log-loss differences (same scheme as accuracy)."""
import csv
import sys

import numpy as np

SEED, NB = 2020, 10_000


def load(path, model, cities, binary=False):
    out = {}
    for p in csv.DictReader(open(path, newline="")):
        if p.get("model", model) != model:
            continue
        if binary:
            ps = float(p["p_Santiago"])
            pr = {"Sacramento": 1 - ps, "Santiago": ps}
        else:
            pr = {c: float(p[f"p_{c}"]) for c in cities}
        out[p["run_id"]] = pr
    return out


def contrast(rows, a, b):
    d = np.array([-np.log(max(a[r["run_id"]][r["city"]], 1e-15)) + np.log(max(b[r["run_id"]][r["city"]], 1e-15)) for r in rows])
    rng = np.random.default_rng(SEED)
    boot = np.zeros(NB)
    for city in sorted({r["city"] for r in rows}):
        ids = [i for i, r in enumerate(rows) if r["city"] == city]
        sites = sorted({rows[i]["site"] for i in ids})
        groups = [d[[i for i in ids if rows[i]["site"] == s]] for s in sites]
        draw = rng.integers(len(sites), size=(NB, len(sites)))
        boot += (len(ids) / len(rows)) * np.array([g.sum() for g in groups])[draw].sum(1) / np.array([len(g) for g in groups])[draw].sum(1)
    return d.mean(), *np.quantile(boot, (0.025, 0.975))


if __name__ == "__main__":
    R = sys.argv[1]
    rows = list(csv.DictReader(open(f"{R}/data/cohort.csv", newline="")))
    cities = sorted({r["city"] for r in rows})
    full = load(f"{R}/kmer31_full/predictions_benchmark.csv", None, cities)
    P = {m: load(f"{R}/pooled_dbg/predictions.csv", m, cities) for m in ("unitig", "random_groups", "kmer31")}
    for a, b in (("unitig", "kmer31_full"), ("unitig", "random_groups"), ("random_groups", "kmer31_full")):
        A, B = (full if a == "kmer31_full" else P[a]), (full if b == "kmer31_full" else P[b])
        print("benchmark  %-14s - %-12s log-loss diff %+.3f [%+.3f, %+.3f]" % (a, b, *contrast(rows, A, B)))
    sub = [r for r in rows if r["flowcell"] == "H75CGCCXY" and r["city"] in ("Sacramento", "Santiago")]
    W = {m: load(f"{R}/within_flowcell/predictions.csv", m, cities, True) for m in ("unitig", "random_groups", "kmer31")}
    for a, b in (("unitig", "kmer31"), ("unitig", "random_groups")):
        print("flowcell   %-14s - %-12s log-loss diff %+.3f [%+.3f, %+.3f]" % (a, b, *contrast(sub, W[a], W[b])))
