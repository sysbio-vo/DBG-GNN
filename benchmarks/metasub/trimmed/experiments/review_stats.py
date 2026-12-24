"""Shared statistics for the revision experiments: exact McNemar test and paired station bootstrap."""
from math import comb

import numpy as np

SEED, NB = 2020, 10_000


def per_sample(rows, prob, cities):
    """prob: run_id -> class probabilities. Returns (correct, log-loss) in the order of rows."""
    P = np.array([prob[r["run_id"]] for r in rows], dtype=np.float64)
    y = np.array([list(cities).index(r["city"]) for r in rows])
    return P.argmax(1) == y, -np.log(np.clip(P[np.arange(len(y)), y], 1e-15, None))


def bootstrap(rows, d):
    """Mean of per-sample differences d with a 95% interval; stations resampled within each city."""
    d = np.asarray(d, dtype=np.float64)
    rng = np.random.default_rng(SEED)
    boot = np.zeros(NB)
    for city in sorted({r["city"] for r in rows}):
        ids = [i for i, r in enumerate(rows) if r["city"] == city]
        sites = sorted({rows[i]["site"] for i in ids})
        groups = [d[[i for i in ids if rows[i]["site"] == s]] for s in sites]
        draw = rng.integers(len(sites), size=(NB, len(sites)))
        total = np.array([g.sum() for g in groups])[draw].sum(1)
        boot += (len(ids) / len(rows)) * total / np.array([len(g) for g in groups])[draw].sum(1)
    lo, hi = np.quantile(boot, (0.025, 0.975))
    return {"diff": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi)}


def mcnemar(ok_a, ok_b):
    a, b = int((ok_a & ~ok_b).sum()), int((ok_b & ~ok_a).sum())
    n = a + b
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(a, b) + 1)) / 2 ** n)
    return {"a_only": a, "b_only": b, "p_exact": p}


def contrast(rows, prob_a, prob_b, cities):
    (oa, la), (ob, lb) = per_sample(rows, prob_a, cities), per_sample(rows, prob_b, cities)
    return {"correct_a": int(oa.sum()), "correct_b": int(ob.sum()), "log_loss_a": float(la.mean()),
            "log_loss_b": float(lb.mean()), "mcnemar": mcnemar(oa, ob),
            "accuracy": bootstrap(rows, oa.astype(float) - ob), "log_loss": bootstrap(rows, la - lb)}
