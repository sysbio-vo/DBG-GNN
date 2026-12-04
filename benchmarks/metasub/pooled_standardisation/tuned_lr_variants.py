"""Count baseline with C chosen inside the training folds, for several input scalings.

    python benchmarks/metasub/pooled_standardisation/tuned_lr_variants.py benchmarks/metasub/pooled_standardisation/data K
"""
import csv, sys, warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
DATA, K = sys.argv[1], int(sys.argv[2])
rows = list(csv.DictReader(open(DATA + "/cohort.csv")))
cities = sorted({r["city"] for r in rows}); y = np.array([cities.index(r["city"]) for r in rows]); folds = np.array([int(r["fold"]) for r in rows])
c = np.stack([np.load(f"{DATA}/graphs/{r['run_id']}.npz")[f"counts_{K}"].astype(float) for r in rows])
P = c / c.sum(1, keepdims=True)
INPUTS = {"max-scaled (as published)": c / c.max(1, keepdims=True), "relative frequency": P, "log of relative frequency": np.log(P),
          "centred log-ratio": np.log(P) - np.log(P).mean(1, keepdims=True)}
CS = [0.001, 0.01, 0.1, 1.0]
model = lambda C, std: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000)) if std else LogisticRegression(C=C, max_iter=5000)
print(f"{K}-mers, same folds; C chosen by inner cross-validation over the four training folds unless fixed")
for name, X in INPUTS.items():
    for std in (False, True):
        if name != "max-scaled (as published)" and not std: continue
        pred = np.empty(64, int); chosen = []
        for outer in range(5):
            tot = []
            for C in CS:
                n = 0
                for v in range(5):
                    if v == outer: continue
                    tr = (folds != outer) & (folds != v); va = folds == v
                    n += int((model(C, std).fit(X[tr], y[tr]).predict(X[va]) == y[va]).sum())
                tot.append(n)
            C = CS[int(np.argmax(tot))]; chosen.append(C)
            pred[folds == outer] = model(C, std).fit(X[folds != outer], y[folds != outer]).predict(X[folds == outer])
        print(f"   {name:28s} {'standardised' if std else 'not standardised':17s} C tuned {chosen}: {int((pred == y).sum())}/64  per city {[int(((pred == y) & (y == k)).sum()) for k in range(4)]}", flush=True)
X = c / c.max(1, keepdims=True); pred = np.empty(64, int)
for outer in range(5): pred[folds == outer] = LogisticRegression(C=1.0, max_iter=5000, tol=1e-6).fit(X[folds != outer], y[folds != outer]).predict(X[folds == outer])
print(f"   max-scaled, not standardised, C fixed at 1 (the paper): {int((pred == y).sum())}/64")
