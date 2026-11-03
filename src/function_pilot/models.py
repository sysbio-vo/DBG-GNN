"""Homology transfer and a feature-matched multi-label logistic."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import SGDClassifier
from sklearn.multiclass import OneVsRestClassifier

from function_pilot.features import KMER_VOCAB, kmer3_counts


def kmer_matrix(sequences: list[str]) -> csr_matrix:
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    n_features = len(KMER_VOCAB)
    for row, sequence in enumerate(sequences):
        length = max(len(sequence) - 2, 1)
        for col, count in kmer3_counts(sequence).items():
            rows.append(row)
            cols.append(col)
            data.append(count / length)
    return csr_matrix((data, (rows, cols)), shape=(len(sequences), n_features), dtype=np.float32)


def stack_features(kmer: csr_matrix, neighbor: np.ndarray | None) -> csr_matrix:
    if neighbor is None:
        return kmer
    return hstack([kmer, csr_matrix(neighbor, dtype=np.float32)], format="csr")


def fit_logistic(x: csr_matrix, y: np.ndarray, seed: int) -> OneVsRestClassifier:
    if y.ndim != 2 or y.shape[1] == 0:
        raise ValueError("label matrix must be 2-d with at least one term")
    base = SGDClassifier(
        loss="log_loss",
        alpha=1e-4,
        max_iter=1000,
        tol=1e-3,
        random_state=seed,
    )
    model = OneVsRestClassifier(base, n_jobs=8)
    model.fit(x, y)
    return model


def predict_proba(model: OneVsRestClassifier, x: csr_matrix) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(x), dtype=np.float32)
    scores = np.asarray(model.decision_function(x), dtype=np.float32)
    return 1.0 / (1.0 + np.exp(-scores))


def homology_scores(
    hits: list[tuple[str, str, float, float]],
    train_labels: dict[str, set[str]],
    terms: list[str],
    queries: list[str],
    min_pident: float,
    min_qcov: float,
) -> np.ndarray:
    """Score-weighted GO transfer from train hits. No test labels."""
    term_index = {term: i for i, term in enumerate(terms)}
    by_query: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for query, target, pident, qcov in hits:
        if pident < min_pident or qcov < min_qcov:
            continue
        if target not in train_labels:
            continue
        by_query[query].append((target, pident))
    matrix = np.zeros((len(queries), len(terms)), dtype=np.float32)
    for row, query in enumerate(queries):
        weight_sum = 0.0
        totals = np.zeros(len(terms), dtype=np.float32)
        for target, pident in by_query.get(query, ()):
            weight_sum += pident
            for term in train_labels[target]:
                index = term_index.get(term)
                if index is not None:
                    totals[index] += pident
        if weight_sum:
            matrix[row] = totals / weight_sum
    return matrix


def best_hit(
    hits: list[tuple[str, str, float, float]],
    allowed_targets: set[str],
    min_pident: float,
    min_qcov: float,
) -> dict[str, tuple[str, float]]:
    chosen: dict[str, tuple[str, float]] = {}
    for query, target, pident, qcov in hits:
        if target not in allowed_targets:
            continue
        if pident < min_pident or qcov < min_qcov:
            continue
        prev = chosen.get(query)
        if prev is None or pident > prev[1]:
            chosen[query] = (target, pident)
    return chosen


def max_pident(
    hits: list[tuple[str, str, float, float]],
    allowed_targets: set[str],
) -> dict[str, float]:
    best: dict[str, float] = {}
    for query, target, pident, _qcov in hits:
        if target not in allowed_targets:
            continue
        if pident > best.get(query, -1.0):
            best[query] = pident
    return best


def parse_m8(path) -> list[tuple[str, str, float, float]]:
    hits: list[tuple[str, str, float, float]] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) < 4:
                continue
            hits.append((parts[0], parts[1], float(parts[2]), float(parts[3])))
    return hits
