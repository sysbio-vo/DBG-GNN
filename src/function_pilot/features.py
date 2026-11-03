"""Sequence k-mers and neighbour GO frequencies from training labels only."""

from __future__ import annotations

from itertools import product

AA = "ACDEFGHIKLMNPQRSTVWY"
KMER_VOCAB = ["".join(parts) for parts in product(AA, repeat=3)]
KMER_INDEX = {kmer: i for i, kmer in enumerate(KMER_VOCAB)}


def kmer3_counts(sequence: str) -> dict[int, int]:
    counts: dict[int, int] = {}
    for i in range(len(sequence) - 2):
        token = sequence[i:i + 3]
        index = KMER_INDEX.get(token)
        if index is None:
            continue
        counts[index] = counts.get(index, 0) + 1
    return counts


def neighbor_term_scores(
    node: str,
    adjacency: dict[str, list[tuple[str, int]]],
    train_labels: dict[str, set[str]],
    terms: list[str],
) -> list[float]:
    """Weighted fraction of training neighbours annotated with each term.

    ``train_labels`` must contain only training proteins. The query node's own
    labels are never read. Test-node identity may be used to look up edges.
    """
    term_index = {term: i for i, term in enumerate(terms)}
    totals = [0.0] * len(terms)
    weight_sum = 0.0
    for neighbour, score in adjacency.get(node, ()):
        labels = train_labels.get(neighbour)
        if not labels:
            continue
        weight = score / 1000.0
        weight_sum += weight
        for term in labels:
            index = term_index.get(term)
            if index is not None:
                totals[index] += weight
    if weight_sum == 0:
        return totals
    return [value / weight_sum for value in totals]


def mixed_neighbor_scores(
    candidates: list[tuple[tuple[str, float], ...]],
    adjacency: dict[str, list[tuple[str, int]]],
    train_labels: dict[str, set[str]],
    terms: list[str],
) -> list[list[float]]:
    """sum_p q(p) neighbor_term_scores(p). Empty candidate lists stay zeros."""
    rows = []
    cache: dict[str, list[float]] = {}
    n_terms = len(terms)
    for choice in candidates:
        mixed = [0.0] * n_terms
        for node, weight in choice:
            if node not in cache:
                cache[node] = neighbor_term_scores(node, adjacency, train_labels, terms)
            scores = cache[node]
            for index, value in enumerate(scores):
                mixed[index] += weight * value
        rows.append(mixed)
    return rows


def has_train_neighbour(
    node: str,
    adjacency: dict[str, list[tuple[str, int]]],
    train_ids: set[str],
) -> bool:
    return any(neighbour in train_ids for neighbour, _score in adjacency.get(node, ()))
