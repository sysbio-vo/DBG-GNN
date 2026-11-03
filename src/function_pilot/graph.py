"""STRING association graphs, channel ablations, and a degree-preserving shuffle."""

from __future__ import annotations

import random
from collections import defaultdict

from function_pilot.io_string import Edge


def filter_edges(
    edges: list[Edge],
    *,
    drop_positive: tuple[str, ...] = (),
    require_positive: tuple[str, ...] = (),
    min_score: int | None = None,
) -> list[Edge]:
    kept: list[Edge] = []
    for edge in edges:
        if min_score is not None and edge.score < min_score:
            continue
        if any(edge.channels.get(name, 0) > 0 for name in drop_positive):
            continue
        if require_positive and not all(edge.channels.get(name, 0) > 0 for name in require_positive):
            continue
        kept.append(edge)
    return kept


def adjacency(edges: list[Edge]) -> dict[str, list[tuple[str, int]]]:
    neighbors: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for edge in edges:
        neighbors[edge.a].append((edge.b, edge.score))
        neighbors[edge.b].append((edge.a, edge.score))
    return dict(neighbors)


def degree_sequence(edges: list[Edge]) -> dict[str, int]:
    degrees: dict[str, int] = defaultdict(int)
    for edge in edges:
        degrees[edge.a] += 1
        degrees[edge.b] += 1
    return dict(degrees)


def shuffle_edges(edges: list[Edge], seed: int, nswap_mult: int = 10) -> list[Edge]:
    """Degree-preserving double-edge swaps. Scores are reattached at random."""
    if len(edges) < 2:
        return list(edges)
    rng = random.Random(seed)
    pairs = [(edge.a, edge.b) if edge.a < edge.b else (edge.b, edge.a) for edge in edges]
    pair_set = set(pairs)
    scores = [edge.score for edge in edges]
    nswap = nswap_mult * len(pairs)
    swaps = 0
    tries = 0
    max_tries = nswap * 20
    while swaps < nswap and tries < max_tries:
        tries += 1
        i = rng.randrange(len(pairs))
        j = rng.randrange(len(pairs))
        if i == j:
            continue
        a, b = pairs[i]
        c, d = pairs[j]
        if len({a, b, c, d}) < 4:
            continue
        if rng.random() < 0.5:
            new_i, new_j = _ordered(a, c), _ordered(b, d)
        else:
            new_i, new_j = _ordered(a, d), _ordered(b, c)
        if new_i[0] == new_i[1] or new_j[0] == new_j[1]:
            continue
        if new_i in pair_set or new_j in pair_set:
            continue
        pair_set.remove(pairs[i])
        pair_set.remove(pairs[j])
        pairs[i], pairs[j] = new_i, new_j
        pair_set.add(new_i)
        pair_set.add(new_j)
        swaps += 1
    rng.shuffle(scores)
    return [
        Edge(a, b, score, {})
        for (a, b), score in zip(pairs, scores)
    ]


def _ordered(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)
