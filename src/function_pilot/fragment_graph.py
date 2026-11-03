"""Sparse candidate-weighted fragment graph. STRING edges and candidate overlap stay separate."""

from __future__ import annotations

import logging
from collections import defaultdict

from function_pilot.candidates import CandidateSet
from function_pilot.config import MAX_W_PAIRS, MIN_W
from function_pilot.io_string import Edge

LOGGER = logging.getLogger(__name__)


def pair_key(left: str, right: str) -> tuple[str, str]:
    return (left, right) if left < right else (right, left)


def invert_candidates(candidates: dict[str, CandidateSet]) -> dict[str, list[tuple[str, float]]]:
    """protein → [(fragment_id, weight)]. Empty candidate sets contribute nothing."""
    inverted: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for fragment_id, choice in candidates.items():
        for hit, weight in zip(choice.hits, choice.weights):
            inverted[hit.target].append((fragment_id, weight))
    return dict(inverted)


def string_score_map(edges: list[Edge]) -> dict[tuple[str, str], int]:
    scores: dict[tuple[str, str], int] = {}
    for edge in edges:
        key = pair_key(edge.a, edge.b)
        prev = scores.get(key, 0)
        if edge.score > prev:
            scores[key] = edge.score
    return scores


def build_weighted_edges(
    candidates: dict[str, CandidateSet],
    edges: list[Edge],
    *,
    min_w: float = MIN_W,
    max_pairs: int = MAX_W_PAIRS,
    degree_normalize: bool = False,
    degrees: dict[str, int] | None = None,
) -> dict[tuple[str, str], float]:
    """W_ij = sum_p sum_r q_i(p) q_j(r) S(p,r). Accumulates via STRING edges only."""
    inverted = invert_candidates(candidates)
    weights: dict[tuple[str, str], float] = {}
    for edge in edges:
        if edge.a == edge.b:
            continue
        left = inverted.get(edge.a)
        right = inverted.get(edge.b)
        if not left or not right:
            continue
        score = float(edge.score)
        if degree_normalize and degrees:
            denom = max(degrees.get(edge.a, 1), 1) * max(degrees.get(edge.b, 1), 1)
            score = score / denom
        for fragment_i, q_i in left:
            for fragment_j, q_j in right:
                if fragment_i == fragment_j:
                    continue
                key = pair_key(fragment_i, fragment_j)
                weights[key] = weights.get(key, 0.0) + q_i * q_j * score
                if len(weights) > max_pairs:
                    raise RuntimeError(
                        f"fragment graph exceeded {max_pairs} pairs; raise min_w or lower K"
                    )
    return {key: value for key, value in weights.items() if value >= min_w}


def overlap_pairs(candidates: dict[str, CandidateSet]) -> set[tuple[str, str]]:
    """Pairs that share at least one candidate protein. Not a STRING edge."""
    inverted = invert_candidates(candidates)
    pairs: set[tuple[str, str]] = set()
    for fragment_rows in inverted.values():
        ids = sorted({fragment_id for fragment_id, _weight in fragment_rows})
        for i, left in enumerate(ids):
            for right in ids[i + 1 :]:
                pairs.add((left, right))
    return pairs


def top_hit_edges(
    candidates: dict[str, CandidateSet],
    scores: dict[tuple[str, str], int],
) -> dict[tuple[str, str], float]:
    fragments = [fragment_id for fragment_id, choice in candidates.items() if choice.top_target]
    weights: dict[tuple[str, str], float] = {}
    for i, left in enumerate(fragments):
        top_left = candidates[left].top_target
        assert top_left is not None
        for right in fragments[i + 1 :]:
            top_right = candidates[right].top_target
            assert top_right is not None
            if top_left == top_right:
                continue
            score = scores.get(pair_key(top_left, top_right), 0)
            if score:
                weights[pair_key(left, right)] = float(score)
    return weights


def graph_stats(
    weights: dict[tuple[str, str], float],
    fragment_ids: list[str],
) -> dict:
    degree: dict[str, int] = defaultdict(int)
    for left, right in weights:
        degree[left] += 1
        degree[right] += 1
    isolated = sum(1 for fragment_id in fragment_ids if degree[fragment_id] == 0)
    values = list(weights.values())
    deg_values = [degree[fragment_id] for fragment_id in fragment_ids]
    return {
        "n_fragments": len(fragment_ids),
        "n_edges": len(weights),
        "n_isolated": isolated,
        "isolated_fraction": isolated / len(fragment_ids) if fragment_ids else 0.0,
        "mean_degree": (sum(deg_values) / len(deg_values)) if deg_values else 0.0,
        "max_degree": max(deg_values) if deg_values else 0,
        "mean_weight": (sum(values) / len(values)) if values else 0.0,
        "max_weight": max(values) if values else 0.0,
    }


def mean_candidate_degree(choice: CandidateSet, degrees: dict[str, int]) -> float:
    if not choice.hits:
        return 0.0
    return sum(degrees.get(hit.target, 0) for hit in choice.hits) / len(choice.hits)


def degree_bias(
    weights: dict[tuple[str, str], float],
    candidates: dict[str, CandidateSet],
    degrees: dict[str, int],
    sample: int = 5000,
) -> dict:
    """Pearson correlation of W with product of mean candidate STRING degrees."""
    items = list(weights.items())
    if len(items) > sample:
        items = items[:: max(1, len(items) // sample)]
    xs = []
    ys = []
    for (left, right), weight in items:
        prod = mean_candidate_degree(candidates[left], degrees) * mean_candidate_degree(
            candidates[right], degrees
        )
        xs.append(prod)
        ys.append(weight)
    if len(xs) < 3:
        return {"n": len(xs), "pearson": 0.0}
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    var_x = sum((value - mean_x) ** 2 for value in xs)
    var_y = sum((value - mean_y) ** 2 for value in ys)
    if var_x == 0 or var_y == 0:
        return {"n": len(xs), "pearson": 0.0}
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    return {"n": len(xs), "pearson": cov / (var_x * var_y) ** 0.5}
