"""Association recovery for distinct-parent fragment pairs. Parents are scoring labels only."""

from __future__ import annotations

import random
from collections import defaultdict

from sklearn.metrics import average_precision_score, roc_auc_score

from function_pilot.candidates import CandidateSet, parent_rank
from function_pilot.config import ASSOC_BASELINE_MARGIN, ASSOC_MIN_POSITIVES, ASSOC_SHUFFLE_MARGIN
from function_pilot.fragment_graph import pair_key
from function_pilot.fragments import Fragment
from function_pilot.io_string import Edge


def kmer_set(sequence: str) -> set[str]:
    return {sequence[i:i + 3] for i in range(len(sequence) - 2)}


def jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def distinct_parent_positives(
    fragments: list[Fragment],
    edges: list[Edge],
) -> list[tuple[str, str]]:
    by_parent: dict[str, list[str]] = defaultdict(list)
    for fragment in fragments:
        by_parent[fragment.protein_id].append(fragment.fragment_id)
    positives: list[tuple[str, str]] = []
    for edge in edges:
        left_frags = by_parent.get(edge.a)
        right_frags = by_parent.get(edge.b)
        if not left_frags or not right_frags:
            continue
        for fragment_i in left_frags:
            for fragment_j in right_frags:
                if fragment_i == fragment_j:
                    continue
                positives.append(pair_key(fragment_i, fragment_j))
    return list(dict.fromkeys(positives))


def sample_negatives(
    fragments: list[Fragment],
    positives: set[tuple[str, str]],
    n: int,
    seed: int,
) -> list[tuple[str, str]]:
    ids = [fragment.fragment_id for fragment in fragments]
    parent = {fragment.fragment_id: fragment.protein_id for fragment in fragments}
    rng = random.Random(seed)
    negatives: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set(positives)
    attempts = 0
    while len(negatives) < n and attempts < n * 50:
        attempts += 1
        left, right = rng.sample(ids, 2)
        if parent[left] == parent[right]:
            continue
        key = pair_key(left, right)
        if key in seen:
            continue
        seen.add(key)
        negatives.append(key)
    return negatives


def pair_scores(
    pairs: list[tuple[str, str]],
    weights: dict[tuple[str, str], float],
) -> list[float]:
    return [weights.get(pair, 0.0) for pair in pairs]


def pair_top_hit_scores(
    pairs: list[tuple[str, str]],
    candidates: dict[str, CandidateSet],
    string_scores: dict[tuple[str, str], int],
) -> list[float]:
    scores = []
    for left, right in pairs:
        top_left = candidates[left].top_target
        top_right = candidates[right].top_target
        if not top_left or not top_right or top_left == top_right:
            scores.append(0.0)
            continue
        scores.append(float(string_scores.get(pair_key(top_left, top_right), 0)))
    return scores


def precision_at_n(y_true: list[int], y_score: list[float], n: int) -> float:
    if not y_true or n <= 0:
        return 0.0
    order = sorted(range(len(y_score)), key=lambda i: y_score[i], reverse=True)[:n]
    return sum(y_true[i] for i in order) / n


def ranking_metrics(y_true: list[int], y_score: list[float]) -> dict[str, float]:
    if not y_true or max(y_true) == 0:
        return {"auprc": 0.0, "auroc": 0.5, "p@100": 0.0, "n": len(y_true), "n_pos": 0}
    return {
        "auprc": float(average_precision_score(y_true, y_score)),
        "auroc": float(roc_auc_score(y_true, y_score)) if len(set(y_true)) > 1 else 0.5,
        "p@100": precision_at_n(y_true, y_score, 100),
        "n": len(y_true),
        "n_pos": int(sum(y_true)),
    }


def sequence_jaccard_scores(
    pairs: list[tuple[str, str]],
    sequences: dict[str, str],
) -> list[float]:
    cache: dict[str, set[str]] = {}

    def kmers(fragment_id: str) -> set[str]:
        cached = cache.get(fragment_id)
        if cached is None:
            cached = kmer_set(sequences[fragment_id])
            cache[fragment_id] = cached
        return cached

    return [jaccard(kmers(left), kmers(right)) for left, right in pairs]


def pair_strata(
    pairs: list[tuple[str, str]],
    fragments: list[Fragment],
    candidates: dict[str, CandidateSet],
) -> dict[str, list[int]]:
    parent = {fragment.fragment_id: fragment.protein_id for fragment in fragments}
    length = {fragment.fragment_id: fragment.length for fragment in fragments}
    both_parents = []
    top_is_parent = []
    short = []
    for left, right in pairs:
        rank_l = parent_rank(candidates[left], parent[left])
        rank_r = parent_rank(candidates[right], parent[right])
        both_parents.append(int(rank_l is not None and rank_r is not None))
        top_is_parent.append(int(rank_l == 1 and rank_r == 1))
        short.append(int(length[left] == 50 or length[right] == 50))
    return {
        "both_parents_in_C": both_parents,
        "both_top_hit_parent": top_is_parent,
        "either_len_50": short,
    }


def association_gate(
    unseen_w_auprc: float,
    unseen_shuffle_auprc: float,
    unseen_tophit_auprc: float,
    unseen_seq_auprc: float,
    n_pos: int,
) -> tuple[bool, str]:
    if n_pos < ASSOC_MIN_POSITIVES:
        return False, f"only {n_pos} distinct-parent STRING pairs (need {ASSOC_MIN_POSITIVES})"
    vs_shuffle = unseen_w_auprc - unseen_shuffle_auprc
    vs_baseline = max(unseen_w_auprc - unseen_tophit_auprc, unseen_w_auprc - unseen_seq_auprc)
    if vs_shuffle >= ASSOC_SHUFFLE_MARGIN and vs_baseline >= ASSOC_BASELINE_MARGIN:
        return True, "unseen W beats shuffled STRING and a non-STRING baseline"
    return False, (
        f"unseen W AUPRC {unseen_w_auprc:.3f} vs shuffle {unseen_shuffle_auprc:.3f} "
        f"(Δ {vs_shuffle:.3f}, need {ASSOC_SHUFFLE_MARGIN}) and vs best baseline "
        f"{max(unseen_tophit_auprc, unseen_seq_auprc):.3f} (Δ {vs_baseline:.3f}, need {ASSOC_BASELINE_MARGIN})"
    )
