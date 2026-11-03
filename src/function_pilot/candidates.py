"""Top-K source-protein candidates from sequence only. Parent IDs are never used."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from function_pilot.config import (
    CANDIDATE_K,
    CANDIDATE_MAX_EVALUE,
    CANDIDATE_MIN_QCOV,
    CANDIDATE_TEMPERATURE,
)
from function_pilot.fragments import Fragment


@dataclass(frozen=True)
class Hit:
    query: str
    target: str
    pident: float
    qcov: float
    evalue: float
    bits: float


@dataclass(frozen=True)
class CandidateSet:
    fragment_id: str
    hits: tuple[Hit, ...]
    weights: tuple[float, ...]

    @property
    def empty(self) -> bool:
        return not self.hits

    @property
    def top_target(self) -> str | None:
        return self.hits[0].target if self.hits else None

    def weight_of(self, target: str) -> float:
        for hit, weight in zip(self.hits, self.weights):
            if hit.target == target:
                return weight
        return 0.0


def parse_search_hits(path: Path) -> list[Hit]:
    hits: list[Hit] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) < 6:
                continue
            hits.append(
                Hit(
                    query=parts[0],
                    target=parts[1],
                    pident=float(parts[2]),
                    qcov=float(parts[3]),
                    evalue=float(parts[4]),
                    bits=float(parts[5]),
                )
            )
    return hits


def coverage_ok(qcov: float, min_qcov_percent: float) -> bool:
    """MMseqs qcov is a fraction in recent versions and a percent in older ones."""
    threshold = min_qcov_percent / 100.0 if qcov <= 1.0 else min_qcov_percent
    return qcov >= threshold


def compatibility_weights(bits: list[float], temperature: float) -> list[float]:
    """Temperature-scaled softmax of bit scores. These are compatibility weights, not probabilities."""
    if not bits:
        return []
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    scaled = [value / temperature for value in bits]
    top = max(scaled)
    exps = [math.exp(value - top) for value in scaled]
    total = sum(exps)
    return [value / total for value in exps]


def select_candidates(
    hits: list[Hit],
    queries: list[str],
    *,
    top_k: int = CANDIDATE_K,
    max_evalue: float = CANDIDATE_MAX_EVALUE,
    min_qcov: float = CANDIDATE_MIN_QCOV,
    temperature: float = CANDIDATE_TEMPERATURE,
    allowed_targets: set[str] | None = None,
) -> dict[str, CandidateSet]:
    grouped: dict[str, list[Hit]] = defaultdict(list)
    for hit in hits:
        if allowed_targets is not None and hit.target not in allowed_targets:
            continue
        if hit.evalue > max_evalue or not coverage_ok(hit.qcov, min_qcov):
            continue
        grouped[hit.query].append(hit)
    selected: dict[str, CandidateSet] = {}
    for query in queries:
        ranked = sorted(grouped.get(query, ()), key=lambda hit: hit.bits, reverse=True)
        kept: list[Hit] = []
        seen: set[str] = set()
        for hit in ranked:
            if hit.target in seen:
                continue
            seen.add(hit.target)
            kept.append(hit)
            if len(kept) >= top_k:
                break
        weights = compatibility_weights([hit.bits for hit in kept], temperature)
        selected[query] = CandidateSet(query, tuple(kept), tuple(weights))
    return selected


def parent_rank(candidates: CandidateSet, parent_id: str) -> int | None:
    for index, hit in enumerate(candidates.hits, start=1):
        if hit.target == parent_id:
            return index
    return None


def recall_at_k(candidates: dict[str, CandidateSet], fragments: list[Fragment], k: int) -> float:
    if not fragments:
        return 0.0
    hits = 0
    for fragment in fragments:
        rank = parent_rank(candidates[fragment.fragment_id], fragment.protein_id)
        if rank is not None and rank <= k:
            hits += 1
    return hits / len(fragments)


def candidate_summary(
    candidates: dict[str, CandidateSet],
    fragments: list[Fragment],
    ks: tuple[int, ...] = (1, 5, 10, 20),
) -> dict:
    sizes = [len(candidates[frag.fragment_id].hits) for frag in fragments]
    empty = sum(size == 0 for size in sizes)
    top1 = []
    entropy = []
    for fragment in fragments:
        choice = candidates[fragment.fragment_id]
        if choice.empty:
            continue
        top1.append(choice.weights[0])
        entropy.append(-sum(weight * math.log(weight) for weight in choice.weights if weight > 0))
    return {
        "n_fragments": len(fragments),
        "n_empty": empty,
        "empty_fraction": empty / len(fragments) if fragments else 0.0,
        "mean_set_size": (sum(sizes) / len(sizes)) if sizes else 0.0,
        "mean_top1_weight": (sum(top1) / len(top1)) if top1 else 0.0,
        "mean_entropy": (sum(entropy) / len(entropy)) if entropy else 0.0,
        "recall": {f"r@{k}": recall_at_k(candidates, fragments, k) for k in ks},
    }


def exclude_targets(
    candidates: dict[str, CandidateSet],
    forbidden: dict[str, set[str]],
    temperature: float = CANDIDATE_TEMPERATURE,
) -> dict[str, CandidateSet]:
    """Drop listed targets and renormalise weights. Used to hide a fragment's parent in unseen mode."""
    updated: dict[str, CandidateSet] = {}
    for fragment_id, choice in candidates.items():
        blocked = forbidden.get(fragment_id, set())
        kept = [hit for hit in choice.hits if hit.target not in blocked]
        weights = compatibility_weights([hit.bits for hit in kept], temperature)
        updated[fragment_id] = CandidateSet(fragment_id, tuple(kept), tuple(weights))
    return updated


def write_candidates(path: Path, candidates: dict[str, CandidateSet]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("fragment_id\trank\ttarget\tpident\tqcov\tevalue\tbits\tweight\n")
        for fragment_id, choice in sorted(candidates.items()):
            if choice.empty:
                handle.write(f"{fragment_id}\t\t\t\t\t\t\t\n")
                continue
            for rank, (hit, weight) in enumerate(zip(choice.hits, choice.weights), start=1):
                handle.write(
                    f"{fragment_id}\t{rank}\t{hit.target}\t{hit.pident:.4f}\t"
                    f"{hit.qcov:.4f}\t{hit.evalue:.4g}\t{hit.bits:.2f}\t{weight:.6f}\n"
                )


def read_candidates(path: Path) -> dict[str, CandidateSet]:
    grouped: dict[str, list[tuple[int, Hit, float]]] = defaultdict(list)
    empty: set[str] = set()
    with open(path, encoding="utf-8") as handle:
        next(handle)
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            fragment_id = parts[0]
            if len(parts) < 8 or not parts[1]:
                empty.add(fragment_id)
                continue
            rank = int(parts[1])
            hit = Hit(fragment_id, parts[2], float(parts[3]), float(parts[4]), float(parts[5]), float(parts[6]))
            grouped[fragment_id].append((rank, hit, float(parts[7])))
    selected: dict[str, CandidateSet] = {}
    for fragment_id, rows in grouped.items():
        rows.sort(key=lambda row: row[0])
        selected[fragment_id] = CandidateSet(
            fragment_id,
            tuple(row[1] for row in rows),
            tuple(row[2] for row in rows),
        )
    for fragment_id in empty:
        selected.setdefault(fragment_id, CandidateSet(fragment_id, (), ()))
    return selected
