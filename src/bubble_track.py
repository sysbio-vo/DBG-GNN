"""Classify a bubble by how its two arms move across samples.

Edge counts come from one packed table per sample. A near-equal pair whose
coverage vectors trade off is a strain. A pair that rises and falls together
is a repeat. A one-read arm in a single sample is an error. Fewer than four
samples, or a schedule where no edge exceeds one count, makes no strain call.
"""
import random

import numpy as np

from branch_tasks import _dna, _snp, _tandem
from cohort_graph import encode_kmer
from create_dbgs_cli import _count_packed

STRAIN = "strain"
REPEAT = "repeat"
ERROR = "error"
CLASSES = (STRAIN, REPEAT, ERROR)


def _other_bases(base: str) -> list[str]:
    return [item for item in "ACGT" if item != base]


def _arm(prefix: str, base: str, tail: str) -> str:
    return prefix + base + tail


def _place(k: int, n_per_class: int) -> tuple[dict, int]:
    span = k + 50
    gap = span + 30
    origin = k + 10
    positions = {}
    cursor = origin
    for label in CLASSES:
        positions[label] = [cursor + index * gap for index in range(n_per_class)]
        cursor += n_per_class * gap
    return positions, cursor + gap


def simulate_bubbles(n_per_class: int = 10, n_samples: int = 8, shallow: bool = False,
                     k: int = 21, seed: int = 1) -> tuple[dict, dict]:
    """One genome, with strain, repeat, and error bubbles at known k-mers.

    Deep samples use an anti-correlated strain schedule and a shared repeat
    schedule. `shallow` gives every arm one read, which is the 1× control.
    """
    rng = random.Random(seed)
    positions, length = _place(k, n_per_class)
    genome = _dna(rng, length)
    duplicated = _tandem(genome, k + 5, 30)
    depth = np.array([10, 20, 30, 40, 40, 30, 20, 10], dtype=np.int64)
    allele_a = np.array([8, 16, 24, 32, 8, 6, 4, 2], dtype=np.int64)
    allele_b = depth - allele_a
    if n_samples != 8 and not shallow:
        raise ValueError("the deep schedule is defined for 8 samples")
    if shallow:
        allele_a = np.ones(n_samples, dtype=np.int64)
        allele_b = np.ones(n_samples, dtype=np.int64)
        depth = np.ones(n_samples, dtype=np.int64)
    else:
        allele_a = allele_a[:n_samples]
        allele_b = allele_b[:n_samples]
        depth = depth[:n_samples]

    samples = {f"sample_{index}": [] for index in range(n_samples)}
    sources = {label: [] for label in CLASSES}

    def add(sample_index: int, read: str, copies: int) -> None:
        samples[f"sample_{sample_index}"].extend([read] * int(copies))

    for pos in positions[STRAIN]:
        prefix = genome[pos - k:pos]
        tail = genome[pos + 1:pos + 41]
        alt = _snp(genome, pos)[pos]
        sources[STRAIN].append(encode_kmer(prefix))
        ancestral = _arm(prefix, genome[pos], tail)
        variant = _arm(prefix, alt, tail)
        for index in range(n_samples):
            add(index, ancestral, allele_a[index])
            add(index, variant, allele_b[index])

    for pos in positions[REPEAT]:
        prefix = genome[pos - k:pos]
        tail = genome[pos + 1:pos + 41]
        alt = _other_bases(genome[pos])[0]
        para_tail = duplicated[k + 5:k + 45]
        if prefix in para_tail:
            para_tail = _dna(rng, 40)
        sources[REPEAT].append(encode_kmer(prefix))
        true_arm = _arm(prefix, genome[pos], tail)
        para_arm = _arm(prefix, alt, para_tail)
        for index in range(n_samples):
            add(index, true_arm, depth[index])
            add(index, para_arm, depth[index])

    for pos in positions[ERROR]:
        prefix = genome[pos - k:pos]
        tail = genome[pos + 1:pos + 41]
        alt = _other_bases(genome[pos])[1]
        sources[ERROR].append(encode_kmer(prefix))
        true_arm = _arm(prefix, genome[pos], tail)
        error_arm = _arm(prefix, alt, _dna(rng, 40))
        for index in range(n_samples):
            add(index, true_arm, depth[index])
        add(0, error_arm, 1)

    truth = {
        "k": k,
        "sources": sources,
        "n_samples": n_samples,
        "shallow": shallow,
        "schedule": {
            "strain_a": allele_a.tolist(),
            "strain_b": allele_b.tolist(),
            "repeat": depth.tolist(),
        },
    }
    return samples, truth


def edge_vectors(samples: dict[str, list[str]], k: int) -> dict[tuple[int, int], np.ndarray]:
    """Map each directed k-mer edge to its count in every sample."""
    names = list(samples)
    vectors: dict[tuple[int, int], np.ndarray] = {}
    for sample_index, name in enumerate(names):
        table = _count_packed(samples[name], k, log_every=10**9, sample_name=name)
        for slot in range(table.edge_cap):
            if not table.edge_occ[slot]:
                continue
            key = (int(table.edge_src[slot]), int(table.edge_dst[slot]))
            vector = vectors.get(key)
            if vector is None:
                vector = np.zeros(len(names), dtype=np.float64)
                vectors[key] = vector
            vector[sample_index] = int(table.edge_count[slot])
    return vectors


def _correlation(left: np.ndarray, right: np.ndarray):
    if float(np.std(left)) == 0 or float(np.std(right)) == 0:
        if float(np.std(left)) == 0 and float(np.std(right)) == 0 and left[0] > 0 and right[0] > 0:
            return 1.0
        return None
    value = float(np.corrcoef(left, right)[0, 1])
    if np.isnan(value):
        return None
    return value


def _pair_label(left: np.ndarray, right: np.ndarray, allow_relation: bool):
    if left.sum() < right.sum():
        left, right = right, left
    heavy = float(left.sum())
    light = float(right.sum())
    light_samples = int(np.count_nonzero(right))
    if light <= 1 and light_samples <= 1 and heavy > 1:
        return ERROR
    if not allow_relation or light <= 0 or heavy / light > 2:
        return None
    corr = _correlation(left, right)
    if corr is None:
        return None
    if corr < 0:
        return STRAIN
    if corr > 0:
        return REPEAT
    return None


def classify_bubbles(vectors: dict, n_samples: int) -> list[dict]:
    """Label near-equal bubbles, and singleton arms, at each branched k-mer."""
    deepest = max((float(vector.max()) for vector in vectors.values()), default=0.0)
    allow_relation = n_samples >= 4 and deepest > 1
    by_src: dict[int, list[np.ndarray]] = {}
    for (src, _dst), vector in vectors.items():
        by_src.setdefault(src, []).append(vector)
    calls = []
    for src, arms in by_src.items():
        if len(arms) < 2:
            continue
        for index in range(len(arms)):
            for other in range(index + 1, len(arms)):
                label = _pair_label(arms[index], arms[other], allow_relation)
                if label is None:
                    continue
                calls.append({"src": src, "label": label})
    return calls


def class_recall(calls: list[dict], sources: dict) -> dict:
    found: dict[int, set] = {}
    for call in calls:
        found.setdefault(call["src"], set()).add(call["label"])
    recalls = {}
    for label in CLASSES:
        group = sources[label]
        if not group:
            recalls[label] = 1.0
            continue
        hits = sum(1 for src in group if label in found.get(src, ()))
        recalls[label] = hits / len(group)
    return recalls


def strain_calls(calls: list[dict]) -> int:
    return sum(1 for call in calls if call["label"] == STRAIN)


def evaluate_schedule(n_per_class: int = 10, n_samples: int = 8, shallow: bool = False,
                      k: int = 21, seed: int = 1) -> dict:
    samples, truth = simulate_bubbles(
        n_per_class=n_per_class, n_samples=n_samples, shallow=shallow, k=k, seed=seed,
    )
    vectors = edge_vectors(samples, k)
    calls = classify_bubbles(vectors, n_samples)
    recalls = class_recall(calls, truth["sources"])
    return {
        "n_samples": n_samples,
        "n_per_class": n_per_class,
        "shallow": shallow,
        "n_edges": len(vectors),
        "n_calls": len(calls),
        "n_strain_calls": strain_calls(calls),
        "recalls": recalls,
        "schedule": truth["schedule"],
    }
