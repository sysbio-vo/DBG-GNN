"""Map unitigs and score accessory-to-core pairs. Strain ids are labels only."""

from __future__ import annotations

from collections import defaultdict, deque

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from cohort_graph import build_cohort_graph, unitig_kmers
from strain_rewiring.simulate import N_STRAINS

TETRA = [a + b + c + d for a in "ACGT" for b in "ACGT" for c in "ACGT" for d in "ACGT"]
TETRA_INDEX = {tet: i for i, tet in enumerate(TETRA)}


def kmer_set(seq: str, k: int) -> set[str]:
    if len(seq) < k:
        return set()
    return {seq[i:i + k] for i in range(len(seq) - k + 1)}


def _kmers_of_strains(strains: dict) -> dict:
    k = strains["k"]
    genomes = [strains["cores"][i] + strains["islands"][i] for i in range(N_STRAINS)]
    return {
        "genome": [kmer_set(seq, k) for seq in genomes],
        "island": [kmer_set(strains["islands"][i], k) for i in range(N_STRAINS)],
        "shared_island": kmer_set(strains["shared_island"], k),
        "decoy": kmer_set(strains["decoy"], k),
        "core": [kmer_set(strains["cores"][i], k) for i in range(N_STRAINS)],
    }


def classify_unitig(spelling: str, kmer_sets: dict, k: int) -> dict:
    kmers = kmer_set(spelling, k)
    n = max(len(kmers), 1)
    genome_frac = [len(kmers & kmer_sets["genome"][i]) / n for i in range(N_STRAINS)]
    island_frac = [len(kmers & kmer_sets["island"][i]) / n for i in range(N_STRAINS)]
    shared_frac = len(kmers & kmer_sets["shared_island"]) / n
    decoy_frac = len(kmers & kmer_sets["decoy"]) / n
    present = [frac >= 0.5 for frac in genome_frac]
    n_present = sum(present)
    best = int(np.argmax(genome_frac))
    if decoy_frac >= 0.5 and n_present == 0:
        return {"class": "decoy", "strain": None}
    if shared_frac >= 0.5:
        return {"class": "shared", "strain": None}
    if n_present >= 2:
        return {"class": "shared", "strain": None}
    if n_present == 1 and island_frac[best] >= 0.5:
        return {"class": "accessory", "strain": best}
    if n_present == 1:
        return {"class": "core", "strain": best}
    return {"class": "ambiguous", "strain": None}


def tetra_vec(seq: str) -> np.ndarray:
    vec = np.zeros(256, dtype=np.float64)
    if len(seq) < 4:
        return vec
    for i in range(len(seq) - 3):
        index = TETRA_INDEX.get(seq[i:i + 4])
        if index is not None:
            vec[index] += 1
    total = vec.sum()
    if total:
        vec /= total
    return vec


def gc_frac(seq: str) -> float:
    if not seq:
        return 0.0
    return sum(base in "GC" for base in seq) / len(seq)


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denom == 0:
        return 0.0
    return float(np.dot(left, right) / denom)


def pearson(left: np.ndarray, right: np.ndarray) -> float:
    if float(np.std(left)) == 0 or float(np.std(right)) == 0:
        return 0.0
    value = float(np.corrcoef(left, right)[0, 1])
    return 0.0 if np.isnan(value) else value


def presence_jaccard(left: np.ndarray, right: np.ndarray) -> float:
    a = left > 0
    b = right > 0
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 0.0
    return float(np.logical_and(a, b).sum() / union)


def path_distance(outgoing, incoming, src: int, dst: int, cap: int = 30) -> float:
    if src == dst:
        return 0.0
    seen = {src}
    queue = deque([(src, 0)])
    while queue:
        node, dist = queue.popleft()
        if dist >= cap:
            continue
        neighbors = [n for n, _ in outgoing[node]] + [n for n, _ in incoming[node]]
        for nxt in neighbors:
            if nxt in seen:
                continue
            if nxt == dst:
                return float(dist + 1)
            seen.add(nxt)
            queue.append((nxt, dist + 1))
    return 99.0


def pair_features(
    acc_i: int,
    core_j: int,
    abundance: np.ndarray,
    tetras: np.ndarray,
    gc: np.ndarray,
    degree: np.ndarray,
    outgoing,
    incoming,
    pe: dict[tuple[int, int], int],
) -> np.ndarray:
    a = abundance[acc_i]
    c = abundance[core_j]
    return np.array(
        [
            cosine(a, c),
            pearson(a, c),
            presence_jaccard(a, c),
            cosine(tetras[acc_i], tetras[core_j]),
            abs(gc[acc_i] - gc[core_j]),
            abs(degree[acc_i] - degree[core_j]),
            path_distance(outgoing, incoming, acc_i, core_j),
            float(pe.get((min(acc_i, core_j), max(acc_i, core_j)), 0)),
            np.log1p(a.sum()),
            np.log1p(c.sum()),
        ],
        dtype=np.float64,
    )


FEATURE_NAMES = (
    "cov_cosine",
    "cov_pearson",
    "cov_jaccard",
    "tetra_cosine",
    "gc_diff",
    "degree_diff",
    "path_dist",
    "pe_count",
    "log_cov_acc",
    "log_cov_core",
)


def build_kmer_index(graph, k: int) -> dict[str, int]:
    index: dict[str, int] = {}
    for node, spelling in enumerate(graph.unitig):
        for kmer in unitig_kmers(spelling, k):
            index.setdefault(kmer, node)
    return index


def pe_counts(pairs: dict[str, list[tuple[str, str]]], kmer_index: dict[str, int], k: int) -> dict[tuple[int, int], int]:
    counts: dict[tuple[int, int], int] = defaultdict(int)
    for mates in pairs.values():
        for left, right in mates:
            u = kmer_index.get(left[:k])
            v = kmer_index.get(right[:k])
            if u is None or v is None or u == v:
                continue
            counts[(min(u, v), max(u, v))] += 1
    return dict(counts)


def make_pairs(labels: list[dict]) -> tuple[list[tuple[int, int]], np.ndarray]:
    accessory = [(i, lab["strain"]) for i, lab in enumerate(labels) if lab["class"] == "accessory"]
    cores = [(i, lab["strain"]) for i, lab in enumerate(labels) if lab["class"] == "core"]
    pairs = []
    y = []
    for acc_i, acc_strain in accessory:
        for core_i, core_strain in cores:
            pairs.append((acc_i, core_i))
            y.append(1 if acc_strain == core_strain else 0)
    return pairs, np.array(y, dtype=np.int32)


def feature_matrix(pairs, abundance, tetras, gc, degree, outgoing, incoming, pe) -> np.ndarray:
    rows = [
        pair_features(a, c, abundance, tetras, gc, degree, outgoing, incoming, pe)
        for a, c in pairs
    ]
    if not rows:
        return np.zeros((0, len(FEATURE_NAMES)))
    return np.vstack(rows)


def _safe_ap(y: np.ndarray, scores: np.ndarray) -> float:
    if y.size == 0 or y.max() == 0 or y.min() == 1:
        return 0.0
    return float(average_precision_score(y, scores))


def _safe_auc(y: np.ndarray, scores: np.ndarray) -> float:
    if y.size == 0 or len(np.unique(y)) < 2:
        return 0.5
    return float(roc_auc_score(y, scores))


def score_vectors(y: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    return {
        "auprc": _safe_ap(y, scores),
        "auroc": _safe_auc(y, scores),
        "n": int(len(y)),
        "n_pos": int(y.sum()),
        "n_neg": int(len(y) - y.sum()),
    }


def family_scores(x: np.ndarray, y: np.ndarray) -> dict[str, dict[str, float]]:
    """Unsupervised ranking from one feature family. Higher is more same-strain."""
    cov = x[:, 0]
    tetra = x[:, 3]
    # closer in the graph should score higher
    topo = -x[:, 6]
    pe = x[:, 7]
    return {
        "coverage": score_vectors(y, cov),
        "composition": score_vectors(y, tetra),
        "topology": score_vectors(y, topo),
        "pe": score_vectors(y, pe),
    }


def fit_models(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, seed: int) -> dict:
    out = {}
    if len(np.unique(y_train)) < 2 or len(x_train) < 10:
        zeros = np.zeros(len(x_test), dtype=np.float64)
        return {"logistic": zeros, "gbt": zeros}
    log = LogisticRegression(max_iter=500, class_weight="balanced", random_state=seed)
    log.fit(x_train, y_train)
    out["logistic"] = log.predict_proba(x_test)[:, 1]
    gbt = GradientBoostingClassifier(random_state=seed, max_depth=2, n_estimators=50)
    gbt.fit(x_train, y_train)
    out["gbt"] = gbt.predict_proba(x_test)[:, 1]
    return out


def annotate_graph(graph, strains: dict, pairs: dict) -> dict:
    k = int(graph.k)
    kmer_sets = _kmers_of_strains(strains)
    labels = [classify_unitig(spelling, kmer_sets, k) for spelling in graph.unitig]
    abundance = np.asarray(graph.abundance, dtype=np.float64)
    tetras = np.stack([tetra_vec(seq) for seq in graph.unitig])
    gc = np.array([gc_frac(seq) for seq in graph.unitig], dtype=np.float64)
    degree = np.array(
        [len(graph.outgoing[i]) + len(graph.incoming[i]) for i in range(len(graph.unitig))],
        dtype=np.float64,
    )
    kmer_index = build_kmer_index(graph, k)
    pe = pe_counts(pairs, kmer_index, k)
    pair_ids, y = make_pairs(labels)
    x = feature_matrix(
        pair_ids, abundance, tetras, gc, degree, graph.outgoing, graph.incoming, pe
    )
    counts = defaultdict(int)
    for lab in labels:
        counts[lab["class"]] += 1
    return {
        "labels": labels,
        "x": x,
        "y": y,
        "pairs": pair_ids,
        "class_counts": dict(counts),
        "n_unitigs": len(graph.unitig),
        "n_edges": int(graph.edge_index.shape[1]) if graph.edge_index.ndim == 2 else 0,
    }
