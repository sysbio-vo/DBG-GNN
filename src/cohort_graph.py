"""One compacted de Bruijn graph for a cohort, with per-sample abundance.

Topology comes from counting every sample together. Abundance is the mean
k-mer count of each unitig inside each sample. Node features are structural:
length, degree, coverage, arm balance, and the abundance columns. Sequence
embeddings are not included, so a model cannot memorize a k-mer it has seen.
"""
from collections import deque

import numpy as np
import torch
from torch_geometric.data import Data

from create_dbgs_cli import _BASE2, _count_packed


def encode_kmer(text: str) -> int | None:
    code = 0
    for base in text:
        bits = _BASE2.get(base)
        if bits is None:
            return None
        code = (code << 2) | bits
    return code


def unitig_kmers(spelling: str, k: int) -> list[str]:
    if len(spelling) < k:
        return []
    return [spelling[index:index + k] for index in range(len(spelling) - k + 1)]


def _mean_count(table, kmers: list[str]) -> float:
    if not kmers:
        return 0.0
    total = 0
    for kmer in kmers:
        code = encode_kmer(kmer)
        if code is None:
            continue
        slot = table.find_node(code)
        if slot is not None:
            total += int(table.node_counts[slot])
    return total / len(kmers)


def build_cohort_graph(samples: dict[str, list[str]], k: int, min_count: int = 1) -> Data:
    """Compact every sample into one unitig graph.

    `samples` maps a sample name to its reads. The returned graph has one node
    per joint unitig and one abundance column per sample.
    """
    names = list(samples)
    per_sample = []
    joint_reads = []
    for name in names:
        reads = list(samples[name])
        per_sample.append(_count_packed(reads, k, log_every=10**9, sample_name=name))
        joint_reads.extend(reads)
    joint = _count_packed(joint_reads, k, log_every=10**9, sample_name="cohort")
    if min_count > 1:
        joint.drop_below(min_count)
    unitigs, edges = joint.compact(k, source_norm=True)
    spellings = [unitig["spelling"] for unitig in unitigs]
    kmer_lists = [unitig_kmers(spelling, k) for spelling in spellings]
    abundance = np.zeros((len(unitigs), len(names)), dtype=np.float32)
    for sample_index, table in enumerate(per_sample):
        for node_index, kmers in enumerate(kmer_lists):
            abundance[node_index, sample_index] = _mean_count(table, kmers)

    indeg = np.zeros(len(unitigs), dtype=np.float32)
    outdeg = np.zeros(len(unitigs), dtype=np.float32)
    outgoing = [[] for _ in unitigs]
    incoming = [[] for _ in unitigs]
    for src, dst, weight in edges:
        outdeg[src] += 1
        indeg[dst] += 1
        outgoing[src].append((dst, float(weight)))
        incoming[dst].append((src, float(weight)))
    arm_balance = np.zeros(len(unitigs), dtype=np.float32)
    for node_index, dests in enumerate(outgoing):
        if len(dests) < 2:
            continue
        weights = np.array([weight for _, weight in dests], dtype=np.float64)
        total = weights.sum()
        if total <= 0:
            continue
        share = weights / total
        # 1 when the arms are equal, 0 when one arm takes every read.
        arm_balance[node_index] = float(1.0 - share.max())

    mean_abundance = abundance.mean(axis=1) if len(unitigs) else np.zeros(0, dtype=np.float32)
    max_abundance = abundance.max(axis=1) if len(unitigs) else np.zeros(0, dtype=np.float32)
    present = (abundance >= 1).sum(axis=1).astype(np.float32) if len(unitigs) else np.zeros(0, dtype=np.float32)
    # Spread across samples, without a column that names the sample. A column per
    # sample would let the classifier memorize which sample was held out.
    deviation = abundance.std(axis=1) / np.maximum(mean_abundance, 1e-6) if len(unitigs) else np.zeros(0, dtype=np.float32)
    columns = [
        np.array([unitig["length"] for unitig in unitigs], dtype=np.float32),
        indeg,
        outdeg,
        np.log1p(mean_abundance),
        arm_balance,
        np.log1p(max_abundance),
        present,
        deviation.astype(np.float32),
    ]
    if len(unitigs):
        features = np.column_stack(columns).astype(np.float32)
    else:
        features = np.zeros((0, 8), dtype=np.float32)
    if edges:
        edge_index = torch.tensor([[src, dst] for src, dst, _ in edges], dtype=torch.long).t().contiguous()
        edge_weight = torch.tensor([weight for _, _, weight in edges], dtype=torch.float32)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_weight = torch.empty(0, dtype=torch.float32)
    graph = Data(
        x=torch.from_numpy(features),
        edge_index=edge_index,
        edge_weight=edge_weight,
    )
    graph.unitig = spellings
    graph.abundance = torch.from_numpy(abundance)
    graph.sample_names = names
    graph.k = k
    graph.arm_balance = torch.from_numpy(arm_balance)
    graph.incoming = incoming
    graph.outgoing = outgoing
    return graph


def seeded_neighborhood(graph: Data, seed: str, hops: int = 2) -> list[int]:
    """Unitigs that contain `seed`, plus the unitigs within `hops` links."""
    if not seed:
        return []
    starts = [index for index, spelling in enumerate(graph.unitig) if seed in spelling]
    seen = set(starts)
    queue = deque((index, 0) for index in starts)
    while queue:
        node, depth = queue.popleft()
        if depth >= hops:
            continue
        neighbors = [dst for dst, _ in graph.outgoing[node]] + [src for src, _ in graph.incoming[node]]
        for neighbor in neighbors:
            if neighbor in seen:
                continue
            seen.add(neighbor)
            queue.append((neighbor, depth + 1))
    return sorted(seen)
