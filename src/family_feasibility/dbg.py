"""Locus-scale check that the repository unitig compactor preserves gene adjacency.

This is not a new de Bruijn implementation. Genome-wide graphs are out of
scope for the pure-Python counter, so the check is a short nucleotide window.
"""

from __future__ import annotations


def _kmers(sequence: str, k: int) -> set[str]:
    return {sequence[index:index + k] for index in range(0, len(sequence) - k + 1)}


def unitigs_covering(unitigs: list[dict], sequence: str, k: int) -> list[int]:
    target = _kmers(sequence, k)
    found = []
    for index, unitig in enumerate(unitigs):
        spelling = unitig["spelling"]
        if _kmers(spelling, k) & target:
            found.append(index)
    return found


def within_one_hop(left: list[int], right: list[int], edges: list[tuple[int, int, float]]) -> bool:
    """True when two gene spans share a unitig or are joined by one overlap edge."""
    if not left or not right:
        return False
    if set(left) & set(right):
        return True
    adjacent = set()
    left_set = set(left)
    for src, dst, _weight in edges:
        if src in left_set:
            adjacent.add(dst)
        if dst in left_set:
            adjacent.add(src)
    return bool(adjacent & set(right))


def neighbor_recovery(sequence: str, k: int, read_length: int, keep_every: int = 1) -> dict:
    """Tile ``sequence`` with the existing compactor and report unitig connectivity.

    ``keep_every`` drops reads to imitate lower coverage. Reads are error-free,
    so this is a fragmentation check, not an error model.
    """
    from gene_function.data import build_unitig_graph, tiling_reads

    if k >= len(sequence) or read_length <= k:
        raise ValueError("window must be longer than the read, and the read longer than k")
    reads = tiling_reads(sequence, read_length, copies=1)
    if keep_every > 1:
        reads = reads[::keep_every]
    unitigs, edges = build_unitig_graph(reads, k)
    midpoint = len(sequence) // 2
    left = unitigs_covering(unitigs, sequence[:midpoint], k)
    right = unitigs_covering(unitigs, sequence[midpoint:], k)
    return {
        "n_reads": len(reads),
        "n_unitigs": len(unitigs),
        "n_edges": len(edges),
        "left_unitigs": len(left),
        "right_unitigs": len(right),
        "connected": within_one_hop(left, right, edges),
    }
