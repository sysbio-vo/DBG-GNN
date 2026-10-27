"""One-hop novel flanks with a shared-tip stop.

Reads are recruited for one overlap past an anchor. A unitig is then dropped
when one of its k-mers occurs in another reference, or when one of its two
end k-mers is common in the sample. Held-out alleles are true k-mers that a
mutated catalog no longer contains.
"""
from cohort_graph import unitig_kmers


def mutate(genome: str, positions: list[int]) -> str:
    """Copy `genome` with a different base at each position."""
    bases = list(genome)
    for pos in positions:
        current = bases[pos]
        bases[pos] = next(base for base in "ACGT" if base != current)
    return "".join(bases)


def covering_kmers(sequence: str, position: int, k: int) -> list[str]:
    start = max(0, position - k + 1)
    end = min(position + 1, len(sequence) - k + 1)
    if start >= end:
        return []
    return [sequence[index:index + k] for index in range(start, end)]


def held_out_alleles(truth: str, catalog: str, positions: list[int], k: int) -> set[str]:
    """True k-mers covering `positions` that the catalog no longer contains."""
    alleles = set()
    for pos in positions:
        for kmer in covering_kmers(truth, pos, k):
            if "N" not in kmer and kmer not in catalog:
                alleles.add(kmer)
    return alleles


def private_snp_positions(genome: str, others: list[str], origin: int, k: int,
                          n: int = 15, step: int = 10, window: int = 250) -> list[int]:
    """Positions downstream of `origin` whose covering k-mers miss every other genome."""
    limit = min(len(genome) - 1, origin + window)
    candidates = list(range(origin, limit, step))
    owners: dict[str, list[int]] = {}
    for pos in candidates:
        for kmer in covering_kmers(genome, pos, k):
            if "N" in kmer:
                continue
            owners.setdefault(kmer, []).append(pos)
    found = kmers_found_in(set(owners), others, k)
    chosen = []
    for pos in candidates:
        kmers = [kmer for kmer in covering_kmers(genome, pos, k) if "N" not in kmer]
        if kmers and all(kmer not in found for kmer in kmers):
            chosen.append(pos)
        if len(chosen) >= n:
            break
    return chosen


def spelling_kmers(spellings: list[str], k: int) -> set[str]:
    found = set()
    for spelling in spellings:
        found.update(unitig_kmers(spelling, k))
    return found


def kmers_found_in(wanted: set[str], sequences: list[str], k: int) -> set[str]:
    """Subset of `wanted` that occurs as a k-mer in some sequence."""
    if not wanted:
        return set()
    found = set()
    remaining = set(wanted)
    for sequence in sequences:
        limit = len(sequence) - k + 1
        for index in range(max(limit, 0)):
            piece = sequence[index:index + k]
            if piece in remaining:
                found.add(piece)
                remaining.discard(piece)
                if not remaining:
                    return found
    return found


def cut_unitigs(spellings: list[str], k: int, blocked: set[str],
                common_tips: set[str] | None = None) -> list[str]:
    """Drop a unitig that contains a blocked k-mer or a common end k-mer."""
    tips = common_tips or set()
    kept = []
    for spelling in spellings:
        kmers = unitig_kmers(spelling, k)
        if any(kmer in blocked for kmer in kmers):
            continue
        if kmers and (kmers[0] in tips or kmers[-1] in tips):
            continue
        kept.append(spelling)
    return kept


def score_spellings(spellings: list[str], k: int, held_out: set[str],
                    in_truth: set[str], in_other: set[str]) -> dict:
    """Recall of held-out alleles, and how much of the graph sits on another genome."""
    present = spelling_kmers(spellings, k)
    held_present = held_out & present
    n_kmers = len(present)
    only_other = {kmer for kmer in present if kmer in in_other and kmer not in in_truth}
    return {
        "n_unitigs": len(spellings),
        "n_kmers": n_kmers,
        "heldout_total": len(held_out),
        "heldout_present": len(held_present),
        "heldout_recall": (len(held_present) / len(held_out)) if held_out else 1.0,
        "n_in_other": len(present & in_other),
        "n_only_other": len(only_other),
        "only_other": (len(only_other) / n_kmers) if n_kmers else 0.0,
    }


def common_threshold(anchor_reads: int) -> int:
    """A tip seen more often than this in the sample is common."""
    return max(500, 10 * int(anchor_reads))


def flank_pass(n_reads: int, stopped: bool, before: dict, after: dict,
               read_cap: int = 5000, recall_min: float = 0.8,
               other_max: float = 0.05) -> dict:
    """Listeria bar: local one-hop graph, alleles kept, other genomes cut away."""
    local = (not stopped) and n_reads <= read_cap
    recall_ok = after["heldout_recall"] >= recall_min
    other_ok = after["only_other"] <= other_max
    other_removed = before["n_in_other"] - after["n_in_other"]
    allele_removed = before["heldout_present"] - after["heldout_present"]
    cut_ok = other_removed > allele_removed
    bars = {
        "local": local,
        "recall": recall_ok,
        "only_other": other_ok,
        "cut": cut_ok,
    }
    return {
        "bars": bars,
        "passed": all(bars.values()),
        "other_removed": other_removed,
        "allele_removed": allele_removed,
    }
