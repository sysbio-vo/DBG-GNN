"""Local unitig graph built from the reads around a bait.

Round 0 keeps reads that contain the bait. Later rounds keep reads that
overlap a tip k-mer of a sequence already kept. A tip is the first or last
k-mer of that sequence, so internal k-mers of a recruited read do not recruit
anything else. The mate of a recruited read is kept even when it shares no
k-mer; only the mate's two end k-mers join the next frontier.

`reads` is either a list of `(mates, tag)` records or a zero-argument callable
that yields them. A callable is invoked once per round so a FASTQ can be
streamed again instead of loaded. `mates` is a string or a tuple of strings.
"""
import logging
from dataclasses import dataclass

from cohort_graph import encode_kmer
from create_dbgs_cli import _count_packed, _decode_kmer

logger = logging.getLogger(__name__)


@dataclass
class Recruitment:
    windows: list
    tags: list
    n_reads: int
    per_round: list
    stopped: bool


@dataclass
class LocalGraph:
    spellings: list
    n_nodes: int
    n_edges: int
    longest: int


def _mates_of(mates) -> tuple:
    if isinstance(mates, str):
        return (mates,)
    return tuple(mates)


def _end_kmers(seq: str, k: int) -> set:
    if len(seq) < k:
        return set()
    tips = set()
    for piece in (seq[:k], seq[-k:]):
        code = encode_kmer(piece)
        if code is not None:
            tips.add(code)
    return tips


def _window_around(seq: str, patterns: list, extend_bp):
    """Bases within `extend_bp` of a frontier hit. None when the read misses."""
    radius = len(seq) if extend_bp is None else extend_bp
    if radius >= len(seq):
        for pattern in patterns:
            if pattern in seq:
                return seq
        return None
    first = None
    last = None
    for pattern in patterns:
        start = 0
        while True:
            at = seq.find(pattern, start)
            if at < 0:
                break
            if first is None or at < first:
                first = at
            end = at + len(pattern)
            if last is None or end > last:
                last = end
            start = at + 1
    if first is None:
        return None
    left = max(0, first - radius)
    right = min(len(seq), last + radius)
    return seq[left:right]


def _iterate(reads):
    if callable(reads):
        yield from reads()
    else:
        yield from reads


def recruit_flanks(reads, bait: str, k: int, steps: int = 2,
                   max_reads: int = 50_000, extend_bp=None,
                   log_every: int = 500_000) -> Recruitment:
    """Recruit bait hits, then `steps` tip-overlap rounds, plus positional mates.

    Stops when another recruited sequence would pass `max_reads`. The caller
    does not compact a stopped recruitment: the bait pulled in too much.
    """
    if not bait:
        raise ValueError("bait must be non-empty")
    if k < 1:
        raise ValueError("k must be positive")
    if steps < 0:
        raise ValueError("steps must be non-negative")

    recruited = set()
    windows = []
    tags = []
    frontier = set()
    per_round = []
    stopped = False

    for round_index in range(steps + 1):
        if round_index > 0 and not frontier:
            per_round.append(0)
            logger.info("round %s skipped, empty frontier", round_index)
            continue
        patterns = [_decode_kmer(code, k) for code in frontier]
        added = 0
        new_tips = set()
        stream = _iterate(reads)
        try:
            for index, record in enumerate(stream):
                if index in recruited:
                    continue
                if log_every and index and index % log_every == 0:
                    logger.info("round %s scanned %s records", round_index, index)
                mates, tag = record
                mates = _mates_of(mates)
                hit_at = None
                window = None
                for mate_index, seq in enumerate(mates):
                    if round_index == 0:
                        if bait not in seq:
                            continue
                        window = seq
                    else:
                        window = _window_around(seq, patterns, extend_bp)
                        if window is None:
                            continue
                    hit_at = mate_index
                    break
                if hit_at is None:
                    continue
                incoming = [(window, tag)]
                new_tips |= _end_kmers(window, k)
                for mate_index, seq in enumerate(mates):
                    if mate_index == hit_at:
                        continue
                    incoming.append((seq, tag))
                    new_tips |= _end_kmers(seq, k)
                if len(windows) + len(incoming) > max_reads:
                    stopped = True
                    break
                for seq, seq_tag in incoming:
                    windows.append(seq)
                    tags.append(seq_tag)
                added += len(incoming)
                recruited.add(index)
        finally:
            close = getattr(stream, "close", None)
            if close is not None:
                close()
        per_round.append(added)
        logger.info(
            "round %s recruited %s sequences, frontier %s",
            round_index, added, len(new_tips),
        )
        frontier = new_tips
        if stopped:
            break

    return Recruitment(windows, tags, len(windows), per_round, stopped)


def local_unitig_graph(windows, k: int, min_count: int = 1) -> LocalGraph:
    """Compact recruited windows with the packed counter. Nothing is written."""
    if not windows:
        return LocalGraph([], 0, 0, 0)
    table = _count_packed(windows, k, log_every=10**9, sample_name="flank")
    if min_count > 1:
        table.drop_below(min_count)
    unitigs, edges = table.compact(k, source_norm=True)
    spellings = [unitig["spelling"] for unitig in unitigs]
    longest = max((int(unitig["length"]) for unitig in unitigs), default=0)
    return LocalGraph(spellings, len(spellings), len(edges), longest)


def kmer_fraction(kmers, spellings) -> float:
    """Share of k-mers that occur inside some unitig spelling."""
    kmers = list(kmers)
    if not kmers:
        return 1.0
    found = 0
    for kmer in kmers:
        if any(kmer in spelling for spelling in spellings):
            found += 1
    return found / len(kmers)
