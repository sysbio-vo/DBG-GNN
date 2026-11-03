"""Pfam clan table, gathering thresholds, and HMMER domtblout parsing."""

from __future__ import annotations

import gzip
from pathlib import Path

from family_feasibility.categories import DomainHit


def _open_text(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt")
    return open(path, encoding="utf-8")


def strip_version(accession: str) -> str:
    accession = accession.strip()
    if not accession or accession == "-":
        return ""
    return accession.split(".", 1)[0]


def parse_clans(path: Path) -> dict[str, str | None]:
    """Map a version-stripped Pfam accession to its clan, or None."""
    clans: dict[str, str | None] = {}
    with _open_text(path) as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            accession = strip_version(parts[0])
            clan = parts[1].strip() if len(parts) > 1 else ""
            clans[accession] = clan or None
    return clans


def _second_number(line: str) -> float:
    tokens = line.replace(";", " ").split()
    numbers = [float(token) for token in tokens[1:]]
    if not numbers:
        raise ValueError(f"no cutoff in {line!r}")
    return numbers[-1]


def parse_hmm_cutoffs(path: Path) -> dict[str, tuple[float, float]]:
    """Domain GA and NC from a Pfam-A.hmm text file. NC falls back to GA."""
    cutoffs: dict[str, tuple[float, float]] = {}
    accession = ""
    ga = None
    nc = None

    def flush() -> None:
        nonlocal accession, ga, nc
        if accession and ga is not None:
            cutoffs[strip_version(accession)] = (ga, ga if nc is None else nc)
        accession, ga, nc = "", None, None

    with _open_text(path) as handle:
        for line in handle:
            if line.startswith("ACC "):
                accession = line.split()[1]
            elif line.startswith("GA "):
                ga = _second_number(line)
            elif line.startswith("NC "):
                nc = _second_number(line)
            elif line.startswith("//"):
                flush()
    flush()
    return cutoffs


def load_cutoffs_table(path: Path) -> dict[str, tuple[float, float]]:
    cutoffs: dict[str, tuple[float, float]] = {}
    with _open_text(path) as handle:
        for line in handle:
            if not line.strip() or line.startswith("family"):
                continue
            family, ga, nc = line.rstrip("\n").split("\t")
            cutoffs[family] = (float(ga), float(nc))
    return cutoffs


def write_cutoffs_table(cutoffs: dict[str, tuple[float, float]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("family\tga\tnc\n")
        for family in sorted(cutoffs):
            ga, nc = cutoffs[family]
            handle.write(f"{family}\t{ga}\t{nc}\n")


def parse_domtblout(
    path: Path,
    cutoffs: dict[str, tuple[float, float]],
    clans: dict[str, str | None],
) -> dict[str, list[DomainHit]]:
    """Parse hmmsearch --domtblout. The query is the HMM and the target is the protein."""
    hits: dict[str, list[DomainHit]] = {}
    with _open_text(path) as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.split(maxsplit=22)
            if len(parts) < 22:
                continue
            sequence_id = parts[0]
            family = strip_version(parts[4])
            hmm_length = int(parts[5])
            score = float(parts[13])
            hmm_from = int(parts[15])
            hmm_to = int(parts[16])
            env_start = int(parts[19])
            env_end = int(parts[20])
            if hmm_length <= 0 or not family:
                continue
            ga, nc = cutoffs.get(family, (0.0, 0.0))
            hit = DomainHit(
                family=family,
                clan=clans.get(family),
                score=score,
                ga=ga,
                nc=nc,
                coverage=(hmm_to - hmm_from + 1) / hmm_length,
                env_start=env_start,
                env_end=env_end,
            )
            hits.setdefault(sequence_id, []).append(hit)
    return hits
