"""STRING v12.5 parsers and UniProt mapping."""

from __future__ import annotations

import gzip
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from function_pilot.config import CHANNELS, UNIPROT_AC_SOURCES


@dataclass(frozen=True)
class ProteinInfo:
    string_id: str
    preferred_name: str
    size: int
    annotation: str


@dataclass(frozen=True)
class Edge:
    a: str
    b: str
    score: int
    channels: dict[str, int]


@dataclass(frozen=True)
class MappingResult:
    string_to_uniprot: dict[str, str]
    uniprot_to_string: dict[str, str]
    n_string: int
    n_with_uniprot: int
    n_ambiguous: int
    n_unmapped: int
    dropped_ids: tuple[str, ...]


def _open_text(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, encoding="utf-8")


def load_protein_info(path: Path) -> dict[str, ProteinInfo]:
    proteins: dict[str, ProteinInfo] = {}
    with _open_text(path) as handle:
        header = handle.readline()
        if "string_protein_id" not in header:
            raise ValueError(f"unexpected protein.info header in {path}")
        for line in handle:
            string_id, name, size, annotation = line.rstrip("\n").split("\t", 3)
            proteins[string_id] = ProteinInfo(string_id, name, int(size), annotation)
    return proteins


def load_sequences(path: Path) -> dict[str, str]:
    sequences: dict[str, str] = {}
    name = None
    chunks: list[str] = []
    with _open_text(path) as handle:
        for line in handle:
            if line.startswith(">"):
                if name is not None:
                    sequences[name] = "".join(chunks)
                name = line[1:].strip().split()[0]
                chunks = []
            else:
                chunks.append(line.strip())
        if name is not None:
            sequences[name] = "".join(chunks)
    return sequences


def load_aliases(path: Path) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    with _open_text(path) as handle:
        header = handle.readline()
        if "string_protein_id" not in header:
            raise ValueError(f"unexpected aliases header in {path}")
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            rows.append((parts[0], parts[1], parts[2]))
    return rows


def map_string_to_uniprot(
    aliases: list[tuple[str, str, str]],
    string_ids: set[str],
    gaf_accessions: set[str] | None = None,
) -> MappingResult:
    """1:1 STRING → UniProt AC. Ambiguous ids are dropped from the labeled set."""
    by_string: dict[str, set[str]] = defaultdict(set)
    for string_id, alias, source in aliases:
        if source not in UNIPROT_AC_SOURCES:
            continue
        if string_id not in string_ids:
            continue
        by_string[string_id].add(alias)

    chosen: dict[str, str] = {}
    dropped: list[str] = []
    for string_id, accessions in by_string.items():
        if len(accessions) == 1:
            chosen[string_id] = next(iter(accessions))
            continue
        if gaf_accessions is not None:
            in_gaf = accessions & gaf_accessions
            if len(in_gaf) == 1:
                chosen[string_id] = next(iter(in_gaf))
                continue
        dropped.append(string_id)

    reverse: dict[str, list[str]] = defaultdict(list)
    for string_id, accession in chosen.items():
        reverse[accession].append(string_id)
    unique: dict[str, str] = {}
    for accession, ids in reverse.items():
        if len(ids) == 1:
            unique[ids[0]] = accession
        else:
            dropped.extend(ids)

    uniprot_to_string = {accession: string_id for string_id, accession in unique.items()}
    n_with = len(by_string)
    return MappingResult(
        string_to_uniprot=unique,
        uniprot_to_string=uniprot_to_string,
        n_string=len(string_ids),
        n_with_uniprot=n_with,
        n_ambiguous=len(set(dropped)),
        n_unmapped=len(string_ids) - n_with,
        dropped_ids=tuple(sorted(set(dropped))),
    )


def load_undirected_edges(path: Path, min_score: int) -> list[Edge]:
    """Deduplicate directed STRING pairs; keep the higher combined score."""
    best: dict[tuple[str, str], tuple[int, dict[str, int]]] = {}
    with _open_text(path) as handle:
        header = handle.readline().split()
        idx = {name: i for i, name in enumerate(header)}
        required = ("protein1", "protein2", "combined_score", *CHANNELS)
        missing = [name for name in required if name not in idx]
        if missing:
            raise ValueError(f"missing STRING columns {missing} in {path}")
        for line in handle:
            parts = line.split()
            score = int(parts[idx["combined_score"]])
            if score < min_score:
                continue
            a = parts[idx["protein1"]]
            b = parts[idx["protein2"]]
            if a == b:
                continue
            key = (a, b) if a < b else (b, a)
            prev = best.get(key)
            if prev is not None and prev[0] >= score:
                continue
            channels = {name: int(parts[idx[name]]) for name in CHANNELS}
            best[key] = (score, channels)
    return [Edge(a, b, score, channels) for (a, b), (score, channels) in best.items()]
