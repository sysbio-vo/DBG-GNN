"""Inventory of STRING files, GOA, identifier mapping, and coverage blockers."""

from __future__ import annotations

import gzip
import statistics
from collections import Counter
from pathlib import Path

from function_pilot.config import (
    CHANNELS,
    DEFAULT_RAW_DIR,
    DEFAULT_STRING_DIR,
    HS11286_GAF,
    MIN_LABELED_FRACTION,
    MIN_SCORE,
    MIN_SCORE_HIGH,
    TAXON_ID,
)
from function_pilot.io_goa import annotations_by_protein, gaf_counts, gaf_header_fields, parse_gaf
from function_pilot.io_string import load_aliases, load_protein_info, load_sequences, map_string_to_uniprot
from function_pilot.ontology import obo_data_version


def string_paths(string_dir: Path) -> dict[str, Path]:
    stem = f"{TAXON_ID}"
    return {
        "info": string_dir / f"{stem}.protein.info.v12.5.txt.gz",
        "sequences": string_dir / f"{stem}.protein.sequences.v12.5.fa.gz",
        "links": string_dir / f"{stem}.protein.links.detailed.v12.5.txt.gz",
        "links_simple": string_dir / f"{stem}.protein.links.v12.5.txt.gz",
        "physical": string_dir / f"{stem}.protein.physical.links.v12.5.txt.gz",
    }


def raw_paths(raw_dir: Path) -> dict[str, Path]:
    return {
        "aliases": raw_dir / f"{TAXON_ID}.protein.aliases.v12.5.txt.gz",
        "gaf": raw_dir / f"{TAXON_ID}.quickgo.gaf",
        "obo": raw_dir / "go-basic.obo",
    }


def _percentile(values: list[int], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return float(ordered[index])


def audit_links(path: Path) -> dict:
    n_rows = 0
    undirected: dict[tuple[str, str], int] = {}
    channel_nonzero = Counter()
    self_loops = 0
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        header = handle.readline().split()
        idx = {name: i for i, name in enumerate(header)}
        for line in handle:
            parts = line.split()
            n_rows += 1
            a, b = parts[idx["protein1"]], parts[idx["protein2"]]
            if a == b:
                self_loops += 1
            score = int(parts[idx["combined_score"]])
            key = (a, b) if a < b else (b, a)
            prev = undirected.get(key)
            if prev is None or score > prev:
                undirected[key] = score
            for name in CHANNELS:
                if int(parts[idx[name]]) > 0:
                    channel_nonzero[name] += 1
    nodes = set()
    scores = []
    degrees: Counter[str] = Counter()
    for (a, b), score in undirected.items():
        nodes.add(a)
        nodes.add(b)
        scores.append(score)
        degrees[a] += 1
        degrees[b] += 1
    deg_values = list(degrees.values())
    thresholds = {}
    for cutoff in (150, MIN_SCORE, MIN_SCORE_HIGH):
        kept = [(a, b) for (a, b), score in undirected.items() if score >= cutoff]
        kept_nodes = {node for pair in kept for node in pair}
        thresholds[str(cutoff)] = {"edges": len(kept), "nodes": len(kept_nodes)}
    return {
        "n_directed_rows": n_rows,
        "n_undirected": len(undirected),
        "n_duplicate_direction": n_rows - len(undirected) - self_loops,
        "self_loops": self_loops,
        "n_nodes": len(nodes),
        "score_min": min(scores) if scores else 0,
        "score_median": statistics.median(scores) if scores else 0,
        "score_mean": round(sum(scores) / len(scores), 1) if scores else 0,
        "score_max": max(scores) if scores else 0,
        "degree_min": min(deg_values) if deg_values else 0,
        "degree_median": statistics.median(deg_values) if deg_values else 0,
        "degree_mean": round(sum(deg_values) / len(deg_values), 1) if deg_values else 0,
        "degree_max": max(deg_values) if deg_values else 0,
        "degree_p90": _percentile(deg_values, 0.9),
        "channel_nonzero_directed": dict(channel_nonzero),
        "thresholds": thresholds,
    }


def audit_dataset(
    string_dir: Path = DEFAULT_STRING_DIR,
    raw_dir: Path = DEFAULT_RAW_DIR,
) -> dict:
    paths = string_paths(string_dir)
    raw = raw_paths(raw_dir)
    missing = [str(path) for path in list(paths.values())[:3] if not path.exists()]
    missing.extend(str(path) for path in raw.values() if not path.exists())
    info = load_protein_info(paths["info"])
    sequences = load_sequences(paths["sequences"])
    sizes = [protein.size for protein in info.values()]
    seq_ids = set(sequences)
    info_ids = set(info)
    report: dict = {
        "organism": "Klebsiella pneumoniae subsp. pneumoniae MGH 78578",
        "taxon_id": TAXON_ID,
        "string_version": "12.5",
        "string_dir": str(string_dir),
        "n_proteins": len(info),
        "n_sequences": len(sequences),
        "info_seq_equal": info_ids == seq_ids,
        "length_min": min(sizes) if sizes else 0,
        "length_median": statistics.median(sizes) if sizes else 0,
        "length_max": max(sizes) if sizes else 0,
        "missing_files": missing,
        "hs11286_gaf": str(HS11286_GAF),
        "hs11286_note": (
            "KLEPH-uniprot.gaf is taxon 1125630 (HS11286) and is not used as labels."
        ),
    }
    if paths["links"].exists():
        report["network"] = audit_links(paths["links"])
        report["network"]["isolated_vs_info"] = len(info) - report["network"]["n_nodes"]
    if not raw["aliases"].exists() or not raw["gaf"].exists():
        report["blockers"] = ["matching GOA and/or STRING aliases are missing; run fetch"]
        report["labeled_fraction"] = 0.0
        report["proceed"] = False
        return report

    aliases = load_aliases(raw["aliases"])
    records = parse_gaf(raw["gaf"])
    gaf_proteins = {record.db_object_id for record in records}
    mapping = map_string_to_uniprot(aliases, info_ids, gaf_proteins)
    mf = annotations_by_protein(records, "F")
    mapped_mf = [
        string_id
        for string_id, accession in mapping.string_to_uniprot.items()
        if accession in mf and string_id in sequences
    ]
    labeled_fraction = len(mapped_mf) / len(info) if info else 0.0
    report["gaf"] = gaf_counts(records)
    report["gaf"]["header"] = gaf_header_fields(raw["gaf"])
    report["obo_data_version"] = obo_data_version(raw["obo"]) if raw["obo"].exists() else ""
    report["mapping"] = {
        "n_string": mapping.n_string,
        "n_with_uniprot": mapping.n_with_uniprot,
        "n_ambiguous": mapping.n_ambiguous,
        "n_unmapped": mapping.n_unmapped,
        "n_unique_mapped": len(mapping.string_to_uniprot),
        "n_mapped_with_mf": len(mapped_mf),
        "labeled_fraction": round(labeled_fraction, 4),
    }
    report["labeled_fraction"] = round(labeled_fraction, 4)
    report["min_labeled_fraction"] = MIN_LABELED_FRACTION
    report["proceed"] = labeled_fraction >= MIN_LABELED_FRACTION
    report["blockers"] = []
    if mapping.n_ambiguous:
        report["blockers"].append(f"{mapping.n_ambiguous} ambiguous STRING/UniProt ids dropped")
    if labeled_fraction < MIN_LABELED_FRACTION:
        report["blockers"].append(
            f"mapped MF coverage {labeled_fraction:.1%} is below {MIN_LABELED_FRACTION:.0%}"
        )
    return report
