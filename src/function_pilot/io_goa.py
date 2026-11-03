"""GAF 2.2 parser. NOT annotations are discarded."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GafRecord:
    db: str
    db_object_id: str
    db_object_symbol: str
    qualifier: str
    go_id: str
    evidence: str
    aspect: str
    taxon: str
    assigned_by: str
    date: str
    db_object_synonym: str


def parse_gaf(path: Path) -> list[GafRecord]:
    records: list[GafRecord] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip() or line.startswith("!"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 15:
                raise ValueError(f"GAF row has {len(parts)} columns, need ≥15")
            qualifier = parts[3]
            if "NOT" in qualifier.split("|"):
                continue
            records.append(
                GafRecord(
                    db=parts[0],
                    db_object_id=parts[1],
                    db_object_symbol=parts[2],
                    qualifier=qualifier,
                    go_id=parts[4],
                    evidence=parts[6],
                    aspect=parts[8],
                    taxon=parts[12],
                    assigned_by=parts[14],
                    date=parts[13],
                    db_object_synonym=parts[10],
                )
            )
    return records


def gaf_header_fields(path: Path) -> dict[str, str]:
    fields: dict[str, str] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.startswith("!"):
                break
            text = line[1:].strip()
            if text.startswith("http://") or text.startswith("https://"):
                fields.setdefault("urls", [])
                if isinstance(fields["urls"], list):
                    fields["urls"].append(text)
                continue
            if ":" in text:
                key, value = text.split(":", 1)
                fields[key.strip()] = value.strip()
    return fields


def annotations_by_protein(records: list[GafRecord], aspect: str) -> dict[str, set[str]]:
    by_protein: dict[str, set[str]] = defaultdict(set)
    for record in records:
        if record.aspect == aspect:
            by_protein[record.db_object_id].add(record.go_id)
    return dict(by_protein)


def gaf_counts(records: list[GafRecord]) -> dict:
    proteins = {record.db_object_id for record in records}
    terms = {record.go_id for record in records}
    return {
        "n_rows": len(records),
        "n_proteins": len(proteins),
        "n_terms": len(terms),
        "evidence": dict(Counter(record.evidence for record in records)),
        "aspect": dict(Counter(record.aspect for record in records)),
        "taxon": dict(Counter(record.taxon for record in records)),
        "assigned_by": dict(Counter(record.assigned_by for record in records).most_common(12)),
        "n_iea": sum(record.evidence == "IEA" for record in records),
        "n_experimental": sum(
            record.evidence in {"EXP", "IDA", "IPI", "IMP", "IGI", "IEP"} for record in records
        ),
    }
