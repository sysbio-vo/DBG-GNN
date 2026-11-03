"""Minimal go-basic.obo parser. Follows is_a and part_of only."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GoTerm:
    go_id: str
    name: str
    namespace: str
    parents: tuple[str, ...]
    is_obsolete: bool


def parse_obo(path: Path) -> dict[str, GoTerm]:
    terms: dict[str, GoTerm] = {}
    current: dict[str, object] | None = None
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if line == "[Term]":
                if current is not None:
                    _store(terms, current)
                current = {"parents": [], "is_obsolete": False, "name": "", "namespace": ""}
                continue
            if line.startswith("[") and current is not None:
                _store(terms, current)
                current = None
                continue
            if current is None or not line:
                continue
            if line.startswith("id: "):
                current["go_id"] = line[4:].strip()
            elif line.startswith("name: "):
                current["name"] = line[6:].strip()
            elif line.startswith("namespace: "):
                current["namespace"] = line[11:].strip()
            elif line.startswith("is_a: "):
                parent = line[6:].split("!")[0].strip()
                current["parents"].append(parent)  # type: ignore[union-attr]
            elif line.startswith("relationship: part_of "):
                parent = line[len("relationship: part_of "):].split("!")[0].strip()
                current["parents"].append(parent)  # type: ignore[union-attr]
            elif line == "is_obsolete: true":
                current["is_obsolete"] = True
        if current is not None:
            _store(terms, current)
    return terms


def _store(terms: dict[str, GoTerm], current: dict[str, object]) -> None:
    go_id = current.get("go_id")
    if not isinstance(go_id, str) or not go_id.startswith("GO:"):
        return
    terms[go_id] = GoTerm(
        go_id=go_id,
        name=str(current.get("name", "")),
        namespace=str(current.get("namespace", "")),
        parents=tuple(current["parents"]),  # type: ignore[arg-type]
        is_obsolete=bool(current.get("is_obsolete")),
    )


def ancestor_table(ontology: dict[str, GoTerm]) -> dict[str, set[str]]:
    """Inclusive ancestors for every term. Cycle-safe."""
    table: dict[str, set[str]] = {}

    def walk(go_id: str) -> set[str]:
        cached = table.get(go_id)
        if cached is not None:
            return cached
        term = ontology.get(go_id)
        if term is None or term.is_obsolete:
            table[go_id] = set()
            return table[go_id]
        found = {go_id}
        table[go_id] = found
        for parent_id in term.parents:
            found.update(walk(parent_id))
        table[go_id] = found
        return found

    for go_id in ontology:
        walk(go_id)
    return table


def propagate(
    term_ids: set[str],
    ancestors: dict[str, set[str]],
    drop_roots: set[str],
) -> set[str]:
    expanded: set[str] = set()
    for term_id in term_ids:
        expanded.update(ancestors.get(term_id, set()))
    return {term_id for term_id in expanded if term_id not in drop_roots}


def obo_data_version(path: Path) -> str:
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("data-version:"):
                return line.split(":", 1)[1].strip()
            if line.startswith("[Term]"):
                break
    return ""
