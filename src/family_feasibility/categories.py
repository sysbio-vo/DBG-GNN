"""Mutually exclusive family-ambiguity categories from Pfam domain hits.

Primary rule, applied in this order:

* E — the protein has fewer than 50 amino acids, or it is a partial ORF and
  no domain passes the Pfam gathering threshold at the required model coverage.
  Fifty residues is the classical twilight-zone alignment length (Rost, 1999):
  below that, a family call is not a meaningful sequence decision. Short
  complete peptides (for example leader peptides) fall in E as well.
* C — at least one region has two or more distinct families, not in the same
  Pfam clan, that both pass the gathering threshold, cover the model, overlap
  on the protein, and have domain bitscores within ``score_ratio`` of the best.
* B — the same situation, but every competing family belongs to one clan.
  The clan is supported and the family is not.
* A — every trusted region has a single winning family. A protein with two
  non-overlapping trusted domains is A, and is flagged multi-domain. Multiple
  domains are not ambiguity.
* D — none of the above: a long enough, non-partial protein with no trusted domain.

Hits to the same family are collapsed before comparison. A second family is
"comparably supported" only when its domain bitscore is at least ``score_ratio``
times the best overlapping hit and it passes the same gathering cutoff. The
default ratio is 0.9. Sensitivity runs repeat the classification at 0.8 and
0.95, and at model-coverage cutoffs 0.3, 0.5, and 0.7.

Pfam's own gathering (GA) and noise (NC) cutoffs are the inclusion lines.
They are not re-fit on this data. Model coverage is the fraction of the HMM
matched by the domain envelope. Overlap is half the shorter envelope, which
keeps separate domains on one protein from being treated as rivals.
"""

from __future__ import annotations

from dataclasses import dataclass


MIN_INFORMATIVE_AA = 50
DEFAULT_COVERAGE = 0.50
DEFAULT_SCORE_RATIO = 0.90
DEFAULT_OVERLAP = 0.50


@dataclass(frozen=True)
class DomainHit:
    family: str
    clan: str | None
    score: float
    ga: float
    nc: float
    coverage: float
    env_start: int
    env_end: int

    def passes_gathering(self, coverage: float) -> bool:
        return self.score >= self.ga and self.coverage >= coverage and self.ga > 0

    def passes_noise(self, coverage: float) -> bool:
        floor = self.nc if self.nc > 0 else self.ga
        return self.score >= floor and self.coverage >= coverage and floor > 0


@dataclass(frozen=True)
class Region:
    category: str
    families: tuple[str, ...]
    best: str
    best_score: float
    env_start: int
    env_end: int


@dataclass(frozen=True)
class CategoryCall:
    category: str
    best_family: str | None
    best_score: float | None
    regions: tuple[Region, ...]
    multi_domain: bool
    reason: str

    @property
    def competing(self) -> tuple[str, ...]:
        for region in self.regions:
            if region.category in {"B", "C"}:
                return region.families
        return ()


def _envelopes_overlap(left: DomainHit, right: DomainHit, fraction: float) -> bool:
    start = max(left.env_start, right.env_start)
    end = min(left.env_end, right.env_end)
    if end < start:
        return False
    overlap = end - start + 1
    shorter = min(left.env_end - left.env_start + 1, right.env_end - right.env_start + 1)
    if shorter <= 0:
        return False
    return overlap / shorter >= fraction


def _best_per_family(hits: list[DomainHit]) -> list[DomainHit]:
    best: dict[str, DomainHit] = {}
    for hit in hits:
        current = best.get(hit.family)
        if current is None or hit.score > current.score:
            best[hit.family] = hit
    return list(best.values())


def _cluster(hits: list[DomainHit], fraction: float) -> list[list[DomainHit]]:
    parent = list(range(len(hits)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for i in range(len(hits)):
        for j in range(i + 1, len(hits)):
            if _envelopes_overlap(hits[i], hits[j], fraction):
                union(i, j)
    groups: dict[int, list[DomainHit]] = {}
    for index, hit in enumerate(hits):
        groups.setdefault(find(index), []).append(hit)
    return list(groups.values())


def _same_clan(hits: list[DomainHit]) -> bool:
    clans = {hit.clan for hit in hits}
    return len(clans) == 1 and None not in clans


def _region_from_group(group: list[DomainHit], score_ratio: float) -> Region:
    ordered = sorted(group, key=lambda hit: hit.score, reverse=True)
    best = ordered[0]
    comparable = [hit for hit in ordered if hit.score >= score_ratio * best.score]
    if len(comparable) == 1:
        category = "A"
        families = (best.family,)
    elif _same_clan(comparable):
        category = "B"
        families = tuple(hit.family for hit in comparable)
    else:
        category = "C"
        families = tuple(hit.family for hit in comparable)
    return Region(
        category=category,
        families=families,
        best=best.family,
        best_score=best.score,
        env_start=best.env_start,
        env_end=best.env_end,
    )


def classify_hits(
    hits: list[DomainHit],
    length_aa: int,
    partial: bool,
    coverage: float = DEFAULT_COVERAGE,
    score_ratio: float = DEFAULT_SCORE_RATIO,
    overlap_fraction: float = DEFAULT_OVERLAP,
    allow_nc_competitors: bool = False,
) -> CategoryCall:
    """Classify one protein. See the module docstring for the category order."""
    if length_aa < MIN_INFORMATIVE_AA:
        return CategoryCall("E", None, None, (), False, "shorter than 50 aa")

    trusted = _best_per_family([hit for hit in hits if hit.passes_gathering(coverage)])
    if not trusted and allow_nc_competitors:
        trusted = _best_per_family([hit for hit in hits if hit.passes_noise(coverage)])
    if not trusted:
        if partial:
            return CategoryCall("E", None, None, (), False, "partial ORF without a trusted domain")
        return CategoryCall("D", None, None, (), False, "no hit at the Pfam gathering threshold")

    if allow_nc_competitors:
        best_score = max(hit.score for hit in trusted)
        extra = []
        seen = {hit.family for hit in trusted}
        for hit in hits:
            if hit.family in seen or not hit.passes_noise(coverage):
                continue
            if hit.score >= score_ratio * best_score:
                extra.append(hit)
                seen.add(hit.family)
        trusted = _best_per_family(trusted + extra)

    regions = [
        _region_from_group(group, score_ratio)
        for group in _cluster(trusted, overlap_fraction)
    ]
    regions.sort(key=lambda region: region.best_score, reverse=True)
    if any(region.category == "C" for region in regions):
        category, reason = "C", "overlapping families from different clans"
    elif any(region.category == "B" for region in regions):
        category, reason = "B", "one clan, more than one family"
    else:
        category, reason = "A", "trusted family without a comparable rival"
    best = regions[0]
    return CategoryCall(
        category=category,
        best_family=best.best,
        best_score=best.best_score,
        regions=tuple(regions),
        multi_domain=len(regions) > 1 and category == "A",
        reason=reason,
    )


def interval_overlap(start_a: int, end_a: int, start_b: int, end_b: int) -> int:
    start = max(start_a, start_b)
    end = min(end_a, end_b)
    if end < start:
        return 0
    return end - start + 1


def gold_for_interval(call: CategoryCall, aa_start: int, aa_end: int, min_overlap: int = 20) -> dict:
    """Gold family for the part of a full-length protein covered by a fragment.

    A reliable gold label exists only when the overlapped evidence is a single
    category-A region, or when the whole protein is category A with one region
    and the fragment simply missed that envelope. Category B or C on the
    full protein is recorded as naturally ambiguous and is not treated as truth.
    """
    if aa_end < aa_start:
        aa_start, aa_end = aa_end, aa_start
    overlapping = []
    for region in call.regions:
        overlap = interval_overlap(aa_start, aa_end, region.env_start, region.env_end)
        if overlap >= min_overlap or (overlap > 0 and overlap >= 0.5 * (aa_end - aa_start + 1)):
            overlapping.append(region)
    if any(region.category in {"B", "C"} for region in overlapping):
        rivals = next(region for region in overlapping if region.category in {"B", "C"})
        return {
            "status": "naturally_ambiguous",
            "family": None,
            "silver": rivals.best,
            "competitors": rivals.families,
        }
    a_regions = [region for region in overlapping if region.category == "A"]
    if len(a_regions) == 1:
        return {"status": "domain", "family": a_regions[0].best, "silver": None, "competitors": ()}
    if len(a_regions) > 1:
        return {"status": "multi_domain", "family": None, "silver": None, "competitors": ()}
    if call.category == "A" and len(call.regions) == 1:
        return {"status": "single_family_gene", "family": call.best_family, "silver": None, "competitors": ()}
    if call.category in {"B", "C"}:
        return {
            "status": "naturally_ambiguous",
            "family": None,
            "silver": call.best_family,
            "competitors": call.competing,
        }
    return {"status": "no_gold", "family": None, "silver": None, "competitors": ()}
