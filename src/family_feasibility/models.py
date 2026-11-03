"""Sequence, neighbor, knowledge-graph, logistic, and message-passing baselines.

Every model that re-ranks is limited to Pfam families already supported by the
observed sequence, except the open neighbor model, which is scored separately
on genes with no trusted hit.

The co-occurrence table is built only from category-A genes of training genomes.
Query labels are not features. Neighbor features on a test contig are the
neighbors' own sequence calls, not their held-out gold labels.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from family_feasibility.categories import DEFAULT_COVERAGE, DEFAULT_SCORE_RATIO, CategoryCall, DomainHit


FEATURE_NAMES = (
    "hit_score",
    "coverage",
    "score_ratio",
    "log_freq",
    "neighbor_logprob",
    "n_confident_neighbors",
    "partial",
    "homolog_match",
    "length_aa",
    "contig_len",
    "n_candidates",
)


@dataclass(frozen=True)
class Candidate:
    family: str
    score: float
    coverage: float


def sequence_candidates(
    hits: list[DomainHit],
    coverage: float = DEFAULT_COVERAGE,
    score_ratio: float = DEFAULT_SCORE_RATIO,
) -> list[Candidate]:
    """Trusted families, best domain score first, cut at ``score_ratio`` of the best."""
    best: dict[str, DomainHit] = {}
    for hit in hits:
        if not hit.passes_gathering(coverage):
            continue
        current = best.get(hit.family)
        if current is None or hit.score > current.score:
            best[hit.family] = hit
    if not best:
        return []
    ordered = sorted(best.values(), key=lambda hit: hit.score, reverse=True)
    top = ordered[0].score
    return [
        Candidate(hit.family, hit.score, hit.coverage)
        for hit in ordered
        if hit.score >= score_ratio * top
    ]


def sequence_prediction(candidates: list[Candidate]) -> str | None:
    if not candidates:
        return None
    return candidates[0].family


class PairModel:
    """Ordered genomic co-occurrence of families in training genomes.

    ``log P(right | left)`` uses add-alpha smoothing over the families that
    occur in the training pairs. A family never seen in training gets only the
    smoothed background, which cannot single it out.
    """

    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha
        self.ordered: Counter[tuple[str, str]] = Counter()
        self.left_n: Counter[str] = Counter()
        self.right_n: Counter[str] = Counter()
        self.freq: Counter[str] = Counter()
        self.families: set[str] = set()

    def add_gene(self, family: str) -> None:
        self.freq[family] += 1
        self.families.add(family)

    def add_pair(self, left: str, right: str) -> None:
        self.ordered[(left, right)] += 1
        self.left_n[left] += 1
        self.right_n[right] += 1
        self.families.add(left)
        self.families.add(right)

    def _denominator(self, marginal: int) -> float:
        return marginal + self.alpha * max(len(self.families), 1)

    def log_p_right_given_left(self, left: str, right: str) -> float:
        numerator = self.ordered[(left, right)] + self.alpha
        return math.log(numerator / self._denominator(self.left_n[left]))

    def log_p_left_given_right(self, left: str, right: str) -> float:
        numerator = self.ordered[(left, right)] + self.alpha
        return math.log(numerator / self._denominator(self.right_n[right]))

    def neighbor_score(self, family: str, left_families: list[str], right_families: list[str]) -> float | None:
        terms = []
        for other in left_families:
            terms.append(self.log_p_right_given_left(other, family))
        for other in right_families:
            terms.append(self.log_p_left_given_right(family, other))
        if not terms:
            return None
        return sum(terms) / len(terms)

    def partners(self, family: str) -> set[str]:
        found = set()
        for left, right in self.ordered:
            if left == family:
                found.add(right)
            elif right == family:
                found.add(left)
        return found


def oriented_neighbor_families(
    gene: dict,
    by_id: dict[str, dict],
    family_of,
    confident,
) -> tuple[list[str], list[str]]:
    """Observed families of confident neighbors, split into left and right of ``gene``."""
    left, right = [], []
    for neighbor_id in gene.get("neighbor_ids", ()):
        other = by_id.get(neighbor_id)
        if other is None or not confident(other):
            continue
        family = family_of(other)
        if not family:
            continue
        if int(other["start"]) < int(gene["start"]):
            left.append(family)
        else:
            right.append(family)
    return left, right


def prior_prediction(candidates: list[Candidate], model: PairModel) -> str | None:
    """Most frequent training family among the sequence candidates. No locus information."""
    if not candidates:
        return None
    return max(candidates, key=lambda candidate: (model.freq[candidate.family], candidate.score)).family


def neighbor_prediction(
    candidates: list[Candidate],
    left: list[str],
    right: list[str],
    model: PairModel,
) -> str | None:
    """Re-rank sequence candidates by co-occurrence with observed neighbors.

    With no confident neighbor, this returns the top sequence hit, so a gain
    on the full set can be compared with the subset that actually has context.
    """
    if not candidates:
        return None
    if not left and not right:
        return candidates[0].family
    scored = []
    for candidate in candidates:
        score = model.neighbor_score(candidate.family, left, right)
        scored.append((score if score is not None else -1e9, candidate.score, candidate.family))
    scored.sort(reverse=True)
    return scored[0][2]


def open_neighbor_prediction(left: list[str], right: list[str], model: PairModel, limit: int = 30) -> list[str]:
    """Families that co-occur with a neighbor, best conditional score first.

    Used only when the query itself has no trusted hit. The returned list is
    a shortlist, not evidence that the neighbor shares the query's function.
    """
    pool: set[str] = set()
    for family in left + right:
        pool |= model.partners(family)
    ranked = []
    for family in pool:
        score = model.neighbor_score(family, left, right)
        if score is None:
            continue
        ranked.append((score, model.freq[family], family))
    ranked.sort(reverse=True)
    return [family for _, _, family in ranked[:limit]]


def homolog_prediction(homolog_family: str | None) -> str | None:
    return homolog_family or None


def feature_row(
    candidate: Candidate,
    candidates: list[Candidate],
    left: list[str],
    right: list[str],
    model: PairModel,
    partial: bool,
    length_aa: int,
    contig_length: int,
    homolog_family: str | None,
) -> list[float]:
    """One candidate's features. The gold family is not an input."""
    top = candidates[0].score if candidates else candidate.score
    neighbor = model.neighbor_score(candidate.family, left, right)
    return [
        candidate.score / 100.0,
        candidate.coverage,
        candidate.score / top if top else 0.0,
        math.log1p(model.freq[candidate.family]),
        0.0 if neighbor is None else neighbor,
        float(len(left) + len(right)),
        1.0 if partial else 0.0,
        1.0 if homolog_family and homolog_family == candidate.family else 0.0,
        length_aa / 1000.0,
        contig_length / 10000.0,
        float(len(candidates)),
    ]


def assert_features_hide_label(row: list[float], gold: str) -> None:
    """The feature vector is numeric. A family accession must not appear in it."""
    if any(isinstance(value, str) for value in row):
        raise AssertionError("feature row contains a string label")
    if gold in FEATURE_NAMES:
        raise AssertionError("gold family name is a feature")
    if len(row) != len(FEATURE_NAMES):
        raise AssertionError("feature row does not match FEATURE_NAMES")


class LogisticRanker:
    def __init__(self):
        self.model = None
        self.mean: list[float] | None = None
        self.std: list[float] | None = None

    def fit(self, rows: list[list[float]], labels: list[int]) -> bool:
        if len(set(labels)) < 2 or len(rows) < 8:
            return False
        from sklearn.linear_model import LogisticRegression

        width = len(rows[0])
        mean = [0.0] * width
        for row in rows:
            for index, value in enumerate(row):
                mean[index] += value
        mean = [value / len(rows) for value in mean]
        var = [0.0] * width
        for row in rows:
            for index, value in enumerate(row):
                var[index] += (value - mean[index]) ** 2
        std = [math.sqrt(value / len(rows)) or 1.0 for value in var]
        scaled = [
            [(value - mean[index]) / std[index] for index, value in enumerate(row)]
            for row in rows
        ]
        clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=400, solver="lbfgs")
        clf.fit(scaled, labels)
        self.model = clf
        self.mean = mean
        self.std = std
        return True

    def predict_family(self, candidates: list[Candidate], rows: list[list[float]]) -> str | None:
        if not candidates:
            return None
        if self.model is None or self.mean is None or self.std is None:
            return candidates[0].family
        scaled = [
            [(value - self.mean[index]) / self.std[index] for index, value in enumerate(row)]
            for row in rows
        ]
        probabilities = self.model.predict_proba(scaled)
        positive = list(self.model.classes_).index(1) if 1 in self.model.classes_ else -1
        scores = [float(row[positive]) for row in probabilities]
        return candidates[max(range(len(candidates)), key=lambda index: scores[index])].family


def build_local_graph(
    candidates: list[Candidate],
    left: list[str],
    right: list[str],
    model: PairModel,
    partial: bool,
    length_aa: int,
    contig_length: int,
    homolog_family: str | None,
    clans: dict[str, str | None],
) -> dict:
    """A candidate/neighbor graph whose edges do not include the gold label.

    Edge kinds are hit (encoded as a node feature), adjacency via neighbor
    families, co-occurrence, and shared clan. There is no gene-to-gold edge.
    """
    neighbor_families = list(dict.fromkeys(left + right))
    nodes = [candidate.family for candidate in candidates]
    for family in neighbor_families:
        if family not in nodes:
            nodes.append(family)
    index = {family: position for position, family in enumerate(nodes)}
    features = []
    candidate_set = {candidate.family for candidate in candidates}
    by_family = {candidate.family: candidate for candidate in candidates}
    for family in nodes:
        if family in by_family:
            features.append(feature_row(
                by_family[family], candidates, left, right, model,
                partial, length_aa, contig_length, homolog_family,
            ))
        else:
            features.append([
                0.0, 0.0, 0.0, math.log1p(model.freq[family]), 0.0,
                float(len(neighbor_families)), 1.0 if partial else 0.0, 0.0,
                length_aa / 1000.0, contig_length / 10000.0, float(len(candidates)),
            ])
    edges = []
    edge_kinds = []
    for family in neighbor_families:
        for candidate in candidates:
            score = model.neighbor_score(candidate.family, [family] if family in left else [], [family] if family in right else [])
            if family in left and family in right:
                score = model.neighbor_score(candidate.family, [family], [family])
            weight = 0.0 if score is None else math.exp(max(min(score, 0.0), -20.0))
            edges.append((index[family], index[candidate.family], weight))
            edges.append((index[candidate.family], index[family], weight))
            edge_kinds.append("cooccur")
            edge_kinds.append("cooccur")
    for i, left_family in enumerate(nodes):
        clan = clans.get(left_family)
        if not clan:
            continue
        for right_family in nodes[i + 1:]:
            if clans.get(right_family) == clan and left_family in candidate_set and right_family in candidate_set:
                edges.append((index[left_family], index[right_family], 1.0))
                edges.append((index[right_family], index[left_family], 1.0))
                edge_kinds.append("clan")
                edge_kinds.append("clan")
    return {
        "nodes": nodes,
        "x": features,
        "edges": edges,
        "edge_kinds": edge_kinds,
        "candidates": [candidate.family for candidate in candidates],
    }


def forbidden_edge_kinds() -> frozenset[str]:
    return frozenset({"gold", "label", "member_of_truth"})


class MessagePassingRanker:
    """Two-layer mean aggregator over the local family graph. No custom operator."""

    def __init__(self, seed: int = 0):
        self.seed = seed
        self.net = None
        self.mean: list[float] | None = None
        self.std: list[float] | None = None

    def fit(self, graphs: list[dict], gold: list[str], epochs: int = 5) -> bool:
        examples = []
        for graph, label in zip(graphs, gold):
            if label in graph["candidates"] and graph["nodes"]:
                examples.append((graph, graph["candidates"].index(label)))
        if len(examples) < 8 or len({index for _, index in examples}) < 1:
            # index is within each graph, not a global class. Require some positives.
            if len(examples) < 8:
                return False
        try:
            import torch
        except ImportError:
            return False
        torch.manual_seed(self.seed)
        rows = [row for graph, _ in examples for row in graph["x"]]
        if not rows:
            return False
        width = len(rows[0])
        mean = [0.0] * width
        for row in rows:
            for index, value in enumerate(row):
                mean[index] += value
        mean = [value / len(rows) for value in mean]
        var = [0.0] * width
        for row in rows:
            for index, value in enumerate(row):
                var[index] += (value - mean[index]) ** 2
        std = [math.sqrt(value / len(rows)) or 1.0 for value in var]

        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lin1 = torch.nn.Linear(width, 32)
                self.lin2 = torch.nn.Linear(32, 32)
                self.out = torch.nn.Linear(32, 1)

            def forward(self, x, edges):
                h = torch.relu(self.lin1(x))
                h = _aggregate(h, edges)
                h = torch.relu(self.lin2(h))
                h = _aggregate(h, edges)
                return self.out(h).squeeze(-1)

        def _aggregate(h, edges):
            if not edges:
                return h
            out = torch.zeros_like(h)
            weight_sum = torch.zeros(h.shape[0], device=h.device)
            for src, dst, weight in edges:
                out[dst] = out[dst] + weight * h[src]
                weight_sum[dst] = weight_sum[dst] + weight
            weight_sum = torch.clamp(weight_sum, min=1e-6).unsqueeze(1)
            return h + out / weight_sum

        net = Net()
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-2, weight_decay=1e-3)
        net.train()
        for _ in range(epochs):
            optimizer.zero_grad()
            loss = torch.zeros(())
            used = 0
            for graph, target in examples:
                x = torch.tensor([
                    [(value - mean[index]) / std[index] for index, value in enumerate(row)]
                    for row in graph["x"]
                ], dtype=torch.float32)
                scores = net(x, graph["edges"])
                candidate_index = [graph["nodes"].index(family) for family in graph["candidates"]]
                logits = scores[candidate_index]
                loss = loss + torch.nn.functional.cross_entropy(logits.unsqueeze(0), torch.tensor([target]))
                used += 1
                if used % 64 == 0:
                    (loss / 64).backward()
                    optimizer.step()
                    optimizer.zero_grad()
                    loss = torch.zeros(())
            if used % 64:
                (loss / max(used % 64, 1)).backward()
                optimizer.step()
        self.net = net
        self.mean = mean
        self.std = std
        return True

    def predict_family(self, graph: dict) -> str | None:
        if not graph["candidates"]:
            return None
        if self.net is None or self.mean is None or self.std is None:
            return graph["candidates"][0]
        import torch

        self.net.eval()
        with torch.no_grad():
            x = torch.tensor([
                [(value - self.mean[index]) / self.std[index] for index, value in enumerate(row)]
                for row in graph["x"]
            ], dtype=torch.float32)
            scores = self.net(x, graph["edges"])
            candidate_index = [graph["nodes"].index(family) for family in graph["candidates"]]
            choice = int(torch.argmax(scores[candidate_index]))
        return graph["candidates"][choice]


def fit_pair_model(genes: list[dict], calls: dict[str, CategoryCall], train_genomes: set[str]) -> PairModel:
    """Co-occurrence from training genomes only, using category-A reference calls."""
    model = PairModel()
    by_id = {gene["gene_id"]: gene for gene in genes}
    for gene in genes:
        if gene["dataset"] != "refseq" or gene["genome_id"] not in train_genomes:
            continue
        call = calls.get(gene["gene_id"])
        if call is None or call.category != "A" or not call.best_family:
            continue
        model.add_gene(call.best_family)
    for gene in genes:
        if gene["dataset"] != "refseq" or gene["genome_id"] not in train_genomes:
            continue
        call = calls.get(gene["gene_id"])
        if call is None or call.category != "A" or not call.best_family:
            continue
        for neighbor_id in gene["neighbor_ids"]:
            other = by_id.get(neighbor_id)
            if other is None or int(other["start"]) < int(gene["start"]):
                continue
            other_call = calls.get(neighbor_id)
            if other_call is None or other_call.category != "A" or not other_call.best_family:
                continue
            if other["genome_id"] not in train_genomes:
                continue
            model.add_pair(call.best_family, other_call.best_family)
    return model
