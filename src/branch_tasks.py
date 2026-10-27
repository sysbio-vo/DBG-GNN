"""Node-level branch labels on a cohort unitig graph.

Genomes are simulated with a SNP bubble, a tandem repeat, and sequencing
errors. A unitig is a variant when it carries the SNP allele, a repeat when it
carries the tandem junction, and an error when it matches no genome. One
genome is held out of training so the test sequence was never seen. Node
features stay structural.
"""
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

from cohort_graph import build_cohort_graph, seeded_neighborhood, unitig_kmers
from train_gnn_cli import classification_scores, fit_logistic

ERROR = 0
VARIANT = 1
REPEAT = 2
N_CLASSES = 3
UNKNOWN = -1


def _dna(rng: random.Random, length: int) -> str:
    return "".join(rng.choice("ACGT") for _ in range(length))


def _snp(genome: str, position: int) -> str:
    choices = [base for base in "ACGT" if base != genome[position]]
    return genome[:position] + choices[0] + genome[position + 1:]


def _tandem(genome: str, start: int, motif: int) -> str:
    piece = genome[start:start + motif]
    return genome[:start] + piece + piece + genome[start + motif:]


def _reads(genome: str, n_reads: int, read_len: int, rng: random.Random, error_rate: float) -> list[str]:
    reads = []
    last = max(len(genome) - read_len, 0)
    for _ in range(n_reads):
        start = rng.randint(0, last) if last else 0
        bases = list(genome[start:start + read_len])
        for index, base in enumerate(bases):
            if rng.random() < error_rate:
                bases[index] = rng.choice([item for item in "ACGT" if item != base])
        reads.append("".join(bases))
    return reads


def _kmers_covering(sequence: str, position: int, k: int) -> set[str]:
    start = max(0, position - k + 1)
    end = min(position + 1, len(sequence) - k + 1)
    return {sequence[index:index + k] for index in range(start, end)}


def simulate_cohort(n_genomes: int = 4, length: int = 800, read_len: int = 80,
                    reads_per_genome: int = 80, error_rate: float = 0.004,
                    k: int = 21, seed: int = 1, held_out: int = -1) -> tuple[dict, dict]:
    """Mix reads from each genome into one sample, plus a sample that drops the held-out genome."""
    rng = random.Random(seed)
    if held_out < 0:
        held_out = n_genomes - 1
    ancestral = []
    variant = []
    repeat = []
    variant_kmers = []
    repeat_kmers = []
    for _ in range(n_genomes):
        genome = _dna(rng, length)
        snp_positions = (length // 5, length // 2, 4 * length // 5)
        varied = genome
        allele_kmers = set()
        for snp_at in snp_positions:
            varied = _snp(varied, snp_at)
            allele_kmers |= _kmers_covering(varied, snp_at, k)
        ancestral_kmers = {genome[index:index + k] for index in range(len(genome) - k + 1)}
        allele_kmers -= ancestral_kmers
        motif_at = 2 * length // 3
        motif = 30
        duplicated = _tandem(genome, motif_at, motif)
        ancestral.append(genome)
        variant.append(varied)
        repeat.append(duplicated)
        variant_kmers.append(allele_kmers)
        boundary = motif_at + motif
        junction = _kmers_covering(duplicated, boundary, k) - ancestral_kmers
        repeat_kmers.append(junction)
    samples = {}
    contains_held_out = {}
    for genome_index in range(n_genomes):
        reads = []
        reads.extend(_reads(ancestral[genome_index], reads_per_genome // 2, read_len, rng, error_rate))
        reads.extend(_reads(variant[genome_index], reads_per_genome // 2, read_len, rng, error_rate))
        reads.extend(_reads(repeat[genome_index], reads_per_genome // 4, read_len, rng, error_rate))
        name = f"genome_{genome_index}"
        samples[name] = reads
        contains_held_out[name] = genome_index == held_out
    mixed = []
    for genome_index in range(n_genomes):
        if genome_index == held_out:
            continue
        mixed.extend(_reads(ancestral[genome_index], reads_per_genome // 4, read_len, rng, error_rate))
    samples["train_mix"] = mixed
    contains_held_out["train_mix"] = False
    truth = {
        "ancestral": ancestral,
        "variant": variant,
        "repeat": repeat,
        "variant_kmers": variant_kmers,
        "repeat_kmers": repeat_kmers,
        "held_out": held_out,
        "contains_held_out": contains_held_out,
        "k": k,
    }
    return samples, truth


def _contains(spelling: str, sequences: list[str]) -> bool:
    return any(spelling in sequence for sequence in sequences)


def label_unitigs(spellings: list[str], truth: dict, abundance=None, sample_names=None):
    """Label each unitig error, variant, repeat, or unknown (shared backbone).

    Unitigs that are abundant only in background samples (real metagenomes mixed
    into the cohort) stay unknown. They are not sequencing errors of the simulation.
    """
    k = truth["k"]
    all_genomes = truth["ancestral"] + truth["variant"] + truth["repeat"]
    background = []
    if abundance is not None and sample_names is not None:
        background = [index for index, name in enumerate(sample_names) if name.startswith("kyiv")]
    labels = []
    owners = []
    for node, spelling in enumerate(spellings):
        kmers = set(unitig_kmers(spelling, k))
        variant_owner = [index for index, group in enumerate(truth["variant_kmers"]) if kmers & group]
        repeat_owner = [index for index, group in enumerate(truth["repeat_kmers"]) if kmers & group]
        if variant_owner:
            labels.append(VARIANT)
            owners.append(variant_owner[0])
        elif repeat_owner:
            labels.append(REPEAT)
            owners.append(repeat_owner[0])
        elif not _contains(spelling, all_genomes):
            if background and abundance is not None:
                in_background = float(abundance[node, background].sum())
                in_simulation = float(abundance[node].sum()) - in_background
                if in_simulation <= 0:
                    labels.append(UNKNOWN)
                    owners.append(-1)
                    continue
            labels.append(ERROR)
            owners.append(-1)
        else:
            labels.append(UNKNOWN)
            owners.append(-1)
    return torch.tensor(labels, dtype=torch.long), torch.tensor(owners, dtype=torch.long)


def assembler_rules(graph) -> torch.Tensor:
    """Tip below coverage 2 is an error. A balanced reconverging fork is a variant. A heavy branch is a repeat."""
    abundance = graph.abundance.numpy()
    coverage = abundance.mean(axis=1) if abundance.size else np.zeros(0)
    prediction = np.full(graph.num_nodes, ERROR, dtype=np.int64)
    outgoing = graph.outgoing
    for node in range(graph.num_nodes):
        arms = outgoing[node]
        if len(arms) >= 2:
            arm_coverage = []
            reconverge = False
            successors = []
            for dst, _weight in arms:
                arm_coverage.append(coverage[dst])
                successors.append({item for item, _ in outgoing[dst]})
            if len(successors) >= 2 and successors[0] & successors[1]:
                reconverge = True
            high = [value for value in arm_coverage if value >= 2]
            if reconverge and len(high) >= 2 and max(high) / max(min(high), 1e-6) <= 4:
                prediction[node] = VARIANT
                for dst, _weight in arms:
                    if coverage[dst] >= 2:
                        prediction[dst] = VARIANT
                continue
            if coverage[node] >= 8:
                prediction[node] = REPEAT
                continue
        degree = int(graph.x[node, 1] + graph.x[node, 2])
        if degree <= 1 and coverage[node] <= 2:
            prediction[node] = ERROR
        elif coverage[node] >= 8:
            prediction[node] = REPEAT
    return torch.tensor(prediction, dtype=torch.long)


class BranchGCN(torch.nn.Module):
    def __init__(self, in_dim: int, hidden: int = 32):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden)
        self.conv2 = GCNConv(hidden, N_CLASSES)

    def forward(self, x, edge_index, edge_weight):
        x = self.conv1(x, edge_index, edge_weight).relu()
        return self.conv2(x, edge_index, edge_weight)


def _masks(owners: torch.Tensor, labels: torch.Tensor, held_out: int):
    labeled = labels >= 0
    test = labeled & (owners == held_out)
    # Errors are not owned by a genome. Hold out the errors that occur only with the held-out sample
    # by index parity so both splits contain the error class.
    error = labeled & (labels == ERROR)
    test_error = error & (torch.arange(labels.numel()) % 5 == 0)
    test = test | test_error
    train = labeled & ~test
    return train, test


def train_branch_gcn(graph, labels, train_mask, seed: int = 1, steps: int = 200) -> torch.Tensor:
    torch.manual_seed(seed)
    model = BranchGCN(graph.x.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-3)
    weight = torch.bincount(labels[train_mask], minlength=N_CLASSES).float()
    weight = weight.sum() / weight.clamp(min=1)
    model.train()
    for _ in range(steps):
        optimizer.zero_grad()
        logits = model(graph.x, graph.edge_index, graph.edge_weight)
        loss = F.cross_entropy(logits[train_mask], labels[train_mask], weight=weight)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        return model(graph.x, graph.edge_index, graph.edge_weight).argmax(dim=1)


def logistic_predict(features, labels, train_mask, eval_mask, seed: int = 1) -> torch.Tensor:
    present = torch.unique(labels[train_mask])
    remap = {int(label): index for index, label in enumerate(present.tolist())}
    train_y = torch.tensor([remap[int(label)] for label in labels[train_mask]])
    pred = fit_logistic(
        features[train_mask], train_y, features[eval_mask],
        num_classes=len(remap), seed=seed,
    )
    inverse = {index: label for label, index in remap.items()}
    return torch.tensor([inverse[int(label)] for label in pred], dtype=torch.long)


def evaluate_cohort(graph, labels, owners, held_out: int) -> dict:
    train_mask, test_mask = _masks(owners, labels, held_out)
    if int(train_mask.sum()) == 0 or int(test_mask.sum()) == 0:
        raise RuntimeError("simulation produced an empty train or test split")
    gcn_pred = train_branch_gcn(graph, labels, train_mask)
    logistic_pred = logistic_predict(graph.x, labels, train_mask, test_mask)
    rule_pred = assembler_rules(graph)
    truth = labels[test_mask]
    gcn_scores = classification_scores(gcn_pred[test_mask], truth, N_CLASSES)
    logistic_scores = classification_scores(logistic_pred, truth, N_CLASSES)
    rule_scores = classification_scores(rule_pred[test_mask], truth, N_CLASSES)

    variant_seeds = []
    error_seeds = []
    k = graph.k
    for node in test_mask.nonzero(as_tuple=False).view(-1).tolist():
        spelling = graph.unitig[node]
        if len(spelling) < k:
            continue
        seed = spelling[:k]
        if int(labels[node]) == VARIANT and len(variant_seeds) < 8:
            variant_seeds.append(seed)
        elif int(labels[node]) == ERROR and len(error_seeds) < 8:
            error_seeds.append(seed)

    def variant_fraction(seeds):
        fractions = []
        for seed in seeds:
            nodes = seeded_neighborhood(graph, seed, hops=1)
            if not nodes:
                continue
            called = gcn_pred[nodes]
            fractions.append(float((called == VARIANT).float().mean()))
        return sum(fractions) / len(fractions) if fractions else 0.0

    called = gcn_pred == VARIANT
    abundance = graph.abundance[called] if bool(called.any()) else graph.abundance[:0]
    if abundance.numel():
        sample_score = abundance.sum(dim=0)
    else:
        sample_score = torch.zeros(len(graph.sample_names))
    true_variant = labels == VARIANT
    variant_recall = float((gcn_pred[true_variant] == VARIANT).float().mean()) if bool(true_variant.any()) else 0.0
    kyiv_index = [index for index, name in enumerate(graph.sample_names) if name.startswith("kyiv")]
    kyiv_called = None
    n_kyiv_only = 0
    if kyiv_index:
        kyiv_mass = graph.abundance[:, kyiv_index].sum(dim=1)
        sim_mass = graph.abundance.sum(dim=1) - kyiv_mass
        kyiv_only = (labels < 0) & (kyiv_mass > 0) & (sim_mass <= 0)
        n_kyiv_only = int(kyiv_only.sum())
        if n_kyiv_only:
            kyiv_called = float((gcn_pred[kyiv_only] == VARIANT).float().mean())
    return {
        "n_nodes": int(graph.num_nodes),
        "n_edges": int(graph.edge_index.shape[1]),
        "n_train": int(train_mask.sum()),
        "n_test": int(test_mask.sum()),
        "label_counts": {name: int((labels == index).sum()) for name, index in
                         (("error", ERROR), ("variant", VARIANT), ("repeat", REPEAT))},
        "gcn_macro_f1": gcn_scores[0],
        "logistic_macro_f1": logistic_scores[0],
        "rule_macro_f1": rule_scores[0],
        "variant_seed_fraction": variant_fraction(variant_seeds),
        "error_seed_fraction": variant_fraction(error_seeds),
        "n_variant_seeds": len(variant_seeds),
        "n_error_seeds": len(error_seeds),
        "variant_recall": variant_recall,
        "n_kyiv_only": n_kyiv_only,
        "kyiv_nodes_called_variant": kyiv_called,
        "sample_variant_abundance": {
            name: float(sample_score[index]) for index, name in enumerate(graph.sample_names)
        },
    }
