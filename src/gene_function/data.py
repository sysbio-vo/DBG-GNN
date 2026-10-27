"""Synthetic genomes, local unitig graphs, and a leakage-safe biological graph.

Unitigs come from ``create_dbgs_cli._count_packed`` and ``compact``. This
module does not implement a second de Bruijn graph.

The function label is never stored as a node feature or as a gene-to-pathway
edge. Family-to-pathway edges use training genomes only. Test labels are not
read while the graph is built.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import torch

from create_dbgs_cli import _count_packed
from node_embedding_methods.sub_k_mer_freq import subkmer_frequencies_in_kmer

BASES = ("A", "C", "G", "T")
BASE_INDEX = {base: index for index, base in enumerate(BASES)}
SUBKMER_LEN = 2
N_CLASSES = 4
EXT_LEN = 4
N_BUCKETS = 5  # A,C,G,T and an ambiguous unitig extension
HELD_OUT_FAMILY = "F3"
SEQ_DIM = 4 ** SUBKMER_LEN

# Six genes: consecutive labels differ by +1 (mod 4), except there is no edge
# past the last gene. Two genes of each similarity stratum when the genome
# uses the full pattern.
# Consecutive labels are +1 mod 4. "none" is not placed on the last gene, because
# each test genome rewrites that gene into the held-out family.
GENE_PATTERN: tuple[tuple[int, str], ...] = (
    (0, "strong"),
    (1, "none"),
    (2, "weak"),
    (3, "strong"),
    (0, "none"),
    (1, "weak"),
)
MIN_GENE_FRACTION = 0.5

# Length 6 is shorter than k=7, so a shared domain does not by itself fuse unitigs.
DOMAINS = {
    "F0": "AAACCC",
    "F1": "ACGTAC",
    "F2": "TTTGGG",
    "F3": "CCCGAT",
}

# Preferred base distribution inside the class window. Not an exact k-mer,
# so two genes of one class do not collapse to the same unitig.
CLASS_BIAS = {
    0: np.array([0.46, 0.04, 0.04, 0.46], dtype=np.float64),  # AT
    1: np.array([0.04, 0.46, 0.46, 0.04], dtype=np.float64),  # CG
    2: np.array([0.46, 0.46, 0.04, 0.04], dtype=np.float64),  # AC
    3: np.array([0.04, 0.04, 0.46, 0.46], dtype=np.float64),  # GT
}
UNIFORM = np.full(4, 0.25, dtype=np.float64)

FORBIDDEN_RELATIONS = frozenset({
    "has_function",
    "function_label",
    "label",
    "gene_function",
    "gene_to_pathway",
})

NODE_EXTRA = 8  # length, gc, coverage, missing, indeg, outdeg, ambiguous, on-target
EDGE_DIM = EXT_LEN * 4 + 4  # extension one-hots, ext length, overlap, ambiguous, support
FUSION_DIM = SEQ_DIM + SEQ_DIM + 1 + N_CLASSES + 1
BIO_PAYLOAD = SEQ_DIM
BIO_TYPE = 3
BIO_DIM = BIO_TYPE + BIO_PAYLOAD


@dataclass
class GenerateConfig:
    n_train: int = 8
    n_val: int = 2
    n_test: int = 2
    genes_per_genome: int = 6
    gene_length: int = 90
    k: int = 7
    read_length: int = 36
    coverage: int = 4
    seed: int = 0
    window_start: int = 20
    window_length: int = 30
    domain_start: int = 8

    def to_dict(self) -> dict:
        return {
            "n_train": self.n_train,
            "n_val": self.n_val,
            "n_test": self.n_test,
            "genes_per_genome": self.genes_per_genome,
            "gene_length": self.gene_length,
            "k": self.k,
            "read_length": self.read_length,
            "coverage": self.coverage,
            "seed": self.seed,
            "window_start": self.window_start,
            "window_length": self.window_length,
            "domain_start": self.domain_start,
        }


@dataclass
class GeneRecord:
    gene_id: str
    genome_id: str
    split: str
    label: int
    similarity: str
    family_id: str | None
    sequence: str
    start: int
    end: int
    genome: str
    upstream: str


@dataclass
class Relation:
    src: str
    dst: str
    relation: str
    evidence: str
    confidence: float


@dataclass
class LocalGraph:
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    edge_bucket: torch.Tensor
    target_mask: torch.Tensor
    edge_role: torch.Tensor
    spellings: list[str] = field(default_factory=list)


@dataclass
class Example:
    gene_id: str
    genome_id: str
    split: str
    label: int
    similarity: str
    family_id: str | None
    family_supported: bool
    held_out_family: bool
    seq_feat: torch.Tensor
    fusion_feat: torch.Tensor
    bio_node: int
    graph: LocalGraph
    n_mapped: int
    n_context: int
    missing_coverage: bool


@dataclass
class BioData:
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_type: torch.Tensor
    gene_ids: list[str]
    missing_family: torch.Tensor
    isolated: torch.Tensor


@dataclass
class Dims:
    n_classes: int = N_CLASSES
    seq_dim: int = SEQ_DIM
    node_dim: int = SEQ_DIM + NODE_EXTRA
    edge_dim: int = EDGE_DIM
    n_buckets: int = N_BUCKETS
    bio_dim: int = BIO_DIM
    fusion_dim: int = FUSION_DIM
    n_relations: int = 3
    hidden: int = 32

    def to_dict(self) -> dict:
        return {
            "n_classes": self.n_classes,
            "seq_dim": self.seq_dim,
            "node_dim": self.node_dim,
            "edge_dim": self.edge_dim,
            "n_buckets": self.n_buckets,
            "bio_dim": self.bio_dim,
            "fusion_dim": self.fusion_dim,
            "n_relations": self.n_relations,
            "hidden": self.hidden,
        }

    @staticmethod
    def from_dict(raw: dict) -> "Dims":
        return Dims(**raw)


@dataclass
class Cohort:
    config: dict
    records: list[GeneRecord]
    relations: list[Relation]
    examples: list[Example]
    bio: BioData
    dims: Dims
    gene_index: dict[str, int]


def _silence_dbg_logs():
    return logging.getLogger("create_dbgs_cli")


def gc_content(sequence: str) -> float:
    if not sequence:
        return 0.0
    return (sequence.count("G") + sequence.count("C")) / len(sequence)


def sequence_features(sequence: str) -> np.ndarray:
    if len(sequence) < SUBKMER_LEN:
        return np.zeros(SEQ_DIM, dtype=np.float32)
    return subkmer_frequencies_in_kmer(
        sequence, SUBKMER_LEN, skip_N=True, normalize=True,
    ).astype(np.float32)


def kmer_set(sequence: str, k: int) -> set[str]:
    if len(sequence) < k:
        return set()
    return {sequence[index:index + k] for index in range(len(sequence) - k + 1)}


def shares_kmer(left: str, right: str, k: int) -> bool:
    if len(left) < k or len(right) < k:
        return False
    wanted = kmer_set(right, k)
    for index in range(len(left) - k + 1):
        if left[index:index + k] in wanted:
            return True
    return False


def kmer_fraction(spelling: str, reference: str, k: int) -> float:
    """Share of ``spelling`` k-mers that occur in ``reference``.

    A unitig that only borrows the junction k-mer scores near zero and is not
    treated as covering the gene.
    """
    kmers = kmer_set(spelling, k)
    if not kmers:
        return 0.0
    reference_kmers = kmer_set(reference, k)
    return sum(kmer in reference_kmers for kmer in kmers) / len(kmers)


def _bias_for(label: int, similarity: str) -> np.ndarray:
    if similarity == "strong":
        return CLASS_BIAS[label]
    if similarity == "weak":
        return 0.55 * CLASS_BIAS[label] + 0.45 * UNIFORM
    return UNIFORM


def _sample_base(rng: np.random.Generator, probs: np.ndarray, blocked: set[str], prefix: str, k: int) -> str | None:
    order = list(range(4))
    rng.shuffle(order)
    # Try the biased draw first, then every base, so a repeat-free base is found when one exists.
    biased = int(rng.choice(4, p=probs / probs.sum()))
    tries = [biased] + [item for item in order if item != biased]
    for choice in tries:
        base = BASES[choice]
        if len(prefix) < k - 1:
            return base
        kmer = prefix[-(k - 1):] + base
        if kmer not in blocked:
            return base
    return None


def _append_sequence(
    rng: np.random.Generator,
    length: int,
    k: int,
    blocked: set[str],
    label: int,
    similarity: str,
    family_id: str | None,
    window_start: int,
    window_length: int,
    domain_start: int,
) -> str | None:
    """One repeat-free string. Domain bases are fixed; every new k-mer is new."""
    domain = DOMAINS[family_id] if family_id else ""
    probs_window = _bias_for(label, similarity)
    sequence: list[str] = []
    local: set[str] = set()
    for index in range(length):
        if domain and domain_start <= index < domain_start + len(domain):
            base = domain[index - domain_start]
            if len(sequence) >= k - 1:
                kmer = "".join(sequence[-(k - 1):]) + base
                if kmer in blocked or kmer in local:
                    return None
                local.add(kmer)
            sequence.append(base)
            continue
        in_window = window_start <= index < window_start + window_length
        probs = probs_window if in_window else UNIFORM
        base = _sample_base(rng, probs, blocked | local, "".join(sequence), k)
        if base is None:
            return None
        if len(sequence) >= k - 1:
            local.add("".join(sequence[-(k - 1):]) + base)
        sequence.append(base)
    blocked.update(local)
    return "".join(sequence)


def _build_genome_strings(config: GenerateConfig, rng: np.random.Generator, split: str, genome_id: str):
    """Leader plus labeled genes, with no repeated k-mer inside the genome."""
    for _attempt in range(80):
        blocked: set[str] = set()
        genes: list[tuple[int, str, str | None, str]] = []
        ok = True
        first_label = GENE_PATTERN[0][0]
        leader_label = (first_label - 1) % N_CLASSES
        leader = _append_sequence(
            rng, config.gene_length, config.k, blocked,
            leader_label, "strong", None,
            config.window_start, config.window_length, config.domain_start,
        )
        if leader is None:
            continue
        cursor = len(leader)
        sequences = [leader]
        built = []
        for gene_i in range(config.genes_per_genome):
            label, similarity = GENE_PATTERN[gene_i % len(GENE_PATTERN)]
            # Keep a class motif on the held-out family gene so that slice is not
            # the same as the "no motif" slice.
            if split == "test" and gene_i == config.genes_per_genome - 1:
                similarity = "strong"
            family = _assign_family(rng, label, similarity, split, gene_i, config.genes_per_genome)
            seq = _append_sequence(
                rng, config.gene_length, config.k, blocked,
                label, similarity, family,
                config.window_start, config.window_length, config.domain_start,
            )
            if seq is None:
                ok = False
                break
            built.append((label, similarity, family, seq, cursor))
            sequences.append(seq)
            cursor += len(seq)
        if not ok:
            continue
        genome = "".join(sequences)
        if len(kmer_set(genome, config.k)) != len(genome) - config.k + 1:
            continue
        return leader, genome, built
    raise RuntimeError(f"could not build a repeat-free genome for {genome_id}")


def _assign_family(rng: np.random.Generator, label: int, similarity: str, split: str, gene_i: int, n_genes: int) -> str | None:
    if similarity == "none":
        family = None
    elif float(rng.random()) < 0.7:
        family = f"F{label}"
    else:
        family = f"F{(label + 1) % N_CLASSES}"
    if split != "test" and family == HELD_OUT_FAMILY:
        family = "F0" if label == 3 else f"F{label}"
    # One gene per test genome is an unseen family, with its sequence signal left intact.
    if split == "test" and gene_i == n_genes - 1:
        family = HELD_OUT_FAMILY
    return family


def make_records(config: GenerateConfig) -> list[GeneRecord]:
    if config.k < 2:
        raise ValueError("k must be at least 2")
    if config.gene_length <= config.window_start + config.window_length:
        raise ValueError("gene_length is shorter than the class window")
    if config.domain_start + 6 > config.window_start:
        raise ValueError("domain and class window overlap")
    rng = np.random.default_rng(config.seed)
    n_genomes = config.n_train + config.n_val + config.n_test
    records = []
    for genome_i in range(n_genomes):
        if genome_i < config.n_train:
            split = "train"
        elif genome_i < config.n_train + config.n_val:
            split = "val"
        else:
            split = "test"
        genome_id = f"g{genome_i}"
        leader, genome, genes = _build_genome_strings(config, rng, split, genome_id)
        previous = leader
        for gene_i, (label, similarity, family, sequence, start) in enumerate(genes):
            records.append(GeneRecord(
                gene_id=f"{genome_id}_g{gene_i}",
                genome_id=genome_id,
                split=split,
                label=label,
                similarity=similarity,
                family_id=family,
                sequence=sequence,
                start=start,
                end=start + len(sequence),
                genome=genome,
                upstream=previous,
            ))
            previous = sequence
    return records


def relations_from_records(records: list[GeneRecord]) -> list[Relation]:
    """Biological edges. Training labels only, and never a gene-to-pathway edge."""
    relations: list[Relation] = []
    by_genome: dict[str, list[GeneRecord]] = {}
    for record in records:
        by_genome.setdefault(record.genome_id, []).append(record)
        if record.family_id is None:
            continue
        relations.append(Relation(
            record.gene_id, record.family_id, "member_of", "sequence_similarity", 1.0,
        ))
    catalog: dict[str, list[int]] = {}
    for record in records:
        if record.split != "train":
            continue
        if record.family_id is None or record.family_id == HELD_OUT_FAMILY:
            continue
        catalog.setdefault(record.family_id, []).append(int(record.label))
    for family in sorted(catalog):
        labels = catalog[family]
        for cls in range(N_CLASSES):
            count = labels.count(cls)
            if count == 0:
                continue
            relations.append(Relation(
                family, f"P{cls}", "in_pathway", "training_catalog", count / len(labels),
            ))
    for genome_id in sorted(by_genome):
        ordered = sorted(by_genome[genome_id], key=lambda item: item.start)
        for left, right in zip(ordered, ordered[1:]):
            relations.append(Relation(
                left.gene_id, right.gene_id, "genomic_neighbor", "assembly_adjacency", 1.0,
            ))
            relations.append(Relation(
                right.gene_id, left.gene_id, "genomic_neighbor", "assembly_adjacency", 1.0,
            ))
    assert_no_label_leakage(relations, records)
    return relations


def assert_no_label_leakage(relations: list[Relation], records: list[GeneRecord] | None = None) -> None:
    gene_ids = {record.gene_id for record in records} if records is not None else None
    for relation in relations:
        if relation.relation in FORBIDDEN_RELATIONS:
            raise ValueError(f"forbidden relation {relation.relation}")
        if relation.relation == "in_pathway":
            if not relation.src.startswith("F") or not relation.dst.startswith("P"):
                raise ValueError("in_pathway must run from a family to a pathway")
            if relation.src == HELD_OUT_FAMILY:
                raise ValueError("held-out family received a pathway edge")
        if relation.relation == "member_of" and relation.dst.startswith("P"):
            raise ValueError("member_of must not point at a pathway")
        if gene_ids is not None and relation.src in gene_ids and relation.dst.startswith("P"):
            raise ValueError(f"gene {relation.src} is linked directly to pathway {relation.dst}")
        if relation.evidence == "function_label":
            raise ValueError("function label used as edge evidence")


def dump_bio_tsv(relations: list[Relation], entities_path, relations_path) -> None:
    entities = []
    seen = set()
    for relation in relations:
        for node, kind in (
            (relation.src, _entity_type(relation.src)),
            (relation.dst, _entity_type(relation.dst)),
        ):
            if node not in seen:
                seen.add(node)
                entities.append((node, kind))
    with open(entities_path, "w", encoding="utf-8") as handle:
        handle.write("id\ttype\n")
        for node, kind in entities:
            handle.write(f"{node}\t{kind}\n")
    with open(relations_path, "w", encoding="utf-8") as handle:
        handle.write("src\tdst\trelation\tevidence\tconfidence\n")
        for relation in relations:
            handle.write(
                f"{relation.src}\t{relation.dst}\t{relation.relation}\t"
                f"{relation.evidence}\t{relation.confidence}\n"
            )


def load_bio_tsv(entities_path, relations_path) -> tuple[list[tuple[str, str]], list[Relation]]:
    entities = []
    with open(entities_path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if parts[0] == "id":
                continue
            if len(parts) < 2:
                raise ValueError(f"bad entity row: {line}")
            entities.append((parts[0], parts[1]))
    relations = []
    with open(relations_path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if parts[0] == "src":
                continue
            if len(parts) != 5:
                raise ValueError(f"bad relation row: {line}")
            relation = Relation(parts[0], parts[1], parts[2], parts[3], float(parts[4]))
            if relation.relation in FORBIDDEN_RELATIONS:
                raise ValueError(f"forbidden relation {relation.relation}")
            relations.append(relation)
    assert_no_label_leakage(relations)
    return entities, relations


def _entity_type(node: str) -> str:
    if node.startswith("F"):
        return "family"
    if node.startswith("P"):
        return "pathway"
    return "gene"


def build_unitig_graph(reads: list[str], k: int) -> tuple[list[dict], list[tuple[int, int, float]]]:
    """Compact reads with the repository's packed de Bruijn counter."""
    if k > 31:
        raise ValueError("packed k-mer counter supports k <= 31")
    logger = _silence_dbg_logs()
    previous = logger.level
    logger.setLevel(logging.ERROR)
    try:
        table = _count_packed(reads, k, log_every=10**12, sample_name="gene")
        unitigs, edges = table.compact(k, source_norm=True)
    finally:
        logger.setLevel(previous)
    return unitigs, edges


def tiling_reads(genome: str, read_length: int, copies: int) -> list[str]:
    if read_length <= 0:
        raise ValueError("read_length must be positive")
    if len(genome) <= read_length:
        return [genome] * max(copies, 1)
    step = max(1, read_length // 3)
    starts = list(range(0, len(genome) - read_length + 1, step))
    if starts[-1] != len(genome) - read_length:
        starts.append(len(genome) - read_length)
    reads = [genome[start:start + read_length] for start in starts]
    return reads * max(copies, 1)


def fragmented_reads(genome: str, k: int) -> list[str]:
    """Abutting reads of length k+1. Adjacent reads share no k-mer."""
    read_length = k + 1
    return [genome[start:start + read_length] for start in range(0, len(genome) - k, read_length)]


def branch_decoys(genome: str, k: int, block: int, rng: np.random.Generator) -> list[str]:
    """Outgoing decoy at the last k-mer of every block except the final one.

    The branch k-mer is the end of a unitig. The true successor and the decoy
    are different extensions, which is the transition the gate is meant to see.
    """
    reads = []
    used = kmer_set(genome, k)
    for boundary in range(block, len(genome), block):
        junction = genome[boundary - k:boundary]
        true_base = genome[boundary]
        for wrong in BASES:
            if wrong == true_base:
                continue
            prefix = junction[1:] + wrong
            if any(prefix + extra in used for extra in ("",)):
                # The (k)-mer that starts one base into the junction.
                kmer = junction[1:] + wrong
                if kmer in used:
                    continue
            tip = _novel_tip(rng, k, used, junction[1:] + wrong)
            if tip is None:
                continue
            reads.append(junction + tip)
            used.update(kmer_set(junction + tip, k))
            break
    return reads


def _novel_tip(rng: np.random.Generator, k: int, used: set[str], first_kmer: str) -> str | None:
    """Bases after an already-chosen first extension k-mer. ``first_kmer`` has length k."""
    if first_kmer in used or len(first_kmer) != k:
        return None
    tip = [first_kmer[-1]]
    local = {first_kmer}
    prefix = first_kmer
    for _ in range(12):
        base = _sample_base(rng, UNIFORM, used | local, prefix, k)
        if base is None:
            return None
        prefix = prefix[1:] + base
        local.add(prefix)
        tip.append(base)
    return "".join(tip)


def incoming_noise(junction: str, k: int, n_extra: int, rng: np.random.Generator, role_seq_bias: np.ndarray | None = None) -> list[str]:
    """Sequences that end on ``junction`` and therefore enter its unitig."""
    if len(junction) != k:
        raise ValueError("junction must be one k-mer")
    reads = []
    used = set()
    for _ in range(n_extra):
        pieces = [junction]
        prefix = junction
        # Grow backwards conceptually by writing a forward string that finishes at the junction.
        body = []
        blocked = used
        ok = True
        for _base in range(28):
            probs = role_seq_bias if role_seq_bias is not None else UNIFORM
            base = _sample_base(rng, probs, blocked, "".join(body), k)
            if base is None:
                ok = False
                break
            body.append(base)
        if not ok or len(body) < k:
            continue
        # Overwrite the tail so the read ends with the real junction.
        text = "".join(body)
        if len(text) < k:
            continue
        text = text[:-k] + junction
        # Drop the read when the forced tail reuses a k-mer we just created.
        reads.append(text)
        used.update(kmer_set(text, k))
    return reads


def reads_for_genome(
    genome: str,
    k: int,
    read_length: int,
    coverage: int,
    block: int,
    rng: np.random.Generator,
    fragmented: bool = False,
) -> list[str]:
    if fragmented:
        return fragmented_reads(genome, k)
    reads = tiling_reads(genome, read_length, copies=max(coverage, 1))
    reads.extend(branch_decoys(genome, k, block, rng))
    return reads


def _extension_features(source: str, dest: str, k: int, weight: float) -> tuple[np.ndarray, int]:
    overlap_ok = len(source) >= k and len(dest) >= k and source[-k:] == dest[:k]
    extension = dest[k:] if overlap_ok else ""
    ambiguous = 0.0 if overlap_ok and extension else 1.0
    one_hot = np.zeros(EXT_LEN * 4, dtype=np.float32)
    for index, base in enumerate(extension[:EXT_LEN]):
        slot = BASE_INDEX.get(base)
        if slot is None:
            ambiguous = 1.0
            continue
        one_hot[index * 4 + slot] = 1.0
    if ambiguous:
        bucket = 4
    elif extension[:1] in BASE_INDEX:
        bucket = BASE_INDEX[extension[0]]
    else:
        bucket = 4
        ambiguous = 1.0
    extra = np.array([
        min(len(extension), EXT_LEN) / EXT_LEN,
        (k if overlap_ok else 0) / k,
        ambiguous,
        float(np.log1p(max(weight, 0.0))),
    ], dtype=np.float32)
    return np.concatenate([one_hot, extra]), bucket


def expand_one_hop(seeds: list[int], edges: list[tuple[int, int, float]]) -> list[int]:
    """Nodes in ``seeds`` plus their directed in- and out-neighbors. One hop only."""
    keep = set(seeds)
    for src, dst, _weight in edges:
        if src in seeds or dst in seeds:
            keep.add(src)
            keep.add(dst)
    return sorted(keep)


def _node_feature(spelling: str, coverage: float, indeg: int, outdeg: int, on_target: bool, missing_coverage: bool) -> np.ndarray:
    seq = sequence_features(spelling)
    if missing_coverage:
        cov = 0.0
        missing = 1.0
    else:
        cov = float(np.log1p(max(coverage, 0.0)))
        missing = 0.0
    extra = np.array([
        float(np.log1p(len(spelling))),
        gc_content(spelling),
        cov,
        missing,
        float(indeg),
        float(outdeg),
        1.0 if outdeg > 1 else 0.0,
        1.0 if on_target else 0.0,
    ], dtype=np.float32)
    return np.concatenate([seq, extra])


def local_graph_from_unitigs(
    unitigs: list[dict],
    edges: list[tuple[int, int, float]],
    record: GeneRecord,
    k: int,
    missing_coverage: bool,
    noise_seqs: list[str],
    noise_role: int,
) -> LocalGraph:
    spellings = [unitig["spelling"] for unitig in unitigs]
    overlapping = [
        index for index, spelling in enumerate(spellings)
        if kmer_fraction(spelling, record.sequence, k) >= MIN_GENE_FRACTION
    ]
    kept = expand_one_hop(overlapping, edges)
    if not kept:
        empty = torch.zeros((0, SEQ_DIM + NODE_EXTRA), dtype=torch.float32)
        return LocalGraph(
            x=empty,
            edge_index=torch.zeros((2, 0), dtype=torch.long),
            edge_attr=torch.zeros((0, EDGE_DIM), dtype=torch.float32),
            edge_bucket=torch.zeros(0, dtype=torch.long),
            target_mask=torch.zeros(0, dtype=torch.bool),
            edge_role=torch.zeros(0, dtype=torch.long),
            spellings=[],
        )
    indeg = [0] * len(unitigs)
    outdeg = [0] * len(unitigs)
    for src, dst, _weight in edges:
        outdeg[src] += 1
        indeg[dst] += 1
    remap = {old: new for new, old in enumerate(kept)}
    target_set = set(overlapping)
    rows = []
    local_spellings = []
    for old in kept:
        unitig = unitigs[old]
        rows.append(_node_feature(
            unitig["spelling"], float(unitig["coverage"]), indeg[old], outdeg[old],
            old in target_set, missing_coverage,
        ))
        local_spellings.append(unitig["spelling"])
    edge_src = []
    edge_dst = []
    attrs = []
    buckets = []
    roles = []
    upstream_kmers = kmer_set(record.upstream, k)
    gene_kmers = kmer_set(record.sequence, k)
    for src, dst, weight in edges:
        if src not in remap or dst not in remap:
            continue
        source_spelling = spellings[src]
        dest_spelling = spellings[dst]
        attr, bucket = _extension_features(source_spelling, dest_spelling, k, float(weight))
        edge_src.append(remap[src])
        edge_dst.append(remap[dst])
        attrs.append(attr)
        buckets.append(bucket)
        roles.append(_edge_role(
            source_spelling, dest_spelling, k, upstream_kmers, gene_kmers, noise_seqs, noise_role,
        ))
    x = torch.tensor(np.vstack(rows), dtype=torch.float32)
    if edge_src:
        edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)
        edge_attr = torch.tensor(np.vstack(attrs), dtype=torch.float32)
        edge_bucket = torch.tensor(buckets, dtype=torch.long)
        edge_role = torch.tensor(roles, dtype=torch.long)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, EDGE_DIM), dtype=torch.float32)
        edge_bucket = torch.zeros(0, dtype=torch.long)
        edge_role = torch.zeros(0, dtype=torch.long)
    target_mask = torch.tensor([old in target_set for old in kept], dtype=torch.bool)
    graph = LocalGraph(x, edge_index, edge_attr, edge_bucket, target_mask, edge_role, local_spellings)
    _validate_local_graph(graph)
    return graph


def _edge_role(
    source: str,
    dest: str,
    k: int,
    upstream_kmers: set[str],
    gene_kmers: set[str],
    noise_seqs: list[str],
    noise_role: int,
) -> int:
    source_kmers = kmer_set(source, k)
    if not source_kmers:
        return 2
    novel = sum(kmer not in upstream_kmers and kmer not in gene_kmers for kmer in source_kmers) / len(source_kmers)
    for noise in noise_seqs:
        if shares_kmer(source, noise, k) and novel >= 0.25:
            return noise_role
    if novel > 0.5:
        return 2  # decoy tip or other sequence that is not on the genome
    source_up = sum(kmer in upstream_kmers for kmer in source_kmers) / len(source_kmers)
    dest_gene = sum(kmer in gene_kmers for kmer in kmer_set(dest, k)) / max(len(kmer_set(dest, k)), 1)
    if source_up >= 0.5 and dest_gene >= 0.5:
        return 1  # operon / true upstream continuation
    return 0


def _validate_local_graph(graph: LocalGraph) -> None:
    n_nodes = graph.x.shape[0]
    if graph.x.ndim != 2 or graph.x.shape[1] != SEQ_DIM + NODE_EXTRA:
        raise ValueError(f"node features have shape {tuple(graph.x.shape)}")
    if graph.edge_index.ndim != 2 or graph.edge_index.shape[0] != 2:
        raise ValueError("edge_index must be [2, E]")
    n_edges = graph.edge_index.shape[1]
    if graph.edge_attr.shape != (n_edges, EDGE_DIM):
        raise ValueError("edge_attr does not match the edge count")
    if graph.edge_bucket.shape != (n_edges,) or graph.edge_role.shape != (n_edges,):
        raise ValueError("edge bucket or role does not match the edge count")
    if graph.target_mask.shape != (n_nodes,):
        raise ValueError("target mask does not match the node count")
    if n_edges and int(graph.edge_index.max()) >= n_nodes:
        raise ValueError("edge_index points past the node list")
    if n_edges and int(graph.edge_index.min()) < 0:
        raise ValueError("edge_index has a negative node")


def build_bio(records: list[GeneRecord], relations: list[Relation]) -> BioData:
    gene_ids = [record.gene_id for record in records]
    families = sorted({relation.dst for relation in relations if relation.relation == "member_of"})
    pathways = [f"P{cls}" for cls in range(N_CLASSES)]
    nodes = gene_ids + families + pathways
    index = {node: position for position, node in enumerate(nodes)}
    x = np.zeros((len(nodes), BIO_DIM), dtype=np.float32)
    id_of = {record.gene_id: record for record in records}
    for gene_id in gene_ids:
        row = index[gene_id]
        x[row, 0] = 1.0  # gene type
        x[row, BIO_TYPE:BIO_TYPE + SEQ_DIM] = sequence_features(id_of[gene_id].sequence)
    for family in families:
        row = index[family]
        x[row, 1] = 1.0
        slot = int(family[1:])
        if slot < SEQ_DIM:
            x[row, BIO_TYPE + slot] = 1.0
    for pathway in pathways:
        row = index[pathway]
        x[row, 2] = 1.0
        slot = int(pathway[1:])
        if slot < SEQ_DIM:
            x[row, BIO_TYPE + slot] = 1.0

    # Messages that can reach a gene without writing gene sequences back into the catalog:
    # pathway -> family, family -> gene, and observed gene adjacency.
    message_edges = []
    message_types = []
    for relation in relations:
        if relation.relation == "in_pathway":
            src, dst, rel = relation.dst, relation.src, 0
        elif relation.relation == "member_of":
            src, dst, rel = relation.dst, relation.src, 1
        elif relation.relation == "genomic_neighbor":
            src, dst, rel = relation.src, relation.dst, 2
        else:
            raise ValueError(f"unknown relation {relation.relation}")
        if src not in index or dst not in index:
            raise ValueError(f"relation endpoint missing from the node table: {src} {dst}")
        message_edges.append((index[src], index[dst]))
        message_types.append(rel)
    if message_edges:
        edge_index = torch.tensor(message_edges, dtype=torch.long).t().contiguous()
        edge_type = torch.tensor(message_types, dtype=torch.long)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_type = torch.zeros(0, dtype=torch.long)
    degree = np.zeros(len(gene_ids), dtype=np.int64)
    missing = np.ones(len(gene_ids), dtype=np.float32)
    for relation in relations:
        if relation.relation == "member_of" and relation.src in index:
            gene_row = gene_ids.index(relation.src)
            missing[gene_row] = 0.0
            degree[gene_row] += 1
        if relation.relation == "genomic_neighbor" and relation.dst in gene_ids:
            degree[gene_ids.index(relation.dst)] += 1
    isolated = degree == 0
    return BioData(
        x=torch.tensor(x, dtype=torch.float32),
        edge_index=edge_index,
        edge_type=edge_type,
        gene_ids=gene_ids,
        missing_family=torch.tensor(missing, dtype=torch.float32),
        isolated=torch.tensor(isolated),
    )


def _pathway_confidence(family_id: str | None, relations: list[Relation]) -> np.ndarray:
    conf = np.zeros(N_CLASSES, dtype=np.float32)
    if family_id is None:
        return conf
    for relation in relations:
        if relation.relation == "in_pathway" and relation.src == family_id:
            conf[int(relation.dst[1:])] = relation.confidence
    return conf


def _fusion_vector(record: GeneRecord, graph: LocalGraph, relations: list[Relation]) -> torch.Tensor:
    seq = sequence_features(record.sequence)
    if int(graph.target_mask.numel()) and int((~graph.target_mask).sum()) > 0 and graph.x.numel():
        neighbor = graph.x[~graph.target_mask, :SEQ_DIM].mean(dim=0).numpy()
        no_neighbor = 0.0
    else:
        neighbor = np.zeros(SEQ_DIM, dtype=np.float32)
        no_neighbor = 1.0
    supported = _pathway_confidence(record.family_id, relations)
    no_family = 1.0 if record.family_id is None or float(supported.sum()) == 0.0 else 0.0
    vector = np.concatenate([
        seq, neighbor, np.array([no_neighbor], dtype=np.float32), supported,
        np.array([no_family], dtype=np.float32),
    ])
    if vector.shape != (FUSION_DIM,):
        raise ValueError(f"fusion vector has width {vector.shape[0]}, expected {FUSION_DIM}")
    return torch.tensor(vector, dtype=torch.float32)


def make_example(
    record: GeneRecord,
    reads: list[str],
    relations: list[Relation],
    bio_node: int,
    k: int,
    missing_coverage: bool = False,
    noise_seqs: list[str] | None = None,
    noise_role: int = 2,
) -> Example:
    unitigs, edges = build_unitig_graph(reads, k)
    graph = local_graph_from_unitigs(
        unitigs, edges, record, k, missing_coverage, noise_seqs or [], noise_role,
    )
    supported = bool(record.family_id) and float(_pathway_confidence(record.family_id, relations).sum()) > 0
    n_mapped = int(graph.target_mask.sum()) if graph.target_mask.numel() else 0
    n_context = int(graph.x.shape[0]) - n_mapped
    return Example(
        gene_id=record.gene_id,
        genome_id=record.genome_id,
        split=record.split,
        label=record.label,
        similarity=record.similarity,
        family_id=record.family_id,
        family_supported=supported,
        held_out_family=record.family_id == HELD_OUT_FAMILY,
        seq_feat=torch.tensor(sequence_features(record.sequence), dtype=torch.float32),
        fusion_feat=_fusion_vector(record, graph, relations),
        bio_node=bio_node,
        graph=graph,
        n_mapped=n_mapped,
        n_context=n_context,
        missing_coverage=missing_coverage,
    )


def generate_cohort(config: GenerateConfig | None = None) -> Cohort:
    config = config or GenerateConfig()
    records = make_records(config)
    relations = relations_from_records(records)
    bio = build_bio(records, relations)
    gene_index = {gene_id: index for index, gene_id in enumerate(bio.gene_ids)}
    # One de Bruijn graph per genome, then a one-hop view around each gene.
    by_genome: dict[str, list[GeneRecord]] = {}
    for record in records:
        by_genome.setdefault(record.genome_id, []).append(record)
    examples = []
    rng = np.random.default_rng(config.seed + 17)
    for genome_id in sorted(by_genome):
        group = by_genome[genome_id]
        genome = group[0].genome
        # The leader occupies [0, gene_length). Blocks are gene_length long.
        reads = reads_for_genome(
            genome, config.k, config.read_length, config.coverage, config.gene_length, rng,
        )
        unitigs, edges = build_unitig_graph(reads, config.k)
        for record in group:
            graph = local_graph_from_unitigs(unitigs, edges, record, config.k, False, [], 2)
            supported = bool(record.family_id) and float(_pathway_confidence(record.family_id, relations).sum()) > 0
            n_mapped = int(graph.target_mask.sum()) if graph.target_mask.numel() else 0
            if n_mapped == 0:
                raise RuntimeError(f"{record.gene_id} does not overlap any unitig")
            examples.append(Example(
                gene_id=record.gene_id,
                genome_id=record.genome_id,
                split=record.split,
                label=record.label,
                similarity=record.similarity,
                family_id=record.family_id,
                family_supported=supported,
                held_out_family=record.family_id == HELD_OUT_FAMILY,
                seq_feat=torch.tensor(sequence_features(record.sequence), dtype=torch.float32),
                fusion_feat=_fusion_vector(record, graph, relations),
                bio_node=gene_index[record.gene_id],
                graph=graph,
                n_mapped=n_mapped,
                n_context=int(graph.x.shape[0]) - n_mapped,
                missing_coverage=False,
            ))
    operon = 0
    for example in examples:
        if example.graph.edge_role.numel() and int((example.graph.edge_role == 1).sum()) > 0:
            operon += 1
    if operon < max(1, int(0.7 * len(examples))):
        raise RuntimeError(
            f"only {operon} of {len(examples)} genes have an upstream operon edge; "
            "the local graph is not carrying genomic context"
        )
    return Cohort(
        config=config.to_dict(),
        records=records,
        relations=relations,
        examples=examples,
        bio=bio,
        dims=Dims(),
        gene_index=gene_index,
    )


def background_example(
    cohort: Cohort,
    example: Example,
    condition: str,
    level: int,
    seed: int,
) -> Example:
    """Rebuild one gene's local graph with extra background. The label stays fixed."""
    if level <= 0:
        return example
    record = next(item for item in cohort.records if item.gene_id == example.gene_id)
    config = cohort.config
    k = int(config["k"])
    rng = np.random.default_rng(seed)
    noise: list[str] = []
    role = 2
    missing = False
    fragmented = False
    if condition == "unrelated":
        junction = record.upstream[-k:]
        noise = incoming_noise(junction, k, n_extra=level * 4, rng=rng)
        role = 2
    elif condition == "repeat":
        junction = record.upstream[-k:]
        motif = record.upstream[20:20 + 16]
        noise = []
        for copy in range(level * 3):
            flank = "".join(BASES[int(b)] for b in rng.integers(0, 4, size=20))
            text = flank + motif
            if len(text) >= k:
                text = text[:-k] + junction
            noise.append(text)
        role = 4
    elif condition == "homolog":
        junction = record.upstream[-k:]
        other = (record.label + 2) % N_CLASSES
        bias = CLASS_BIAS[other]
        body = "".join(BASES[int(b)] for b in rng.choice(4, size=40, p=bias))
        # A 20 bp copy of the target makes the extra path look like a related gene.
        body = record.sequence[20:40] + body[20:]
        if len(body) >= k:
            body = body[:-k] + junction
        noise = [body] * max(level, 1)
        role = 3
    elif condition == "fragmented":
        fragmented = True
        role = 0
    elif condition == "missing_coverage":
        missing = True
        role = 0
    else:
        raise ValueError(f"unknown background condition {condition}")
    if fragmented:
        reads = fragmented_reads(record.genome, k)
    else:
        base_rng = np.random.default_rng(int(config["seed"]) + 17 + _genome_offset(record.genome_id))
        reads = reads_for_genome(
            record.genome, k, int(config["read_length"]), int(config["coverage"]),
            int(config["gene_length"]), base_rng, fragmented=False,
        )
        reads = list(reads) + noise
    return make_example(
        record, reads, cohort.relations, example.bio_node, k,
        missing_coverage=missing, noise_seqs=noise, noise_role=role,
    )


def _genome_offset(genome_id: str) -> int:
    return int(genome_id[1:]) * 1009


def examples_for_split(cohort: Cohort, split: str) -> list[Example]:
    return [example for example in cohort.examples if example.split == split]


def _example_from_graph(
    record: GeneRecord,
    graph: LocalGraph,
    relations: list[Relation],
    bio_node: int,
    missing_coverage: bool,
) -> Example:
    supported = bool(record.family_id) and float(_pathway_confidence(record.family_id, relations).sum()) > 0
    n_mapped = int(graph.target_mask.sum()) if graph.target_mask.numel() else 0
    return Example(
        gene_id=record.gene_id,
        genome_id=record.genome_id,
        split=record.split,
        label=record.label,
        similarity=record.similarity,
        family_id=record.family_id,
        family_supported=supported,
        held_out_family=record.family_id == HELD_OUT_FAMILY,
        seq_feat=torch.tensor(sequence_features(record.sequence), dtype=torch.float32),
        fusion_feat=_fusion_vector(record, graph, relations),
        bio_node=bio_node,
        graph=graph,
        n_mapped=n_mapped,
        n_context=int(graph.x.shape[0]) - n_mapped,
        missing_coverage=missing_coverage,
    )


def _without_coverage(example: Example, cohort: Cohort) -> Example:
    """Same unitigs and edges, with coverage features marked missing."""
    record = next(item for item in cohort.records if item.gene_id == example.gene_id)
    x = example.graph.x.clone()
    if x.numel():
        x[:, SEQ_DIM + 2] = 0
        x[:, SEQ_DIM + 3] = 1
    graph = LocalGraph(
        x=x,
        edge_index=example.graph.edge_index,
        edge_attr=example.graph.edge_attr,
        edge_bucket=example.graph.edge_bucket,
        target_mask=example.graph.target_mask,
        edge_role=example.graph.edge_role,
        spellings=list(example.graph.spellings),
    )
    return _example_from_graph(record, graph, cohort.relations, example.bio_node, missing_coverage=True)


def background_examples(
    cohort: Cohort,
    examples: list[Example],
    condition: str,
    level: int,
    seed: int,
) -> list[Example]:
    """One compacted graph per genome, then a local view of each requested gene.

    Level 0 returns the clean examples. A homolog is simulated with another class
    bias; that choice stays in the read simulator and is not a model feature.
    """
    if level <= 0:
        return examples
    if condition == "missing_coverage":
        return [_without_coverage(example, cohort) for example in examples]
    if condition not in ("unrelated", "repeat", "homolog", "fragmented"):
        raise ValueError(f"unknown background condition {condition}")
    wanted = {example.gene_id for example in examples}
    by_genome: dict[str, list[GeneRecord]] = {}
    for record in cohort.records:
        if record.gene_id in wanted:
            by_genome.setdefault(record.genome_id, []).append(record)
    config = cohort.config
    k = int(config["k"])
    built: dict[str, Example] = {}
    for genome_id, group in by_genome.items():
        group = sorted(group, key=lambda item: item.start)
        rng = np.random.default_rng(seed + _genome_offset(genome_id))
        genome = group[0].genome
        missing = False
        role = {"unrelated": 2, "repeat": 4, "homolog": 3}.get(condition, 0)
        noise_by_gene = {record.gene_id: [] for record in group}
        if condition == "fragmented":
            reads = fragmented_reads(genome, k)
        else:
            base_rng = np.random.default_rng(int(config["seed"]) + 91 + _genome_offset(genome_id))
            reads = list(reads_for_genome(
                genome, k, int(config["read_length"]), int(config["coverage"]),
                int(config["gene_length"]), base_rng,
            ))
            if condition in ("unrelated", "repeat", "homolog"):
                for record in group:
                    junction = record.upstream[-k:]
                    if condition == "unrelated":
                        extra = incoming_noise(junction, k, level * 4, rng)
                    elif condition == "repeat":
                        motif = record.upstream[20:20 + 16]
                        extra = []
                        for _copy in range(level * 3):
                            flank = "".join(BASES[int(base)] for base in rng.integers(0, 4, size=20))
                            text = flank + motif
                            extra.append(text[:-k] + junction if len(text) >= k else text)
                    else:
                        other = (record.label + 2) % N_CLASSES
                        body_idx = rng.choice(4, size=40, p=CLASS_BIAS[other])
                        body = "".join(BASES[int(base)] for base in body_idx)
                        body = record.sequence[20:40] + body[20:]
                        extra = [body[:-k] + junction if len(body) >= k else body] * level
                    noise_by_gene[record.gene_id] = extra
                    reads.extend(extra)
        unitigs, edges = build_unitig_graph(reads, k)
        for record in group:
            graph = local_graph_from_unitigs(
                unitigs, edges, record, k, missing, noise_by_gene[record.gene_id], role,
            )
            built[record.gene_id] = _example_from_graph(
                record, graph, cohort.relations, cohort.gene_index[record.gene_id], missing,
            )
    return [built[example.gene_id] for example in examples]
