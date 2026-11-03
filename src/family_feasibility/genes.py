"""Reference genes, fragmented contigs, and metagenomic gene calls.

Fragmentation is a controlled degradation of real chromosomes. It is not a
metagenome. The Kyiv contigs are a real assembly and are kept in their own
dataset so the two are never pooled without a label.
"""

from __future__ import annotations

import gzip
from dataclasses import dataclass
from pathlib import Path


MAX_NEIGHBOR_GAP = 10_000


@dataclass
class Gene:
    gene_id: str
    dataset: str
    genome_id: str
    replicon_id: str
    contig_id: str
    start: int
    end: int
    strand: int
    length_aa: int
    partial: bool
    contig_length: int
    sequence: str
    neighbor_ids: tuple[str, ...] = ()
    mapped_gene_id: str = ""
    map_aa_start: int = 0
    map_aa_end: int = 0

    def as_row(self) -> dict[str, str]:
        return {
            "gene_id": self.gene_id,
            "dataset": self.dataset,
            "genome_id": self.genome_id,
            "replicon_id": self.replicon_id,
            "contig_id": self.contig_id,
            "start": str(self.start),
            "end": str(self.end),
            "strand": str(self.strand),
            "length_aa": str(self.length_aa),
            "partial": "1" if self.partial else "0",
            "contig_length": str(self.contig_length),
            "neighbor_ids": ";".join(self.neighbor_ids),
            "mapped_gene_id": self.mapped_gene_id,
            "map_aa_start": str(self.map_aa_start),
            "map_aa_end": str(self.map_aa_end),
        }


GENE_FIELDS = list(Gene(
    "", "", "", "", "", 0, 0, 1, 0, False, 0, "",
).as_row())


def read_fasta(path: Path):
    opener = gzip.open if str(path).endswith(".gz") else open
    name = None
    chunks: list[str] = []
    with opener(path, "rt") as handle:
        for line in handle:
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(chunks)
                header = line[1:].strip()
                name = header.split()[0]
                chunks = [header]
                chunks = []
                # keep the description separately via a side channel? store in name only.
                # Re-read: we need the description for the organism. Yield header too.
                name = header
            else:
                chunks.append(line.strip())
        if name is not None:
            yield name, "".join(chunks)


def read_fasta_records(path: Path) -> list[tuple[str, str, str]]:
    """Return (id, description, sequence) with the sequence upper-cased."""
    records = []
    for header, sequence in read_fasta(path):
        token, _, description = header.partition(" ")
        records.append((token, description, sequence.upper().replace("*", "")))
    return records


def parse_gff_cds(path: Path) -> list[dict]:
    opener = gzip.open if str(path).endswith(".gz") else open
    rows = []
    with opener(path, "rt") as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9 or parts[2] != "CDS":
                continue
            attributes = {}
            for item in parts[8].split(";"):
                if "=" not in item:
                    continue
                key, value = item.split("=", 1)
                attributes[key] = value
            if attributes.get("pseudo") == "true":
                continue
            protein_id = attributes.get("protein_id", "")
            if not protein_id:
                continue
            strand = 1 if parts[6] == "+" else -1
            rows.append({
                "replicon_id": parts[0],
                "start": int(parts[3]),
                "end": int(parts[4]),
                "strand": strand,
                "partial": attributes.get("partial", "") == "true",
                "protein_id": protein_id,
                "product": attributes.get("product", ""),
                "gene": attributes.get("gene", ""),
            })
    return rows


def fragment_sequence(sequence: str, mean_length: int, rng, min_length: int = 300):
    """Cut a replicon into contigs whose lengths are exponential with the given mean."""
    if mean_length < min_length:
        raise ValueError("mean contig length must be at least the minimum")
    if len(sequence) <= min_length:
        yield 0, sequence
        return
    position = 0
    while position < len(sequence):
        span = max(min_length, int(rng.exponential(mean_length)))
        end = min(len(sequence), position + span)
        if len(sequence) - end < min_length:
            end = len(sequence)
        yield position, sequence[position:end]
        position = end


def attach_neighbors(genes: list[Gene], max_gap: int = MAX_NEIGHBOR_GAP) -> None:
    """Immediate previous and next CDS on the same contig, within ``max_gap`` bp."""
    groups: dict[tuple[str, str], list[Gene]] = {}
    for gene in genes:
        groups.setdefault((gene.dataset, gene.contig_id), []).append(gene)
    for group in groups.values():
        group.sort(key=lambda gene: (gene.start, gene.end, gene.gene_id))
        for index, gene in enumerate(group):
            neighbors = []
            if index > 0 and gene.start - group[index - 1].end <= max_gap:
                neighbors.append(group[index - 1].gene_id)
            if index + 1 < len(group) and group[index + 1].start - gene.end <= max_gap:
                neighbors.append(group[index + 1].gene_id)
            gene.neighbor_ids = tuple(neighbors)


def protein_interval_on_cds(cds_start: int, cds_end: int, strand: int, overlap_start: int, overlap_end: int) -> tuple[int, int]:
    """1-based inclusive amino-acid coordinates of a genomic overlap inside a CDS."""
    if strand == 1:
        aa_start = (overlap_start - cds_start) // 3 + 1
        aa_end = (overlap_end - cds_start + 1) // 3
    else:
        aa_start = (cds_end - overlap_end) // 3 + 1
        aa_end = (cds_end - overlap_start + 1) // 3
    return max(1, aa_start), max(1, aa_end)


def map_fragments_to_reference(fragments: list[Gene], references: list[Gene], min_overlap_bp: int = 60) -> None:
    """Assign each fragment gene to the RefSeq CDS with the largest same-strand overlap.

    A second CDS within 10 percent of that overlap leaves the fragment unmapped,
    so a chimeric overlap is not given a false gold gene.
    """
    by_replicon: dict[tuple[str, str], list[Gene]] = {}
    for gene in references:
        by_replicon.setdefault((gene.genome_id, gene.replicon_id), []).append(gene)
    for group in by_replicon.values():
        group.sort(key=lambda gene: gene.start)

    for fragment in fragments:
        pool = by_replicon.get((fragment.genome_id, fragment.replicon_id), [])
        ranked = []
        for reference in pool:
            if reference.strand != fragment.strand:
                continue
            start = max(fragment.start, reference.start)
            end = min(fragment.end, reference.end)
            overlap = end - start + 1
            if overlap < min_overlap_bp:
                continue
            if overlap / max(1, fragment.end - fragment.start + 1) < 0.5:
                continue
            ranked.append((overlap, reference, start, end))
        ranked.sort(key=lambda item: item[0], reverse=True)
        if not ranked:
            continue
        if len(ranked) > 1 and ranked[1][0] >= 0.9 * ranked[0][0]:
            continue
        overlap, reference, start, end = ranked[0]
        aa_start, aa_end = protein_interval_on_cds(reference.start, reference.end, reference.strand, start, end)
        fragment.mapped_gene_id = reference.gene_id
        fragment.map_aa_start = aa_start
        fragment.map_aa_end = min(aa_end, reference.length_aa)


def call_pyrodigal(contigs: list[tuple[str, str, str, str, int]], dataset: str, genome_id: str) -> list[Gene]:
    """Run pyrodigal in metagenomic mode.

    Each contig is (contig_id, replicon_id, sequence, genome override ignored, offset).
    ``offset`` is the 0-based coordinate of the contig on the replicon. Pass 0 for a
    contig that is already in its own coordinate system; fragment genes are then
    lifted back onto the replicon.
    """
    import pyrodigal

    finder = pyrodigal.GeneFinder(meta=True)
    genes: list[Gene] = []
    for contig_id, replicon_id, sequence, _, offset in contigs:
        if len(sequence) < 90:
            continue
        found = finder.find_genes(sequence.encode("ascii"))
        for index, orf in enumerate(found):
            protein = orf.translate().rstrip("*")
            partial = bool(orf.partial_begin or orf.partial_end)
            start = offset + int(orf.begin)
            end = offset + int(orf.end)
            genes.append(Gene(
                gene_id=f"{dataset}|{genome_id}|{contig_id}|{index}",
                dataset=dataset,
                genome_id=genome_id,
                replicon_id=replicon_id,
                contig_id=f"{dataset}|{genome_id}|{contig_id}",
                start=start,
                end=end,
                strand=1 if int(orf.strand) >= 0 else -1,
                length_aa=len(protein),
                partial=partial,
                contig_length=len(sequence),
                sequence=protein,
            ))
    return genes


def reference_genes_from_files(genome_id: str, fna: Path, gff: Path, faa: Path) -> tuple[list[Gene], dict[str, str], list[tuple[str, str]]]:
    """RefSeq CDS as genes, plus replicon sequences and the organism description."""
    replicons = []
    descriptions = []
    for token, description, sequence in read_fasta_records(fna):
        replicons.append((token, sequence))
        descriptions.append(description)
    lengths = {token: len(sequence) for token, sequence in replicons}
    proteins = {token: sequence for token, _, sequence in read_fasta_records(faa)}
    genes = []
    for cds in parse_gff_cds(gff):
        protein = proteins.get(cds["protein_id"], "")
        if not protein:
            continue
        replicon_length = lengths.get(cds["replicon_id"], 0)
        genes.append(Gene(
            gene_id=f"refseq|{genome_id}|{cds['protein_id']}",
            dataset="refseq",
            genome_id=genome_id,
            replicon_id=cds["replicon_id"],
            contig_id=f"refseq|{genome_id}|{cds['replicon_id']}",
            start=cds["start"],
            end=cds["end"],
            strand=cds["strand"],
            length_aa=len(protein),
            partial=cds["partial"],
            contig_length=replicon_length,
            sequence=protein,
        ))
    organism = descriptions[0] if descriptions else ""
    return genes, {"organism": organism}, replicons
