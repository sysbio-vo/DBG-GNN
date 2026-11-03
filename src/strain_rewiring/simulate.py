"""Three related strains: shared core, SNPs, unique islands, one shared island.

Islands are sequenced as separate molecules so they are disconnected from core
in the DBG (no spanning reads). Strain labels never enter read generation
beyond abundance.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np

from function_pilot.io_string import load_sequences

DEFAULT_ECOLI = Path(
    "/scratch2/sysbio/dbg_gnn/flank_graph/zymo_even/refs/"
    "ZymoBIOMICS.STD.refseq.v2/Genomes/Escherichia_coli_complete_genome.fasta"
)

K = 31
READ_LEN = 150
INSERT = 400
CORE_LEN = 60_000
ISLAND_LEN = 4_000
SHARED_ISLAND_LEN = 3_000
DECOY_LEN = 5_000
N_SNPS = 24
N_SAMPLES = 8
N_STRAINS = 3
ERROR_RATE = 0.002

# Rows are strains, columns are samples. Depth is mean coverage of that molecule.
INDEPENDENT = np.array(
    [
        [20, 16, 12, 8, 4, 2, 1, 0],
        [2, 4, 8, 12, 16, 20, 12, 8],
        [1, 1, 1, 2, 2, 1, 8, 12],
    ],
    dtype=np.float64,
)
COVARIATE = np.array(
    [
        [10, 20, 30, 40, 40, 30, 20, 10],
        [9, 19, 28, 38, 39, 29, 19, 9],
        [8, 18, 27, 36, 37, 28, 18, 8],
    ],
    dtype=np.float64,
)


def _longest_record(path: Path) -> str:
    sequences = load_sequences(path)
    if not sequences:
        raise FileNotFoundError(f"no records in {path}")
    seq = max(sequences.values(), key=len).upper().replace("N", "A")
    return "".join(base if base in "ACGT" else "A" for base in seq)


def _revcomp(seq: str) -> str:
    table = str.maketrans("ACGT", "TGCA")
    return seq.translate(table)[::-1]


def _snp(seq: str, position: int, rng: random.Random) -> str:
    alt = rng.choice([base for base in "ACGT" if base != seq[position]])
    return seq[:position] + alt + seq[position + 1:]


def load_backbone(fasta: Path | None = None) -> str:
    path = fasta or DEFAULT_ECOLI
    seq = _longest_record(path)
    need = CORE_LEN + N_STRAINS * ISLAND_LEN + SHARED_ISLAND_LEN + DECOY_LEN + 10_000
    if len(seq) < need:
        raise ValueError(f"{path} is shorter than {need} bases")
    return seq


def make_strains(backbone: str, seed: int = 1) -> dict:
    """Plant SNPs and islands. Island sequence is taken from distant unique windows."""
    rng = random.Random(seed)
    core = backbone[50_000:50_000 + CORE_LEN]
    islands = []
    cursor = 400_000
    for _ in range(N_STRAINS):
        islands.append(backbone[cursor:cursor + ISLAND_LEN])
        cursor += ISLAND_LEN + 20_000
    shared_island = backbone[cursor:cursor + SHARED_ISLAND_LEN]
    decoy = backbone[cursor + 50_000:cursor + 50_000 + DECOY_LEN]
    snp_positions = [CORE_LEN * (i + 1) // (N_SNPS + 1) for i in range(N_SNPS)]
    cores = []
    for strain in range(N_STRAINS):
        seq = core
        strain_rng = random.Random(seed * 17 + strain)
        for pos in snp_positions:
            seq = _snp(seq, pos, strain_rng)
        cores.append(seq)
    return {
        "cores": cores,
        "islands": islands,
        "shared_island": shared_island,
        "decoy": decoy,
        "snp_positions": snp_positions,
        "k": K,
    }


def _mutate_read(seq: str, rng: random.Random, error_rate: float) -> str:
    bases = list(seq)
    for i, base in enumerate(bases):
        if rng.random() < error_rate:
            bases[i] = rng.choice([b for b in "ACGT" if b != base])
    return "".join(bases)


def _fragments(
    molecule: str,
    n_frag: int,
    rng: random.Random,
    read_len: int = READ_LEN,
    insert: int = INSERT,
    error_rate: float = ERROR_RATE,
) -> tuple[list[str], list[tuple[str, str]]]:
    reads: list[str] = []
    pairs: list[tuple[str, str]] = []
    if len(molecule) < insert:
        return reads, pairs
    last = len(molecule) - insert
    for _ in range(n_frag):
        start = rng.randint(0, last) if last else 0
        end = start + insert
        r1 = _mutate_read(molecule[start:start + read_len], rng, error_rate)
        r2 = _mutate_read(_revcomp(molecule[end - read_len:end]), rng, error_rate)
        reads.extend([r1, r2])
        pairs.append((r1, r2))
    return reads, pairs


def n_fragments(coverage: float, length: int, read_len: int = READ_LEN) -> int:
    if coverage <= 0 or length < read_len:
        return 0
    return int(round(coverage * length / (2 * read_len)))


def simulate_community(
    strains: dict,
    schedule: np.ndarray,
    seed: int,
    decoy_depth: float = 8.0,
) -> dict:
    rng = random.Random(seed)
    samples = {f"sample_{i}": [] for i in range(schedule.shape[1])}
    pairs = {name: [] for name in samples}

    def add_molecule(sample_i: int, seq: str, coverage: float) -> None:
        name = f"sample_{sample_i}"
        n_frag = n_fragments(coverage, len(seq))
        reads, mate_pairs = _fragments(seq, n_frag, rng)
        samples[name].extend(reads)
        pairs[name].extend(mate_pairs)

    for strain, depths in enumerate(schedule):
        for sample_i, depth in enumerate(depths):
            add_molecule(sample_i, strains["cores"][strain], float(depth))
            add_molecule(sample_i, strains["islands"][strain], float(depth))
            if strain in (0, 1):
                add_molecule(sample_i, strains["shared_island"], float(depth))
    for sample_i in range(schedule.shape[1]):
        add_molecule(sample_i, strains["decoy"], decoy_depth)

    return {
        "samples": samples,
        "pairs": pairs,
        "schedule": schedule,
        "seed": seed,
        "k": strains["k"],
    }
