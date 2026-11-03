"""Sequence-similarity clusters, then a protein-level split. Fragments follow parents."""

from __future__ import annotations

import random
import shutil
import subprocess
from pathlib import Path

from function_pilot.config import CLUSTER_MIN_SEQ_ID, MMSEQS_FALLBACK, TRAIN_FRAC, VAL_FRAC


def find_mmseqs() -> Path:
    which = shutil.which("mmseqs")
    if which:
        return Path(which)
    if MMSEQS_FALLBACK.exists():
        return MMSEQS_FALLBACK
    raise FileNotFoundError(
        "MMseqs2 not found. Install mmseqs2 or point --mmseqs at the binary."
    )


def write_fasta(path: Path, sequences: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for name, sequence in sequences.items():
            handle.write(f">{name}\n")
            for i in range(0, len(sequence), 80):
                handle.write(sequence[i:i + 80] + "\n")


def cluster_proteins(
    sequences: dict[str, str],
    workdir: Path,
    mmseqs: Path,
    min_seq_id: float = CLUSTER_MIN_SEQ_ID,
    threads: int = 4,
) -> dict[str, str]:
    """protein_id → cluster representative (MMseqs2 easy-cluster)."""
    fasta = workdir / "proteins.fasta"
    prefix = workdir / "cluster"
    tmp = workdir / "mmseqs_cluster_tmp"
    write_fasta(fasta, sequences)
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    command = [
        str(mmseqs),
        "easy-cluster",
        str(fasta),
        str(prefix),
        str(tmp),
        "--min-seq-id",
        str(min_seq_id),
        "-c",
        "0.8",
        "--cov-mode",
        "1",
        "--threads",
        str(threads),
    ]
    subprocess.run(command, check=True, capture_output=True, text=True)
    mapping: dict[str, str] = {}
    tsv = Path(str(prefix) + "_cluster.tsv")
    if not tsv.exists():
        raise FileNotFoundError(f"MMseqs cluster TSV missing: {tsv}")
    with open(tsv, encoding="utf-8") as handle:
        for line in handle:
            rep, member = line.rstrip("\n").split("\t")[:2]
            mapping[member] = rep
    missing = set(sequences) - set(mapping)
    if missing:
        raise RuntimeError(f"MMseqs omitted {len(missing)} proteins, e.g. {next(iter(missing))}")
    return mapping


def assign_splits(
    cluster_of: dict[str, str],
    seed: int,
    train_frac: float = TRAIN_FRAC,
    val_frac: float = VAL_FRAC,
) -> dict[str, str]:
    rng = random.Random(seed)
    clusters = sorted(set(cluster_of.values()))
    rng.shuffle(clusters)
    n = len(clusters)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    split_of_cluster: dict[str, str] = {}
    for i, cluster in enumerate(clusters):
        if i < n_train:
            split_of_cluster[cluster] = "train"
        elif i < n_train + n_val:
            split_of_cluster[cluster] = "val"
        else:
            split_of_cluster[cluster] = "test"
    return {protein: split_of_cluster[cluster] for protein, cluster in cluster_of.items()}


def assert_split_integrity(cluster_of: dict[str, str], split_of: dict[str, str]) -> None:
    """Every member of a cluster must share the same split."""
    if set(cluster_of) != set(split_of):
        raise AssertionError("cluster map and split map cover different proteins")
    by_cluster: dict[str, set[str]] = {}
    for protein, cluster in cluster_of.items():
        by_cluster.setdefault(cluster, set()).add(split_of[protein])
    mixed = {cluster: splits for cluster, splits in by_cluster.items() if len(splits) > 1}
    if mixed:
        example = next(iter(mixed))
        raise AssertionError(f"cluster {example} spans splits {mixed[example]}")


def search_sequences(
    query_fasta: Path,
    target_fasta: Path,
    out_m8: Path,
    tmp: Path,
    mmseqs: Path,
    threads: int = 4,
    max_seqs: int | None = None,
    sensitivity: float | None = None,
) -> None:
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    out_m8.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(mmseqs),
        "easy-search",
        str(query_fasta),
        str(target_fasta),
        str(out_m8),
        str(tmp),
        "--threads",
        str(threads),
        "--format-output",
        "query,target,pident,qcov,evalue,bits",
    ]
    if max_seqs is not None:
        command.extend(["--max-seqs", str(max_seqs)])
    if sensitivity is not None:
        command.extend(["-s", str(sensitivity)])
    subprocess.run(command, check=True, capture_output=True, text=True)
