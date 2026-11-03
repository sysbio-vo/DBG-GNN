"""Catalog GO on real Zymo ORFs: top-hit transfer vs STRING neighbour transfer.

Parent genomes are gold only. Catalog search and neighbour labels hold out the
query species. No GNN is trained.
"""

from __future__ import annotations

import logging
import os
import subprocess
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from family_feasibility.genes import call_pyrodigal, read_fasta_records
from function_pilot.candidates import coverage_ok, parse_search_hits, select_candidates
from function_pilot.config import (
    CANDIDATE_K,
    CANDIDATE_MAX_EVALUE,
    CANDIDATE_MIN_QCOV,
    CANDIDATE_SENSITIVITY,
    CANDIDATE_TEMPERATURE,
    CATALOG_COVERAGE_PRECISIONS,
    CATALOG_MIN_ORF_AA,
    CATALOG_ORF_PIDENT,
    CATALOG_ORF_QCOV,
    CATALOG_REF_PIDENT,
    CATALOG_REF_QCOV,
    CATALOG_SUBSAMPLE_STRIDE,
    DEFAULT_CATALOG_DIR,
    DEFAULT_CATALOG_RESULTS,
    DEFAULT_RAW_DIR,
    EXTRA_GO_TAXON,
    MF_ROOT,
    MIN_SCORE,
    MIN_TRAIN_TERM,
    OBO_URL,
    QUICKGO_TAXON_URL,
    SEED,
    SPADES_BIN,
    STRING_ALIAS_URL,
    STRING_INFO_URL,
    STRING_LINKS_URL,
    STRING_SEQUENCE_URL,
    STRING_VERSION,
    ZYMO_BACTERIA,
    ZYMO_GENOME_DIR,
    ZYMO_R1,
    ZYMO_R2,
)
from function_pilot.decide import decide_catalog
from function_pilot.features import mixed_neighbor_scores
from function_pilot.graph import adjacency, shuffle_edges
from function_pilot.io_goa import annotations_by_protein, parse_gaf
from function_pilot.io_string import (
    load_aliases,
    load_protein_info,
    load_sequences,
    load_undirected_edges,
    map_string_to_uniprot,
)
from function_pilot.metrics import choose_threshold, coverage_at_precision, score_pack
from function_pilot.models import fit_logistic, kmer_matrix, parse_m8, predict_proba
from function_pilot.ontology import ancestor_table, obo_data_version, parse_obo, propagate
from function_pilot.pipeline import _label_matrix, _write_json
from function_pilot.splits import find_mmseqs, search_sequences, write_fasta

LOGGER = logging.getLogger(__name__)


def _safe_id(name: str) -> str:
    """MMseqs parses '|' as an NCBI accession delimiter, so drop it from FASTA ids."""
    return name.replace("|", "__").replace(" ", "_")


@dataclass(frozen=True)
class Orf:
    orf_id: str
    sequence: str
    length_aa: int
    partial: bool
    contig_id: str
    species: str = ""
    gold_ref: str = ""
    gold_string: str = ""


def taxid_of(string_id: str) -> str:
    return string_id.split(".", 1)[0]


def tophit_term_scores(
    candidates: dict[str, CandidateSet],
    labels: dict[str, set[str]],
    terms: list[str],
    queries: list[str],
) -> np.ndarray:
    """Copy GO from the top catalog hit. Empty candidate lists stay zeros."""
    index = {term: i for i, term in enumerate(terms)}
    matrix = np.zeros((len(queries), len(terms)), dtype=np.float32)
    for row, query in enumerate(queries):
        choice = candidates.get(query)
        if choice is None or choice.empty:
            continue
        hit_labels = labels.get(choice.top_target, ())
        if not hit_labels:
            continue
        weight = float(choice.weights[0])
        for term in hit_labels:
            col = index.get(term)
            if col is not None:
                matrix[row, col] = weight
    return matrix


def holdout_targets(species_of: dict[str, str], holdout: str) -> set[str]:
    return {protein for protein, species in species_of.items() if species != holdout}


def _curl(path: Path, url: str, extra: list[str] | None = None, timeout: int = 600) -> None:
    if path.exists() and path.stat().st_size > 0:
        LOGGER.info("skip existing %s", path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["curl", "-L", "--fail", "--max-time", str(timeout), *(extra or []), "-o", str(path), url]
    LOGGER.info("fetch %s", url)
    subprocess.run(cmd, check=True)


def fetch_catalog(workdir: Path = DEFAULT_CATALOG_DIR, raw_dir: Path = DEFAULT_RAW_DIR) -> dict:
    string_root = workdir / "string"
    gaf_dir = workdir / "gaf"
    obo = workdir / "go-basic.obo"
    if not obo.exists():
        shared = raw_dir / "go-basic.obo"
        if shared.exists():
            obo.write_bytes(shared.read_bytes())
        else:
            _curl(obo, OBO_URL)
    downloaded = []
    for _name, taxid, _fasta in ZYMO_BACTERIA:
        dest = string_root / taxid
        dest.mkdir(parents=True, exist_ok=True)
        jobs = [
            (dest / f"{taxid}.protein.sequences.v12.5.fa.gz", STRING_SEQUENCE_URL.format(taxid=taxid), []),
            (dest / f"{taxid}.protein.info.v12.5.txt.gz", STRING_INFO_URL.format(taxid=taxid), []),
            (dest / f"{taxid}.protein.links.detailed.v12.5.txt.gz", STRING_LINKS_URL.format(taxid=taxid), []),
            (dest / f"{taxid}.protein.aliases.v12.5.txt.gz", STRING_ALIAS_URL.format(taxid=taxid), []),
            (gaf_dir / f"{taxid}.quickgo.gaf", QUICKGO_TAXON_URL.format(taxid=taxid), ["-H", "Accept: text/gaf"]),
        ]
        for extra_tax in EXTRA_GO_TAXON.get(taxid, ()):
            jobs.append(
                (gaf_dir / f"{extra_tax}.quickgo.gaf", QUICKGO_TAXON_URL.format(taxid=extra_tax), ["-H", "Accept: text/gaf"])
            )
        for path, url, extra in jobs:
            before = path.exists()
            _curl(path, url, extra)
            if not before:
                downloaded.append(str(path))
    return {"downloaded": downloaded, "string_root": str(string_root), "obo": str(obo)}


def subsample_pairs(r1: Path, r2: Path, out1: Path, out2: Path, stride: int, seed: int) -> int:
    """Keep every ``stride``-th pair. Real Zymo reads, not simulated sequence."""
    out1.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    index = 0
    with open(r1, encoding="utf-8") as left, open(r2, encoding="utf-8") as right, open(
        out1, "w", encoding="utf-8"
    ) as out_left, open(out2, "w", encoding="utf-8") as out_right:
        while True:
            rec_left = [left.readline() for _ in range(4)]
            rec_right = [right.readline() for _ in range(4)]
            if not rec_left[0] or not rec_right[0]:
                break
            index += 1
            if (index + seed) % stride:
                continue
            out_left.writelines(rec_left)
            out_right.writelines(rec_right)
            kept += 1
    return kept


def assemble_subsample(
    workdir: Path,
    r1: Path = ZYMO_R1,
    r2: Path = ZYMO_R2,
    stride: int = CATALOG_SUBSAMPLE_STRIDE,
    threads: int = 16,
    memory: int = 80,
    seed: int = SEED,
) -> Path:
    """metaSPAdes on a stride-subsample of ERR2984773. The on-disk Listeria-only assembly is not used."""
    contigs = workdir / "metaspades" / "contigs.fasta"
    if contigs.exists() and contigs.stat().st_size > 0:
        LOGGER.info("using existing assembly %s", contigs)
        return contigs
    sub1 = workdir / "subsample" / "R1.fastq"
    sub2 = workdir / "subsample" / "R2.fastq"
    if not (sub1.exists() and sub2.exists()):
        LOGGER.info("subsampling every %s-th pair from %s", stride, r1)
        kept = subsample_pairs(r1, r2, sub1, sub2, stride, seed)
        LOGGER.info("kept %s pairs", kept)
    outdir = workdir / "metaspades"
    if outdir.exists() and not contigs.exists():
        raise RuntimeError(f"{outdir} exists without contigs.fasta; remove it to rerun")
    env = os.environ.copy()
    env["PATH"] = str(SPADES_BIN) + os.pathsep + env.get("PATH", "")
    LOGGER.info("running metaSPAdes")
    proc = subprocess.run(
        [
            str(SPADES_BIN / "metaspades.py"),
            "-1", str(sub1), "-2", str(sub2),
            "-o", str(outdir),
            "-t", str(threads),
            "-m", str(memory),
            "--phred-offset", "33",
        ],
        check=False,
        env=env,
    )
    if proc.returncode != 0 or not contigs.exists():
        raise RuntimeError(f"metaSPAdes failed with code {proc.returncode}")
    return contigs


def call_assembly_orfs(contigs: Path, min_aa: int = CATALOG_MIN_ORF_AA) -> list[Orf]:
    records = read_fasta_records(contigs)
    rows = [(token, token, sequence, "", 0) for token, _desc, sequence in records]
    genes = call_pyrodigal(rows, "zymo", "assembly")
    return [
        Orf(_safe_id(gene.gene_id), gene.sequence, gene.length_aa, gene.partial, _safe_id(gene.contig_id))
        for gene in genes
        if gene.length_aa >= min_aa and gene.sequence
    ]


def call_reference_proteins(genome_dir: Path = ZYMO_GENOME_DIR, min_aa: int = CATALOG_MIN_ORF_AA) -> list[Orf]:
    proteins: list[Orf] = []
    for species, _taxid, fasta_name in ZYMO_BACTERIA:
        path = genome_dir / fasta_name
        records = read_fasta_records(path)
        rows = [(token, token, sequence, "", 0) for token, _desc, sequence in records]
        genes = call_pyrodigal(rows, "ref", species)
        for gene in genes:
            if gene.length_aa < min_aa or not gene.sequence:
                continue
            proteins.append(
                Orf(
                    _safe_id(gene.gene_id),
                    gene.sequence,
                    gene.length_aa,
                    gene.partial,
                    _safe_id(gene.contig_id),
                    species=species,
                )
            )
    return proteins


def load_species_string(workdir: Path) -> tuple[dict[str, str], dict[str, set[str]], list, dict[str, str]]:
    """STRING sequences, propagated MF labels, union edges, and protein→species."""
    obo = parse_obo(workdir / "go-basic.obo")
    ancestors = ancestor_table(obo)
    sequences: dict[str, str] = {}
    labels: dict[str, set[str]] = {}
    species_of: dict[str, str] = {}
    edges = []
    for species, taxid, _fasta in ZYMO_BACTERIA:
        dest = workdir / "string" / taxid
        seqs = load_sequences(dest / f"{taxid}.protein.sequences.v12.5.fa.gz")
        info = load_protein_info(dest / f"{taxid}.protein.info.v12.5.txt.gz")
        aliases = load_aliases(dest / f"{taxid}.protein.aliases.v12.5.txt.gz")
        records = parse_gaf(workdir / "gaf" / f"{taxid}.quickgo.gaf")
        for extra_tax in EXTRA_GO_TAXON.get(taxid, ()):
            extra_gaf = workdir / "gaf" / f"{extra_tax}.quickgo.gaf"
            if extra_gaf.exists():
                records.extend(parse_gaf(extra_gaf))
        mapping = map_string_to_uniprot(aliases, set(info), {row.db_object_id for row in records})
        mf_direct = annotations_by_protein(records, "F")
        for string_id, accession in mapping.string_to_uniprot.items():
            sequence = seqs.get(string_id)
            if not sequence:
                continue
            direct = {
                term
                for term in mf_direct.get(accession, ())
                if term in obo and obo[term].namespace == "molecular_function" and not obo[term].is_obsolete
            }
            propagated = propagate(direct, ancestors, {MF_ROOT})
            if not propagated:
                continue
            labels[string_id] = propagated
            sequences[string_id] = sequence
            species_of[string_id] = species
        for string_id, sequence in seqs.items():
            sequences.setdefault(string_id, sequence)
            species_of.setdefault(string_id, species)
        edges.extend(load_undirected_edges(dest / f"{taxid}.protein.links.detailed.v12.5.txt.gz", MIN_SCORE))
    return sequences, labels, edges, species_of


def _map_best(
    queries: dict[str, str],
    targets: dict[str, str],
    workdir: Path,
    mmseqs: Path,
    threads: int,
    tag: str,
    min_pident: float,
    min_qcov: float,
) -> dict[str, tuple[str, float]]:
    if not queries or not targets:
        return {}
    q_fa = workdir / f"{tag}_query.fasta"
    t_fa = workdir / f"{tag}_target.fasta"
    write_fasta(q_fa, queries)
    write_fasta(t_fa, targets)
    search_sequences(q_fa, t_fa, workdir / f"{tag}.m8", workdir / f"{tag}_tmp", mmseqs, threads=threads)
    hits = parse_m8(workdir / f"{tag}.m8")
    allowed = set(targets)
    chosen: dict[str, tuple[str, float]] = {}
    for query, target, pident, qcov in hits:
        if target not in allowed:
            continue
        if pident < min_pident or not coverage_ok(qcov, min_qcov):
            continue
        prev = chosen.get(query)
        if prev is None or pident > prev[1]:
            chosen[query] = (target, pident)
    return chosen


def _mean_pack(packs: list[dict[str, float]], key: str) -> float:
    weights = [pack.get("n", 0) for pack in packs]
    total = sum(weights)
    if not total:
        return 0.0
    return float(sum(pack.get(key, 0.0) * pack.get("n", 0) for pack in packs) / total)


def _attach_coverage(pack: dict[str, float], y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    for precision in CATALOG_COVERAGE_PRECISIONS:
        cov = coverage_at_precision(y_true, y_score, precision)
        pack[f"cov_p{precision}"] = cov["coverage"]
        pack[f"cov_p{precision}_achieved"] = float(cov["achieved"])
    return pack


def _length_bin(length: int) -> str:
    if length < 100:
        return "50-99"
    if length < 200:
        return "100-199"
    return ">=200"


def evaluate_catalog(
    workdir: Path,
    orfs: list[Orf],
    sequences: dict[str, str],
    labels: dict[str, set[str]],
    edges: list,
    species_of: dict[str, str],
    mmseqs: Path,
    threads: int,
    seed: int,
) -> dict:
    adj_main = adjacency(edges)
    adj_shuf = adjacency(shuffle_edges(edges, seed))
    labeled_orfs = [orf for orf in orfs if orf.gold_string and orf.gold_string in labels]
    species_names = sorted({orf.species for orf in labeled_orfs if orf.species})
    folds = []
    for holdout in species_names:
        test_orfs = [orf for orf in labeled_orfs if orf.species == holdout]
        if len(test_orfs) < 20:
            LOGGER.info("skip fold %s: %s labeled ORFs", holdout, len(test_orfs))
            continue
        allowed = holdout_targets(species_of, holdout)
        train_ids = {protein for protein in allowed if protein in labels}
        if len(train_ids) < 50:
            LOGGER.info("skip fold %s: %s labeled catalog proteins", holdout, len(train_ids))
            continue
        catalog_seqs = {protein: sequences[protein] for protein in allowed if protein in sequences}
        orf_seqs = {orf.orf_id: orf.sequence for orf in test_orfs}
        tag = f"catalog_{holdout}"
        write_fasta(workdir / f"{tag}_orfs.fasta", orf_seqs)
        write_fasta(workdir / f"{tag}_catalog.fasta", catalog_seqs)
        search_sequences(
            workdir / f"{tag}_orfs.fasta",
            workdir / f"{tag}_catalog.fasta",
            workdir / f"{tag}.m8",
            workdir / f"{tag}_tmp",
            mmseqs,
            threads=threads,
            max_seqs=CANDIDATE_K,
            sensitivity=CANDIDATE_SENSITIVITY,
        )
        candidates = select_candidates(
            parse_search_hits(workdir / f"{tag}.m8"),
            [orf.orf_id for orf in test_orfs],
            top_k=CANDIDATE_K,
            max_evalue=CANDIDATE_MAX_EVALUE,
            min_qcov=CANDIDATE_MIN_QCOV,
            temperature=CANDIDATE_TEMPERATURE,
            allowed_targets=allowed,
        )
        leaked = [
            hit.target
            for choice in candidates.values()
            for hit in choice.hits
            if species_of.get(hit.target) == holdout
        ]
        if leaked:
            raise AssertionError(f"holdout species leaked into catalog hits: {leaked[:3]}")

        rng = np.random.RandomState(seed)
        train_list = sorted(train_ids)
        rng.shuffle(train_list)
        cap = 4000
        if len(train_list) > cap:
            train_list = list(train_list[:cap])
        n_val = max(1, int(0.1 * len(train_list)))
        val_ids = set(train_list[:n_val])
        fit_ids = set(train_list[n_val:])
        terms = sorted(
            term
            for term, count in Counter(term for protein in fit_ids for term in labels[protein]).items()
            if count >= MIN_TRAIN_TERM
        )
        if not terms:
            LOGGER.info("skip fold %s: no frequent GO terms", holdout)
            continue
        train_labels = {protein: labels[protein] & set(terms) for protein in fit_ids}
        queries = [orf.orf_id for orf in test_orfs]
        y_test = _label_matrix([orf.gold_string for orf in test_orfs], labels, terms)
        y_fit = _label_matrix(sorted(fit_ids), labels, terms)
        y_val = _label_matrix(sorted(val_ids), labels, terms)
        x_fit = kmer_matrix([sequences[protein] for protein in sorted(fit_ids)])
        x_val = kmer_matrix([sequences[protein] for protein in sorted(val_ids)])
        x_test = kmer_matrix([orf.sequence for orf in test_orfs])

        model_a = fit_logistic(x_fit, y_fit, seed)
        val_a = predict_proba(model_a, x_val)
        test_a = predict_proba(model_a, x_test)
        t_a = choose_threshold(y_val, val_a)
        pack_a = _attach_coverage(score_pack(y_test, test_a, t_a), y_test, test_a)

        tophit = tophit_term_scores(candidates, labels, terms, queries)
        dummy_t = 0.5
        pack_tophit = _attach_coverage(score_pack(y_test, tophit, dummy_t), y_test, tophit)

        pairs = [tuple((hit.target, weight) for hit, weight in zip(candidates[orf.orf_id].hits, candidates[orf.orf_id].weights)) for orf in test_orfs]
        neighbor = np.asarray(mixed_neighbor_scores(pairs, adj_main, train_labels, terms), dtype=np.float32)
        shuffled = np.asarray(mixed_neighbor_scores(pairs, adj_shuf, train_labels, terms), dtype=np.float32)
        pack_nb = _attach_coverage(score_pack(y_test, neighbor, dummy_t), y_test, neighbor)
        pack_sh = _attach_coverage(score_pack(y_test, shuffled, dummy_t), y_test, shuffled)

        empty = sum(candidates[orf.orf_id].empty for orf in test_orfs)
        by_length = defaultdict(list)
        for orf in test_orfs:
            by_length[_length_bin(orf.length_aa)].append(orf)
        length_rows = {}
        for name, group in by_length.items():
            idx = [queries.index(orf.orf_id) for orf in group]
            length_rows[name] = {
                "n": len(group),
                "tophit_macro_auprc": score_pack(y_test[idx], tophit[idx], dummy_t)["macro_auprc"],
                "neighbor_macro_auprc": score_pack(y_test[idx], neighbor[idx], dummy_t)["macro_auprc"],
            }
        folds.append(
            {
                "holdout": holdout,
                "n_test": len(test_orfs),
                "n_terms": len(terms),
                "n_train": len(fit_ids),
                "empty_fraction": empty / len(test_orfs),
                "mean_length": float(np.mean([orf.length_aa for orf in test_orfs])),
                "partial_fraction": sum(orf.partial for orf in test_orfs) / len(test_orfs),
                "kmer": pack_a,
                "tophit": pack_tophit,
                "neighbor": pack_nb,
                "shuffle": pack_sh,
                "by_length": length_rows,
            }
        )
        LOGGER.info(
            "fold %s n=%s empty=%.3f tophit=%.3f neighbor=%.3f",
            holdout,
            len(test_orfs),
            empty / len(test_orfs),
            pack_tophit["macro_auprc"],
            pack_nb["macro_auprc"],
        )
    tophit_packs = [fold["tophit"] for fold in folds]
    neighbor_packs = [fold["neighbor"] for fold in folds]
    shuffle_packs = [fold["shuffle"] for fold in folds]
    kmer_packs = [fold["kmer"] for fold in folds]
    n_test = int(sum(fold["n_test"] for fold in folds))
    tophit_auprc = _mean_pack(tophit_packs, "macro_auprc")
    neighbor_auprc = _mean_pack(neighbor_packs, "macro_auprc")
    shuffle_auprc = _mean_pack(shuffle_packs, "macro_auprc")
    tophit_cov80 = _mean_pack(tophit_packs, "cov_p0.8")
    neighbor_cov80 = _mean_pack(neighbor_packs, "cov_p0.8")
    decision, reason = decide_catalog(
        tophit_auprc, neighbor_auprc, shuffle_auprc, tophit_cov80, neighbor_cov80, n_test
    )
    return {
        "decision": decision,
        "reason": reason,
        "n_test": n_test,
        "n_folds": len(folds),
        "tophit_macro_auprc": tophit_auprc,
        "neighbor_macro_auprc": neighbor_auprc,
        "shuffle_macro_auprc": shuffle_auprc,
        "kmer_macro_auprc": _mean_pack(kmer_packs, "macro_auprc"),
        "tophit_cov_p0.5": _mean_pack(tophit_packs, "cov_p0.5"),
        "neighbor_cov_p0.5": _mean_pack(neighbor_packs, "cov_p0.5"),
        "tophit_cov_p0.8": tophit_cov80,
        "neighbor_cov_p0.8": neighbor_cov80,
        "shuffle_cov_p0.8": _mean_pack(shuffle_packs, "cov_p0.8"),
        "folds": folds,
    }


def write_catalog_report(outdir: Path, summary: dict, manifest: dict) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Catalog GO on real Zymo ORFs",
        "",
        "Leave-one-species-out on pyrodigal ORFs from a stride-subsampled ERR2984773 metaSPAdes assembly.",
        "Gold is the GO of the mapped Zymo reference protein (via that species' STRING node).",
        "Catalog search and neighbour labels hold out the query species. Parent genomes are gold only.",
        "Yeasts are unused. Labels are mostly IEA. No GNN was trained.",
        "",
        f"**{summary['decision']}** — {summary['reason']}",
        "",
        "## Data",
        "",
        f"- Assembly ORFs ≥{CATALOG_MIN_ORF_AA} aa: {manifest.get('n_orfs')}.",
        f"- Gold-labeled ORFs: {manifest.get('n_labeled_orfs')} (mapped fraction {manifest.get('labeled_fraction')}).",
        f"- STRING proteins with propagated MF: {manifest.get('n_labeled_string')}.",
        f"- Folds: {summary['n_folds']}. Test ORFs: {summary['n_test']}.",
        f"- OBO: {manifest.get('obo_data_version')}. STRING {STRING_VERSION}. Subsample stride {manifest.get('stride')}.",
        "",
        "## Weighted-mean test scores",
        "",
        "| method | macro-AUPRC | coverage@P0.5 | coverage@P0.8 |",
        "| --- | ---: | ---: | ---: |",
        f"| 3-mer logistic | {summary['kmer_macro_auprc']:.3f} | {_mean_pack([fold['kmer'] for fold in summary['folds']], 'cov_p0.5'):.3f} | {_mean_pack([fold['kmer'] for fold in summary['folds']], 'cov_p0.8'):.3f} |",
        f"| top-hit GO | {summary['tophit_macro_auprc']:.3f} | {summary['tophit_cov_p0.5']:.3f} | {summary['tophit_cov_p0.8']:.3f} |",
        f"| neighbour GO | {summary['neighbor_macro_auprc']:.3f} | {summary['neighbor_cov_p0.5']:.3f} | {summary['neighbor_cov_p0.8']:.3f} |",
        f"| shuffled neighbour | {summary['shuffle_macro_auprc']:.3f} | {_mean_pack([fold['shuffle'] for fold in summary['folds']], 'cov_p0.5'):.3f} | {summary['shuffle_cov_p0.8']:.3f} |",
        "",
        "## Per-species folds",
        "",
        "| holdout | n | empty | top-hit | neighbour | shuffle | cov80 top-hit | cov80 neighbour |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for fold in summary["folds"]:
        lines.append(
            f"| {fold['holdout']} | {fold['n_test']} | {fold['empty_fraction']:.3f} | "
            f"{fold['tophit']['macro_auprc']:.3f} | {fold['neighbor']['macro_auprc']:.3f} | "
            f"{fold['shuffle']['macro_auprc']:.3f} | {fold['tophit'].get('cov_p0.8', 0):.3f} | "
            f"{fold['neighbor'].get('cov_p0.8', 0):.3f} |"
        )
    length_n: dict[str, int] = {}
    length_top: dict[str, float] = {}
    length_nb: dict[str, float] = {}
    for fold in summary["folds"]:
        for name, row in fold.get("by_length", {}).items():
            n = int(row["n"])
            length_n[name] = length_n.get(name, 0) + n
            length_top[name] = length_top.get(name, 0.0) + row["tophit_macro_auprc"] * n
            length_nb[name] = length_nb.get(name, 0.0) + row["neighbor_macro_auprc"] * n
    lines.extend(["", "## Length strata", "", "| length | n | top-hit | neighbour |", "| --- | ---: | ---: | ---: |"])
    for name in ("50-99", "100-199", ">=200"):
        n = length_n.get(name, 0)
        if not n:
            continue
        lines.append(
            f"| {name} | {n} | {length_top[name] / n:.3f} | {length_nb[name] / n:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Research questions",
            "",
            f"1. Does neighbour GO beat top-hit transfer? **{summary['decision']}**",
            f"2. Coverage at precision 0.8: top-hit {summary['tophit_cov_p0.8']:.3f}, neighbour {summary['neighbor_cov_p0.8']:.3f}.",
            "3. A GNN is not trained on this result.",
            "4. *L. fermentum* STRING taxid 1613 had almost no MF labels, so that fold was skipped.",
            "",
            f"Runtime {manifest.get('seconds')} s, max RSS {manifest.get('max_rss_mb')} MB.",
        ]
    )
    path = outdir / "REPORT.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run_catalog(
    workdir: Path = DEFAULT_CATALOG_DIR,
    outdir: Path = DEFAULT_CATALOG_RESULTS,
    genome_dir: Path = ZYMO_GENOME_DIR,
    mmseqs: Path | None = None,
    threads: int = 8,
    seed: int = SEED,
    skip_assemble: bool = False,
    contigs: Path | None = None,
) -> dict:
    import resource

    started = time.perf_counter()
    workdir.mkdir(parents=True, exist_ok=True)
    mmseqs = mmseqs or find_mmseqs()
    fetch_catalog(workdir)
    if contigs is None:
        if skip_assemble:
            raise ValueError("skip_assemble requires --contigs")
        contigs = assemble_subsample(workdir, threads=threads, seed=seed)
    LOGGER.info("gene-calling assembly %s", contigs)
    orfs = call_assembly_orfs(contigs)
    LOGGER.info("gene-calling reference genomes")
    refs = call_reference_proteins(genome_dir)
    sequences, labels, edges, species_of = load_species_string(workdir)
    LOGGER.info("mapping references to STRING")
    ref_to_string: dict[str, str] = {}
    ref_species = {ref.orf_id: ref.species for ref in refs}
    for species, taxid, _fasta in ZYMO_BACTERIA:
        species_refs = {ref.orf_id: ref.sequence for ref in refs if ref.species == species}
        species_string = {sid: seq for sid, seq in sequences.items() if species_of.get(sid) == species}
        mapped = _map_best(
            species_refs,
            species_string,
            workdir,
            mmseqs,
            threads,
            f"ref2string_{species}",
            CATALOG_REF_PIDENT,
            CATALOG_REF_QCOV,
        )
        for ref_id, (string_id, _pident) in mapped.items():
            ref_to_string[ref_id] = string_id
    LOGGER.info("mapping ORFs to reference proteins for gold")
    orf_to_ref = _map_best(
        {orf.orf_id: orf.sequence for orf in orfs},
        {ref.orf_id: ref.sequence for ref in refs},
        workdir,
        mmseqs,
        threads,
        "orf2ref",
        CATALOG_ORF_PIDENT,
        CATALOG_ORF_QCOV,
    )
    labeled_orfs: list[Orf] = []
    for orf in orfs:
        hit = orf_to_ref.get(orf.orf_id)
        if hit is None:
            labeled_orfs.append(orf)
            continue
        ref_id, _pident = hit
        gold_string = ref_to_string.get(ref_id, "")
        labeled_orfs.append(
            Orf(
                orf.orf_id,
                orf.sequence,
                orf.length_aa,
                orf.partial,
                orf.contig_id,
                species=ref_species.get(ref_id, ""),
                gold_ref=ref_id,
                gold_string=gold_string,
            )
        )
    n_labeled = sum(1 for orf in labeled_orfs if orf.gold_string in labels)
    LOGGER.info("ORFs %s, gold-labeled %s", len(orfs), n_labeled)
    summary = evaluate_catalog(
        workdir, labeled_orfs, sequences, labels, edges, species_of, mmseqs, threads, seed
    )
    manifest = {
        "n_orfs": len(orfs),
        "n_refs": len(refs),
        "n_labeled_orfs": n_labeled,
        "labeled_fraction": round(n_labeled / len(orfs), 4) if orfs else 0.0,
        "n_labeled_string": len(labels),
        "n_string": len(sequences),
        "n_edges": len(edges),
        "obo_data_version": obo_data_version(workdir / "go-basic.obo"),
        "stride": CATALOG_SUBSAMPLE_STRIDE,
        "contigs": str(contigs),
        "seconds": round(time.perf_counter() - started, 1),
        "max_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "mmseqs": str(mmseqs),
        "seed": seed,
    }
    summary["manifest"] = manifest
    outdir.mkdir(parents=True, exist_ok=True)
    _write_json(outdir / "metrics.json", summary)
    _write_json(outdir / "manifest.json", manifest)
    report = write_catalog_report(outdir, summary, manifest)
    LOGGER.info("wrote %s (%s)", report, summary["decision"])
    return summary
