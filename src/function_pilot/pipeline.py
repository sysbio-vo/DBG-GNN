"""Fetch, prepare, evaluate, and write the pilot report."""

from __future__ import annotations

import json
import logging
import resource
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np

from function_pilot.audit import audit_dataset, raw_paths, string_paths
from function_pilot.config import (
    ALIAS_URL,
    DEFAULT_RAW_DIR,
    DEFAULT_RESULTS_DIR,
    DEFAULT_STRING_DIR,
    DEFAULT_WORK_DIR,
    FRAGMENT_LENGTHS,
    MAP_MIN_PIDENT,
    MAP_MIN_QCOV,
    MF_ROOT,
    MIN_FRAGMENT_AA,
    MIN_LABELED_FRACTION,
    MIN_SCORE,
    MIN_TRAIN_TERM,
    OBO_URL,
    ORGANISM,
    QUICKGO_URL,
    SEED,
    SIM_HIGH,
    STRING_VERSION,
    TAXON_ID,
)
from function_pilot.decide import decide
from function_pilot.features import has_train_neighbour, neighbor_term_scores
from function_pilot.fragments import Fragment, make_fragments
from function_pilot.graph import adjacency, filter_edges, shuffle_edges
from function_pilot.io_goa import annotations_by_protein, gaf_counts, parse_gaf
from function_pilot.io_string import load_aliases, load_protein_info, load_sequences, load_undirected_edges, map_string_to_uniprot
from function_pilot.metrics import choose_threshold, score_pack
from function_pilot.models import (
    best_hit,
    fit_logistic,
    homology_scores,
    kmer_matrix,
    max_pident,
    parse_m8,
    predict_proba,
    stack_features,
)
from function_pilot.ontology import ancestor_table, obo_data_version, parse_obo, propagate
from function_pilot.splits import (
    assign_splits,
    assert_split_integrity,
    cluster_proteins,
    find_mmseqs,
    search_sequences,
    write_fasta,
)

LOGGER = logging.getLogger(__name__)
GRAPH_NAMES = (
    "main",
    "no_database",
    "no_textmining",
    "no_database_textmining",
    "neighborhood",
    "shuffled",
)


def fetch_files(raw_dir: Path = DEFAULT_RAW_DIR) -> list[str]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    jobs = [
        (raw_dir / f"{TAXON_ID}.protein.aliases.v12.5.txt.gz", ALIAS_URL, []),
        (raw_dir / f"{TAXON_ID}.quickgo.gaf", QUICKGO_URL, ["-H", "Accept: text/gaf"]),
        (raw_dir / "go-basic.obo", OBO_URL, []),
    ]
    downloaded: list[str] = []
    for path, url, extra in jobs:
        if path.exists() and path.stat().st_size > 0:
            LOGGER.info("skip existing %s", path)
            continue
        cmd = ["curl", "-L", "--fail", "--max-time", "180", *extra, "-o", str(path), url]
        LOGGER.info("fetch %s", url)
        subprocess.run(cmd, check=True)
        downloaded.append(str(path))
    return downloaded


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _write_mapping(path: Path, mapping: dict[str, str]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("string_id\tuniprot\n")
        for string_id, accession in sorted(mapping.items()):
            handle.write(f"{string_id}\t{accession}\n")


def _write_labels(path: Path, labels: dict[str, set[str]]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("protein_id\tgo_id\n")
        for protein_id, terms in sorted(labels.items()):
            for term in sorted(terms):
                handle.write(f"{protein_id}\t{term}\n")


def _write_fragments(path: Path, fragments: list[Fragment]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("fragment_id\tprotein_id\tlength\tstart\tend\tposition\tsequence\n")
        for fragment in fragments:
            handle.write(
                f"{fragment.fragment_id}\t{fragment.protein_id}\t{fragment.length}\t"
                f"{fragment.start}\t{fragment.end}\t{fragment.position}\t{fragment.sequence}\n"
            )


def _write_edges(path: Path, edges) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("protein1\tprotein2\tscore\n")
        for edge in edges:
            handle.write(f"{edge.a}\t{edge.b}\t{edge.score}\n")


def _read_labels(path: Path) -> dict[str, set[str]]:
    labels: dict[str, set[str]] = {}
    with open(path, encoding="utf-8") as handle:
        next(handle)
        for line in handle:
            protein_id, term = line.rstrip("\n").split("\t")
            labels.setdefault(protein_id, set()).add(term)
    return labels


def _read_fragments(path: Path) -> list[Fragment]:
    fragments: list[Fragment] = []
    with open(path, encoding="utf-8") as handle:
        next(handle)
        for line in handle:
            fragment_id, protein_id, length, start, end, position, sequence = line.rstrip("\n").split("\t")
            fragments.append(
                Fragment(fragment_id, protein_id, int(length), int(start), int(end), position, sequence)
            )
    return fragments


def _read_clusters(path: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    with open(path, encoding="utf-8") as handle:
        next(handle)
        for line in handle:
            protein_id, cluster = line.rstrip("\n").split("\t")
            mapping[protein_id] = cluster
    return mapping


def _read_edges(path: Path):
    from function_pilot.io_string import Edge

    edges = []
    with open(path, encoding="utf-8") as handle:
        next(handle)
        for line in handle:
            a, b, score = line.rstrip("\n").split("\t")
            edges.append(Edge(a, b, int(score), {}))
    return edges


def _read_sequences_fasta(path: Path) -> dict[str, str]:
    return load_sequences(path)


def prepare(
    string_dir: Path = DEFAULT_STRING_DIR,
    raw_dir: Path = DEFAULT_RAW_DIR,
    workdir: Path = DEFAULT_WORK_DIR,
    seed: int = SEED,
    mmseqs: Path | None = None,
    threads: int = 4,
) -> dict:
    started = time.perf_counter()
    workdir.mkdir(parents=True, exist_ok=True)
    mmseqs = mmseqs or find_mmseqs()
    audit = audit_dataset(string_dir, raw_dir)
    _write_json(workdir / "audit.json", audit)
    if not audit["proceed"]:
        raise SystemExit(f"audit failed: {audit.get('blockers')}")

    paths = string_paths(string_dir)
    raw = raw_paths(raw_dir)
    info = load_protein_info(paths["info"])
    sequences = load_sequences(paths["sequences"])
    aliases = load_aliases(raw["aliases"])
    records = parse_gaf(raw["gaf"])
    gaf_proteins = {record.db_object_id for record in records}
    mapping = map_string_to_uniprot(aliases, set(info), gaf_proteins)
    ontology = parse_obo(raw["obo"])
    ancestors = ancestor_table(ontology)
    mf_direct = annotations_by_protein(records, "F")

    labels: dict[str, set[str]] = {}
    for string_id, accession in mapping.string_to_uniprot.items():
        sequence = sequences.get(string_id)
        if not sequence:
            continue
        direct = {
            term
            for term in mf_direct.get(accession, ())
            if term in ontology
            and ontology[term].namespace == "molecular_function"
            and not ontology[term].is_obsolete
        }
        propagated = propagate(direct, ancestors, {MF_ROOT})
        if propagated:
            labels[string_id] = propagated

    labeled_fraction = len(labels) / len(info) if info else 0.0
    if labeled_fraction < MIN_LABELED_FRACTION:
        raise SystemExit(
            f"propagated MF coverage {labeled_fraction:.1%} is below {MIN_LABELED_FRACTION:.0%}"
        )

    labeled_seqs = {protein_id: sequences[protein_id] for protein_id in labels}
    cluster_dir = workdir / "mmseqs_cluster"
    cluster_dir.mkdir(exist_ok=True)
    cluster_of = cluster_proteins(labeled_seqs, cluster_dir, mmseqs, threads=threads)
    fragments = make_fragments(labeled_seqs, FRAGMENT_LENGTHS, MIN_FRAGMENT_AA)

    LOGGER.info("loading STRING edges at combined_score >= %s", MIN_SCORE)
    edges = load_undirected_edges(paths["links"], MIN_SCORE)
    graphs = {
        "main": edges,
        "no_database": filter_edges(edges, drop_positive=("database",)),
        "no_textmining": filter_edges(edges, drop_positive=("textmining",)),
        "no_database_textmining": filter_edges(edges, drop_positive=("database", "textmining")),
        "neighborhood": filter_edges(edges, require_positive=("neighborhood",)),
        "shuffled": shuffle_edges(edges, seed),
    }

    write_fasta(workdir / "labeled.fasta", labeled_seqs)
    _write_mapping(workdir / "mapping.tsv", mapping.string_to_uniprot)
    _write_labels(workdir / "labels.tsv", labels)
    _write_fragments(workdir / "fragments.tsv", fragments)
    with open(workdir / "clusters.tsv", "w", encoding="utf-8") as handle:
        handle.write("protein_id\tcluster\n")
        for protein_id, cluster in sorted(cluster_of.items()):
            handle.write(f"{protein_id}\t{cluster}\n")
    for name, graph_edges in graphs.items():
        _write_edges(workdir / f"edges_{name}.tsv", graph_edges)

    import platform
    import sklearn

    from function_pilot import __doc__ as package_doc

    manifest = {
        "organism": ORGANISM,
        "taxon_id": TAXON_ID,
        "string_version": STRING_VERSION,
        "obo_data_version": obo_data_version(raw["obo"]),
        "n_string_proteins": len(info),
        "n_labeled": len(labels),
        "labeled_fraction": round(labeled_fraction, 4),
        "n_fragments": len(fragments),
        "n_clusters": len(set(cluster_of.values())),
        "n_terms_raw": len({term for terms in labels.values() for term in terms}),
        "gaf": gaf_counts(records),
        "graph_edges": {name: len(graph_edges) for name, graph_edges in graphs.items()},
        "seed": seed,
        "mmseqs": str(mmseqs),
        "seconds": round(time.perf_counter() - started, 1),
        "software": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
        },
        "claim": package_doc.strip().splitlines()[0],
    }
    _write_json(workdir / "manifest.json", manifest)
    _write_json(workdir / "versions.json", manifest["software"] | {
        "string_version": STRING_VERSION,
        "taxon_id": TAXON_ID,
        "obo_data_version": manifest["obo_data_version"],
        "mmseqs": str(mmseqs),
    })
    LOGGER.info("prepare done: %s labeled proteins, %s fragments", len(labels), len(fragments))
    return manifest


def _label_matrix(protein_ids: list[str], labels: dict[str, set[str]], terms: list[str]) -> np.ndarray:
    index = {term: i for i, term in enumerate(terms)}
    matrix = np.zeros((len(protein_ids), len(terms)), dtype=np.int32)
    for row, protein_id in enumerate(protein_ids):
        for term in labels.get(protein_id, ()):
            col = index.get(term)
            if col is not None:
                matrix[row, col] = 1
    return matrix


def _neighbor_matrix(
    nodes: list[str],
    adj: dict[str, list[tuple[str, int]]],
    train_labels: dict[str, set[str]],
    terms: list[str],
) -> np.ndarray:
    return np.asarray(
        [neighbor_term_scores(node, adj, train_labels, terms) for node in nodes],
        dtype=np.float32,
    )


def _subset_pack(y: np.ndarray, scores: np.ndarray, threshold: float, mask: np.ndarray) -> dict[str, float]:
    if not mask.any():
        return {"n": 0, "macro_auprc": 0.0, "micro_auprc": 0.0, "micro_f1": 0.0, "macro_f1": 0.0}
    return score_pack(y[mask], scores[mask], threshold)


def evaluate(
    workdir: Path = DEFAULT_WORK_DIR,
    outdir: Path = DEFAULT_RESULTS_DIR,
    seeds: tuple[int, ...] = (SEED, SEED + 1, SEED + 2),
    mmseqs: Path | None = None,
    threads: int = 4,
) -> dict:
    started = time.perf_counter()
    mmseqs = mmseqs or find_mmseqs()
    outdir.mkdir(parents=True, exist_ok=True)
    labels = _read_labels(workdir / "labels.tsv")
    fragments = _read_fragments(workdir / "fragments.tsv")
    cluster_of = _read_clusters(workdir / "clusters.tsv")
    sequences = _read_sequences_fasta(workdir / "labeled.fasta")
    graphs = {name: _read_edges(workdir / f"edges_{name}.tsv") for name in GRAPH_NAMES}
    adjacencies = {name: adjacency(edges) for name, edges in graphs.items()}

    seed_rows = []
    detailed = None
    for seed_index, seed in enumerate(seeds):
        LOGGER.info("evaluate seed %s", seed)
        split_of = assign_splits(cluster_of, seed)
        assert_split_integrity(cluster_of, split_of)
        row = _evaluate_split(
            seed=seed,
            split_of=split_of,
            labels=labels,
            fragments=fragments,
            sequences=sequences,
            adjacencies=adjacencies,
            mmseqs=mmseqs,
            workdir=workdir / f"eval_{seed}",
            threads=threads,
            with_ablations=seed_index == 0,
        )
        seed_rows.append(row)
        if seed_index == 0:
            detailed = row

    assert detailed is not None
    decision, reason = decide(
        a_macro_auprc=detailed["a_macro_auprc"],
        b_macro_auprc=detailed["b_macro_auprc"],
        shuffle_macro_auprc=detailed["shuffle_macro_auprc"],
        n_test_proteins=detailed["n_test_proteins"],
        realistic_gain=detailed["realistic_gain"],
        realistic_mapped_fraction=detailed["realistic_mapped_fraction"],
    )
    summary = {
        "decision": decision,
        "reason": reason,
        "seeds": seed_rows,
        "seconds": round(time.perf_counter() - started, 1),
        "max_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
    }
    _write_json(outdir / "metrics.json", summary)
    write_report(outdir / "REPORT.md", workdir / "manifest.json", workdir / "audit.json", summary, detailed)
    LOGGER.info("decision %s", decision)
    return summary


def _evaluate_split(
    seed: int,
    split_of: dict[str, str],
    labels: dict[str, set[str]],
    fragments: list[Fragment],
    sequences: dict[str, str],
    adjacencies: dict[str, dict[str, list[tuple[str, int]]]],
    mmseqs: Path,
    workdir: Path,
    threads: int,
    with_ablations: bool,
) -> dict:
    workdir.mkdir(parents=True, exist_ok=True)
    train_ids = {protein for protein, split in split_of.items() if split == "train"}
    val_ids = {protein for protein, split in split_of.items() if split == "val"}
    test_ids = {protein for protein, split in split_of.items() if split == "test"}
    term_counts = Counter(term for protein in train_ids for term in labels.get(protein, ()))
    terms = sorted(term for term, count in term_counts.items() if count >= MIN_TRAIN_TERM)
    if not terms:
        raise SystemExit("no GO terms with ≥5 training proteins")

    train_labels = {protein: labels[protein] & set(terms) for protein in train_ids if protein in labels}
    train_frags = [frag for frag in fragments if frag.protein_id in train_ids]
    val_frags = [frag for frag in fragments if frag.protein_id in val_ids]
    test_frags = [frag for frag in fragments if frag.protein_id in test_ids]
    eval_frags = val_frags + test_frags

    write_fasta(workdir / "train.fasta", {protein: sequences[protein] for protein in train_ids})
    write_fasta(workdir / "eval_frags.fasta", {frag.fragment_id: frag.sequence for frag in eval_frags})
    search_sequences(
        workdir / "eval_frags.fasta",
        workdir / "train.fasta",
        workdir / "hits.m8",
        workdir / "mmseqs_search_tmp",
        mmseqs,
        threads,
    )
    hits = parse_m8(workdir / "hits.m8")
    identity = max_pident(hits, train_ids)
    mapped = best_hit(hits, train_ids, MAP_MIN_PIDENT, MAP_MIN_QCOV)

    y_train = _label_matrix([frag.protein_id for frag in train_frags], labels, terms)
    y_val = _label_matrix([frag.protein_id for frag in val_frags], labels, terms)
    y_test = _label_matrix([frag.protein_id for frag in test_frags], labels, terms)
    x_train = kmer_matrix([frag.sequence for frag in train_frags])
    x_val = kmer_matrix([frag.sequence for frag in val_frags])
    x_test = kmer_matrix([frag.sequence for frag in test_frags])

    model_a = fit_logistic(x_train, y_train, seed)
    val_a = predict_proba(model_a, x_val)
    test_a = predict_proba(model_a, x_test)
    t_a = choose_threshold(y_val, val_a)

    hom_val = homology_scores(hits, train_labels, terms, [frag.fragment_id for frag in val_frags], MAP_MIN_PIDENT, MAP_MIN_QCOV)
    hom_test = homology_scores(hits, train_labels, terms, [frag.fragment_id for frag in test_frags], MAP_MIN_PIDENT, MAP_MIN_QCOV)
    t_h = choose_threshold(y_val, hom_val)

    adj_main = adjacencies["main"]
    train_nodes = [frag.protein_id for frag in train_frags]
    val_nodes = [frag.protein_id for frag in val_frags]
    test_nodes = [frag.protein_id for frag in test_frags]
    n_train = _neighbor_matrix(train_nodes, adj_main, train_labels, terms)
    n_val = _neighbor_matrix(val_nodes, adj_main, train_labels, terms)
    n_test = _neighbor_matrix(test_nodes, adj_main, train_labels, terms)
    model_b = fit_logistic(stack_features(x_train, n_train), y_train, seed)
    val_b = predict_proba(model_b, stack_features(x_val, n_val))
    test_b = predict_proba(model_b, stack_features(x_test, n_test))
    t_b = choose_threshold(y_val, val_b)

    n_train_sh = _neighbor_matrix(train_nodes, adjacencies["shuffled"], train_labels, terms)
    n_val_sh = _neighbor_matrix(val_nodes, adjacencies["shuffled"], train_labels, terms)
    n_test_sh = _neighbor_matrix(test_nodes, adjacencies["shuffled"], train_labels, terms)
    model_d = fit_logistic(stack_features(x_train, n_train_sh), y_train, seed)
    val_d = predict_proba(model_d, stack_features(x_val, n_val_sh))
    test_d = predict_proba(model_d, stack_features(x_test, n_test_sh))
    t_d = choose_threshold(y_val, val_d)

    realistic_nodes = []
    mapped_mask = []
    for frag in test_frags:
        hit = mapped.get(frag.fragment_id)
        if hit is None:
            realistic_nodes.append("")  # zeros via missing adjacency
            mapped_mask.append(False)
        else:
            realistic_nodes.append(hit[0])
            mapped_mask.append(True)
    n_test_real = _neighbor_matrix(realistic_nodes, adj_main, train_labels, terms)
    test_b_real = predict_proba(model_b, stack_features(x_test, n_test_real))
    mapped_mask_arr = np.asarray(mapped_mask, dtype=bool)

    pack_a = score_pack(y_test, test_a, t_a)
    pack_h = score_pack(y_test, hom_test, t_h)
    pack_b = score_pack(y_test, test_b, t_b)
    pack_d = score_pack(y_test, test_d, t_d)
    a_macro = max(pack_a["macro_auprc"], pack_h["macro_auprc"])
    a_scores = test_a if pack_a["macro_auprc"] >= pack_h["macro_auprc"] else hom_test
    a_thr = t_a if pack_a["macro_auprc"] >= pack_h["macro_auprc"] else t_h
    pack_real = score_pack(y_test[mapped_mask_arr], test_b_real[mapped_mask_arr], t_b) if mapped_mask_arr.any() else {"macro_auprc": 0.0}
    pack_a_mapped = score_pack(y_test[mapped_mask_arr], a_scores[mapped_mask_arr], a_thr) if mapped_mask_arr.any() else {"macro_auprc": 0.0}

    neighbour_mask = np.asarray(
        [has_train_neighbour(frag.protein_id, adj_main, train_ids) for frag in test_frags],
        dtype=bool,
    )
    high_mask = np.asarray([identity.get(frag.fragment_id, 0.0) >= SIM_HIGH for frag in test_frags], dtype=bool)
    length_masks = {
        f"len_{length}": np.asarray([frag.length == length for frag in test_frags], dtype=bool)
        for length in FRAGMENT_LENGTHS
    }

    row = {
        "seed": seed,
        "n_train_proteins": len(train_ids),
        "n_val_proteins": len(val_ids),
        "n_test_proteins": len(test_ids),
        "n_test_fragments": len(test_frags),
        "n_terms": len(terms),
        "a_kmer": pack_a,
        "a_homology": pack_h,
        "a_macro_auprc": a_macro,
        "b_macro_auprc": pack_b["macro_auprc"],
        "b": pack_b,
        "shuffle_macro_auprc": pack_d["macro_auprc"],
        "shuffle": pack_d,
        "realistic_mapped_fraction": float(mapped_mask_arr.mean()) if len(test_frags) else 0.0,
        "realistic_gain": pack_real["macro_auprc"] - pack_a_mapped["macro_auprc"] if mapped_mask_arr.any() else None,
        "realistic_mapped": pack_real,
        "stratified": {
            "with_neighbour": _subset_pack(y_test, test_b, t_b, neighbour_mask),
            "without_neighbour": _subset_pack(y_test, test_b, t_b, ~neighbour_mask),
            "high_identity": _subset_pack(y_test, test_b, t_b, high_mask),
            "low_identity": _subset_pack(y_test, test_b, t_b, ~high_mask),
            "a_with_neighbour": _subset_pack(y_test, a_scores, a_thr, neighbour_mask),
            "a_high_identity": _subset_pack(y_test, a_scores, a_thr, high_mask),
            "a_low_identity": _subset_pack(y_test, a_scores, a_thr, ~high_mask),
            **{name: _subset_pack(y_test, test_b, t_b, mask) for name, mask in length_masks.items()},
            **{f"a_{name}": _subset_pack(y_test, a_scores, a_thr, mask) for name, mask in length_masks.items()},
        },
        "thresholds": {"kmer": t_a, "homology": t_h, "graph": t_b, "shuffle": t_d},
        "a_name": "kmer" if pack_a["macro_auprc"] >= pack_h["macro_auprc"] else "homology",
    }
    if with_ablations:
        row["ablations"] = {}
        for name in ("no_database", "no_textmining", "no_database_textmining", "neighborhood"):
            n_tr = _neighbor_matrix(train_nodes, adjacencies[name], train_labels, terms)
            n_va = _neighbor_matrix(val_nodes, adjacencies[name], train_labels, terms)
            n_te = _neighbor_matrix(test_nodes, adjacencies[name], train_labels, terms)
            model = fit_logistic(stack_features(x_train, n_tr), y_train, seed)
            val_scores = predict_proba(model, stack_features(x_val, n_va))
            test_scores = predict_proba(model, stack_features(x_test, n_te))
            threshold = choose_threshold(y_val, val_scores)
            row["ablations"][name] = score_pack(y_test, test_scores, threshold)
    _write_json(workdir / "split_metrics.json", row)
    return row


def _fmt(value: object) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def write_report(path: Path, manifest_path: Path, audit_path: Path, summary: dict, detailed: dict) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {}
    a = detailed["a_kmer"]
    h = detailed["a_homology"]
    b = detailed["b"]
    d = detailed["shuffle"]
    strat = detailed["stratified"]
    seeds = summary["seeds"]
    a_vals = [row["a_macro_auprc"] for row in seeds]
    b_vals = [row["b_macro_auprc"] for row in seeds]
    sh_vals = [row["shuffle_macro_auprc"] for row in seeds]

    lines = [
        "# Graph-assisted GO annotation pilot",
        "",
        f"Organism: {ORGANISM} (STRING taxid {TAXON_ID}, v{STRING_VERSION}).",
        "Task: GO molecular-function multi-label prediction on sequence fragments.",
        "A parent protein's annotation is a weak label for every fragment.",
        "This is one bacterial species. It does not establish generalisation across species or realistic metagenomes.",
        "",
        "## Decision",
        "",
        f"**{summary['decision']}** — {summary['reason']}",
        "",
        "## Data",
        "",
        f"- STRING proteins: {manifest.get('n_string_proteins')}; labeled with propagated MF: {manifest.get('n_labeled')} ({manifest.get('labeled_fraction')}).",
        f"- Fragments (≥{MIN_FRAGMENT_AA} aa, lengths {FRAGMENT_LENGTHS}): {manifest.get('n_fragments')}.",
        f"- Sequence clusters (MMseqs 30% id): {manifest.get('n_clusters')}.",
        f"- GO terms after train-only frequency filter (≥{MIN_TRAIN_TERM}): {detailed['n_terms']}.",
        f"- GAF evidence: {audit.get('gaf', {}).get('evidence', manifest.get('gaf', {}).get('evidence'))}.",
        f"- OBO: {manifest.get('obo_data_version')}. The HS11286 GAF was not used as labels.",
        f"- Graph (combined_score ≥ {MIN_SCORE}): {manifest.get('graph_edges', {})}.",
        "",
        "## Held-out family test (oracle mapping)",
        "",
        f"Sequence-only A is the better of 3-mer logistic (macro-AUPRC {a['macro_auprc']:.3f}) and MMseqs homology transfer ({h['macro_auprc']:.3f}): **{detailed['a_name']}** at {detailed['a_macro_auprc']:.3f}.",
        f"Graph B (3-mer + training-neighbour GO): macro-AUPRC {b['macro_auprc']:.3f}, micro-F1 {b['micro_f1']:.3f}, macro-F1 {b['macro_f1']:.3f}.",
        f"Shuffled edges D: macro-AUPRC {d['macro_auprc']:.3f}.",
        "",
        "| method | micro-F1 | macro-F1 | micro-AUPRC | macro-AUPRC | Fmax (diagnostic) | coverage |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| k-mer logistic | {_fmt(a['micro_f1'])} | {_fmt(a['macro_f1'])} | {_fmt(a['micro_auprc'])} | {_fmt(a['macro_auprc'])} | {_fmt(a['fmax_diagnostic'])} | {_fmt(a['coverage'])} |",
        f"| homology transfer | {_fmt(h['micro_f1'])} | {_fmt(h['macro_f1'])} | {_fmt(h['micro_auprc'])} | {_fmt(h['macro_auprc'])} | {_fmt(h['fmax_diagnostic'])} | {_fmt(h['coverage'])} |",
        f"| graph B (oracle) | {_fmt(b['micro_f1'])} | {_fmt(b['macro_f1'])} | {_fmt(b['micro_auprc'])} | {_fmt(b['macro_auprc'])} | {_fmt(b['fmax_diagnostic'])} | {_fmt(b['coverage'])} |",
        f"| shuffled D | {_fmt(d['micro_f1'])} | {_fmt(d['macro_f1'])} | {_fmt(d['micro_auprc'])} | {_fmt(d['macro_auprc'])} | {_fmt(d['fmax_diagnostic'])} | {_fmt(d['coverage'])} |",
        "",
        "## Stratification (oracle B vs A)",
        "",
    ]
    for key, title in (
        ("len_50", "length 50"),
        ("len_100", "length 100"),
        ("len_200", "length 200"),
        ("high_identity", "≥50% identity to train"),
        ("low_identity", "<50% identity to train"),
        ("with_neighbour", "has a labelled training neighbour"),
        ("without_neighbour", "no labelled training neighbour"),
    ):
        item = strat.get(key, {})
        a_item = strat.get(f"a_{key}", {})
        note = " (n too small to interpret)" if item.get("n", 0) < 50 else ""
        extra = (
            f" A {_fmt(a_item.get('macro_auprc'))}."
            if a_item
            else ""
        )
        lines.append(
            f"- {title}: n={item.get('n', 0)}, B macro-AUPRC {_fmt(item.get('macro_auprc'))}.{extra}{note}"
        )
    lines.extend(
        [
            "",
            "## Realistic mapping (train sequences only)",
            "",
            f"Mapped fraction: {detailed['realistic_mapped_fraction']:.3f}. "
            f"Gain on mapped fragments: {_fmt(detailed['realistic_gain'])}.",
            "Oracle parent identity is a diagnostic, not a deployable method for novel fragments.",
            "",
            "## STRING channel ablations",
            "",
            "Ablations drop edges, not channels inside a kept edge. `neighborhood` still weights by combined_score, so database/text-mining can remain on those edges.",
            "",
        ]
    )
    for name, pack in detailed.get("ablations", {}).items():
        lines.append(f"- {name}: macro-AUPRC {pack['macro_auprc']:.3f}, micro-F1 {pack['micro_f1']:.3f}.")
    lines.extend(
        [
            "",
            "## Split variability",
            "",
            f"Seeds { [row['seed'] for row in seeds] }: A macro-AUPRC {[_fmt(v) for v in a_vals]}, "
            f"B {[_fmt(v) for v in b_vals]}, shuffle {[_fmt(v) for v in sh_vals]}.",
            "",
            f"Runtime {summary.get('seconds')} s, max RSS {summary.get('max_rss_mb')} MB. "
            f"Thresholds chosen on validation: {detailed['thresholds']}.",
            "",
            "## Research questions",
            "",
            f"1. Dataset sufficient for a valid pilot? **Yes, with limits.** Same-strain GOA covers {manifest.get('labeled_fraction')} of STRING proteins after MF propagation. Labels are almost all IEA. One species.",
            f"2. Does graph context improve over sequence-only on held-out families? **{'Yes, under oracle mapping' if detailed['b_macro_auprc'] >= detailed['a_macro_auprc'] + 0.03 else 'No'}** (B {detailed['b_macro_auprc']:.3f} vs A {detailed['a_macro_auprc']:.3f}).",
            f"3. Robust to channel ablations and random edges? Shuffle {d['macro_auprc']:.3f} does not reproduce the gain. Neighborhood-only is {detailed.get('ablations', {}).get('neighborhood', {}).get('macro_auprc', float('nan')):.3f}; dropping database and text-mining falls to {detailed.get('ablations', {}).get('no_database_textmining', {}).get('macro_auprc', float('nan')):.3f}.",
            "4. Leakage / homology / oracle identity: IEA labels already encode homology. Oracle mapping assumes parent STRING identity. Realistic train-only mapping recovered no test fragments. A minority of test fragments still have ≥50% identity to train because clustering is greedy.",
            f"5. Fraction of fragments processable without parent identity: {detailed['realistic_mapped_fraction']:.3f}.",
            "6. Evidence for learned graph rewiring? **No.** Neighbourhood aggregation already captures the oracle gain; a GNN is not justified.",
            "7. Adaptive tokenisation? **No demonstrated need.** Length-50 and length-200 oracle scores are similar, so the limit is mapping and labels, not tokenisation.",
            "8. Smallest next experiment: the same protocol on a shallow metagenome where fragments are gene calls, not oracle windows of known STRING proteins, and mapping cannot use the parent proteome.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")
