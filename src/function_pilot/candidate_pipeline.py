"""Retrieve candidates, build sparse W, recover associations, optionally predict GO."""

from __future__ import annotations

import json
import logging
import resource
import time
from collections import Counter
from pathlib import Path

import numpy as np

from function_pilot.association import (
    association_gate,
    distinct_parent_positives,
    pair_scores,
    pair_top_hit_scores,
    ranking_metrics,
    sample_negatives,
    sequence_jaccard_scores,
)
from function_pilot.candidates import (
    CandidateSet,
    candidate_summary,
    exclude_targets,
    parse_search_hits,
    read_candidates,
    select_candidates,
    write_candidates,
)
from function_pilot.config import (
    CANDIDATE_K,
    CANDIDATE_MAX_EVALUE,
    CANDIDATE_MIN_QCOV,
    CANDIDATE_SENSITIVITY,
    CANDIDATE_TEMPERATURE,
    DEFAULT_CANDIDATE_DIR,
    DEFAULT_CANDIDATE_RESULTS,
    DEFAULT_WORK_DIR,
    FRAGMENT_LENGTHS,
    MIN_SCORE,
    MIN_TRAIN_TERM,
    MIN_W,
    SEED,
)
from function_pilot.decide import MIN_AUPRC_GAIN, decide_candidates
from function_pilot.features import mixed_neighbor_scores
from function_pilot.fragment_graph import (
    build_weighted_edges,
    degree_bias,
    graph_stats,
    overlap_pairs,
    string_score_map,
)
from function_pilot.graph import adjacency, degree_sequence
from function_pilot.metrics import choose_threshold, score_pack
from function_pilot.models import fit_logistic, kmer_matrix, predict_proba, stack_features
from function_pilot.pipeline import (
    _label_matrix,
    _read_clusters,
    _read_edges,
    _read_fragments,
    _read_labels,
    _read_sequences_fasta,
    _write_json,
)
from function_pilot.splits import assign_splits, assert_split_integrity, find_mmseqs, search_sequences, write_fasta

LOGGER = logging.getLogger(__name__)


def _write_weights(path: Path, weights: dict[tuple[str, str], float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("fragment1\tfragment2\tweight\n")
        for (left, right), weight in weights.items():
            handle.write(f"{left}\t{right}\t{weight:.6f}\n")


def _read_weights(path: Path) -> dict[tuple[str, str], float]:
    weights: dict[tuple[str, str], float] = {}
    with open(path, encoding="utf-8") as handle:
        next(handle)
        for line in handle:
            left, right, weight = line.rstrip("\n").split("\t")
            weights[(left, right)] = float(weight)
    return weights


def _choice_pairs(choice) -> tuple[tuple[str, float], ...]:
    return tuple((hit.target, weight) for hit, weight in zip(choice.hits, choice.weights))


def run_retrieve(
    derived: Path = DEFAULT_WORK_DIR,
    outdir: Path = DEFAULT_CANDIDATE_DIR,
    mmseqs: Path | None = None,
    threads: int = 8,
    seed: int = SEED,
) -> dict:
    started = time.perf_counter()
    mmseqs = mmseqs or find_mmseqs()
    outdir.mkdir(parents=True, exist_ok=True)
    fragments = _read_fragments(derived / "fragments.tsv")
    sequences = _read_sequences_fasta(derived / "labeled.fasta")
    cluster_of = _read_clusters(derived / "clusters.tsv")
    split_of = assign_splits(cluster_of, seed)
    assert_split_integrity(cluster_of, split_of)
    train_ids = {protein for protein, split in split_of.items() if split == "train"}
    eval_frags = [frag for frag in fragments if split_of[frag.protein_id] != "train"]
    queries = [frag.fragment_id for frag in fragments]

    write_fasta(outdir / "fragments.fasta", {frag.fragment_id: frag.sequence for frag in fragments})
    write_fasta(outdir / "eval_fragments.fasta", {frag.fragment_id: frag.sequence for frag in eval_frags})
    write_fasta(outdir / "train_proteins.fasta", {protein: sequences[protein] for protein in train_ids})

    LOGGER.info("covered search: %s fragments vs %s proteins", len(fragments), len(sequences))
    search_sequences(
        outdir / "fragments.fasta",
        derived / "labeled.fasta",
        outdir / "hits_covered.m8",
        outdir / "mmseqs_covered_tmp",
        mmseqs,
        threads=threads,
        max_seqs=CANDIDATE_K,
        sensitivity=CANDIDATE_SENSITIVITY,
    )
    covered = select_candidates(
        parse_search_hits(outdir / "hits_covered.m8"),
        queries,
        top_k=CANDIDATE_K,
        max_evalue=CANDIDATE_MAX_EVALUE,
        min_qcov=CANDIDATE_MIN_QCOV,
        temperature=CANDIDATE_TEMPERATURE,
    )
    write_candidates(outdir / "candidates_covered.tsv", covered)

    LOGGER.info("unseen search: %s fragments vs %s train proteins", len(fragments), len(train_ids))
    search_sequences(
        outdir / "fragments.fasta",
        outdir / "train_proteins.fasta",
        outdir / "hits_unseen.m8",
        outdir / "mmseqs_unseen_tmp",
        mmseqs,
        threads=threads,
        max_seqs=CANDIDATE_K,
        sensitivity=CANDIDATE_SENSITIVITY,
    )
    unseen = select_candidates(
        parse_search_hits(outdir / "hits_unseen.m8"),
        queries,
        top_k=CANDIDATE_K,
        max_evalue=CANDIDATE_MAX_EVALUE,
        min_qcov=CANDIDATE_MIN_QCOV,
        temperature=CANDIDATE_TEMPERATURE,
        allowed_targets=train_ids,
    )
    forbidden = {frag.fragment_id: {frag.protein_id} for frag in fragments}
    unseen = exclude_targets(unseen, forbidden, CANDIDATE_TEMPERATURE)
    for frag in fragments:
        unseen.setdefault(frag.fragment_id, CandidateSet(frag.fragment_id, (), ()))
    write_candidates(outdir / "candidates_unseen.tsv", unseen)

    test_frags = [frag for frag in fragments if split_of[frag.protein_id] == "test"]
    by_length = {
        str(length): [frag for frag in test_frags if frag.length == length] for length in FRAGMENT_LENGTHS
    }
    identity_bins: dict[str, list] = {"<30": [], "30-50": [], "50-70": [], ">=70": [], "empty": []}
    for frag in test_frags:
        choice = unseen[frag.fragment_id]
        if choice.empty:
            identity_bins["empty"].append(frag)
            continue
        pident = choice.hits[0].pident
        if pident < 30:
            identity_bins["<30"].append(frag)
        elif pident < 50:
            identity_bins["30-50"].append(frag)
        elif pident < 70:
            identity_bins["50-70"].append(frag)
        else:
            identity_bins[">=70"].append(frag)
    summary = {
        "seed": seed,
        "k": CANDIDATE_K,
        "temperature": CANDIDATE_TEMPERATURE,
        "max_evalue": CANDIDATE_MAX_EVALUE,
        "min_qcov": CANDIDATE_MIN_QCOV,
        "sensitivity": CANDIDATE_SENSITIVITY,
        "n_train": len(train_ids),
        "n_test_fragments": len(test_frags),
        "covered": candidate_summary(covered, test_frags),
        "unseen": candidate_summary(unseen, test_frags),
        "covered_by_length": {length: candidate_summary(covered, group) for length, group in by_length.items()},
        "unseen_by_length": {length: candidate_summary(unseen, group) for length, group in by_length.items()},
        "unseen_by_nearest_train_pident": {
            name: candidate_summary(unseen, group) for name, group in identity_bins.items()
        },
        "seconds": round(time.perf_counter() - started, 1),
        "note": (
            "Covered parent recall is catalog retrieval, not oracle IDs. "
            "Unseen parent recall is 0 if the parent was excluded from the candidate database."
        ),
    }
    _write_json(outdir / "retrieve.json", summary)
    LOGGER.info("retrieve done in %ss", summary["seconds"])
    return summary


def run_graph(
    derived: Path = DEFAULT_WORK_DIR,
    canddir: Path = DEFAULT_CANDIDATE_DIR,
    seed: int = SEED,
) -> dict:
    started = time.perf_counter()
    fragments = _read_fragments(derived / "fragments.tsv")
    cluster_of = _read_clusters(derived / "clusters.tsv")
    split_of = assign_splits(cluster_of, seed)
    test_ids = {frag.fragment_id for frag in fragments if split_of[frag.protein_id] == "test"}
    main_edges = _read_edges(derived / "edges_main.tsv")
    shuffled_edges = _read_edges(derived / "edges_shuffled.tsv")
    abl_edges = _read_edges(derived / "edges_no_database_textmining.tsv")
    degrees = degree_sequence(main_edges)
    report: dict = {"seed": seed, "settings": {}}
    for setting in ("covered", "unseen"):
        raw = read_candidates(canddir / f"candidates_{setting}.tsv")
        candidates = {fragment_id: choice for fragment_id, choice in raw.items() if fragment_id in test_ids}
        informative = [fragment_id for fragment_id, choice in candidates.items() if not choice.empty]
        LOGGER.info("%s: building W for %s test fragments with candidates", setting, len(informative))
        weights = build_weighted_edges(candidates, main_edges, min_w=MIN_W)
        shuffled = build_weighted_edges(candidates, shuffled_edges, min_w=MIN_W)
        ablated = build_weighted_edges(candidates, abl_edges, min_w=MIN_W)
        overlap = overlap_pairs(candidates)
        bias = degree_bias(weights, candidates, degrees)
        _write_weights(canddir / f"W_{setting}.tsv", weights)
        _write_weights(canddir / f"W_{setting}_shuffled.tsv", shuffled)
        _write_weights(canddir / f"W_{setting}_nodbtm.tsv", ablated)
        (canddir / f"overlap_{setting}.txt").write_text(
            "fragment1\tfragment2\n" + "".join(f"{a}\t{b}\n" for a, b in sorted(overlap)),
            encoding="utf-8",
        )
        normalized_stats = None
        if abs(bias["pearson"]) >= 0.5:
            normalized = build_weighted_edges(
                candidates, main_edges, min_w=0.0, degree_normalize=True, degrees=degrees
            )
            _write_weights(canddir / f"W_{setting}_degnorm.tsv", normalized)
            normalized_stats = graph_stats(normalized, list(test_ids))
        report["settings"][setting] = {
            "informative_fraction": len(informative) / len(test_ids) if test_ids else 0.0,
            "n_overlap_pairs": len(overlap),
            "n_string_pairs": len(weights),
            "overlap_and_string": len(overlap & set(weights)),
            "main": graph_stats(weights, list(test_ids)),
            "shuffled": graph_stats(shuffled, list(test_ids)),
            "nodbtm": graph_stats(ablated, list(test_ids)),
            "degree_bias": bias,
            "degnorm": normalized_stats,
        }
    report["seconds"] = round(time.perf_counter() - started, 1)
    report["rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    _write_json(canddir / "graph.json", report)
    LOGGER.info("graph done in %ss", report["seconds"])
    return report


def _recover_setting(
    setting: str,
    test_frags,
    candidates,
    weights,
    shuffled,
    main_edges,
    seed: int,
) -> dict:
    positives = distinct_parent_positives(test_frags, main_edges)
    negatives = sample_negatives(test_frags, set(positives), max(len(positives), 1), seed)
    pairs = positives + negatives
    y = [1] * len(positives) + [0] * len(negatives)
    sequences = {frag.fragment_id: frag.sequence for frag in test_frags}
    scores = string_score_map(main_edges)
    metrics = {
        "n_positives": len(positives),
        "n_negatives": len(negatives),
        "weighted": ranking_metrics(y, pair_scores(pairs, weights)),
        "shuffled": ranking_metrics(y, pair_scores(pairs, shuffled)),
        "tophit": ranking_metrics(y, pair_top_hit_scores(pairs, candidates, scores)),
        "jaccard": ranking_metrics(y, sequence_jaccard_scores(pairs, sequences)),
    }
    LOGGER.info("%s association W AUPRC %s", setting, metrics["weighted"]["auprc"])
    return metrics


def run_recover(
    derived: Path = DEFAULT_WORK_DIR,
    canddir: Path = DEFAULT_CANDIDATE_DIR,
    outdir: Path = DEFAULT_CANDIDATE_RESULTS,
    seed: int = SEED,
) -> dict:
    fragments = _read_fragments(derived / "fragments.tsv")
    cluster_of = _read_clusters(derived / "clusters.tsv")
    split_of = assign_splits(cluster_of, seed)
    test_frags = [frag for frag in fragments if split_of[frag.protein_id] == "test"]
    main_edges = _read_edges(derived / "edges_main.tsv")
    retrieve = json.loads((canddir / "retrieve.json").read_text(encoding="utf-8"))
    report: dict = {"seed": seed, "settings": {}}
    for setting in ("covered", "unseen"):
        candidates = read_candidates(canddir / f"candidates_{setting}.tsv")
        weights = _read_weights(canddir / f"W_{setting}.tsv")
        shuffled = _read_weights(canddir / f"W_{setting}_shuffled.tsv")
        report["settings"][setting] = _recover_setting(
            setting, test_frags, candidates, weights, shuffled, main_edges, seed
        )
    unseen = report["settings"]["unseen"]
    passed, reason = association_gate(
        unseen["weighted"]["auprc"],
        unseen["shuffled"]["auprc"],
        unseen["tophit"]["auprc"],
        unseen["jaccard"]["auprc"],
        unseen["n_positives"],
    )
    report["gate_passed"] = passed
    report["gate_reason"] = reason
    report["retrieve"] = retrieve
    outdir.mkdir(parents=True, exist_ok=True)
    _write_json(outdir / "recover.json", report)
    _write_json(canddir / "recover.json", report)
    LOGGER.info("gate %s: %s", passed, reason)
    return report


def run_predict(
    derived: Path = DEFAULT_WORK_DIR,
    canddir: Path = DEFAULT_CANDIDATE_DIR,
    outdir: Path = DEFAULT_CANDIDATE_RESULTS,
    seed: int = SEED,
) -> dict:
    recover = json.loads((canddir / "recover.json").read_text(encoding="utf-8"))
    outdir.mkdir(parents=True, exist_ok=True)
    if not recover["gate_passed"]:
        decision, reason = decide_candidates(
            False,
            recover["gate_reason"],
            recover["retrieve"]["unseen"]["recall"]["r@20"],
            recover["retrieve"]["unseen"]["empty_fraction"],
            None,
            None,
        )
        summary = {"decision": decision, "reason": reason, "gate_passed": False, "go": None}
        _write_json(outdir / "predict.json", summary)
        return summary

    fragments = _read_fragments(derived / "fragments.tsv")
    sequences = _read_sequences_fasta(derived / "labeled.fasta")
    labels = _read_labels(derived / "labels.tsv")
    cluster_of = _read_clusters(derived / "clusters.tsv")
    split_of = assign_splits(cluster_of, seed)
    train_ids = {protein for protein, split in split_of.items() if split == "train"}
    val_ids = {protein for protein, split in split_of.items() if split == "val"}
    test_ids = {protein for protein, split in split_of.items() if split == "test"}
    terms = sorted(
        term
        for term, count in Counter(
            term for protein in train_ids for term in labels.get(protein, ())
        ).items()
        if count >= MIN_TRAIN_TERM
    )
    train_labels = {protein: labels[protein] & set(terms) for protein in train_ids if protein in labels}
    train_frags = [frag for frag in fragments if frag.protein_id in train_ids]
    val_frags = [frag for frag in fragments if frag.protein_id in val_ids]
    test_frags = [frag for frag in fragments if frag.protein_id in test_ids]
    candidates = read_candidates(canddir / "candidates_unseen.tsv")
    adj_main = adjacency(_read_edges(derived / "edges_main.tsv"))
    adj_shuf = adjacency(_read_edges(derived / "edges_shuffled.tsv"))
    adj_abl = adjacency(_read_edges(derived / "edges_no_database_textmining.tsv"))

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
    pack_a = score_pack(y_test, test_a, t_a)

    def graph_pack(adj):
        n_train = np.asarray(
            mixed_neighbor_scores(
                [_choice_pairs(candidates[frag.fragment_id]) for frag in train_frags],
                adj,
                train_labels,
                terms,
            ),
            dtype=np.float32,
        )
        n_val = np.asarray(
            mixed_neighbor_scores(
                [_choice_pairs(candidates[frag.fragment_id]) for frag in val_frags],
                adj,
                train_labels,
                terms,
            ),
            dtype=np.float32,
        )
        n_test = np.asarray(
            mixed_neighbor_scores(
                [_choice_pairs(candidates[frag.fragment_id]) for frag in test_frags],
                adj,
                train_labels,
                terms,
            ),
            dtype=np.float32,
        )
        model = fit_logistic(stack_features(x_train, n_train), y_train, seed)
        val_scores = predict_proba(model, stack_features(x_val, n_val))
        test_scores = predict_proba(model, stack_features(x_test, n_test))
        threshold = choose_threshold(y_val, val_scores)
        return score_pack(y_test, test_scores, threshold)

    def tophit_pairs(frags):
        rows = []
        for frag in frags:
            top = candidates[frag.fragment_id].top_target
            rows.append(((top, 1.0),) if top else ())
        return rows

    n_train_b = np.asarray(mixed_neighbor_scores(tophit_pairs(train_frags), adj_main, train_labels, terms), dtype=np.float32)
    n_val_b = np.asarray(mixed_neighbor_scores(tophit_pairs(val_frags), adj_main, train_labels, terms), dtype=np.float32)
    n_test_b = np.asarray(mixed_neighbor_scores(tophit_pairs(test_frags), adj_main, train_labels, terms), dtype=np.float32)
    model_b = fit_logistic(stack_features(x_train, n_train_b), y_train, seed)
    t_b = choose_threshold(y_val, predict_proba(model_b, stack_features(x_val, n_val_b)))
    pack_b = score_pack(y_test, predict_proba(model_b, stack_features(x_test, n_test_b)), t_b)

    pack_c = graph_pack(adj_main)
    pack_d = graph_pack(adj_shuf)
    pack_e = graph_pack(adj_abl)
    go_gain = pack_c["macro_auprc"] - pack_a["macro_auprc"]
    shuffle_gain = pack_d["macro_auprc"] - pack_a["macro_auprc"]
    decision, reason = decide_candidates(
        True,
        recover["gate_reason"],
        recover["retrieve"]["unseen"]["recall"]["r@20"],
        recover["retrieve"]["unseen"]["empty_fraction"],
        go_gain,
        shuffle_gain,
    )
    summary = {
        "decision": decision,
        "reason": reason,
        "gate_passed": True,
        "go": {"A": pack_a, "B_tophit": pack_b, "C_weighted": pack_c, "D_shuffled": pack_d, "E_nodbtm": pack_e},
        "go_gain": go_gain,
        "shuffle_go_gain": shuffle_gain,
        "n_terms": len(terms),
        "n_test_fragments": len(test_frags),
    }
    _write_json(outdir / "predict.json", summary)
    return summary


def write_candidate_report(
    outdir: Path,
    retrieve: dict,
    graph: dict,
    recover: dict,
    predict: dict,
) -> None:
    unseen_r = retrieve["unseen"]
    covered_r = retrieve["covered"]
    unseen_g = graph["settings"]["unseen"]
    unseen_a = recover["settings"]["unseen"]
    covered_a = recover["settings"]["covered"]
    go = predict.get("go")
    lines = [
        "# Candidate-weighted fragment graph",
        "",
        "STRING v12.5 taxid 272620 (MGH 78578): 4,776 proteins, 108,286 undirected associations at combined_score ≥ 400.",
        "GO: QuickGO GAF, almost all IEA; 3,292 proteins with propagated MF (68.9%). Ontology go-basic.obo 2026-07-26.",
        "Splits: MMseqs 30% protein clusters, 70/10/20; 27,510 fragments (50/100/200 aa). All fragments of a protein stay together.",
        "Parent protein IDs were not used to retrieve candidates or to build W.",
        "Recovering STRING pairs with a STRING-derived W is a consistency diagnostic, not independent biology.",
        "",
        f"**{predict['decision']}** — {predict['reason']}",
        "",
        "## Candidates",
        "",
        f"- Covered (all catalog sequences): empty {covered_r['empty_fraction']:.3f}, mean |C| {covered_r['mean_set_size']:.2f}, "
        f"parent recall@1 {covered_r['recall']['r@1']:.3f}, recall@20 {covered_r['recall']['r@20']:.3f}. This is catalog retrieval.",
        f"- Unseen (train sequences only): empty {unseen_r['empty_fraction']:.3f}, mean |C| {unseen_r['mean_set_size']:.2f}, "
        f"parent recall@20 {unseen_r['recall']['r@20']:.3f} (parent is absent from the DB), mean top-1 weight {unseen_r['mean_top1_weight']:.3f}.",
        f"- Length strata (unseen empty): "
        + ", ".join(
            f"{length} empty={retrieve['unseen_by_length'][length]['empty_fraction']:.2f}"
            for length in ("50", "100", "200")
            if length in retrieve.get("unseen_by_length", {})
        ),
        f"- Nearest-train pident bins (unseen n): "
        + ", ".join(
            f"{name}={retrieve['unseen_by_nearest_train_pident'][name]['n_fragments']}"
            for name in ("<30", "30-50", "50-70", ">=70", "empty")
            if name in retrieve.get("unseen_by_nearest_train_pident", {})
        ),
        "",
        "## Fragment graph (test fragments)",
        "",
        f"- Unseen W edges {unseen_g['n_string_pairs']}, overlap pairs {unseen_g['n_overlap_pairs']}, "
        f"both {unseen_g['overlap_and_string']}. Isolated fraction {unseen_g['main']['isolated_fraction']:.3f}.",
        f"- Informative-candidate fraction {unseen_g['informative_fraction']:.3f}. Degree-bias Pearson {unseen_g['degree_bias']['pearson']:.3f}.",
        "",
        "## Association recovery (distinct parents only)",
        "",
        "| setting | W AUPRC | W AUROC | W P@100 | shuffled | top-hit | 3-mer Jaccard | n_pos |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| covered | {covered_a['weighted']['auprc']:.3f} | {covered_a['weighted']['auroc']:.3f} | {covered_a['weighted']['p@100']:.3f} | {covered_a['shuffled']['auprc']:.3f} | {covered_a['tophit']['auprc']:.3f} | {covered_a['jaccard']['auprc']:.3f} | {covered_a['n_positives']} |",
        f"| unseen | {unseen_a['weighted']['auprc']:.3f} | {unseen_a['weighted']['auroc']:.3f} | {unseen_a['weighted']['p@100']:.3f} | {unseen_a['shuffled']['auprc']:.3f} | {unseen_a['tophit']['auprc']:.3f} | {unseen_a['jaccard']['auprc']:.3f} | {unseen_a['n_positives']} |",
        "",
        f"Gate: **{recover['gate_passed']}** — {recover['gate_reason']}",
        "",
        "Covered recovery is catalog-hit, not generalisation: retrieving the parent makes W ≈ S(parent_i, parent_j).",
        "Unseen P@100 can be high while AUPRC stays near chance when most positives have empty C and therefore W=0.",
        "",
        "## Function prediction",
        "",
    ]
    if go is None:
        lines.append("Skipped: association gate failed.")
    else:
        lines.extend(
            [
                "| method | macro-AUPRC | micro-F1 | macro-F1 |",
                "| --- | ---: | ---: | ---: |",
                f"| A sequence | {go['A']['macro_auprc']:.3f} | {go['A']['micro_f1']:.3f} | {go['A']['macro_f1']:.3f} |",
                f"| B top-hit STRING | {go['B_tophit']['macro_auprc']:.3f} | {go['B_tophit']['micro_f1']:.3f} | {go['B_tophit']['macro_f1']:.3f} |",
                f"| C candidate-weighted STRING | {go['C_weighted']['macro_auprc']:.3f} | {go['C_weighted']['micro_f1']:.3f} | {go['C_weighted']['macro_f1']:.3f} |",
                f"| D shuffled | {go['D_shuffled']['macro_auprc']:.3f} | {go['D_shuffled']['micro_f1']:.3f} | {go['D_shuffled']['macro_f1']:.3f} |",
                f"| E no db/textmining | {go['E_nodbtm']['macro_auprc']:.3f} | {go['E_nodbtm']['micro_f1']:.3f} | {go['E_nodbtm']['macro_f1']:.3f} |",
            ]
        )
    lines.extend(
        [
            "",
            "## Research questions",
            "",
            f"1. Parent among top-K without using the id? Covered recall@20 {covered_r['recall']['r@20']:.3f}. Unseen {unseen_r['recall']['r@20']:.3f}.",
            f"2. Meaningful source-protein associations? Unseen W AUPRC {unseen_a['weighted']['auprc']:.3f} vs shuffle {unseen_a['shuffled']['auprc']:.3f}.",
            f"3. Beat top-hit and sequence similarity? Top-hit {unseen_a['tophit']['auprc']:.3f}, Jaccard {unseen_a['jaccard']['auprc']:.3f}.",
            "4. GO beyond sequence-only? "
            + (
                "skipped"
                if go is None
                else f"C {go['C_weighted']['macro_auprc']:.3f} vs A {go['A']['macro_auprc']:.3f}"
            )
            + ".",
            "5. Persist in reference-unseen? The GO claim, if any, is unseen-only.",
            f"6. Robust to ablation/randomisation? Unseen shuffled association {unseen_a['shuffled']['auprc']:.3f}.",
            f"7. Fragments with informative C? Unseen non-empty {1 - unseen_r['empty_fraction']:.3f}, mean top-1 weight {unseen_r['mean_top1_weight']:.3f}.",
            "8. GNN justified? Only if C helps and still fails on fragments that already have informative candidates. Not trained.",
            "9. Next experiment: pyrodigal calls on a shallow assembly with the same retrieve+W protocol, no synthetic windows of catalog proteins.",
            "",
            "q values are temperature-scaled bit-score weights, not calibrated probabilities.",
            f"STRING combined_score ≥ {MIN_SCORE}. One species. IEA labels.",
        ]
    )
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
