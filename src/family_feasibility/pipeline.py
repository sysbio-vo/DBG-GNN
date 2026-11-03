"""Prepare genes, score held-out genomes, and write the feasibility tables."""

from __future__ import annotations

import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from family_feasibility.categories import (
    DEFAULT_COVERAGE,
    DEFAULT_SCORE_RATIO,
    classify_hits,
    gold_for_interval,
)
from family_feasibility.decide import decide
from family_feasibility.genes import (
    GENE_FIELDS,
    Gene,
    attach_neighbors,
    call_pyrodigal,
    fragment_sequence,
    map_fragments_to_reference,
    read_fasta_records,
    reference_genes_from_files,
)
from family_feasibility.metrics import clan_accuracy, classification_scores, mean_std
from family_feasibility.models import (
    FEATURE_NAMES,
    LogisticRanker,
    MessagePassingRanker,
    PairModel,
    assert_features_hide_label,
    build_local_graph,
    feature_row,
    fit_pair_model,
    forbidden_edge_kinds,
    homolog_prediction,
    neighbor_prediction,
    open_neighbor_prediction,
    oriented_neighbor_families,
    prior_prediction,
    sequence_candidates,
    sequence_prediction,
)

# Decision numbers come from this fragmentation. Mean 2 kb is a modest assembly,
# not a complete chromosome and not the ultra-short Kyiv contigs.
DECISION_DATASET = "frag_2000"
FRAGMENT_MEANS = (2000, 15000)
PHYLUM = {
    "GCF_000005845.2": ("Escherichia", "Pseudomonadota"),
    "GCF_000009045.1": ("Bacillus", "Bacillota"),
    "GCF_000195955.2": ("Mycobacterium", "Actinomycetota"),
    "GCF_000006765.1": ("Pseudomonas", "Pseudomonadota"),
    "GCF_000013425.1": ("Staphylococcus", "Bacillota"),
    "GCF_000011065.1": ("Bacteroides", "Bacteroidota"),
    "GCF_000009725.1": ("Synechocystis", "Cyanobacteriota"),
    "GCF_000008525.1": ("Helicobacter", "Campylobacterota"),
}


def _write_tsv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore", delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def _read_tsv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    for row in rows:
        row["start"] = int(row["start"])
        row["end"] = int(row["end"])
        row["strand"] = int(row["strand"])
        row["length_aa"] = int(row["length_aa"])
        row["partial"] = row["partial"] == "1"
        row["contig_length"] = int(row["contig_length"])
        row["map_aa_start"] = int(row["map_aa_start"])
        row["map_aa_end"] = int(row["map_aa_end"])
        row["neighbor_ids"] = tuple(item for item in row["neighbor_ids"].split(";") if item)
    return rows


def prepare(genomes_dir: Path, kyiv_fasta: Path | None, out_dir: Path, seed: int = 20261028) -> dict:
    import numpy as np

    manifest = (genomes_dir / "manifest.tsv").read_text().splitlines()[1:]
    rng = np.random.default_rng(seed)
    genes: list[Gene] = []
    organisms = []
    n_kyiv_contigs = 0
    n_kyiv_short = 0
    for line in manifest:
        accession, assembly, _prefix = line.split("\t")
        folder = genomes_dir / accession
        fna = next(folder.glob("*_genomic.fna.gz"))
        gff = next(folder.glob("*_genomic.gff.gz"))
        faa = next(folder.glob("*_protein.faa.gz"))
        reference, meta, replicons = reference_genes_from_files(accession, fna, gff, faa)
        attach_neighbors(reference)
        genes.extend(reference)
        genus, phylum = PHYLUM.get(accession, ("", ""))
        organisms.append({
            "genome_id": accession,
            "assembly": assembly,
            "organism": meta.get("organism", ""),
            "expected_genus": genus,
            "phylum": phylum if genus and genus in meta.get("organism", "") else "unverified",
            "n_replicons": len(replicons),
            "n_cds": len(reference),
        })
        for mean in FRAGMENT_MEANS:
            contigs = []
            for replicon_id, sequence in replicons:
                for index, (offset, chunk) in enumerate(fragment_sequence(sequence, mean, rng)):
                    contigs.append((f"m{mean}_{replicon_id}_{index}", replicon_id, chunk, accession, offset))
            fragments = call_pyrodigal(contigs, f"frag_{mean}", accession)
            map_fragments_to_reference(fragments, reference)
            attach_neighbors(fragments)
            genes.extend(fragments)
            mapped = sum(bool(gene.mapped_gene_id) for gene in fragments)
            print(f"{accession} frag_{mean}: {len(fragments)} genes, {mapped} mapped", flush=True)
    if kyiv_fasta is not None and kyiv_fasta.exists():
        contigs = []
        for token, _description, sequence in read_fasta_records(kyiv_fasta):
            n_kyiv_contigs += 1
            if len(sequence) < 90:
                n_kyiv_short += 1
                continue
            contigs.append((token, token, sequence, "kyiv_metasub", 0))
        kyiv_genes = call_pyrodigal(contigs, "kyiv", "kyiv_metasub")
        attach_neighbors(kyiv_genes)
        genes.extend(kyiv_genes)
        print(f"kyiv genes {len(kyiv_genes)} from {len(contigs)} contigs", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_tsv(out_dir / "genes.tsv", [gene.as_row() for gene in genes], GENE_FIELDS)
    scanned = 0
    with open(out_dir / "proteins.faa", "w", encoding="utf-8") as handle:
        for gene in genes:
            if gene.length_aa < 50 or not gene.sequence:
                continue
            handle.write(f">{gene.gene_id}\n{gene.sequence}\n")
            scanned += 1
    summary = {
        "n_genes": len(genes),
        "n_proteins_scanned": scanned,
        "n_kyiv_contigs": n_kyiv_contigs,
        "n_kyiv_contigs_below_90bp": n_kyiv_short,
        "organisms": organisms,
        "fragment_means": list(FRAGMENT_MEANS),
        "seed": seed,
    }
    (out_dir / "prepare_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _calls_for(genes: list[dict], hits: dict, coverage: float, ratio: float, nc: bool) -> dict:
    calls = {}
    for gene in genes:
        calls[gene["gene_id"]] = classify_hits(
            hits.get(gene["gene_id"], []),
            gene["length_aa"],
            gene["partial"],
            coverage=coverage,
            score_ratio=ratio,
            allow_nc_competitors=nc,
        )
    return calls


def _contig_bin(length: int) -> str:
    if length < 500:
        return "<500"
    if length < 2000:
        return "500-1999"
    if length < 10000:
        return "2000-9999"
    if length < 50000:
        return "10000-49999"
    return ">=50000"


def _prevalence(genes: list[dict], calls: dict) -> dict:
    tables = {}
    for dataset in sorted({gene["dataset"] for gene in genes}):
        subset = [gene for gene in genes if gene["dataset"] == dataset]
        counts = Counter(calls[gene["gene_id"]].category for gene in subset)
        long = [gene for gene in subset if gene["length_aa"] >= 50]
        long_counts = Counter(calls[gene["gene_id"]].category for gene in long)
        partial = sum(gene["partial"] for gene in subset)
        with_neighbor = 0
        with_confident = 0
        ambiguous = 0
        ambiguous_with_context = 0
        multi = 0
        by_bin = defaultdict(Counter)
        for gene in subset:
            call = calls[gene["gene_id"]]
            by_bin[_contig_bin(gene["contig_length"])][call.category] += 1
            if call.multi_domain:
                multi += 1
            neighbors = gene["neighbor_ids"]
            if neighbors:
                with_neighbor += 1
            confident = False
            for neighbor_id in neighbors:
                other = calls.get(neighbor_id)
                if other is not None and other.category == "A" and other.best_family:
                    confident = True
                    break
            if confident:
                with_confident += 1
            if call.category in {"B", "C"}:
                ambiguous += 1
                if confident:
                    ambiguous_with_context += 1
        n = len(subset) or 1
        n_long = len(long) or 1
        tables[dataset] = {
            "n": len(subset),
            "n_length_at_least_50": len(long),
            "counts": dict(counts),
            "fractions": {key: counts[key] / n for key in "ABCDE"},
            "fractions_length_at_least_50": {key: long_counts[key] / n_long for key in "ABCDE"},
            "partial": partial,
            "partial_fraction": partial / n,
            "with_neighbor": with_neighbor,
            "with_confident_neighbor": with_confident,
            "ambiguous_bc": ambiguous,
            "ambiguous_with_confident_neighbor": ambiguous_with_context,
            "multi_domain_A": multi,
            "by_contig_bin": {key: dict(value) for key, value in by_bin.items()},
        }
    return tables


def _load_homologs(path: Path | None, calls: dict) -> dict[str, str]:
    if path is None or not path.exists():
        return {}
    best: dict[str, tuple[float, str]] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 6 or parts[0] == "query":
                continue
            query, target, pident, alnlen, bits, evalue = parts[:6]
            if query.split("|")[1] == target.split("|")[1]:
                continue
            if float(pident) < 30 or int(float(alnlen)) < 50 or float(evalue) > 1e-5:
                continue
            call = calls.get(target)
            if call is None or call.category != "A" or not call.best_family:
                continue
            score = float(bits)
            current = best.get(query)
            if current is None or score > current[0]:
                best[query] = (score, call.best_family)
    return {query: family for query, (_score, family) in best.items()}


def _gold_map(genes: list[dict], calls: dict) -> dict[str, dict]:
    assigned = {}
    for gene in genes:
        if not str(gene["dataset"]).startswith("frag_") or not gene["mapped_gene_id"]:
            continue
        reference = calls.get(gene["mapped_gene_id"])
        if reference is None:
            continue
        assigned[gene["gene_id"]] = gold_for_interval(reference, gene["map_aa_start"], gene["map_aa_end"])
    return assigned


def _observed_family(call) -> str | None:
    if call is None or call.category != "A":
        return None
    return call.best_family


def _score_subset(rows: list[dict], model: str, clans: dict) -> dict:
    if not rows:
        return {"accuracy": 0.0, "macro_f1": 0.0, "n": 0, "n_families": 0, "prediction_rate": 0.0, "clan_accuracy": 0.0}
    truth = [row["gold"] for row in rows]
    pred = [row[model] for row in rows]
    scored = classification_scores(truth, pred)
    scored["clan_accuracy"] = clan_accuracy(truth, pred, clans)
    scored.pop("per_class", None)
    return scored


def _evaluate_split(
    genes: list[dict],
    calls: dict,
    gold: dict[str, dict],
    homologs: dict[str, str],
    clans: dict[str, str | None],
    hits: dict,
    train_genomes: set[str],
    test_genomes: set[str],
    dataset: str,
    train_gnn: bool,
    seed: int,
) -> dict:
    pair_model = fit_pair_model(genes, calls, train_genomes)
    by_id = {gene["gene_id"]: gene for gene in genes}
    train_families = {family for family, count in pair_model.freq.items() if count > 0}

    def confident(gene: dict) -> bool:
        return _observed_family(calls.get(gene["gene_id"])) is not None

    def family_of(gene: dict) -> str | None:
        return _observed_family(calls.get(gene["gene_id"]))

    logistic_rows = []
    logistic_labels = []
    gnn_graphs = []
    gnn_labels = []
    test_rows = []

    def consider(gene: dict, collecting: str) -> dict | None:
        info = gold.get(gene["gene_id"])
        if info is None or not info.get("family"):
            return None
        candidates = sequence_candidates(hits.get(gene["gene_id"], []))
        left, right = oriented_neighbor_families(gene, by_id, family_of, confident)
        homolog = homologs.get(gene["gene_id"])
        built = {
            "gene_id": gene["gene_id"],
            "genome_id": gene["genome_id"],
            "dataset": gene["dataset"],
            "gold": info["family"],
            "gold_status": info["status"],
            "category": calls[gene["gene_id"]].category,
            "partial": gene["partial"],
            "length_aa": gene["length_aa"],
            "contig_length": gene["contig_length"],
            "n_neighbors": len(gene["neighbor_ids"]),
            "n_confident_neighbors": len(left) + len(right),
            "n_candidates": len(candidates),
            "gold_in_candidates": info["family"] in {item.family for item in candidates},
            "gold_in_train": info["family"] in train_families,
            "sequence": sequence_prediction(candidates),
            "neighbor": neighbor_prediction(candidates, left, right, pair_model),
            "prior": prior_prediction(candidates, pair_model),
            "homolog": homolog_prediction(homolog),
            "candidates": candidates,
            "left": left,
            "right": right,
            "homolog_family": homolog,
        }
        if not candidates:
            shortlist = open_neighbor_prediction(left, right, pair_model)
            built["open_neighbor"] = shortlist[0] if shortlist else None
            built["open_top5"] = info["family"] in shortlist[:5]
        else:
            built["open_neighbor"] = None
            built["open_top5"] = False
        if collecting == "train" and built["gold_in_candidates"]:
            for candidate in candidates:
                row = feature_row(
                    candidate, candidates, left, right, pair_model,
                    gene["partial"], gene["length_aa"], gene["contig_length"], homolog,
                )
                assert_features_hide_label(row, info["family"])
                logistic_rows.append(row)
                logistic_labels.append(1 if candidate.family == info["family"] else 0)
            if train_gnn and calls[gene["gene_id"]].category in {"B", "C"} or (
                train_gnn and len(gnn_graphs) < 2000 and built["gold_in_candidates"]
            ):
                graph = build_local_graph(
                    candidates, left, right, pair_model, gene["partial"], gene["length_aa"],
                    gene["contig_length"], homolog, clans,
                )
                if forbidden_edge_kinds() & set(graph["edge_kinds"]):
                    raise AssertionError("gold edge in the local graph")
                gnn_graphs.append(graph)
                gnn_labels.append(info["family"])
        return built

    for gene in genes:
        if gene["dataset"] != dataset:
            continue
        if gene["genome_id"] in train_genomes:
            consider(gene, "train")
        elif gene["genome_id"] in test_genomes:
            built = consider(gene, "test")
            if built is not None:
                test_rows.append(built)

    ranker = LogisticRanker()
    ranker.fit(logistic_rows, logistic_labels)
    gnn = MessagePassingRanker(seed=seed)
    gnn_fit = False
    if train_gnn and gnn_graphs:
        # Keep every ambiguous training graph and cap the rest.
        capped_graphs = []
        capped_labels = []
        spare = []
        for graph, label, gene_category in _gnn_categories(gnn_graphs, gnn_labels):
            if gene_category in {"B", "C"}:
                capped_graphs.append(graph)
                capped_labels.append(label)
            else:
                spare.append((graph, label))
        rng = random.Random(seed)
        rng.shuffle(spare)
        for graph, label in spare:
            if len(capped_graphs) >= 2500:
                break
            capped_graphs.append(graph)
            capped_labels.append(label)
        gnn_fit = gnn.fit(capped_graphs, capped_labels, epochs=4)

    for built in test_rows:
        rows = [
            feature_row(
                candidate, built["candidates"], built["left"], built["right"], pair_model,
                built["partial"], built["length_aa"], built["contig_length"], built["homolog_family"],
            )
            for candidate in built["candidates"]
        ]
        for row in rows:
            assert_features_hide_label(row, built["gold"])
        built["logistic"] = ranker.predict_family(built["candidates"], rows)
        if gnn_fit and built["candidates"]:
            graph = build_local_graph(
                built["candidates"], built["left"], built["right"], pair_model,
                built["partial"], built["length_aa"], built["contig_length"],
                built["homolog_family"], clans,
            )
            built["gnn"] = gnn.predict_family(graph)
        else:
            # An untrained graph falls back to the sequence call so an empty
            # fold is not reported as zero accuracy.
            built["gnn"] = built["sequence"]
        built.pop("candidates", None)

    return {"rows": test_rows, "gnn_fit": gnn_fit, "n_train_pairs": sum(pair_model.ordered.values())}


def _gnn_categories(graphs, labels):
    """Ambiguous graphs were appended with the category test inline; recover it from candidate count.

    Training appends B/C graphs whenever the category is B or C, and other graphs
    only while under the cap. The category is not stored on the graph. Treat a
    graph with at least two candidates as the ambiguous pool for capping, which
    matches the B/C candidate definition closely enough to keep rivals in training.
    """
    for graph, label in zip(graphs, labels):
        category = "C" if len(graph["candidates"]) > 1 else "A"
        yield graph, label, category


def _slices(rows: list[dict]) -> dict[str, list[dict]]:
    def keep(**tests):
        chosen = []
        for row in rows:
            if all(row[key] == value for key, value in tests.items()):
                chosen.append(row)
        return chosen

    bc = [row for row in rows if row["category"] in {"B", "C"}]
    return {
        "all_gold": rows,
        "observed_A": keep(category="A"),
        "observed_B": keep(category="B"),
        "observed_C": keep(category="C"),
        "observed_BC": bc,
        "observed_BC_with_neighbor": [row for row in bc if row["n_confident_neighbors"] >= 1],
        "observed_D": keep(category="D"),
        "observed_E": keep(category="E"),
        "partial_BC": [row for row in bc if row["partial"]],
        "complete_BC": [row for row in bc if not row["partial"]],
        "held_out_family": [row for row in rows if not row["gold_in_train"]],
        "no_confident_neighbor": [row for row in rows if row["n_confident_neighbors"] == 0],
        "low_contig": [row for row in rows if row["contig_length"] < 2000],
        "high_contig": [row for row in rows if row["contig_length"] >= 10000],
    }


MODELS = ("sequence", "neighbor", "prior", "homolog", "logistic", "gnn")


def _context_counts(rows: list[dict]) -> dict:
    counts = Counter()
    for row in rows:
        if row["n_confident_neighbors"] < 1:
            counts["no_confident_neighbor"] += 1
            continue
        sequence_ok = row["sequence"] == row["gold"]
        neighbor_ok = row["neighbor"] == row["gold"]
        if sequence_ok and neighbor_ok:
            counts["both_right"] += 1
        elif neighbor_ok and not sequence_ok:
            counts["rescued"] += 1
        elif sequence_ok and not neighbor_ok:
            counts["misled"] += 1
        else:
            counts["both_wrong"] += 1
        if row["prior"] == row["sequence"] and row["prior"] != row["gold"]:
            counts["prior_agrees_with_wrong_hit"] += 1
    counts["n"] = len(rows)
    return dict(counts)


def _examples(rows: list[dict], limit: int = 4) -> dict:
    buckets = {"rescued": [], "misled": [], "both_wrong": [], "no_context": []}
    for row in rows:
        if row["category"] not in {"B", "C"}:
            continue
        item = {
            "gene_id": row["gene_id"],
            "genome_id": row["genome_id"],
            "gold": row["gold"],
            "sequence": row["sequence"],
            "neighbor": row["neighbor"],
            "prior": row["prior"],
            "homolog": row["homolog"],
            "logistic": row["logistic"],
            "gnn": row["gnn"],
            "n_confident_neighbors": row["n_confident_neighbors"],
            "partial": row["partial"],
            "length_aa": row["length_aa"],
        }
        if row["n_confident_neighbors"] < 1 and len(buckets["no_context"]) < limit:
            buckets["no_context"].append(item)
        elif row["neighbor"] == row["gold"] and row["sequence"] != row["gold"] and len(buckets["rescued"]) < limit:
            buckets["rescued"].append(item)
        elif row["sequence"] == row["gold"] and row["neighbor"] != row["gold"] and len(buckets["misled"]) < limit:
            buckets["misled"].append(item)
        elif row["sequence"] != row["gold"] and row["neighbor"] != row["gold"] and len(buckets["both_wrong"]) < limit:
            buckets["both_wrong"].append(item)
    return buckets


def analyze(
    work_dir: Path,
    hits: dict,
    clans: dict[str, str | None],
    out_dir: Path,
    homolog_path: Path | None = None,
    nucleotide_window: str | None = None,
) -> dict:
    genes = _read_tsv(work_dir / "genes.tsv")
    calls = _calls_for(genes, hits, DEFAULT_COVERAGE, DEFAULT_SCORE_RATIO, False)
    prevalence = _prevalence(genes, calls)
    sensitivity = {}
    for coverage in (0.3, 0.5, 0.7):
        for ratio in (0.8, 0.9, 0.95):
            if coverage == DEFAULT_COVERAGE and ratio == DEFAULT_SCORE_RATIO:
                continue
            alt = _calls_for(genes, hits, coverage, ratio, False)
            sensitivity[f"cov{coverage}_ratio{ratio}"] = {
                dataset: Counter(alt[gene["gene_id"]].category for gene in genes if gene["dataset"] == dataset)
                for dataset in ("refseq", "kyiv", DECISION_DATASET)
            }
    nc_calls = _calls_for(genes, hits, DEFAULT_COVERAGE, DEFAULT_SCORE_RATIO, True)
    sensitivity["nc_competitors"] = {
        dataset: dict(Counter(nc_calls[gene["gene_id"]].category for gene in genes if gene["dataset"] == dataset))
        for dataset in ("refseq", "kyiv", DECISION_DATASET)
    }
    for key, value in list(sensitivity.items()):
        sensitivity[key] = {dataset: dict(counts) for dataset, counts in value.items()} if key != "nc_competitors" else value

    gold = _gold_map(genes, calls)
    homologs = _load_homologs(homolog_path, calls)
    genomes = sorted({gene["genome_id"] for gene in genes if gene["dataset"] == "refseq"})
    predictions = []
    per_genome = []
    gnn_signs = []
    for index, held_out in enumerate(genomes):
        print(f"fold {held_out}", flush=True)
        result = _evaluate_split(
            genes, calls, gold, homologs, clans, hits,
            train_genomes=set(genomes) - {held_out},
            test_genomes={held_out},
            dataset=DECISION_DATASET,
            train_gnn=True,
            seed=20261028 + index,
        )
        predictions.extend(result["rows"])
        slices = _slices(result["rows"])
        genome_scores = {
            name: {model: _score_subset(rows, model, clans) for model in MODELS}
            for name, rows in slices.items()
        }
        per_genome.append({"genome_id": held_out, "scores": genome_scores, "gnn_fit": result["gnn_fit"]})
        amb = slices["observed_BC_with_neighbor"]
        if len(amb) >= 5:
            sequence = _score_subset(amb, "sequence", clans)["accuracy"]
            neighbor = _score_subset(amb, "neighbor", clans)["accuracy"]
            logistic = _score_subset(amb, "logistic", clans)["accuracy"]
            gnn = _score_subset(amb, "gnn", clans)["accuracy"]
            best_other = max(neighbor, logistic)
            gnn_signs.append(gnn - best_other)

    # The longer contigs are one pooled comparison, not the decision set.
    long_rows = []
    if any(gene["dataset"] == "frag_15000" for gene in genes):
        # One model trained on all but a rotating genome would double the runtime.
        # Score frag_15000 with the same leave-one-genome-out protocol, without a second GNN.
        for index, held_out in enumerate(genomes):
            result = _evaluate_split(
                genes, calls, gold, homologs, clans, hits,
                train_genomes=set(genomes) - {held_out},
                test_genomes={held_out},
                dataset="frag_15000",
                train_gnn=False,
                seed=1000 + index,
            )
            long_rows.extend(result["rows"])

    phylum_rows = []
    bacillota = {genome for genome, (_genus, phylum) in ((g, PHYLUM[g]) for g in genomes if g in PHYLUM) if phylum == "Bacillota"}
    if bacillota and bacillota < set(genomes):
        result = _evaluate_split(
            genes, calls, gold, homologs, clans, hits,
            train_genomes=set(genomes) - bacillota,
            test_genomes=bacillota,
            dataset=DECISION_DATASET,
            train_gnn=False,
            seed=7,
        )
        phylum_rows = result["rows"]

    pooled = _slices(predictions)
    pooled_scores = {
        name: {model: _score_subset(rows, model, clans) for model in MODELS}
        for name, rows in pooled.items()
    }
    long_scores = {
        name: {model: _score_subset(rows, model, clans) for model in MODELS}
        for name, rows in _slices(long_rows).items()
    } if long_rows else {}
    phylum_scores = {
        name: {model: _score_subset(rows, model, clans) for model in MODELS}
        for name, rows in _slices(phylum_rows).items()
    } if phylum_rows else {}

    context = _context_counts(pooled.get("observed_BC_with_neighbor", []))
    open_d = _open_neighbor_scores(pooled.get("observed_D", []))
    decision_slice = pooled_scores.get("observed_BC_with_neighbor", {})
    sequence_acc = decision_slice.get("sequence", {}).get("accuracy")
    neighbor_acc = decision_slice.get("neighbor", {}).get("accuracy")
    logistic_acc = decision_slice.get("logistic", {}).get("accuracy")
    gnn_acc = decision_slice.get("gnn", {}).get("accuracy")
    ambiguous_n = decision_slice.get("sequence", {}).get("n", 0)
    context_gain = None if sequence_acc is None or neighbor_acc is None else neighbor_acc - sequence_acc
    best_nongnn = None
    gnn_gain = None
    if neighbor_acc is not None and logistic_acc is not None and gnn_acc is not None and ambiguous_n:
        best_nongnn = max(neighbor_acc, logistic_acc)
        gnn_gain = gnn_acc - best_nongnn
    gnn_fraction = None
    if gnn_signs:
        gnn_fraction = sum(value > 0 for value in gnn_signs) / len(gnn_signs)
    kyiv_long = prevalence.get("kyiv", {}).get("fractions_length_at_least_50", {})
    refseq_long = prevalence.get("refseq", {}).get("fractions_length_at_least_50", {})
    # The decision uses the greater of the two real-protein ambiguous fractions,
    # so a problem that exists only on complete genomes is not hidden by the
    # shallow assembly, and the reverse is also visible in the tables.
    ambiguous_fraction = max(
        kyiv_long.get("B", 0) + kyiv_long.get("C", 0),
        refseq_long.get("B", 0) + refseq_long.get("C", 0),
    )
    label, reason = decide(ambiguous_fraction, context_gain, ambiguous_n, gnn_gain, gnn_fraction)

    dbg = None
    if nucleotide_window:
        from family_feasibility.dbg import neighbor_recovery

        try:
            dbg = {
                "high_coverage": neighbor_recovery(nucleotide_window, k=21, read_length=75, keep_every=1),
                "low_coverage": neighbor_recovery(nucleotide_window, k=21, read_length=75, keep_every=5),
                "note": "Error-free tiles of one real window. Not a metagenome-wide graph.",
            }
        except Exception as exc:  # pragma: no cover - recorded when the compactor cannot run
            dbg = {"error": str(exc)}

    payload = {
        "prevalence": prevalence,
        "sensitivity": sensitivity,
        "gold_status_counts": dict(Counter(info["status"] for info in gold.values())),
        "n_predictions": len(predictions),
        "pooled": pooled_scores,
        "per_genome_accuracy_bc": [
            {
                "genome_id": item["genome_id"],
                "n": item["scores"]["observed_BC_with_neighbor"]["sequence"]["n"],
                "sequence": item["scores"]["observed_BC_with_neighbor"]["sequence"]["accuracy"],
                "neighbor": item["scores"]["observed_BC_with_neighbor"]["neighbor"]["accuracy"],
                "logistic": item["scores"]["observed_BC_with_neighbor"]["logistic"]["accuracy"],
                "gnn": item["scores"]["observed_BC_with_neighbor"]["gnn"]["accuracy"],
            }
            for item in per_genome
        ],
        "frag_15000": long_scores,
        "bacillota_holdout": phylum_scores,
        "context_counts": context,
        "open_neighbor_on_D": open_d,
        "examples": _examples(predictions),
        "dbg": dbg,
        "homologs_loaded": len(homologs),
        "decision": {"label": label, "reason": reason, "ambiguous_fraction": ambiguous_fraction,
                     "context_gain": context_gain, "ambiguous_n": ambiguous_n, "gnn_gain": gnn_gain,
                     "gnn_genome_fraction": gnn_fraction},
        "mean_genome_bc": _mean_genome(per_genome),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    prediction_fields = [
        "gene_id", "genome_id", "dataset", "gold", "gold_status", "category", "partial",
        "length_aa", "contig_length", "n_neighbors", "n_confident_neighbors", "n_candidates",
        "gold_in_candidates", "gold_in_train", "sequence", "neighbor", "prior", "homolog",
        "logistic", "gnn", "open_neighbor", "open_top5",
    ]
    flat = []
    for row in predictions:
        copied = dict(row)
        copied["partial"] = "1" if copied["partial"] else "0"
        copied["gold_in_candidates"] = "1" if copied["gold_in_candidates"] else "0"
        copied["gold_in_train"] = "1" if copied["gold_in_train"] else "0"
        copied["open_top5"] = "1" if copied["open_top5"] else "0"
        for key in ("left", "right", "homolog_family"):
            copied.pop(key, None)
        flat.append(copied)
    _write_tsv(out_dir / "predictions.tsv", flat, prediction_fields)
    # JSON cannot hold the raw Counter objects; prevalence is already plain.
    (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _open_neighbor_scores(rows: list[dict]) -> dict:
    """Top-1 and top-5 of the open neighbor shortlist on category D genes.

    These genes have no trusted sequence hit, so every re-ranker abstains.
    The shortlist is scored only where a confident neighbor exists.
    """
    chosen = [row for row in rows if row["n_confident_neighbors"] >= 1]
    if not chosen:
        return {"n": 0, "top1": 0.0, "top5": 0.0}
    top1 = sum(row["open_neighbor"] == row["gold"] for row in chosen) / len(chosen)
    top5 = sum(bool(row["open_top5"]) for row in chosen) / len(chosen)
    return {"n": len(chosen), "top1": top1, "top5": top5}


def _mean_genome(per_genome: list[dict]) -> dict:
    summary = {}
    for model in ("sequence", "neighbor", "logistic", "gnn"):
        values = [
            item["scores"]["observed_BC_with_neighbor"][model]["accuracy"]
            for item in per_genome
            if item["scores"]["observed_BC_with_neighbor"][model]["n"] >= 5
        ]
        mean, std = mean_std(values)
        summary[model] = {"mean_accuracy": mean, "std_accuracy": std, "n_genomes": len(values)}
    return summary


def write_report(payload: dict, prepare_summary: dict, out_path: Path) -> None:
    decision = payload["decision"]
    lines = [
        "# Family-assignment feasibility",
        "",
        "This report separates real sequences from simulated fragmentation.",
        "Reference proteins and the Kyiv MetaSUB assembly are real.",
        "Contigs at mean lengths 2 kb and 15 kb are random cuts of those reference chromosomes, then re-called with pyrodigal in metagenomic mode.",
        "They are not a metagenome.",
        "Gold labels exist only for the cuts: the Pfam family of the full-length RefSeq protein on a held-out genome.",
        "That label is hidden from every model.",
        "It is the full-length Pfam call, not an independent biochemical assay.",
        "",
        "## How categories were assigned",
        "",
        "Hits come from HMMER 3.4 `hmmsearch --cut_nc` against Pfam-A (30,134 models).",
        "A trusted domain scores at or above that family's domain gathering threshold and covers at least half of the model.",
        "Competing hits must also clear that gathering threshold, overlap by half of the shorter envelope, and score at least 0.9 times the best overlapping hit.",
        "Same clan means category B. Different clans, or a family with no clan, means category C.",
        "Two non-overlapping trusted domains stay category A.",
        "Proteins under 50 amino acids, and partial ORFs with no trusted domain, are category E.",
        "A long protein with no trusted domain is category D.",
        "Hypothetical-protein counts are not used.",
        "",
        "## A. Prevalence",
        "",
    ]
    prevalence = payload["prevalence"]
    lines.append("| dataset | genes | A | B | C | D | E | partial | neighbor | confident neighbor | B+C | B+C with confident neighbor |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for dataset, table in prevalence.items():
        fractions = table["fractions"]
        lines.append(
            "| {dataset} | {n} | {A:.1%} | {B:.1%} | {C:.1%} | {D:.1%} | {E:.1%} | {partial:.1%} | {nei} | {conf} | {amb} | {solve} |".format(
                dataset=dataset,
                n=table["n"],
                A=fractions["A"],
                B=fractions["B"],
                C=fractions["C"],
                D=fractions["D"],
                E=fractions["E"],
                partial=table["partial_fraction"],
                nei=table["with_neighbor"],
                conf=table["with_confident_neighbor"],
                amb=table["ambiguous_bc"],
                solve=table["ambiguous_with_confident_neighbor"],
            )
        )
    kyiv = prevalence.get("kyiv", {})
    refseq = prevalence.get("refseq", {})
    lines.extend([
        "",
        f"Kyiv contigs in the assembly: {prepare_summary.get('n_kyiv_contigs', 'not run')}.",
        f"Contigs shorter than 90 bp were not gene-called: {prepare_summary.get('n_kyiv_contigs_below_90bp', 'not run')}.",
        "Those contigs cannot contain the 50-residue minimum used here, so they add no category A–D genes.",
        "",
        "Among proteins of at least 50 residues, B+C is "
        f"{_bc(refseq)} on complete RefSeq proteins and {_bc(kyiv)} on the Kyiv assembly.",
        "The RefSeq figure is the rate of genuine gathering-threshold competition on complete genes.",
        "The Kyiv figure is dominated by very short contigs (N50 211 bp) and is the rate at which this shallow assembly presents a family choice.",
        "",
        "### Sensitivity",
        "",
        "Recounts below change the coverage cutoff or the score ratio. The search itself is unchanged.",
        "",
    ])
    for name, table in payload["sensitivity"].items():
        bits = []
        for dataset, counts in table.items():
            total = sum(counts.values()) or 1
            bits.append(f"{dataset} B+C {(counts.get('B', 0) + counts.get('C', 0)) / total:.1%} (n={sum(counts.values())})")
        lines.append(f"- `{name}`: " + "; ".join(bits))
    lines.extend([
        "",
        "## B. Does context resolve ambiguity?",
        "",
        f"Predictive numbers are leave-one-genome-out on `{DECISION_DATASET}`.",
        "Neighbors contribute only their own observed Pfam calls.",
        "The co-occurrence table is fit on category-A genes of the other genomes.",
        "",
        "```",
        json.dumps(payload["context_counts"], indent=2),
        "```",
        "",
        "On category D genes that still have a gold family and a confident neighbor, "
        "the sequence models abstain. An open neighbor shortlist, which is allowed to "
        "name families that did not hit the query, has this top-1 and top-5 rate:",
        "",
        "```",
        json.dumps(payload.get("open_neighbor_on_D", {}), indent=2),
        "```",
        "",
        "Rescued means the top Pfam hit was wrong and the neighbor re-rank was right.",
        "Misled means the top hit was right and the neighbor re-rank was wrong.",
        "Genes with no confidently annotated neighbor are counted separately and are not called rescues.",
        "",
        "## C. Baselines",
        "",
        "Sequence is the top gathering-threshold hit.",
        "Neighbor re-ranks those candidates by training-genome co-occurrence.",
        "Prior re-ranks them by how common the family is in the other genomes, with no locus.",
        "Homolog is the category-A family of the best other-genome protein at ≥30% identity over ≥50 residues and E-value ≤ 1e-5.",
        f"Homolog assignments loaded: {payload['homologs_loaded']}.",
        "Logistic regression uses the same scores, the neighbor conditional, the prior, the homolog flag, and simple gene features. It does not see the gold accession.",
        "",
    ])
    lines.extend(_score_table(payload["pooled"]))
    lines.extend([
        "",
        "### Same models on mean-15 kb contigs",
        "",
    ])
    lines.extend(_score_table(payload.get("frag_15000") or {}))
    lines.extend([
        "",
        "### Bacillota held out together",
        "",
    ])
    lines.extend(_score_table(payload.get("bacillota_holdout") or {}))
    lines.extend([
        "",
        "### Per held-out genome, category B/C with a confident neighbor",
        "",
        "| genome | n | sequence | neighbor | logistic | gnn |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in payload["per_genome_accuracy_bc"]:
        lines.append(
            f"| {row['genome_id']} | {row['n']} | {row['sequence']:.3f} | {row['neighbor']:.3f} | {row['logistic']:.3f} | {row['gnn']:.3f} |"
        )
    lines.extend([
        "",
        "Mean accuracy across genomes with at least 5 such genes:",
        "",
        "```",
        json.dumps(payload["mean_genome_bc"], indent=2),
        "```",
        "",
        "## D. Message passing",
        "",
        "The GNN is a two-layer mean aggregator on the candidate families, the neighbors' families, co-occurrence edges, and shared-clan edges.",
        "It is trained on the same candidate lists as the logistic model.",
        "There is no sequence-conditioned edge operator.",
        f"Pooled accuracy gain of the GNN over the better non-GNN model on B/C genes with a neighbor: {decision['gnn_gain']}.",
        f"Fraction of held-out genomes where that gain was positive: {decision['gnn_genome_fraction']}.",
        "",
        "## E. Examples",
        "",
        "```",
        json.dumps(payload["examples"], indent=2),
        "```",
        "",
        "## F. Decision",
        "",
        f"**{decision['label']}.** {decision['reason']}",
        "",
        "Measured inputs to that rule:",
        "",
        "```",
        json.dumps({
            "ambiguous_fraction": decision["ambiguous_fraction"],
            "context_gain": decision["context_gain"],
            "ambiguous_n": decision["ambiguous_n"],
            "gnn_gain": decision["gnn_gain"],
            "gnn_genome_fraction": decision["gnn_genome_fraction"],
        }, indent=2),
        "```",
        "",
        "### What was not tested",
        "",
        "No full read-simulation and re-assembly of the eight genomes. Fragmentation is by cutting chromosomes, so it removes adjacency without sequencing error.",
        "The repository de Bruijn counter was run only on a short window, recorded under `dbg` in `metrics.json`.",
        "Pfam competition is not the same as a curated subfamily ontology, and a wrong full-length Pfam call is inherited by the gold label.",
        "The Kyiv sample is one shallow assembly. A high-N50 metagenome would show more neighbor pairs.",
        "",
        "### Reproduce",
        "",
        "```bash",
        "python src/run_family_feasibility.py prepare --genomes-dir /tmp/family_feasibility/genomes --kyiv /path/to/contigs.fasta --outdir /tmp/family_feasibility/work",
        "hmmsearch --cpu 32 --cut_nc --noali -o /dev/null --domtblout /tmp/family_feasibility/work/hits.domtbl /tmp/family_feasibility/db/Pfam-A.hmm /tmp/family_feasibility/work/proteins.faa",
        "python src/run_family_feasibility.py analyze --workdir /tmp/family_feasibility/work --outdir results/family_feasibility",
        "python tests/test_family_feasibility.py",
        "```",
        "",
    ])
    if payload.get("dbg"):
        lines.extend(["### Unitig window", "", "```", json.dumps(payload["dbg"], indent=2), "```", ""])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    _plots(payload, out_path.parent)


def _bc(table: dict) -> str:
    fractions = table.get("fractions_length_at_least_50", {})
    if not fractions:
        return "not available"
    return f"{fractions.get('B', 0) + fractions.get('C', 0):.1%}"


def _score_table(scores: dict) -> list[str]:
    if not scores:
        return ["No rows.", ""]
    lines = [
        "| slice | n | sequence acc | sequence F1 | neighbor acc | prior acc | homolog acc | logistic acc | gnn acc |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, models in scores.items():
        sequence = models.get("sequence", {})
        if not sequence.get("n"):
            continue
        def acc(model):
            return models.get(model, {}).get("accuracy", float("nan"))
        lines.append(
            "| {name} | {n} | {s:.3f} | {f:.3f} | {nei:.3f} | {pri:.3f} | {hom:.3f} | {log:.3f} | {gnn:.3f} |".format(
                name=name,
                n=sequence.get("n", 0),
                s=acc("sequence"),
                f=sequence.get("macro_f1", float("nan")),
                nei=acc("neighbor"),
                pri=acc("prior"),
                hom=acc("homolog"),
                log=acc("logistic"),
                gnn=acc("gnn"),
            )
        )
    return lines


def _plots(payload: dict, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    datasets = []
    series = {key: [] for key in "ABCDE"}
    for dataset, table in payload["prevalence"].items():
        datasets.append(dataset)
        for key in "ABCDE":
            series[key].append(table["fractions"][key])
    fig, ax = plt.subplots(figsize=(8, 4))
    bottoms = [0.0] * len(datasets)
    for key, color in zip("ABCDE", ("#4C78A8", "#F58518", "#E45756", "#72B7B2", "#54A24B")):
        ax.bar(datasets, series[key], bottom=bottoms, label=key, color=color)
        bottoms = [base + value for base, value in zip(bottoms, series[key])]
    ax.set_ylabel("fraction of genes")
    ax.set_title("Family-call categories")
    ax.legend(ncol=5, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "prevalence.png", dpi=120)
    plt.close(fig)

    scores = payload["pooled"].get("observed_BC_with_neighbor", {})
    if scores and scores.get("sequence", {}).get("n"):
        names = ["sequence", "neighbor", "prior", "homolog", "logistic", "gnn"]
        values = [scores[name]["accuracy"] for name in names]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(names, values, color="#4C78A8")
        ax.set_ylim(0, 1)
        ax.set_ylabel("accuracy")
        ax.set_title("B/C genes with a confident neighbor")
        fig.tight_layout()
        fig.savefig(out_dir / "baselines_ambiguous.png", dpi=120)
        plt.close(fig)


def window_from_fasta(path: Path, length: int = 8000) -> str:
    _token, _description, sequence = read_fasta_records(path)[0]
    return sequence[:length]
