"""Stage-1 run: two communities, pairwise ranking, frozen decision, report."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np

from cohort_graph import build_cohort_graph
from strain_rewiring.decide import COV_SOLVES, EXTRA_MARGIN, NO_SIGNAL, decide_strain_rewiring
from strain_rewiring.evaluate import (
    annotate_graph,
    family_scores,
    fit_models,
    score_vectors,
)
from strain_rewiring.simulate import (
    COVARIATE,
    DEFAULT_ECOLI,
    INDEPENDENT,
    K,
    N_SAMPLES,
    N_STRAINS,
    load_backbone,
    make_strains,
    simulate_community,
)

LOGGER = logging.getLogger(__name__)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _build(strains: dict, schedule: np.ndarray, seed: int) -> dict:
    community = simulate_community(strains, schedule, seed=seed)
    LOGGER.info("building cohort DBG k=%s seed=%s samples=%s", K, seed, N_SAMPLES)
    graph = build_cohort_graph(community["samples"], k=community["k"], min_count=1)
    packed = annotate_graph(graph, strains, community["pairs"])
    packed["seed"] = seed
    packed["n_reads"] = sum(len(v) for v in community["samples"].values())
    return packed


def run_stage1(
    outdir: Path = Path("results/strain_rewiring_feasibility"),
    fasta: Path | None = None,
    seed: int = 20261103,
) -> dict:
    started = time.perf_counter()
    outdir.mkdir(parents=True, exist_ok=True)
    backbone = load_backbone(fasta or DEFAULT_ECOLI)
    strains = make_strains(backbone, seed=seed)
    train = _build(strains, INDEPENDENT, seed=seed)
    test = _build(strains, INDEPENDENT, seed=seed + 1)
    covary = _build(strains, COVARIATE, seed=seed + 2)

    train_scores = family_scores(train["x"], train["y"])
    test_scores = family_scores(test["x"], test["y"])
    covary_scores = family_scores(covary["x"], covary["y"])
    models = fit_models(train["x"], train["y"], test["x"], seed)
    model_scores = {
        name: score_vectors(test["y"], scores) for name, scores in models.items()
    }
    rng = np.random.default_rng(seed)
    shuffled = test["y"][rng.permutation(len(test["y"]))]
    shuffle_scores = score_vectors(shuffled, test["x"][:, 0])

    decision, reason = decide_strain_rewiring(
        test_scores["coverage"]["auprc"],
        test_scores["pe"]["auprc"],
        test_scores["topology"]["auprc"],
        model_scores.get("logistic", {}).get("auprc", 0.0),
        test_scores["coverage"]["n_pos"],
        test_scores["coverage"]["n_neg"],
    )
    metrics = {
        "decision": decision,
        "reason": reason,
        "k": K,
        "n_strains": N_STRAINS,
        "n_samples": N_SAMPLES,
        "fasta": str(fasta or DEFAULT_ECOLI),
        "train": {"classes": train["class_counts"], "n_unitigs": train["n_unitigs"], "n_reads": train["n_reads"], "features": train_scores},
        "test_independent": {
            "classes": test["class_counts"],
            "n_unitigs": test["n_unitigs"],
            "n_reads": test["n_reads"],
            "features": test_scores,
            "models": model_scores,
            "shuffle_coverage": shuffle_scores,
        },
        "test_covary": {
            "classes": covary["class_counts"],
            "n_unitigs": covary["n_unitigs"],
            "n_reads": covary["n_reads"],
            "features": covary_scores,
        },
        "seconds": time.perf_counter() - started,
    }
    _write_json(outdir / "metrics.json", metrics)
    write_report(outdir, metrics)
    LOGGER.info("%s — %s", decision, reason)
    return metrics


def write_report(outdir: Path, metrics: dict) -> Path:
    test = metrics["test_independent"]
    covary = metrics["test_covary"]
    feat = test["features"]
    cov_ap = feat["coverage"]["auprc"]
    lines = [
        "# Strain-specific accessory assignment: Stage-1 GO/NO-GO",
        "",
        "Feasibility check only. No GNN. No learned compatibility graph unless Stage 1 "
        "is CONDITIONAL GO. Unitigs come from the repository packed de Bruijn counter "
        f"(k={metrics['k']}), not a contig adjacency graph.",
        "",
        f"**{metrics['decision']}** — {metrics['reason']}",
        "",
        "## 1. Executive verdict",
        "",
        f"{metrics['decision']}. Stages 2–4 were not run.",
        "",
        "## 2. Literature and how this task differs",
        "",
        "- CONCOCT / MetaBAT2 / SemiBin assign accessory *contigs* to MAGs by coverage covariance. That is the coverage cosine baseline here, on unitigs.",
        "- STRONG (Quince et al., Genome Biology 2021) phases strain haplotypes on single-copy core-gene subgraphs. It does not assign accessory genes to strains. Correlating accessory-unitig coverage with those strain abundance vectors is cosine, not rewiring.",
        "- GraphMB uses a GNN on a contig graph for species-level MAG binning. Forbidden here, and a different task.",
        "- StrainPhlAn / inStrain / StrainGE map to references.",
        "- This repo already planted anti-correlated bubble arms across eight samples ([src/bubble_track.py](../../src/bubble_track.py); idea 6, 2/10). Perfect recall recovered planted coverage covariance.",
        "",
        "The present task asks whether *disconnected* accessory unitigs can be assigned to *strain-specific core* unitigs of the same species. That is not STRONG's SCG haplotype problem. It is also not novel if coverage cosine already ranks the true core above other strains of the same species.",
        "",
        "## 3. Dataset and simulation",
        "",
        f"- Backbone: `{metrics['fasta']}` (longest record, 60 kb core window plus distant islands).",
        "- Three strains: shared core with 24 SNPs each, a 4 kb unique island, a 3 kb island shared by strains 0 and 1, and a 5 kb decoy.",
        "- Islands were sequenced as separate molecules, so no read spans the core–island junction.",
        "- Reads: 150 bp paired-end, insert 400 bp, error 0.002.",
        "- Eight samples. Independent schedule (anti-correlated, one strain absent in sample 7, one strain low then rising). Co-varying schedule (nearly parallel trajectories).",
        "- Train community and independent test community use the same genomes and different read seeds. All unitigs of a genome stay in that community.",
        "",
        "## 4. DBG construction and ground truth",
        "",
        f"- `build_cohort_graph` / `_count_packed` / `compact`, k={metrics['k']}. Per-sample abundance is mean k-mer count of each unitig.",
        f"- Independent test: {test['n_unitigs']} unitigs, {test['n_reads']} reads, classes {test['classes']}.",
        "- Labels: k-mer membership vs planted sequences. Unique island → accessory; unique core (SNP) → strain-specific core; two or more genomes or the shared island → shared; else ambiguous. Shared and ambiguous unitigs are not forced into a strain.",
        "- Reported pairs: accessory unitig × strain-specific core unitig of the same species. Positive = same originating strain. Hard negative = other strain. Decoy pairs are omitted.",
        "",
        "## 5. Feature availability (independent-abundance test)",
        "",
        "| feature | AUPRC | AUROC | n_pos | n_neg |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name in ("coverage", "composition", "topology", "pe"):
        row = feat[name]
        lines.append(
            f"| {name} | {row['auprc']:.3f} | {row['auroc']:.3f} | {row['n_pos']} | {row['n_neg']} |"
        )
    shuffle = test["shuffle_coverage"]
    lines.extend(
        [
            f"| coverage vs shuffled labels | {shuffle['auprc']:.3f} | {shuffle['auroc']:.3f} | {shuffle['n_pos']} | {shuffle['n_neg']} |",
            "",
            "Logistic and gradient-boosted trees were trained on the independent train community (all pair features, no strain id) and scored on the independent test community:",
            "",
        ]
    )
    for name, row in test.get("models", {}).items():
        lines.append(
            f"- {name}: AUPRC {row['auprc']:.3f}, AUROC {row['auroc']:.3f}."
        )
    covary_f = covary["features"]
    lines.extend(
        [
            "",
            "## 6. Pairwise compatibility prediction",
            "",
            "Stage 2 (learned edge scorer, sparse compatibility graph) was **not run**. "
            f"The Stage-1 gate did not request it ({metrics['decision']}).",
            "",
            "## 7. Downstream graph assignment",
            "",
            "Stage 3 (Leiden / label propagation vs coverage assignment vs oracle edges) was **not run**.",
            "",
            "## 8. Robustness and leakage",
            "",
            "- Features are coverage, tetranucleotide, GC, degree, BFS distance, PE counts. Strain names and genome ids are not inputs.",
            "- Train and test are independent read draws of the same three genomes. A held-out species was not used; hard negatives are other strains of *E. coli*.",
            f"- Co-varying schedule coverage AUPRC {covary_f['coverage']['auprc']:.3f}, PE {covary_f['pe']['auprc']:.3f}, topology {covary_f['topology']['auprc']:.3f}. "
            "Near-identical abundance trajectories are unidentifiable from coverage; a confident assignment there would be a failure.",
            "- Scale cap: 60 kb core windows, not full chromosomes. If the packed counter had OOMed on complete genomes this is the documented fallback.",
            "",
            "## 9. Failure modes",
            "",
            "- Coverage covariance is MAG binning. If it works, rewiring is unnecessary.",
            "- Topology through shared core does not name the strain.",
            "- PE insert 400 bp does not span a 4 kb disconnected island to a distant SNP.",
            "- Co-varying strains are unidentifiable without physical linkage.",
            "- Idea 11: learned edges from the same vectors are kNN smoothing.",
            "",
            "## 10. Recommended next step",
            "",
        ]
    )
    if metrics["decision"] == "CONDITIONAL GO" and "pairwise scorer" in metrics["reason"].lower():
        lines.append(
            "Stage 2: a small calibrated pairwise scorer, still no GNN, on a held-out genome."
        )
    else:
        lines.append(
            "Stop. Do not train a GNN. Do not add compatibility edges. "
            "The remaining graph project in this repo is still the 2023 de Bruijn GNN boundary paper, not accessory-to-core rewiring."
        )
    lines.extend(
        [
            "",
            "## Gate (frozen)",
            "",
            f"- Coverage AUPRC ≥ {COV_SOLVES:.2f}: NO-GO, coverage already solves it.",
            f"- Coverage and extras < {NO_SIGNAL:.2f}: NO-GO, no signal.",
            f"- Coverage in [{NO_SIGNAL:.2f}, {COV_SOLVES:.2f}) and PE or topology adds ≥ {EXTRA_MARGIN:.2f}: CONDITIONAL GO to Stage 2.",
            f"- Measured independent coverage AUPRC: {cov_ap:.3f}.",
            "",
            f"Runtime {metrics['seconds']:.1f} s.",
            "",
        ]
    )
    path = outdir / "REPORT.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
