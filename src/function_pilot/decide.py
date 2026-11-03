"""Pre-registered decision rule. Cutoffs were fixed before test scores existed."""

from __future__ import annotations

from function_pilot.config import AMI_EMBEDDING_MARGIN, AMI_LENGTH_GAP


MIN_AUPRC_GAIN = 0.03
MIN_TEST_PROTEINS = 100
MIN_REALISTIC_MAPPED = 0.30


def decide(
    a_macro_auprc: float,
    b_macro_auprc: float,
    shuffle_macro_auprc: float,
    n_test_proteins: int,
    realistic_gain: float | None,
    realistic_mapped_fraction: float,
) -> tuple[str, str]:
    """Return GO / CONDITIONAL GO / NO-GO and a one-paragraph reason.

    Graph context helps only if oracle-mapped held-out-family macro-AUPRC of B
    beats the sequence-only baseline by MIN_AUPRC_GAIN, the shuffled graph does
    not, and at least MIN_TEST_PROTEINS test proteins are scored.
    """
    if n_test_proteins < MIN_TEST_PROTEINS:
        return (
            "CONDITIONAL GO",
            "The oracle test set has fewer than "
            f"{MIN_TEST_PROTEINS} proteins, so the graph comparison is not estimable.",
        )
    gain = b_macro_auprc - a_macro_auprc
    shuffle_gain = shuffle_macro_auprc - a_macro_auprc
    context_helps = gain >= MIN_AUPRC_GAIN and shuffle_gain < MIN_AUPRC_GAIN
    if not context_helps:
        if gain >= MIN_AUPRC_GAIN and shuffle_gain >= MIN_AUPRC_GAIN:
            return (
                "NO-GO",
                "B beats sequence-only, but a degree-preserving shuffle matches that gain, "
                "so the improvement is not specific to STRING associations.",
            )
        return (
            "NO-GO",
            "STRING neighbour features do not beat the sequence-only baseline by the "
            f"pre-registered margin of {MIN_AUPRC_GAIN:.2f} macro-AUPRC on held-out families.",
        )
    deployable = (
        realistic_gain is not None
        and realistic_gain >= MIN_AUPRC_GAIN
        and realistic_mapped_fraction >= MIN_REALISTIC_MAPPED
    )
    if deployable:
        return (
            "GO",
            "Neighbour context beats sequence-only on held-out families, the shuffled "
            "graph does not, and realistic (train-only) mapping recovers the same margin "
            f"on at least {MIN_REALISTIC_MAPPED:.0%} of fragments. A GNN is not required "
            "to capture this gain.",
        )
    return (
        "CONDITIONAL GO",
        "Oracle mapping to the parent STRING node shows a graph-context gain, but "
        "realistic mapping of fragments without parent identity does not meet the "
        "pre-registered deployability rule. This is a diagnostic, not a method for "
        "novel metagenomic fragments. Do not train a GNN until mapping is solved.",
    )


def decide_candidates(
    gate_passed: bool,
    gate_reason: str,
    unseen_parent_recall_at_k: float,
    unseen_empty_fraction: float,
    go_gain: float | None,
    shuffle_go_gain: float | None,
) -> tuple[str, str]:
    """Decision for the candidate-weighted graph. Failure modes are named."""
    if not gate_passed:
        if unseen_empty_fraction > 0.5:
            mode = "poor candidate retrieval"
        elif unseen_parent_recall_at_k == 0.0 and "shuffle" in gate_reason:
            mode = "uninformative STRING edges or diffuse candidate weights"
        else:
            mode = "association recovery below the pre-registered gate"
        return (
            "NO-GO",
            f"{mode}: {gate_reason}. Do not train a GNN. Do not run GO prediction as a success claim.",
        )
    if go_gain is None:
        return (
            "CONDITIONAL GO",
            "Association recovery passed on unseen fragments, but GO prediction was not run.",
        )
    if go_gain >= MIN_AUPRC_GAIN and (shuffle_go_gain is None or shuffle_go_gain < MIN_AUPRC_GAIN):
        return (
            "GO",
            "Candidate-weighted STRING context beats sequence-only on unseen fragments "
            "and a shuffled graph does not. Neighbour aggregation is enough; a GNN is not justified yet.",
        )
    if go_gain >= MIN_AUPRC_GAIN:
        return (
            "NO-GO",
            "GO gain on unseen fragments is matched by a shuffled candidate graph, so it is not STRING-specific.",
        )
    return (
        "CONDITIONAL GO",
        "The candidate graph recovers associations, but it does not improve GO prediction "
        f"by {MIN_AUPRC_GAIN:.2f} macro-AUPRC. Mapping is no longer the sole bottleneck.",
    )


def decide_catalog(
    tophit_macro_auprc: float,
    neighbor_macro_auprc: float,
    shuffle_macro_auprc: float,
    tophit_cov80: float,
    neighbor_cov80: float,
    n_test: int,
) -> tuple[str, str]:
    """Catalog GO on real ORFs: neighbour transfer vs top-hit transfer.

    Cutoffs were fixed before test scores existed. A GNN is not trained on any outcome.
    """
    if n_test < MIN_TEST_PROTEINS:
        return (
            "CONDITIONAL GO",
            "The catalog test set has fewer than "
            f"{MIN_TEST_PROTEINS} ORFs, so the graph comparison is not estimable. "
            "Do not train a GNN.",
        )
    gain = neighbor_macro_auprc - tophit_macro_auprc
    shuffle_gain = shuffle_macro_auprc - tophit_macro_auprc
    coverage_up = neighbor_cov80 > tophit_cov80
    if gain >= MIN_AUPRC_GAIN and shuffle_gain >= MIN_AUPRC_GAIN:
        return (
            "NO-GO",
            "Neighbour GO beats top-hit transfer, but a degree-preserving shuffle matches "
            "that gain, so the improvement is not specific to STRING associations. "
            "Do not train a GNN. This annotation idea is done.",
        )
    if gain >= MIN_AUPRC_GAIN and coverage_up and shuffle_gain < MIN_AUPRC_GAIN:
        return (
            "GO",
            "STRING neighbour GO beats top-hit transfer by the pre-registered margin, "
            "coverage at precision 0.8 rises, and a shuffled graph does not match. "
            "Neighbour aggregation is enough; do not train a GNN.",
        )
    if gain >= MIN_AUPRC_GAIN and shuffle_gain < MIN_AUPRC_GAIN:
        return (
            "CONDITIONAL GO",
            "Neighbour GO beats top-hit on macro-AUPRC, but coverage at precision 0.8 "
            "does not rise. Do not train a GNN.",
        )
    return (
        "NO-GO",
        "STRING neighbour GO does not beat top-hit transfer by "
        f"{MIN_AUPRC_GAIN:.2f} macro-AUPRC on real catalog-mapped ORFs. "
        "Do not train a GNN. This annotation idea is done.",
    )


def decide_representation(
    esm_ami_50: float,
    esm_ami_200: float,
    mmseqs_ami_50: float,
    kmer_ami_50: float,
    n_proteins: int,
) -> tuple[str, str]:
    """ESM-2 50-vs-200 clan AMI. Cutoffs were fixed before test scores existed.

    A GNN or H-net is not trained on any outcome.
    """
    if n_proteins < MIN_TEST_PROTEINS:
        return (
            "CONDITIONAL GO",
            "Fewer than "
            f"{MIN_TEST_PROTEINS} proteins have a clan label, so the 50-vs-200 "
            "representation gap is not estimable. Do not train H-net or a GNN.",
        )
    length_gap = esm_ami_200 - esm_ami_50
    mmseqs_matches = esm_ami_50 - mmseqs_ami_50 < AMI_EMBEDDING_MARGIN
    kmer_matches = esm_ami_50 - kmer_ami_50 < AMI_EMBEDDING_MARGIN
    if length_gap < AMI_LENGTH_GAP:
        return (
            "NO-GO",
            "ESM-2 clan AMI on 50 aa crops is not at least "
            f"{AMI_LENGTH_GAP:.2f} below AMI on 200 aa crops of the same proteins "
            f"(drop {length_gap:.3f}). Tokens are not the bottleneck. "
            "Do not train H-net or a GNN.",
        )
    if mmseqs_matches:
        return (
            "NO-GO",
            "A 50 aa length drop exists, but MMseqs2 is within "
            f"{AMI_EMBEDDING_MARGIN:.2f} AMI of ESM-2, so learned embeddings are "
            "unnecessary. Do not train H-net or a GNN.",
        )
    if kmer_matches:
        return (
            "NO-GO",
            "A 50 aa length drop exists, but 3-mer composition is within "
            f"{AMI_EMBEDDING_MARGIN:.2f} AMI of ESM-2. Do not train H-net or a GNN.",
        )
    return (
        "CONDITIONAL GO",
        "ESM-2 clan AMI drops by at least "
        f"{AMI_LENGTH_GAP:.2f} from 200 aa to 50 aa crops, and neither MMseqs2 "
        "nor 3-mer composition closes the 50 aa gap. Adaptive tokens remain "
        "untested. Do not train H-net or a GNN in this experiment.",
    )
