"""Pre-registered Stage-1 gate. Cutoffs were fixed before test scores existed."""

from __future__ import annotations

COV_SOLVES = 0.70
NO_SIGNAL = 0.55
EXTRA_MARGIN = 0.05
MIN_PAIRS = 30


def decide_strain_rewiring(
    coverage_auprc: float,
    pe_auprc: float,
    topology_auprc: float,
    combined_auprc: float,
    n_pos: int,
    n_neg: int,
) -> tuple[str, str]:
    """Independent-abundance accessory-to-core ranking, same-species hard negatives.

    A GNN is not trained on any outcome. Stages 2-4 wait on CONDITIONAL GO.
    """
    if n_pos < MIN_PAIRS or n_neg < MIN_PAIRS:
        return (
            "CONDITIONAL GO",
            "Fewer than "
            f"{MIN_PAIRS} positive or hard-negative pairs, so the coverage "
            "comparison is not estimable. Do not learn compatibility edges.",
        )
    extra = max(pe_auprc, topology_auprc)
    if coverage_auprc >= COV_SOLVES:
        return (
            "NO-GO",
            "Coverage cosine already ranks same-strain accessory-to-core pairs "
            f"at AUPRC {coverage_auprc:.3f} (≥ {COV_SOLVES:.2f}). "
            "Simple co-abundance solves the task. Do not learn compatibility edges.",
        )
    if coverage_auprc < NO_SIGNAL and extra < NO_SIGNAL and combined_auprc < NO_SIGNAL:
        return (
            "NO-GO",
            "Neither coverage, paired-end links, topology, nor the combined "
            f"features reach AUPRC {NO_SIGNAL:.2f} on same-species hard negatives. "
            "The observables do not contain the relationship. Do not learn edges.",
        )
    if (
        NO_SIGNAL <= coverage_auprc < COV_SOLVES
        and extra >= coverage_auprc + EXTRA_MARGIN
    ):
        return (
            "CONDITIONAL GO",
            "Coverage is only moderately informative, and paired-end or topology "
            f"adds at least {EXTRA_MARGIN:.2f} AUPRC. A small pairwise scorer is "
            "justified. Do not train a GNN.",
        )
    return (
        "NO-GO",
        "Coverage is the informative feature and neither paired-end links nor "
        "topology add the pre-registered margin. Do not learn compatibility edges.",
    )
