"""Pre-registered decision rule. Cutoffs were fixed before test scores existed."""

from __future__ import annotations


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
