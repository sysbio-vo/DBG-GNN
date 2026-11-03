"""Pre-registered decision rule for the feasibility study.

The cutoffs are effect sizes, not biological constants. They were fixed before
the Pfam search was interpreted:

* A family-level ambiguity problem is common enough to study when categories
  B and C together are at least 2 percent of proteins with at least 50 residues.
* Context helps when, on gold-labeled B/C genes that have a confidently
  annotated neighbor, neighbor re-ranking beats the top Pfam hit by at least
  0.05 accuracy and the subset has at least 40 genes.
* A GNN advantage requires an additional 0.03 accuracy over the better of the
  neighbor model and the logistic model, on that same subset, in at least
  three quarters of held-out genomes that each contribute at least 5 such genes.

Simpler methods performing within those margins is a NO-GO for a new GNN,
even if context itself helps. That case is reported as NO-GO because the
gain is already captured without message passing. CONDITIONAL GO is reserved
for a real context gain whose GNN comparison could not be estimated.
"""

from __future__ import annotations


MIN_AMBIGUOUS_FRACTION = 0.02
MIN_CONTEXT_GAIN = 0.05
MIN_AMBIGUOUS_N = 40
MIN_GNN_GAIN = 0.03
MIN_GENOMES_WITH_GAIN = 0.75
MIN_GENOME_AMBIGUOUS_N = 5


def decide(
    ambiguous_fraction: float,
    context_gain: float | None,
    ambiguous_n: int,
    gnn_gain: float | None,
    gnn_genome_fraction: float | None,
) -> tuple[str, str]:
    problem = ambiguous_fraction >= MIN_AMBIGUOUS_FRACTION
    context_known = context_gain is not None and ambiguous_n >= MIN_AMBIGUOUS_N
    context_helps = bool(context_known and context_gain >= MIN_CONTEXT_GAIN)
    if not problem and not context_helps:
        return (
            "NO-GO",
            "Family-level competition is uncommon in the evaluated proteins, "
            "and genomic context did not show a practical gain on the ambiguous subset.",
        )
    if context_known and not context_helps:
        return (
            "NO-GO",
            "Where a gold family and a confident neighbor both exist, re-ranking "
            "by neighbors does not beat the top Pfam hit by a practical margin.",
        )
    if not context_known:
        return (
            "CONDITIONAL GO" if problem else "NO-GO",
            "The ambiguous subset is too small to judge whether context helps. "
            "The next experiment is the same benchmark on more held-out genomes, not a new architecture.",
        )
    gnn_known = gnn_gain is not None and gnn_genome_fraction is not None
    if not gnn_known:
        return (
            "CONDITIONAL GO",
            "Context improves family assignment on ambiguous genes, but the GNN comparison was not estimable. "
            "Repeat the same feature-matched comparison once the ambiguous test set is larger.",
        )
    gnn_helps = gnn_gain >= MIN_GNN_GAIN and gnn_genome_fraction >= MIN_GENOMES_WITH_GAIN
    if gnn_helps:
        return (
            "GO",
            "Ambiguity is common enough, context beats the top Pfam hit, and message passing "
            "beats the feature model that sees the same evidence.",
        )
    return (
        "NO-GO",
        "Context can change family calls, but a logistic model or the neighbor score "
        "already captures that gain. Message passing does not add a practical improvement.",
    )
