# Graph-assisted GO annotation pilot

Organism: Klebsiella pneumoniae subsp. pneumoniae MGH 78578 (STRING taxid 272620, v12.5).
Task: GO molecular-function multi-label prediction on sequence fragments.
A parent protein's annotation is a weak label for every fragment.
This is one bacterial species. It does not establish generalisation across species or realistic metagenomes.

## Decision

**CONDITIONAL GO** — Oracle mapping to the parent STRING node shows a graph-context gain, but realistic mapping of fragments without parent identity does not meet the pre-registered deployability rule. This is a diagnostic, not a method for novel metagenomic fragments. Do not train a GNN until mapping is solved.

## Data

- STRING proteins: 4776; labeled with propagated MF: 3292 (0.6893).
- Fragments (≥50 aa, lengths (50, 100, 200)): 27510.
- Sequence clusters (MMseqs 30% id): 2478.
- GO terms after train-only frequency filter (≥5): 403.
- GAF evidence: {'EXP': 4, 'IDA': 7, 'IEA': 19383, 'IPI': 1, 'ISS': 16}.
- OBO: releases/2026-07-26. The HS11286 GAF was not used as labels.
- Graph (combined_score ≥ 400): {'main': 108286, 'neighborhood': 55281, 'no_database': 66154, 'no_database_textmining': 29519, 'no_textmining': 40015, 'shuffled': 108286}.

## Held-out family test (oracle mapping)

Sequence-only A is the better of 3-mer logistic (macro-AUPRC 0.087) and MMseqs homology transfer (0.028): **kmer** at 0.087.
Graph B (3-mer + training-neighbour GO): macro-AUPRC 0.252, micro-F1 0.452, macro-F1 0.139.
Shuffled edges D: macro-AUPRC 0.031.

| method | micro-F1 | macro-F1 | micro-AUPRC | macro-AUPRC | Fmax (diagnostic) | coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| k-mer logistic | 0.320 | 0.012 | 0.285 | 0.087 | 0.304 | 1.000 |
| homology transfer | 0.000 | 0.000 | 0.023 | 0.028 | 0.000 | 0.000 |
| graph B (oracle) | 0.452 | 0.139 | 0.460 | 0.252 | 0.435 | 1.000 |
| shuffled D | 0.259 | 0.017 | 0.216 | 0.031 | 0.265 | 1.000 |

## Stratification (oracle B vs A)

- length 50: n=1941, B macro-AUPRC 0.254. A 0.087.
- length 100: n=1887, B macro-AUPRC 0.251. A 0.111.
- length 200: n=1590, B macro-AUPRC 0.263. A 0.135.
- ≥50% identity to train: n=195, B macro-AUPRC 0.623. A 0.377.
- <50% identity to train: n=5223, B macro-AUPRC 0.249. A 0.076.
- has a labelled training neighbour: n=5394, B macro-AUPRC 0.298. A 0.087.
- no labelled training neighbour: n=24, B macro-AUPRC 0.871. (n too small to interpret)

## Realistic mapping (train sequences only)

Mapped fraction: 0.000. Gain on mapped fragments: NA.
Oracle parent identity is a diagnostic, not a deployable method for novel fragments.

## STRING channel ablations

Ablations drop edges, not channels inside a kept edge. `neighborhood` still weights by combined_score, so database/text-mining can remain on those edges.

- neighborhood: macro-AUPRC 0.243, micro-F1 0.435.
- no_database: macro-AUPRC 0.139, micro-F1 0.401.
- no_database_textmining: macro-AUPRC 0.072, micro-F1 0.326.
- no_textmining: macro-AUPRC 0.117, micro-F1 0.386.

## Split variability

Seeds [20261103, 20261104, 20261105]: A macro-AUPRC ['0.087', '0.082', '0.071'], B ['0.252', '0.205', '0.215'], shuffle ['0.031', '0.034', '0.031'].

Runtime 189.9 s, max RSS 1027.3 MB. Thresholds chosen on validation: {'graph': 0.3, 'homology': 0.05, 'kmer': 0.2, 'shuffle': 0.2}.

## Research questions

1. Dataset sufficient for a valid pilot? **Yes, with limits.** Same-strain GOA covers 0.6893 of STRING proteins after MF propagation. Labels are almost all IEA. One species.
2. Does graph context improve over sequence-only on held-out families? **Yes, under oracle mapping** (B 0.252 vs A 0.087).
3. Robust to channel ablations and random edges? Shuffle 0.031 does not reproduce the gain. Neighborhood-only is 0.243; dropping database and text-mining falls to 0.072.
4. Leakage / homology / oracle identity: IEA labels already encode homology. Oracle mapping assumes parent STRING identity. Realistic train-only mapping recovered no test fragments. A minority of test fragments still have ≥50% identity to train because clustering is greedy.
5. Fraction of fragments processable without parent identity: 0.000.
6. Evidence for learned graph rewiring? **No.** Neighbourhood aggregation already captures the oracle gain; a GNN is not justified.
7. Adaptive tokenisation? **No demonstrated need.** Length-50 and length-200 oracle scores are similar, so the limit is mapping and labels, not tokenisation.
8. Smallest next experiment: the same protocol on a shallow metagenome where fragments are gene calls, not oracle windows of known STRING proteins, and mapping cannot use the parent proteome.
