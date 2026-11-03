# Catalog GO on real Zymo ORFs

Leave-one-species-out on pyrodigal ORFs from a stride-subsampled ERR2984773 metaSPAdes assembly.
Gold is the GO of the mapped Zymo reference protein (via that species' STRING node).
Catalog search and neighbour labels hold out the query species. Parent genomes are gold only.
Yeasts are unused. Labels are mostly IEA. No GNN was trained.

**NO-GO** — STRING neighbour GO does not beat top-hit transfer by 0.03 macro-AUPRC on real catalog-mapped ORFs. Do not train a GNN. This annotation idea is done.

## Data

- Assembly ORFs ≥50 aa: 52353.
- Gold-labeled ORFs: 31810 (mapped fraction 0.6076).
- STRING proteins with propagated MF: 17931.
- Folds: 7. Test ORFs: 31806.
- OBO: releases/2026-07-26. STRING 12.5. Subsample stride 20.

## Weighted-mean test scores

| method | macro-AUPRC | coverage@P0.5 | coverage@P0.8 |
| --- | ---: | ---: | ---: |
| 3-mer logistic | 0.131 | 1.000 | 0.331 |
| top-hit GO | 0.731 | 0.802 | 0.802 |
| neighbour GO | 0.145 | 0.805 | 0.000 |
| shuffled neighbour | 0.023 | 0.000 | 0.000 |

## Per-species folds

| holdout | n | empty | top-hit | neighbour | shuffle | cov80 top-hit | cov80 neighbour |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bacillus_subtilis | 4218 | 0.169 | 0.721 | 0.122 | 0.023 | 0.783 | 0.000 |
| Enterococcus_faecalis | 2685 | 0.100 | 0.610 | 0.132 | 0.026 | 0.700 | 0.000 |
| Escherichia_coli | 5800 | 0.054 | 0.804 | 0.161 | 0.026 | 0.888 | 0.000 |
| Listeria_monocytogenes | 3172 | 0.091 | 0.794 | 0.139 | 0.025 | 0.851 | 0.000 |
| Pseudomonas_aeruginosa | 7474 | 0.320 | 0.614 | 0.146 | 0.020 | 0.655 | 0.000 |
| Salmonella_enterica | 5498 | 0.050 | 0.820 | 0.159 | 0.021 | 0.939 | 0.000 |
| Staphylococcus_aureus | 2959 | 0.133 | 0.769 | 0.137 | 0.024 | 0.821 | 0.000 |

## Length strata

| length | n | top-hit | neighbour |
| --- | ---: | ---: | ---: |
| 50-99 | 11886 | 0.702 | 0.163 |
| 100-199 | 13667 | 0.758 | 0.169 |
| >=200 | 6253 | 0.781 | 0.202 |

## Research questions

1. Does neighbour GO beat top-hit transfer? **NO-GO**
2. Coverage at precision 0.8: top-hit 0.802, neighbour 0.000.
3. A GNN is not trained on this result.
4. *L. fermentum* STRING taxid 1613 had almost no MF labels, so that fold was skipped.

Runtime 1393.9 s, max RSS 1448.9 MB.
