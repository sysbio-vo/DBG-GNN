# Candidate-weighted fragment graph

STRING v12.5 taxid 272620 (MGH 78578): 4,776 proteins, 108,286 undirected associations at combined_score ≥ 400.
GO: QuickGO GAF, almost all IEA; 3,292 proteins with propagated MF (68.9%). Ontology go-basic.obo 2026-07-26.
Splits: MMseqs 30% protein clusters, 70/10/20; 27,510 fragments (50/100/200 aa). All fragments of a protein stay together.
Parent protein IDs were not used to retrieve candidates or to build W.
Recovering STRING pairs with a STRING-derived W is a consistency diagnostic, not independent biology.

**NO-GO** — poor candidate retrieval: unseen W AUPRC 0.519 vs shuffle 0.501 (Δ 0.019, need 0.05) and vs best baseline 0.516 (Δ 0.007, need 0.03). Do not train a GNN. Do not run GO prediction as a success claim.

## Candidates

- Covered (all catalog sequences): empty 0.000, mean |C| 3.18, parent recall@1 0.999, recall@20 1.000. This is catalog retrieval.
- Unseen (train sequences only): empty 0.745, mean |C| 1.45, parent recall@20 0.000 (parent is absent from the DB), mean top-1 weight 0.692.
- Length strata (unseen empty): 50 empty=0.87, 100 empty=0.75, 200 empty=0.59
- Nearest-train pident bins (unseen n): <30=375, 30-50=884, 50-70=118, >=70=2, empty=4039

## Fragment graph (test fragments)

- Unseen W edges 78331, overlap pairs 33948, both 28234. Isolated fraction 0.751.
- Informative-candidate fraction 0.255. Degree-bias Pearson 0.292.

## Association recovery (distinct parents only)

| setting | W AUPRC | W AUROC | W P@100 | shuffled | top-hit | 3-mer Jaccard | n_pos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| covered | 1.000 | 1.000 | 1.000 | 0.520 | 1.000 | 0.516 | 195601 |
| unseen | 0.519 | 0.518 | 1.000 | 0.501 | 0.513 | 0.516 | 195601 |

Gate: **False** — unseen W AUPRC 0.519 vs shuffle 0.501 (Δ 0.019, need 0.05) and vs best baseline 0.516 (Δ 0.007, need 0.03)

Covered recovery is catalog-hit, not generalisation: retrieving the parent makes W ≈ S(parent_i, parent_j).
Unseen P@100 can be high while AUPRC stays near chance when most positives have empty C and therefore W=0.

## Function prediction

Skipped: association gate failed.

## Research questions

1. Parent among top-K without using the id? Covered recall@20 1.000. Unseen 0.000.
2. Meaningful source-protein associations? Unseen W AUPRC 0.519 vs shuffle 0.501.
3. Beat top-hit and sequence similarity? Top-hit 0.513, Jaccard 0.516.
4. GO beyond sequence-only? skipped.
5. Persist in reference-unseen? The GO claim, if any, is unseen-only.
6. Robust to ablation/randomisation? Unseen shuffled association 0.501.
7. Fragments with informative C? Unseen non-empty 0.255, mean top-1 weight 0.692.
8. GNN justified? Only if C helps and still fails on fragments that already have informative candidates. Not trained.
9. Next experiment: pyrodigal calls on a shallow assembly with the same retrieve+W protocol, no synthetic windows of catalog proteins.

q values are temperature-scaled bit-score weights, not calibrated probabilities.
STRING combined_score ≥ 400. One species. IEA labels.