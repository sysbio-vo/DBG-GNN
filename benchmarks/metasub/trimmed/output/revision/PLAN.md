# Revision experiments: plan fixed before any result was seen (2026-12-23)

Headings and references were reworded for publication on 2026-12-24; plans, criteria, dates and results are unchanged.
The tuned GCN and the random groupings ran first, then the k = 31 GCN.

Cohort, five station-held-out folds, bootstrap (stations within city, 10,000 resamples, seed 2020) and
tuning rule (lowest pooled log-loss over the inner training folds) are those of the manuscript.
Existing outputs are read, never changed. Held-out samples are used for no choice.

## Tuned GCN: `gcn_tuned.py`
GCN with standardised inputs (as dbg_gcn_fixed.py), k = 5 first, then k = 4. Each wiring (real, permuted, no edges)
is tuned separately, with the same grid: learning rate {0.01, 0.003, 0.001} x L2 {0, 1e-3} x dropout {0.5, 0.2},
epochs {50, 100, 200, 350, 500}; 3 seeds averaged per inner fit. Refit with 10 seeds, scored as an ensemble.
Main contrasts: real vs no edges, real vs permuted, real vs tuned regression on the same k-mer counts.

## Random groupings: `random_groupings.py`
20 new random groupings of each training graph's 31-mers with the unitig size distribution, plus the published
one as a check (counts must match the saved ones exactly). Main contrast: log-loss of unitigs minus the mean
log-loss of the 20 groupings, per sample. Also accuracy per grouping, and the same within the shared flowcell.

## GCN on the shared k = 31 graph: `k31_gcn.py`
GCN on the connected part of each fold's shared k = 31 graph (all unitigs with at least one neighbour):
real links, the same links with permuted node labels, no links. Each wiring tuned separately by inner folds, then
3 seeds, scored as an ensemble. Reference: tuned regression on the same unitigs.
Main contrasts: real vs permuted, real vs no edges (accuracy with exact McNemar p, and log-loss with interval).
The graph is said to help only if real links beat BOTH controls in log-loss with intervals excluding zero.

Settings fixed after a check on training samples only (fold 0; no held-out sample scored): learning rate {0.01, 0.003} x
weight decay {0.01, 1}, epochs {3, 5, 10, 20}, width 32, 3 layers, 8 swabs per step. The network reached training
accuracy 1.00 within 10 to 20 epochs. Inner fits use 1 seed.

Checks passed before the runs: stacked GCN training equals the original model (float64, 100 steps, difference < 1e-10);
the k = 31 network on 3-step neighbourhoods equals the whole graph (logit difference < 3e-6, float32); unitig and published
random-group counts of fold 0 are identical to the saved ones (the script stops if any fold differs).

## Amendment, 2026-12-23 18:25: made AFTER the results of the tuned GCN, BEFORE any result of the k = 31 GCN
Under the planned rule (lowest inner log-loss) the tuned GCN fell to 33/64 (k = 5) and 30/64 (k = 4), against 44 and 43
with the published settings. Cause, from the saved inner fits: inner log-loss is lowest after 50-100 epochs, when the network is
barely trained (training accuracy about 0.5-0.6 in most folds), while inner accuracy keeps rising up to 500 epochs. The
rule therefore handicaps the GCN. The planned results stay reported; a second rule is added:
highest pooled inner accuracy, ties broken by lower inner log-loss (`gcn_tuned_accuracy.py`, same fits, grid and final seeds).
The published settings are refitted with the same code as a check. For the tuned GCN this second rule is post hoc.
k = 31 GCN: the same second rule will be applied to the k = 31 inner fits and reported beside the planned one. The
criterion for "the graph helps" is unchanged and must hold under the planned rule; the second rule is a sensitivity analysis.

## Extension, 2026-12-23, after the results of the tuned GCN and the k = 31 GCN: longer training (`gcn_tuned_long.py`)
18 of 30 settings chosen by the accuracy rule used 500 epochs, the longest tested. The full grid is trained again for 2,000 epochs
and scored on the inner folds at 1,000 and 2,000 as well. The accuracy rule (highest inner accuracy, ties by lower inner
log-loss) then chooses among 50, 100, 200, 350, 500, 1,000 and 2,000 epochs; 10 final seeds; same contrasts. No further
extension will be made whatever the outcome: if 2,000 is often chosen, that is reported.

## Second GCN variant, 2026-12-23 23:16, before any of its held-out results on this benchmark's graphs
A co-author's variant (`fixed_gcn.py`, branch pooled-standardisation, d51b2f6) standardises the pooled graph vector and reached about 50-51/64
per seed on separately prepared reads (50-base minimum length), more than our standardised-input GCN. (1) That script is run
unmodified on this benchmark's graphs, k = 4 and 5. (2) `gcn_pooled_std.py` adds the edge controls it lacks: real vs permuted edges with its own inputs, and
real, permuted and no edges when nodes also carry standardised k-mer abundance (without edges its own inputs are the same in every
sample). Each condition tuned separately by its rule (inner accuracy over dropout and edge scaling), 3 inner seeds, 10 final seeds.
Contrasts: accuracy (exact McNemar on ten-seed ensembles) and log-loss with interval; regression on k-mers and on (k+1)-mers. Edges are said to help
only if real edges beat permuted AND absent ones in log-loss with intervals excluding zero. The variant was chosen by its author after seeing held-out
scores on these samples, which favours the GCN; this is to be stated. Checked: same network as fixed_gcn.py (float64, 40 epochs, difference < 1.4e-8).

## Outcome of the second GCN variant, 2026-12-24

Pooled standardisation, ten-seed ensembles, of 64 (gcn_pooled_std.py): edge weights only, real/permuted 52/54 (k=4) and 52/53 (k=5);
with node abundances, real/permuted/none 48/52/51 at both k. fixed_gcn.py unmodified on the same graphs: 52 (k=4) and 53 (k=5).
No contrast against permuted or absent edges reaches p < 0.05 or a log-loss interval below zero. Against (k+1)-mer regression: 54 (p = 0.625) and 53 (p = 1.0),
with higher log-loss for the GCN (+0.53 [0.08, 1.17], +0.47 [0.07, 1.02]). The revised manuscript uses this variant as the tuned GCN.

## Outcome of the longer training, 2026-12-24
Accuracy rule, up to 2,000 epochs, ten-seed ensembles, of 64: real/permuted/none 46/44/41 (k=4) and 46/41/45 (k=5); regression 54 (p = 0.039 at both k).
20 of 30 chosen settings used 1,000 or 2,000 epochs (15 used 2,000, the longest tested). No contrast of real against permuted or absent edges reaches p < 0.05
or a log-loss interval below zero; the k = 5 log-loss advantage over permuted edges seen with up to 500 epochs (-0.78) is gone (+0.43 [-0.02, 0.91]).
Reported in the revised manuscript. No further extension, as planned.
