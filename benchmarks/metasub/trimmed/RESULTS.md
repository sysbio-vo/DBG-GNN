# Adapter-first rerun: outcome (2026-12-01)

Completed with `run_all.sh` (originally `run_rerun.py`) (log: `output/run_rerun.log`). Everything except read
preprocessing is unchanged. A control rerun of the original sweep on the original graphs
reproduced the published metrics, predictions and loss curves bit-for-bit on this machine,
so differences below come from adapter trimming alone.

## Preprocessing
- 13,139,921 candidate pairs screened; 11,758,600 passed fastp; 7,803,384 passed fastp + host screen;
  100,000 retained per swab (6.4 M total).
- Median fraction of reads with adapter trimmed per batch: 31% (range 19–75%).
- Median 5-mer strand asymmetry (spectrum vs its reverse complement) fell from 0.086 to 0.0038:
  adapter read-through had been adding a large, strand-specific technical signal.

## Held-out accuracy (correct / 64)
| Model | Original | Trimmed |
|---|---|---|
| LR 4-mers | 41 | 38 |
| LR 5-mers (reference) | 40 | **46** |
| LR 6-mers | 42 | **52** |
| GCN 4/2 unit weights | 14 | 14 |
| GCN 4/1 | 26 | 20 |
| GCN 4/2 (primary) | 29 | **26** |
| GCN 5/1 | 21 | 14 |
| GCN 5/2 | 32 | 28 |
| GAT 4/1 | 29 | 32 |
| GAT 4/2 | 26 | 23 |
| GAT 5/1 | 29 | 30 |
| GAT 5/2 | 42 | **17** |

Primary paired contrast (GCN 4/2 − LR 5-mers): original −17.2 pp (95% CI −30.7 to −3.6);
trimmed **−31.3 pp (95% CI −43.2 to −19.7)**. GCN-only correct 2, counts-only correct 22.
Primary GCN macro-F1 0.370 vs counts 0.715. GCN 4/2 identified 0/16 Berlin swabs.
Median primary training loss: 1.387 at epoch 1, 0.957 at epoch 500.
Graph support unchanged: every swab has all 1,024 (k=4) and 4,096 (k=5) edges.
Weighted GCN/GAT range: 21.9%–50.0% (was 32.8%–65.6%).

Outputs: `output/results/`, `output/comparison/`, `output/figures/`
(Fig-1, Fig-2, Fig-S1 regenerated with the manuscript's `plot_benchmark.py`; Fig-S2 is new).

## Step 3: does k=11 topology carry city signal beyond counts? (`large_k_baselines.py`)
Kernel-form L2 logistic regression; C tuned by inner location-fold CV; the paper's 5- and 6-mer
models reproduced 64/64 benchmark predictions (implementation anchor).

| Representation | Correct / 64 |
|---|---|
| paper 5-mer / 6-mer (max-scaled, C=1) | 46 / 52 |
| tuned log-standardised counts, 4/5/6/8/10-mers | 54 / 54 / 53 / 54 / 54 |
| counts of 12-mers (= k=11 graph edge weights) | 49 |
| presence of 12-mers (= k=11 graph topology) | 45 |
| counts + presence, 12-mers | 47 |
| presence of 10-mers (= k=9 topology, nearly saturated) | 27 |
| FracMinHash 21-mer Jaccard / abundance cosine | 51 / 56 |

Paired differences (site bootstrap, 95% CI): topology vs its edge weights at k=11, -6.2 pp
(-12.7 to -1.5; topology alone correct for 0 swabs); adding topology to counts, -3.1 pp
(-8.3 to 0.0; 0 swabs gained); 12-mer counts vs 6-mer counts, -6.2 pp (-14.5 to +2.5);
sketch cosine vs 6-mer counts, +4.7 pp (-5.3 to +14.8).
Caveat: C chose the grid maximum (1e5) for the 12-mer and sketch models, i.e. nearly
unregularised (max-margin-like) fits; five of six flowcells hold one city, so all of these
classifiers may partly learn sequencing batch.

## Minimizer-graph GCN (`minimizer_graphs.py`, `minimizer_gnn.py`; finished 2026-12-01)
Graphs: m=6, w=10 window minimizers (2,987 nodes shared by all swabs; edges = consecutive minimizers
on a read, kept if seen >= 2 times, about 520k per swab). The GCN gets a learned per-minimizer embedding
scaled by the swab's standardised abundance; 3 residual GCN layers, 200 epochs, 3 seeds, all fixed in advance.
Output: `output/minimizer_gnn_m6w10_identity/`, `output/minimizer_baselines_m9w11/`.

| Model (64 swabs) | Correct |
|---|---|
| linear, standardised minimizer counts | 52 |
| linear, cosine on node / edge counts (m=6) | 50 / 50 |
| linear, cosine on node / edge counts (m=9, w=11) | 51 / 51 |
| GCN, real read adjacency (3-seed ensemble; seeds 33/38/34) | 39 |
| GCN, adjacency with node labels permuted (seeds 38/43/37) | 43 |
| GCN, no edges (seeds 35/31/37) | 32 |

All GCNs fit the training folds (final training accuracy 0.94-1.00). Paired differences:
real vs permuted -6.2 pp (-15.8 to +3.0); real vs no edges +10.9 pp (+0.1 to +22.3);
GCN vs the linear model on the same node signal -20.3 pp (-30.0 to -10.3); edge vs node counts
(linear) +0.0 pp at both m=6 and m=9. Message passing helps the GCN, but a random wiring helps
as much: the benefit is smoothing/regularisation, not the reads' adjacency.
At m=9 (about 164k nodes) a GCN without node identity could not fit even the training swabs
(training accuracy about 25%), so only linear models were run there.

## Batch check: Sacramento vs Santiago within flowcell H75CGCCXY (`within_flowcell.py`)
The only flowcell holding two cities (16 Sacramento, 11 Santiago). Same location folds and tuning;
always predicting Sacramento gives 16/27.

| Representation | Correct / 27 | Balanced accuracy |
|---|---|---|
| tuned 6-mer counts | 25 | 0.92 |
| 12-mer counts / presence | 21 / 21 | 0.73 / 0.73 |
| FracMinHash 21-mer cosine / Jaccard | 17 / 16 | 0.55 / 0.50 |

The sketch kernel, the best 64-swab model (56/64), is at chance within one flowcell, so its lead in
the main benchmark plausibly reflects sequencing batch. 6-mer composition separates the two
cities within a flowcell (library-prep or collection-year batch cannot be excluded with this metadata).

## Shared k=31 graph (`pooled_dbg.py`; finished 2026-12-02)
One compacted graph per outer fold from the training swabs only (ggcat, k=31, k-mers seen >= 2 times):
about 4.4M unitigs from 236-249M 31-mers, 3.0-3.2M links; 3.1-3.3M connected components, about 70% of
unitigs isolated. About half of each held-out swab's 31-mers (median 0.495) fall in the training graph.
Output: `output/pooled_dbg/` (metrics, predictions, choices, summary).

| Representation | Correct / 64 | Log-loss | Sac vs Santiago in one flowcell (/27; log-loss) |
|---|---|---|---|
| 31-mer counts, FracMinHash 1/20 of the graph's k-mers | 58 | 0.333 | 23; 0.395 |
| unitig coverage | 57 | 0.235 | 25; 0.163 |
| same 31-mers, random groups of unitig sizes | 53 | 0.590 | 23; 0.277 |
| smoothed over the unitig graph, 1-8 steps (real) | 57 | 0.254-0.281 | 25; 0.156-0.159 |
| smoothed over the permuted graph | 57 | 0.234-0.236 | 25; 0.157-0.159 |
| connected components | 56 | 0.492 | 17; 0.515 |
| random groups with component sizes | 57 | 0.248 | 25; 0.223 |
| reference: tuned 6-mer counts / 21-mer sketch cosine | 53 / 56 | 0.470 / 0.716 | 25 / 17 |

Paired differences (64 swabs): unitig vs random groups +6.2 pp (+1.5 to +12.5); unitig vs 31-mers
-1.6 pp (-6.1 to +3.1); smoothing vs no smoothing and real vs permuted smoothing 0.0 pp (identical
predictions; inner CV chose no smoothing in 4 of 5 folds); components vs random +/-1.6 pp.
Within the flowcell: unitig vs random groups +7.4 pp (0.0 to +19.8); components vs random -29.6 pp.

Reading: (1) compaction into unitigs is a useful graph-derived feature grouping: it keeps the accuracy of
the k-mers it summarises with 50x fewer features and better calibration, and random groups of the same
k-mers do worse, also within one flowcell. (2) Message passing over the shared graph adds nothing, and the
permuted graph is as good. (3) Connected components, like 21-mer sketches, track sequencing batch.
Caveat: the 31-mer baseline is subsampled (1/20), so unitig vs 31-mer is not like for like; random groups is.

## Depth curve, k=11 topology (`depth_curve.py`; finished 2026-12-02)
First d pairs of each swab in a fixed random order. Jaccard of 12-mer sets (= k=11 edge sets) between two
halves of one swab (d/2 pairs each) and between half-swabs of different swabs. Output: `output/depth_curve/`.

| Pairs | 12-mers present (median, of 16.7M) | same-city minus diff-city Jaccard | same-swab minus same-city | counts_6 / counts_12 / presence_12 (/64) |
|---|---|---|---|---|
| 12,500 | 15% | 0.0061 | 0.0115 | 53 / 41 / 43 |
| 25,000 | 25% | 0.0080 | 0.0164 | 53 / 44 / 44 |
| 50,000 | 41% | 0.0095 | 0.0218 | 53 / 46 / 45 |
| 100,000 | 60% | 0.0100 | 0.0263 | 53 / 49 / 45 |

Presence minus counts (12-mers): +3.1, 0.0, -1.6, -6.2 pp. With depth the k=11 graph approaches
saturation, the city gap in topology plateaus, and counts improve while topology does not; deeper
sequencing would push k=11 toward the complete-graph regime seen at k=4-5.

## Full 31-mer baseline and log-loss contrasts (`kmer31_full.py`, `logloss_contrast.py`; 2026-12-02)
All solid 31-mers of each training graph (236-249M features, median 5.4M distinct per swab), no subsampling:
58/64 (log-loss 0.338); within flowcell 23/27 (0.396). Identical per-swab correctness to the 1/20 subsample,
so subsampling did not matter. Paired site bootstrap of per-sample log-loss (negative = first is better):
- unitig - all 31-mers: -0.103 (-0.175 to -0.035); within flowcell: -0.232 (-0.326 to -0.119)
- unitig - random groups: -0.354 (-0.620 to -0.159); within flowcell: -0.114 (-0.192 to -0.064)
Accuracy: unitig vs all 31-mers -1.6 pp (-6.1 to +3.1); within flowcell +7.4 pp (0.0 to +16.3).
Reading: compacting 31-mers into unitigs (about 50x fewer features) keeps accuracy and gives reliably better
calibrated predictions, also within one sequencing batch; random grouping of the same k-mers does not.
Within flowcell, unitig vs tuned 6-mer counts (paired site bootstrap): accuracy 0.0 pp (-12.2 to +11.1; each
right on one swab the other missed), log-loss +0.052 (-0.114 to +0.252): no detectable difference.
All 31-mers vs 6-mers: accuracy -7.4 pp (-20.4 to +5.1), log-loss +0.284 (+0.150 to +0.406): 31-mers are
worse calibrated than 6-mer composition within one batch.

## Fragment- and coverage-link message passing on the shared k=31 graph (pairlink_dbg.py)

Output: `output/pairlink_dbg/` (summary.json, choices.csv). Links from training swabs only.
Fragment links: unitigs hit by one read pair in >= 2 training swabs (~0.87M per fold; 66% of unitigs
still isolated). Coverage links: 10 nearest by Pearson r of log coverage, r >= 0.5, among unitigs in
>= 10 training swabs (~92k eligible, ~0.91M links, 2% of unitigs linked). "both" = mean of the two
propagation operators. Steps r in {1,2,4,8}; `_cv` = r (or no smoothing) by inner CV.

| model (cv) | benchmark correct | log-loss | permuted twin log-loss | flowcell correct | log-loss | permuted |
|---|---|---|---|---|---|---|
| unitig (no smoothing) | 57/64 | 0.235 | – | 25/27 | 0.163 | – |
| pairlink | 57/64 | 0.238 | 0.236 | 25/27 | 0.157 | 0.157 |
| covlink | 57/64 | 0.248 | 0.234 | 25/27 | 0.152 | 0.163 |
| both | 57/64 | 0.251 | 0.236 | 25/27 | 0.159 | 0.158 |

Pre-declared criterion (real cv log-loss < permuted cv log-loss overall AND within flowcell):
not met for any graph. All accuracy contrasts 0.0 pp (identical correctness). More smoothing steps
raised benchmark log-loss monotonically on real graphs (both_r8 55/64, 0.295) while permuted graphs
stayed at ~0.234. Only covlink lowered within-flowcell log-loss (0.152 vs 0.163), not overall.
Conclusion: no linkage rule tested makes message passing useful; consistent with the minimizer GCN
and SGC results.

## Penalty-grid boundary check (penalty_grid.py)

Output: `output/penalty_grid/`. Same out-of-fold evaluation with C grid 1e-2..1e8 instead of
1e-2..1e5, on saved kernels (step-3, full 31-mer, shared-graph). Correct counts unchanged for every model
on the benchmark except jaccard_21 (51 -> 52/64), and unchanged for every model within the flowcell.
Log-loss changes are small and do not reverse any reported contrast (e.g. unitig 0.235 -> 0.252,
all 31-mers 0.338 -> 0.319, random groups 0.590 -> 0.820). Conclusions unchanged.

## Primary GCN with standardised inputs (dbg_gcn_fixed.py)

Output: `output/dbg_gcn_fixed/`. Reimplementation of the colleague's "standardisation fix" (their
code is now in `../pooled_standardisation/`; see the revision experiments below): node features = [z-scored log1p depth-normalised k-mer count (training-fold
stats), sub-2-mer composition z-scored over nodes]; published edges/weights, GCN_MLP, Adam lr 0.01,
500 full-batch epochs; 10 seeds. Controls: node-label-permuted edges, no edges.

| k | real (mean per seed, ensemble) | permuted | no edges | tuned counts |
|---|---|---|---|---|
| 4 | 41.7, 43 | 41.5, 42 | 42.4, 44 | 54 |
| 5 | 42.0 (40-46), 44 | 39.1, 40 | 42.3, 43 | 54 |

Trains now (median train accuracy 0.90; published: loss 1.39 -> 0.96). k=5 contrasts (ensemble):
real - no edges +1.6 pp [-6.6, +9.5]; real - permuted +6.2 [0.0, +12.4]; real - tuned counts -15.6
[-26.1, -5.4]. Our version reaches ~66%, below the colleague's reported ~79% (50.7/64); either way
the GCN stays below tuned regression and edges add nothing beyond the node-only model.

## Surface and batch confounding (`surface_confounding.py`; 2026-12-17)
Curated MetaSUB metadata (`surface`, `surface_material`) for the 64 swabs, cohort folds, paired
site-within-city bootstrap (seed 2020, 10,000 resamples). Output: `output/surface_confounding/`.

| Nuisance variable | Levels | Cramer's V (bias-corrected; shuffled mean) | U(city given it) | That variable alone |
|---|---|---|---|---|
| Surface type | 12 | 0.793 (0.691; 0.416) | 0.713 | 40/64 (62.5%, 52.3-72.9) |
| Surface material | 7 | 0.665 (0.604; 0.307) | 0.458 | 39/64 (60.9%, 51.5-70.3) |
| Surface type + material | 22 | 0.895 (0.701; 0.577) | 0.843 | 41/64 (64.1%, 51.6-76.1) |
| Flowcell | 6 | 0.853 (0.826; 0.279) | 0.794 | 53/64 (82.8%, 73.5-92.2) |

Permutation p = 0.0001 (the smallest attainable with 10,000 shuffles) for every variable. The table is
sparse (mean expected cell count 1.3 for surface type), so the plain V is inflated: Bergsma's correction
and the mean V of shuffled labels are given for scale, and U is a plug-in estimate with the same upward
bias, which is why surface+material scores highest on V and U while adding almost nothing to accuracy.

Surface type alone therefore identifies more cities than the primary GCN (26/64) but fewer than 6-mer
counts (53/64) or unitig coverage (57/64); the sequencing batch is the stronger nuisance variable.
41/64 swabs sit in a surface type that occurs in more than one city.

Holding surface fixed (kiosks: 9 New York, 8 Sacramento; guessing the commonest city gives 9/17),
models fitted on the full benchmark and re-scored on that stratum still identify the city: 5-mer counts
16/17, 6-mer counts 16/17, unitig coverage 16/17, 12-mer counts and presence 17/17, 21-mer cosine 16/17,
primary GCN 9/17. So the city signal is not only surface type. Those two cities sit on different
flowcells, so the stratum controls surface but not batch, and `within_flowcell.py` controls batch but not
surface: holding both fixed leaves 8 swabs (6 Sacramento, 2 Santiago, baseline 6/8), too few to inform.

## Revision experiments (2026-12-23 and 24)
Output: `output/revision/`; plan and amendments in `PLAN.md` there, all paired tests in `comparisons.csv`.
Correct of 64; ten-seed ensembles for k = 4-5, three seeds for k = 31.

| GCN | k | Real edges | Permuted | No edges | Regression |
|---|---|---|---|---|---|
| Standardised inputs, tuned by log-loss (planned rule) | 5 / 4 | 33 / 30 | 33 / 28 | 34 / 36 | 54 / 54 |
| Same, tuned by accuracy (post hoc), up to 500 epochs | 5 / 4 | 42 / 43 | 40 / 41 | 44 / 42 | 54 / 54 |
| Same, up to 2,000 epochs | 5 / 4 | 46 / 46 | 41 / 44 | 45 / 41 | 54 / 54 |
| Pooled standardisation, edge weights only | 5 / 4 | 52 / 52 | 53 / 54 | - | 53 / 54 on (k+1)-mers |
| Pooled standardisation, node abundances | 5 / 4 | 48 / 48 | 52 / 52 | 51 / 51 | 53 / 54 on (k+1)-mers |
| Shared graph, connected unitigs | 31 | 58 | 59 | 61 | 60 on the same unitigs |

- `fixed_gcn.py` unmodified on these graphs: 53 (k = 5) and 52 (k = 4). The pooled-standardisation GCN does not differ
  detectably from regression in accuracy (p = 1.0 and 0.63) but has higher log-loss (+0.47 [0.07, 1.02], +0.53 [0.08, 1.17]).
  It was adopted after its held-out scores on these swabs were known, which favours the GCN.
- No network did detectably better with real edges than with both permuted and absent ones. One partial advantage, lower
  log-loss than permuted edges at k = 5 with up to 500 epochs (-0.78 [-1.45, -0.21]), was gone with up to 2,000 (+0.43 [-0.02, 0.91]).
- With up to 2,000 epochs, 15 of 30 chosen settings used 2,000, the longest tested.
- Unitigs had lower log-loss than all 20 random groupings (difference from their mean -0.349 [-0.606, -0.158]); accuracy
  57 vs 53-54, not significant for any grouping (p = 0.125-0.25).
- `k31_gcn_accuracy.py` (settings chosen by accuracy, sensitivity check) gives 58 real, 60 permuted and 61 without links. It retrains on
  the GPU, which is not bit-for-bit repeatable, so probabilities can shift slightly between runs.
