# GCN with a standardised pooled embedding, and checks of what the graph contributes

This folder holds a second way of making the published de Bruijn GCN train, and a set of fast checks
run with it. It complements `../trimmed/`, which has its own fix (`experiments/dbg_gcn_fixed.py`).
The manuscript does not cite the numbers below, which come from a separate read preparation; they are kept
as a cross-check of its conclusions. The revised manuscript does use this network: `fixed_gcn.py` was run
unmodified on the graphs of `../trimmed/`, and `../trimmed/experiments/gcn_pooled_std.py` adds edge controls
(outputs in `../trimmed/output/revision/`).

Everything here was run on a separate preparation of the same 64 libraries (same cohort and folds,
`data/cohort.csv` is identical to `../cohort.csv`). The scripts also run on the graphs in
`../trimmed/output/` (see "Run on the trimmed benchmark's graphs").

## The fix

The published GCN does not fit its training folds. Every sample has the same nodes, node features and
edges at k = 4–5, so the only sample-specific input is the edge weights, and after three GCN layers and
mean pooling the 32-number vector that reaches the classifier differs between samples by about 1.8% of
its size (`why_not_training.py`).

`fixed_gcn.py` standardises that pooled vector with training-fold statistics before the classifier
head. Two further settings are chosen separately for each held-out fold by cross-validation over the
four remaining station-grouped folds: dropout (0.5 as published, or none) and edge-weight scaling
(maximum 1 as published, or mean 1). Everything else is as published: `GCN_MLP` from `src/model_zoo.py`,
Adam, learning rate 0.01, 500 full-batch epochs, final-epoch predictions, ten seeds.

The count baseline gets the same treatment ("tuned regression"): centred log-ratio of the (k+1)-mer
counts, standardised on the training folds, with C chosen from 0.001, 0.01, 0.1 and 1 by the same
inner cross-validation.

## Read preparation of this data set

- fastp 1.4.0 with `--detect_adapter_for_pe --trim_poly_x --length_required 50`; other defaults.
- Bowtie 2 2.5.5, `--very-sensitive-local`, mates aligned as single reads against the pinned GRCh38
  no-alt index; a pair is dropped if either mate aligns.
- Pairs are visited in the same fixed random order as the parent benchmark; the first 100,000 surviving
  pairs per library are kept.

The main difference from `../trimmed/` is the 50-base minimum read length (mean retained length 128–147
bases per library). The preparation scripts are not included here. `data/logs/<run>.json` records
the counts at each stage, tool versions, options and SHA-256 of the retained reads for every library,
`data/status.tsv` summarises them, and `data/verification.tsv` is an independent check of the final
reads (no read aligns to GRCh38; shortest read 50 bases; strand asymmetry at most 0.0065).

## Contents

| Path | Contents |
|---|---|
| `fixed_gcn.py` | Fixed GCN against published and tuned regression; options `canon` (count both strands) and `log` (also offer log-scaled edge weights) |
| `gcn_potential.py` | Shuffled wiring, abundance on the nodes, learning curve; uses the per-fold settings saved by `fixed_gcn.py` |
| `why_not_training.py` | Diagnostic: size of the between-sample signal at the classifier, and single-change variants |
| `tuned_lr_variants.py` | Tuned regression under different input scalings |
| `graph_saturation.py` | Share of possible k-mers and edges present, k = 5–13 (needs the reads, which are not committed) |
| `data/graphs/` | Per-library 4-, 5- and 6-mer counts built by `src/metasub_graphs.py` from these reads |
| `data/results/` | Published GCN/GAT sweep and count baselines on these reads (`src/metasub_benchmark.py`, unchanged) |
| `data/results_fixed/` | Outputs of `fixed_gcn.py` and `gcn_potential.py`: summaries and per-seed class probabilities |
| `output_logs/` | Run logs of the reported runs |

## Results

Correct predictions of 64, station-held-out folds. Intervals resample stations within city, with the
GCN's correctness averaged over seeds.

Published configurations on these reads (`data/results/metrics.csv`): 4-, 5- and 6-mer regression 40,
43 and 50; primary GCN (k = 4, sub-k = 2) 29.

| | k = 4 (5-mers) | k = 5 (6-mers) |
|---|---|---|
| Fixed GCN, ten seeds | mean 50.2 (48–52) | mean 50.7 (47–53) |
| Tuned regression | 56 | 54 |
| GCN minus tuned regression | −9.1 points (−15.1 to −3.5) | −5.2 points (−10.6 to +0.6) |
| Same, counting both strands (`canon`) | 46.9 against 56: −14.2 (−20.6 to −8.4) | 50.2 against 54: −5.9 (−11.2 to −0.8) |
| Samples the tuned regression misses and the GCN gets right in at least 8 of 10 seeds | 0 | 0 |

Offering log-scaled edge weights to the inner cross-validation at k = 4 did not help (48.0 on average).

Shuffled wiring, ten runs per cell (two random shuffles by five seeds for the shuffles). Each shuffle
is applied identically to all samples.

| Graph given to the fixed GCN | k = 4 | k = 5 | k = 4, both strands |
|---|---|---|---|
| True de Bruijn wiring | 48.1 | 51.1 | 47.4 |
| Edge weights moved to random edges | 49.6 | 50.7 | 48.5 |
| Edges rewired to random target nodes | 49.4 | 49.4 | 48.7 |
| Node features moved to random nodes | 49.1 | 47.7 | 45.4 |
| All node features identical | 28.2 | 29.5 | 32.6 |

Adding each node's k-mer abundance as a node feature gave 50.6 (k = 4) and 51.1 (k = 5); as a
standardised log-ratio, 49.2 and 48.5.

Learning curve, training swabs drawn at random with equal numbers per city, five draws per size:

| Training swabs | k = 4: GCN / tuned regression | k = 5: GCN / tuned regression |
|---|---|---|
| 16 | 36.4 / 44.8 | 36.0 / 45.8 |
| 32 | 43.2 / 54.0 | 45.2 / 54.2 |
| 48 | 46.8 / 55.0 | 48.0 / 54.2 |
| all, about 51 | 50.2 / 56 | 50.7 / 54 |

## Caveats

- The decision to standardise the pooled vector followed a diagnostic (`why_not_training.py`) that
  looked at held-out scores on these same 64 samples. The settings inside the fix were chosen without
  the held-out samples; that one decision was not.
- GPU runs of this model are not bit-for-bit repeatable. The same seeds gave 50.2 in one run and 48.1
  in another at k = 4, so differences of about two samples between ten-run means are noise.
- The k = 5 shuffle and abundance rows come from a run that was stopped before it wrote its JSON; the
  numbers are in `output_logs/gcn_potential_k5.log`.

## Run

From the repository root, with the environment of `../requirements-linux-cu130.txt`:

```sh
T=benchmarks/metasub/pooled_standardisation
python $T/fixed_gcn.py $T/data src 5            # about 25 min on a laptop GPU; K = 4 takes about 10
python $T/gcn_potential.py $T/data src 5        # about an hour; add shuffle, abundance or curve to run one part
python $T/why_not_training.py $T/data src
python $T/tuned_lr_variants.py $T/data 5
```

`fixed_gcn.py` writes into `data/results_fixed/` and overwrites the committed summaries.

### Run on the trimmed benchmark's graphs

The scripts expect a folder with `cohort.csv`, `graphs/` and `results/predictions.csv`:

```sh
D=/path/to/new-folder && mkdir -p $D/results
cp -r benchmarks/metasub/trimmed/output/data/graphs $D/
cp benchmarks/metasub/trimmed/output/data/cohort.csv $D/
cp benchmarks/metasub/trimmed/output/results/predictions.csv $D/results/
python benchmarks/metasub/pooled_standardisation/fixed_gcn.py $D src 5
```
