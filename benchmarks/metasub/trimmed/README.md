# Adapter-trimmed MetaSUB benchmark and graph-structure tests

This folder holds the analysis reported in the manuscript *Do de Bruijn graphs help graph neural
networks predict the city of origin of urban metagenomes? A controlled benchmark*. It reuses the
frozen 64-swab cohort, the five station-held-out folds and the model code of the parent benchmark
(`benchmarks/metasub`, `src/`). Two things change: reads are adapter-trimmed before host screening,
and a set of experiments tests whether graph structure adds information beyond k-mer counts.

## Layout

| Path | Contents |
|---|---|
| `acquisition/` | Download with MD5 check, fastp trimming, strict GRCh38 host screen, 100,000 retained pairs per swab |
| `experiments/` | Count baselines, graph models and controls (one script per analysis; see below) |
| `plotting/` | `make_fig2.py` (Fig. 2 of the revised manuscript), `make_fig3.py` (four-panel version it is drawn from) and `plot_comparison.py` (Fig. S2, before vs after trimming) |
| `run_all.sh` | Runs every step in order, from raw reads to figures and tables |
| `output/` | Committed outputs of the reported run: metrics, held-out predictions, summaries, logs |
| `RESULTS.md` | Analysis log with the numbers behind each result |

The shared model code is in the repository's `src/`: `metasub_graphs.py` (per-swab de Bruijn
graphs), `metasub_benchmark.py` (published GCN/GAT sweep and count baselines) and `model_zoo.py`.
Manuscript figures and tables are indexed in [`../manuscript/README.md`](../manuscript/README.md).

## Experiments

| Script | Output (`output/…`) | Question |
|---|---|---|
| `src/metasub_benchmark.py` | `results/` | Published GCN/GAT configurations and 4–6-mer regression on trimmed reads |
| `compare.py` | `comparison/` | Untrimmed vs trimmed accuracy per model (Fig. 3A, Fig. S2) |
| `large_k_baselines.py` | `large_k_baselines/` | Tuned kernel logistic regression on k = 4–12 counts, k = 11 presence (topology), 21-mer sketches |
| `minimizer_graphs.py`, `minimizer_gnn.py` | `minimizer_gnn_m6w10_identity/`, `minimizer_baselines_m9w11/` | Minimizer-graph GCN with real, shuffled and absent edges |
| `pooled_dbg.py` | `pooled_dbg/` | Shared k = 31 graph per fold (training swabs only): unitig coverage, random 31-mer groups, components, graph smoothing |
| `within_flowcell.py` | `within_flowcell/` | Sacramento vs Santiago within flowcell H75CGCCXY (batch control) |
| `depth_curve.py` | `depth_curve/` | k = 11 edge overlap and accuracy at 12.5k–100k pairs per swab |
| `kmer31_full.py` | `kmer31_full/` | All 31-mers without subsampling, vs unitigs and random groups |
| `pairlink_dbg.py` | `pairlink_dbg/` | Message passing over read-pair and coverage-correlation links between unitigs |
| `penalty_grid.py` | `penalty_grid/` | Widening the regularisation grid to 1e8 (boundary check) |
| `dbg_gcn_fixed.py` | `dbg_gcn_fixed/` | Primary de Bruijn GCN with standardised inputs; permuted and no-edge controls, 10 seeds |
| `logloss_contrast.py` | `logloss_contrast.log` | Paired bootstrap of log-loss differences (unitigs vs 31-mers vs random groups) |
| `surface_confounding.py` | `surface_confounding/` | How far swabbed surface and flowcell are confounded with city, and city prediction within one surface type |
| `gcn_tuned.py` | `revision/gcn_tuned/` | GCN with standardised inputs, tuned by inner-fold log-loss; real, permuted and absent edges tuned separately |
| `gcn_tuned_accuracy.py`, `gcn_tuned_long.py` | `revision/gcn_tuned_accuracy/`, `revision/gcn_tuned_long/` | Same grid, settings chosen by inner-fold accuracy (post hoc); then with up to 2,000 epochs |
| `../pooled_standardisation/fixed_gcn.py` | `revision/pooled_standardisation/` | GCN with a standardised pooled graph vector, run unmodified on these graphs |
| `gcn_pooled_std.py` | `revision/gcn_pooled_std/` | The same network with permuted-edge and no-edge controls (the tuned GCN reported in the manuscript) |
| `random_groupings.py` | `revision/random_groupings/` | Unitigs vs 20 new random groupings of the same 31-mers |
| `k31_gcn.py`, `k31_gcn_accuracy.py` | `revision/k31_gcn/`, `revision/k31_gcn_accuracy/` | GCN trained on the connected part of the shared k = 31 graph, with permuted and absent links |
| `review_comparisons.py`, `review_stats.py` | `revision/comparisons.csv` | Every paired comparison quoted in the manuscript: exact McNemar p, station bootstrap, log-loss |
| `probe_large_k.py` | `large_k_probe_part*.json` | Exploratory feasibility probe for large k; not used in the manuscript |

`output/revision/PLAN.md` records the plan of the revision experiments, fixed before their results, and
every later change with its time and reason. Not committed because of their size: the inner-fold
traces (`fits_inner_*.jsonl`, 36 MB) and kernel caches; `run_all.sh` recomputes them. The chosen
settings and their inner-fold scores are in each `summary*.json`.

`output/within_flowcell_step3only/` is an earlier within-flowcell run without the shared-graph
models; `output/within_flowcell/` supersedes it. All uncertainty intervals are paired
site-within-city bootstraps (seed 2020, 10,000 resamples).

## Requirements

Linux x86_64, Python 3.12 with `../requirements-linux-cu130.txt` (PyTorch with CUDA 13.0 was used;
`DEVICE=cpu` also works but is slow), and on `PATH`: Bowtie 2 2.5.5 and KneadData 0.12.0 (as in
the parent benchmark), fastp 1.4.0, ggcat 2.2.0 and lz4. If ggcat or lz4 are not on `PATH`, set
`GGCAT=/path/to/ggcat` or `LZ4=/path/to/lz4`.

## Reproduce

```sh
python benchmarks/metasub/prepare_reference.py DATA        # pinned GRCh38 no-alt Bowtie 2 index
benchmarks/metasub/trimmed/run_all.sh DATA/reference/GRCh38_noalt_as /path/to/new-output
```

Raw transfer is about 56 GB; raw FASTQs are deleted once the retained pairs and their checksums are
recorded. All steps resume
after interruption. Trimmed reads (735 MB) are not committed; `output/data/logs/` records the
checksums of every retained FASTQ, and the per-swab de Bruijn graphs used by the models are
committed in `output/data/graphs/`.

To regenerate only the figures and tables from the committed outputs (no reads needed):

```sh
python benchmarks/metasub/trimmed/plotting/make_fig3.py               # -> manuscript/figures/
python benchmarks/metasub/manuscript/make_tables.py                   # -> manuscript/tables/
python benchmarks/metasub/trimmed/plotting/plot_comparison.py benchmarks/metasub/trimmed/output
```

## Provenance

Each experiment's `summary.json` stores the SHA-256 of the script that produced it; the committed
scripts match those hashes except `pooled_dbg.py`, whose paths to ggcat and lz4 were changed from a
local installation to `PATH`/environment variables after the run. For `gcn_tuned.py`, `k31_gcn.py` and
`random_groupings.py` only the first docstring line was reworded after the run, so their hashes differ too. `results/protocol.json` records the
hash of the cohort file and of every graph. The script versions in this folder were moved here from
the authors' working repository; the run logs in `output/` therefore show the original paths.
