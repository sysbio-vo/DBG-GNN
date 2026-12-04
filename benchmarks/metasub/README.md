# Four-city MetaSUB benchmark

From the DBG-GNN checkout, use a Linux x86_64 environment with Python 3.12 and Bowtie 2 2.5.5 (Bioconda build h63e9258_2). The reference run used CUDA 13.0 PyTorch and an RTX 4060 Laptop GPU. Activate the Python environment so the KneadData companion commands are on PATH.

```sh
python -m pip install -r benchmarks/metasub/requirements-linux-cu130.txt
python benchmarks/metasub/run_benchmark.py /path/to/benchmark-output
```

The runner uses the versioned 64-swab manifest from BioProject PRJNA732392, verifies both ENA mate checksums, screens randomly ordered pairs against GRCh38, retains 100,000 passing pairs per swab, and checks graph transition counts against independent word counts. Raw downloads are staged one library at a time and removed after successful screening. Budget 56 GB of total raw transfer plus the reference. Reuse the same output directory to resume. CPU execution is available with `--device cpu` in a distinct output directory.

The primary contrast pairs the weighted GCN (k=4, sub-k=2) with 5-mer logistic regression on the same normalised transition counts. All models use identical location-grouped folds. The sweep runs 500 epochs per fit. Outputs include held-out predictions, pooled and per-city performance, model embeddings, paired station-bootstrap uncertainty, graph support, and every training epoch. The unit-edge control and the eight weighted graph configurations use the same classifier head.

`cohort.csv` is the frozen analysis manifest. `freeze_cohort.py DATA` reconstructs the initial accession join using consortium metadata at commit 1d738748b28b12b88c8fc3f5fe3eb3c4754bba1f and the ENA study report. `cohort-revision.json` records the sole accession substitution after repeated checksum failures before model evaluation. Compare source checksums with `sources.sha256` when regenerating the cohort. `reference.sha256` pins the archive and six index files. `data/logs` and `data/graphs` preserve per-library provenance. Use `plot_benchmark.py RESULTS FIGURES` to regenerate figures from the complete measurements.

Source: https://www.ebi.ac.uk/ena/browser/view/PRJNA732392

The committed `graphs/`, `logs/`, `metadata/`, `results/` and `figures/` contain the compact inputs, screening receipts, held-out predictions, training traces and publication figures. The figure CSVs preserve the plotted values. Refit from the saved graphs or regenerate the figures with:

```sh
python src/metasub_benchmark.py --data benchmarks/metasub --out /path/to/new-results --device cuda
python benchmarks/metasub/plot_benchmark.py benchmarks/metasub/results /path/to/new-figures
```

`check_filter.py` verifies strict rejection when either mate maps to a tiny artificial host reference. `run_models.py DATA RESULTS` watches screened reads as they arrive, builds graphs and starts the fixed sweep once the cohort is ready.

## Adapter-trimmed rerun and graph-structure tests (manuscript)

The analysis reported in the manuscript, with fastp adapter trimming before host screening and the
experiments that test graph structure against k-mer counts, is in [`trimmed/`](trimmed/README.md).
Every manuscript figure and table is indexed in [`manuscript/`](manuscript/README.md).
