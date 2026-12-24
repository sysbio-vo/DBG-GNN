# Manuscript figures and tables

Sources of every figure and table in *Do de Bruijn graphs help graph neural networks predict the
city of origin of urban metagenomes? A controlled benchmark*. Paths are relative to
`benchmarks/metasub/`.

| Item | File | Produced by | Data |
|---|---|---|---|
| Fig. 1 | `manuscript/figures/Fig-1-example-de-bruijn-graph.{png,tif}` | Schematic, exported image | – |
| Fig. 2 | `manuscript/figures/Fig-2-model-workflow.{png,tif}` | Schematic, exported image; `Fig-2-model-workflow.drawio` is an earlier editable draw.io version | – |
| Fig. 2, revised manuscript | `manuscript/figures/Fig-2-trimming-and-depth.{png,tif}` | `trimmed/plotting/make_fig2.py` | `trimmed/output/` (comparison, large_k_baselines, depth_curve) |
| Fig. 3 | `manuscript/figures/Fig-3-graph-structure-tests.{png,tif}` | `trimmed/plotting/make_fig3.py` | `trimmed/output/` (comparison, large_k_baselines, dbg_gcn_fixed, minimizer_gnn_m6w10_identity, pooled_dbg, depth_curve, within_flowcell) |
| Table 1 | `manuscript/tables/Table-1-cohort.csv` | `manuscript/make_tables.py` | `trimmed/output/data/cohort.csv` |
| Table 2 | `manuscript/tables/Table-2-correct-predictions.csv` | `manuscript/make_tables.py` | `trimmed/output/` metrics and summaries |
| Fig. S2 | `trimmed/output/figures/Fig-S2-accuracy-original-vs-trimmed.{png,tif}` | `trimmed/plotting/plot_comparison.py` | `trimmed/output/comparison/` |
| Figs. of the published benchmark | `trimmed/output/figures/Fig-{1,2,S1}-*.tif` (trimmed reads), `figures/` (untrimmed) | `plot_benchmark.py` | `trimmed/output/results/`, `results/` |

All figures are 170 mm wide (two journal columns), with panels A–D in reading order (A, B top; C, D bottom). TIFFs are LZW-compressed RGB at 600 dpi; the PNGs are 300 dpi copies for embedding in the manuscript.

Numbers quoted in the text come from the `summary.json`, `metrics.csv` and log files listed in
[`../trimmed/README.md`](../trimmed/README.md); `trimmed/RESULTS.md` collects them per analysis.

Figs. 2 (workflow) and 3 belong to earlier versions of the manuscript. Table 2 is that of the revised manuscript;
its added rows come from `trimmed/output/revision/`.

Regenerate from the committed outputs:

```sh
python benchmarks/metasub/trimmed/plotting/make_fig2.py
python benchmarks/metasub/trimmed/plotting/make_fig3.py
python benchmarks/metasub/manuscript/make_tables.py
```
