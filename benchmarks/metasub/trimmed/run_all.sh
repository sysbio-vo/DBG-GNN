#!/usr/bin/env bash
# Reproduce the adapter-trimmed four-city MetaSUB benchmark and every analysis in the manuscript,
# then regenerate Figs. 2-3, Fig. S2 and Tables 1-2 from the new outputs.
#
# Usage (from anywhere):  benchmarks/metasub/trimmed/run_all.sh REFERENCE [OUT]
#   REFERENCE  GRCh38 no-alt Bowtie 2 index basename, e.g. DATA/reference/GRCh38_noalt_as
#              (fetch and verify it with: python benchmarks/metasub/prepare_reference.py DATA)
#   OUT        new output directory (default ./metasub-trimmed); the committed output/ is never touched
# Environment: PYTHON (default python), DEVICE (default cuda), GGCAT / LZ4 if not on PATH.
# Every step is resumable: rerun the same command after an interruption.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
M=$ROOT/benchmarks/metasub
T=$M/trimmed
REF=$(realpath "$1")
OUT=$(realpath -m "${2:-metasub-trimmed}")
D=$OUT/data
PY=${PYTHON:-python}
DEVICE=${DEVICE:-cuda}
mkdir -p "$OUT"
export PYTHONPATH=$ROOT/src:$T/experiments:$T/acquisition MPLCONFIGDIR=$OUT/.mplcache PYTHONDONTWRITEBYTECODE=1

step() {  # step NAME SCRIPT ARGS... ; output goes to OUT/NAME.log
    local name=$1; shift
    echo "== $name ($(date '+%F %T'))"
    "$PY" -u "$@" > "$OUT/$name.log" 2>&1
}

# 1. Reads: verify ENA FASTQs, fastp adapter/polyG trimming, strict GRCh38 host screen, 100,000 pairs per swab
step check_filter  "$T/acquisition/check_filter.py"
step acquisition   "$T/acquisition/run_all.py" --source "$M" --out "$D" --reference "$REF"

# 2. Per-swab de Bruijn graphs (k = 4, 5), published GCN/GAT sweep and 4-6-mer count baselines (Fig. 3A)
step graphs        "$ROOT/src/metasub_graphs.py" --data "$D"
step results       "$ROOT/src/metasub_benchmark.py" --data "$D" --out "$OUT/results" --device "$DEVICE"
step comparison    "$T/experiments/compare.py" --old-data "$M" --old-results "$M/results" \
                   --new-data "$D" --new-results "$OUT/results" --out "$OUT/comparison"
step figures       "$M/plot_benchmark.py" "$OUT/results" "$OUT/figures"
step fig_s2        "$T/plotting/plot_comparison.py" "$OUT"

# 3. Tuned count models up to k = 12, k = 11 topology (presence) and 21-mer sketches
step large_k_baselines "$T/experiments/large_k_baselines.py" --data "$D" --results "$OUT/results" \
                       --out "$OUT/large_k_baselines"

# 4. Minimizer graphs and the minimizer GCN with real, shuffled and absent edges
step minimizer_graphs_m9w11 "$T/experiments/minimizer_graphs.py" --data "$D" --out "$OUT/minimizer_graphs"
step minimizer_graphs_m6w10 "$T/experiments/minimizer_graphs.py" --data "$D" --out "$OUT/minimizer_graphs_m6w10" --m 6 --w 10
step minimizer_gnn_m6w10_identity "$T/experiments/minimizer_gnn.py" --data "$D" --graphs "$OUT/minimizer_graphs_m6w10" \
                                  --out "$OUT/minimizer_gnn_m6w10_identity" --identity --device "$DEVICE"
step minimizer_baselines_m9w11 "$T/experiments/minimizer_gnn.py" --data "$D" --graphs "$OUT/minimizer_graphs" \
                               --out "$OUT/minimizer_baselines_m9w11" --skip-gnn

# 5. Shared k = 31 graph per outer fold (ggcat): unitigs, random groups, components, graph smoothing
step pooled_dbg    "$T/experiments/pooled_dbg.py" --data "$D" --out "$OUT/pooled_dbg" \
                   --reference "$OUT/large_k_baselines/predictions.csv"

# 6. Sacramento vs Santiago within one flowcell; depth curve; all 31-mers without subsampling
step within_flowcell "$T/experiments/within_flowcell.py" --data "$D" --step3 "$OUT/large_k_baselines" \
                     --pooled "$OUT/pooled_dbg" --out "$OUT/within_flowcell"
step depth_curve   "$T/experiments/depth_curve.py" --data "$D" --out "$OUT/depth_curve"
step kmer31_full   "$T/experiments/kmer31_full.py" --data "$D" --pooled "$OUT/pooled_dbg" \
                   --within "$OUT/within_flowcell" --out "$OUT/kmer31_full" --workers 4

# 7. Read-pair and coverage links between unitigs, penalty-grid check, GCN with standardised inputs
step pairlink_dbg  "$T/experiments/pairlink_dbg.py" --data "$D" --pooled "$OUT/pooled_dbg" \
                   --out "$OUT/pairlink_dbg" --workers 4
step penalty_grid  "$T/experiments/penalty_grid.py" --data "$D" --step3 "$OUT/large_k_baselines" \
                   --pooled "$OUT/pooled_dbg" --out "$OUT/penalty_grid"
step dbg_gcn_fixed "$T/experiments/dbg_gcn_fixed.py" --data "$D" --step3 "$OUT/large_k_baselines" \
                   --out "$OUT/dbg_gcn_fixed" --device "$DEVICE"
step logloss_contrast "$T/experiments/logloss_contrast.py" "$OUT"

# 8. Revision: tuned GCNs with edge controls, random groupings, GCN on the shared k = 31 graph, paired comparisons
V=$OUT/revision; P=$V/pooled_standardisation
mkdir -p "$P/results"
for k in 5 4; do
    for stage in inner final summary; do
        step "revision/gcn_tuned_k${k}_$stage" "$T/experiments/gcn_tuned.py" --data "$D" --step3 "$OUT/large_k_baselines" \
             --out "$V/gcn_tuned" --k $k --stage $stage --device "$DEVICE"
    done
    step "revision/gcn_tuned_accuracy_k$k" "$T/experiments/gcn_tuned_accuracy.py" --data "$D" --step3 "$OUT/large_k_baselines" \
         --inner "$V/gcn_tuned" --out "$V/gcn_tuned_accuracy" --k $k --device "$DEVICE"
    step "revision/gcn_tuned_long_k$k" "$T/experiments/gcn_tuned_long.py" --data "$D" --step3 "$OUT/large_k_baselines" \
         --inner "$V/gcn_tuned" --accuracy "$V/gcn_tuned_accuracy" --out "$V/gcn_tuned_long" --k $k --device "$DEVICE"
    step "revision/gcn_pooled_std_k$k" "$T/experiments/gcn_pooled_std.py" --data "$D" --step3 "$OUT/large_k_baselines" \
         --out "$V/gcn_pooled_std" --k $k --device "$DEVICE"
done
step revision/random_groupings "$T/experiments/random_groupings.py" --data "$D" --pooled "$OUT/pooled_dbg" --out "$V/random_groupings"
step revision/k31_gcn "$T/experiments/k31_gcn.py" --data "$D" --pooled "$OUT/pooled_dbg" --out "$V/k31_gcn" --device "$DEVICE"
step revision/k31_gcn_accuracy "$T/experiments/k31_gcn_accuracy.py" --data "$D" --pooled "$OUT/pooled_dbg" \
     --planned "$V/k31_gcn" --out "$V/k31_gcn_accuracy" --device "$DEVICE"
# fixed_gcn.py unmodified on these graphs (needs CUDA; not resumable, so skipped once its summary exists)
cp -r "$D/graphs" "$D/cohort.csv" "$P/"; cp "$OUT/results/predictions.csv" "$P/results/"
for k in 5 4; do
    [ -f "$P/results_fixed/summary_k$k.json" ] || \
        step "revision/pooled_standardisation_k$k" "$M/pooled_standardisation/fixed_gcn.py" "$P" "$ROOT/src" $k
done
step revision/comparisons "$T/experiments/review_comparisons.py" "$OUT" "$V"

# 9. Manuscript Figs. 2-3 and Tables 1-2 from the new outputs
step fig2          "$T/plotting/make_fig2.py" "$OUT/manuscript" "$OUT"
step fig3          "$T/plotting/make_fig3.py" "$OUT/manuscript" "$OUT"
step tables        "$M/manuscript/make_tables.py" "$OUT/manuscript" "$OUT"
echo "Done: $OUT"
