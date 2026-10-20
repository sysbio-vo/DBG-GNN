#!/usr/bin/env bash
# Stratified training on graphs produced by build_dbgs.sh.
# FUNCTION_TSV is optional. Column 1 must be the graph filename without .labeled_dbg.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
INDIR="${INDIR:-/path/to/graphs}"
OUTFILE="${OUTFILE:-/path/to/model/oof_embeddings.pkl}"
PLOTS_OUTDIR="${PLOTS_OUTDIR:-/path/to/model/plots}"
FUNCTION_TSV="${FUNCTION_TSV:-}"
N_FOLDS="${N_FOLDS:-5}"
N_EPOCHS="${N_EPOCHS:-3000}"
PATIENCE="${PATIENCE:-50}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-64}"
SEED="${SEED:-123}"
CONDA_ENV="${CONDA_ENV:-}"

if [[ -n "${CONDA_ENV}" ]]; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV}"
fi

mkdir -p "$(dirname "${OUTFILE}")" "${PLOTS_OUTDIR}"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export MPLBACKEND=Agg

args=(
    --indir "${INDIR}"
    --outfile "${OUTFILE}"
    --plots_outdir "${PLOTS_OUTDIR}"
    --n_folds "${N_FOLDS}"
    --n_epochs "${N_EPOCHS}"
    --patience "${PATIENCE}"
    --train_batch_size "${TRAIN_BATCH_SIZE}"
    --seed "${SEED}"
    --shuffle_train
    --verbose
)
if [[ -n "${FUNCTION_TSV}" ]]; then
    args+=(--function_tsv "${FUNCTION_TSV}")
fi

python "${ROOT}/src/train_gnn_cli.py" "${args[@]}"
