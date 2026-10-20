#!/usr/bin/env bash
# Build one de Bruijn graph per sample from QC'd paired fastqs.
# `_1` and `_2` files that share a base name are counted as one sample.
# Subsampling is intentionally not part of this script.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
INPUT_DIR="${INPUT_DIR:-/path/to/qc_fastq/clean_fastq}"
OUTDIR="${OUTDIR:-/path/to/graphs}"
KMER_LEN="${KMER_LEN:-4}"
SUBKMER_LEN="${SUBKMER_LEN:-2}"
# rope | subkmer_freq | subkmer_freq_positional
NODE_FEATURE_METHOD="${NODE_FEATURE_METHOD:-rope}"
# source | max | sum. source is the per-node outgoing distribution.
NORMALIZATION_METHOD="${NORMALIZATION_METHOD:-source}"
THREADS="${THREADS:-4}"
CONDA_ENV="${CONDA_ENV:-}"

if [[ -n "${CONDA_ENV}" ]]; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV}"
fi

mkdir -p "${OUTDIR}"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

python "${ROOT}/src/create_dbgs_cli.py" \
    --indir "${INPUT_DIR}" \
    --outdir "${OUTDIR}" \
    --kmer_len "${KMER_LEN}" \
    --subkmer_len "${SUBKMER_LEN}" \
    --node_feature_method "${NODE_FEATURE_METHOD}" \
    --normalization_method "${NORMALIZATION_METHOD}" \
    --normalize_node_features \
    --threads "${THREADS}" \
    --verbose
