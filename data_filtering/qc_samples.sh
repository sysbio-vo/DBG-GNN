#!/usr/bin/env bash
# QC for paired metagenomes, then host removal.
# Reuses the Kyiv fastp + bowtie2 order. Adds phiX and low-complexity filtering.
# Does not subsample and does not deduplicate: abundance is a model feature.
#
# Override any variable from the environment, for example:
#   INPUT_DIR=/data/camda OUTPUT_DIR=/data/camda_qc ./data_filtering/qc_samples.sh

set -euo pipefail

INPUT_DIR="${INPUT_DIR:-/path/to/raw_fastq}"
OUTPUT_DIR="${OUTPUT_DIR:-/path/to/qc_fastq}"
HOST_INDEX="${HOST_INDEX:-/path/to/GRCh38_noalt_as}"
THREADS="${THREADS:-8}"
MIN_QUALITY="${MIN_QUALITY:-20}"
MIN_LENGTH="${MIN_LENGTH:-50}"
# bbduk built-in phiX reference. Set PHIX_REF to a fasta path if `phix` is not installed.
PHIX_REF="${PHIX_REF:-phix}"
CONDA_ENV="${CONDA_ENV:-}"

if [[ -n "${CONDA_ENV}" ]]; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV}"
fi

for tool in fastp bowtie2 bbduk.sh; do
    if ! command -v "${tool}" >/dev/null 2>&1; then
        echo "missing ${tool} on PATH" >&2
        exit 1
    fi
done

CLEAN_FASTQ_DIR="${OUTPUT_DIR}/clean_fastq"
FASTP_REPORTS_DIR="${OUTPUT_DIR}/fastp_reports"
mkdir -p "${CLEAN_FASTQ_DIR}" "${FASTP_REPORTS_DIR}"

shopt -s nullglob
r1_files=("${INPUT_DIR}"/*_1.fastq.gz)
if [[ ${#r1_files[@]} -eq 0 ]]; then
    echo "no *_1.fastq.gz files in ${INPUT_DIR}" >&2
    exit 1
fi

for r1 in "${r1_files[@]}"; do
    r2="${r1%_1.fastq.gz}_2.fastq.gz"
    if [[ ! -f "${r2}" ]]; then
        echo "missing mate for ${r1}" >&2
        exit 1
    fi
    base_name="$(basename "${r1}" _1.fastq.gz)"
    echo "processing ${base_name}"

    trimmed1="${CLEAN_FASTQ_DIR}/${base_name}_trimmed_1.fastq.gz"
    trimmed2="${CLEAN_FASTQ_DIR}/${base_name}_trimmed_2.fastq.gz"
    filt1="${CLEAN_FASTQ_DIR}/${base_name}_filt_1.fastq.gz"
    filt2="${CLEAN_FASTQ_DIR}/${base_name}_filt_2.fastq.gz"

    fastp \
        --in1 "${r1}" \
        --in2 "${r2}" \
        --out1 "${trimmed1}" \
        --out2 "${trimmed2}" \
        --qualified_quality_phred "${MIN_QUALITY}" \
        --length_required "${MIN_LENGTH}" \
        --thread "${THREADS}" \
        --html "${FASTP_REPORTS_DIR}/${base_name}_fastp.html" \
        --json "${FASTP_REPORTS_DIR}/${base_name}_fastp.json" \
        2> "${FASTP_REPORTS_DIR}/${base_name}_fastp.log"

    # phiX and low-complexity reads. No --dedup: duplicate counts are abundance.
    bbduk.sh \
        in1="${trimmed1}" in2="${trimmed2}" \
        out1="${filt1}" out2="${filt2}" \
        ref="${PHIX_REF}" k=31 hdist=1 entropy=0.5 threads="${THREADS}" \
        2> "${FASTP_REPORTS_DIR}/${base_name}_bbduk.log"

    bowtie2 \
        -x "${HOST_INDEX}" \
        -1 "${filt1}" \
        -2 "${filt2}" \
        --un-conc-gz "${CLEAN_FASTQ_DIR}/${base_name}_clean_%.fastq.gz" \
        --threads "${THREADS}" \
        --very-sensitive-local \
        -S /dev/null \
        2> "${OUTPUT_DIR}/${base_name}_bowtie2.log"

    rm -f "${trimmed1}" "${trimmed2}" "${filt1}" "${filt2}"
done

echo "clean pairs are in ${CLEAN_FASTQ_DIR} as *_clean_1.fastq.gz and *_clean_2.fastq.gz"
