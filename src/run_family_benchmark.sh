#!/usr/bin/env bash
# Reproduce the family-feasibility benchmark.
# Large inputs stay in /tmp. The repository only receives the report and tables.
# Requires the gnn conda env (pyrodigal, scikit-learn, torch) and HMMER 3 on PATH
# or extracted at /tmp/family_feasibility/hmmer.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-/home/nepotlet/miniconda3/envs/gnn/bin/python}"
WORK="${WORK:-/tmp/family_feasibility/work}"
DB="${DB:-/tmp/family_feasibility/db}"
GENOMES="${GENOMES:-/tmp/family_feasibility/genomes}"
KYIV="${KYIV:-/home/nepotlet/metaspades_playground/test_out_Kyiv_sample_MetaSUB/contigs.fasta}"
HMMER="${HMMER:-/tmp/family_feasibility/hmmer/bin/hmmsearch}"
export LD_LIBRARY_PATH="/tmp/family_feasibility/hmmer/lib:${LD_LIBRARY_PATH:-}"

"$PY" "$ROOT/src/run_family_feasibility.py" prepare \
  --genomes-dir "$GENOMES" \
  --kyiv "$KYIV" \
  --outdir "$WORK"

if [[ ! -s "$WORK/cutoffs.tsv" ]]; then
  "$PY" "$ROOT/src/run_family_feasibility.py" cutoffs --hmm "$DB/Pfam-A.hmm" --out "$WORK/cutoffs.tsv"
fi

"$HMMER" --cpu "${CPUS:-32}" --cut_nc --noali -o /dev/null \
  --domtblout "$WORK/hits.domtbl" \
  "$DB/Pfam-A.hmm" "$WORK/proteins.faa"

# Homolog baseline. Queries are every non-reference protein; the scorer drops same-genome hits.
awk '/^>/ { keep = ($0 !~ /^>refseq\|/) } keep' "$WORK/proteins.faa" > "$WORK/queries.faa"
awk '/^>/ { keep = ($0 ~ /^>refseq\|/) } keep' "$WORK/proteins.faa" > "$WORK/refseq.faa"
MMSEQS="${MMSEQS:-/tmp/family_feasibility/mmseqs/bin/mmseqs}"
if [[ -x "$MMSEQS" ]]; then
  "$MMSEQS" easy-search "$WORK/queries.faa" "$WORK/refseq.faa" "$WORK/homologs.tsv" "$WORK/mmseqs_tmp" \
    --format-output query,target,pident,alnlen,bits,evalue --max-seqs 10 -e 1e-5 --threads "${CPUS:-16}"
fi

"$PY" "$ROOT/src/run_family_feasibility.py" analyze \
  --workdir "$WORK" \
  --outdir "$ROOT/results/family_feasibility" \
  --clans "$DB/Pfam-A.clans.tsv.gz" \
  --window-fasta "$GENOMES/GCF_000005845.2/"*"_genomic.fna.gz"
