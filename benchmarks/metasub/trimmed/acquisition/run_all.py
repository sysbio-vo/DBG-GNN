"""Download each original ENA library, fastp-trim, host-screen, retain 100k pairs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

from download_run import download
from filter_cohort import run


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Frozen original cohort directory")
    parser.add_argument("--out", type=Path, required=True, help="Fresh output data directory")
    parser.add_argument("--reference", type=Path, required=True, help="GRCh38 Bowtie2 index basename")
    parser.add_argument("--run-id", help="Process just this accession")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    args.source, args.out, args.reference = (p.resolve() for p in (args.source, args.out, args.reference))
    for folder in ("reads", "downloads", "logs", "graphs"):
        (args.out / folder).mkdir(parents=True, exist_ok=True)
    source_cohort, cohort = args.source / "cohort.csv", args.out / "cohort.csv"
    if cohort.exists() and sha256(cohort) != sha256(source_cohort):
        raise ValueError("Output directory belongs to a different cohort")
    shutil.copy2(source_cohort, cohort)
    version = subprocess.check_output(["fastp", "--version"], text=True).strip()
    protocol = {"cohort_sha256": sha256(cohort), "source": "original ENA paired FASTQ, MD5 verified",
                "order": "fastp then strict GRCh38 host screen then 100000 retained pairs",
                "fastp_version": version,
                "fastp_options": ["--detect_adapter_for_pe", "--trim_poly_g", "--trim_poly_x",
                                  "--disable_quality_filtering", "--disable_length_filtering"],
                "reference_index_sha256s": sha256(args.reference.with_name("SHA256SUMS"))}
    protocol_file = args.out / "preprocessing_protocol.json"
    if protocol_file.exists() and json.loads(protocol_file.read_text()) != protocol:
        raise ValueError("Output directory belongs to a different preprocessing protocol")
    protocol_file.write_text(json.dumps(protocol, indent=2) + "\n")
    rows = list(csv.DictReader(cohort.open(newline="")))
    if args.run_id:
        rows = [r for r in rows if r["run_id"] == args.run_id]
        if not rows:
            parser.error("unknown accession")
    else:
        rows.sort(key=lambda r: int(r["bytes_1"]) + int(r["bytes_2"]))
    settings = SimpleNamespace(data=args.out, reference=args.reference, kneaddata="kneaddata",
                               fastp="fastp", threads=args.threads, pairs=100_000)
    def process(row):
        run_id = row["run_id"]
        marker = args.out / "logs" / f"{run_id}.json"
        if marker.exists():
            qc = json.loads(marker.read_text())
            outputs = [args.out / row[f"r{i}"] for i in (1, 2)]
            if qc["retained_pairs"] != 100_000 or [sha256(p) for p in outputs] != [qc["sha256_r1"], qc["sha256_r2"]]:
                raise ValueError(f"Completed output failed integrity check: {run_id}")
            print(f"{run_id}: already complete", flush=True)
            return
        print(f"{run_id}: downloading original ENA mates", flush=True)
        download(args.out, row)
        run(row, settings)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(process, rows))


if __name__ == "__main__":
    main()
