"""Reproduce the frozen four-city benchmark in a separate output directory."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SRC = HERE.parent.parent / "src"


def run(script, *args):
    subprocess.run([sys.executable, str(script), *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    out = args.output.resolve()
    data = out / "data"
    data.mkdir(parents=True, exist_ok=True)
    manifest = data / "cohort.csv"
    if manifest.exists() and manifest.read_bytes() != (HERE / "cohort.csv").read_bytes():
        parser.error("Output directory contains a different cohort")
    if not manifest.exists():
        shutil.copyfile(HERE / "cohort.csv", manifest)
    ref = data / "reference"
    if not (ref / "SHA256SUMS").exists():
        run(HERE / "prepare_reference.py", data)
    checksums = (HERE / "reference.sha256").read_text().splitlines()
    index_checksums = [line for line in checksums if not line.endswith(".zip")]
    for line in index_checksums:
        expected, name = line.split("  ", 1)
        with (ref / name).open("rb") as handle:
            observed = hashlib.file_digest(handle, "sha256").hexdigest()
        if observed != expected:
            raise ValueError(f"Reference index checksum mismatch: {name}")
    with manifest.open() as handle:
        rows = sorted(csv.DictReader(handle), key=lambda r: int(r["bytes_1"])+int(r["bytes_2"]))
    for idx, row in enumerate(rows):
        accession = row["run_id"]
        receipt = data / "logs" / (accession + ".json")
        if not receipt.exists():
            run(HERE / "download_run.py", data, accession)
            run(HERE / "filter_cohort.py", data, "--reference", ref / "GRCh38_noalt_as", "--run", accession)
        record = json.loads(receipt.read_text())
        for mate in ("r1", "r2"):
            with (data / row[mate]).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != record["sha256_"+mate]:
                    raise ValueError(f"Filtered reads differ from receipt: {accession} {mate}")
        run(SRC / "metasub_graphs.py", "--data", data, "--run-id", accession)
        if idx == 0:
            run(SRC / "metasub_benchmark.py", "--data", data, "--out", out / "results",
                "--device", args.device, "--pilot-run", accession)
    run(SRC / "metasub_benchmark.py", "--data", data, "--out", out / "results", "--device", args.device)
    run(HERE / "plot_benchmark.py", out / "results", out / "figures")


if __name__ == "__main__":
    main()
