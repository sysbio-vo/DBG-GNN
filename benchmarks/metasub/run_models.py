"""Build graphs as screened libraries arrive, then run the fixed benchmark."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

SRC = Path(__file__).resolve().parents[2] / "src"
sys.path.insert(0, str(SRC))
from metasub_graphs import build_one, read_cohort


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    data = args.data.resolve()
    results = args.results.resolve()
    done = set()
    pilot_run = "SRR27257261"

    while True:
        rows = read_cohort(data)
        for row in rows:
            accession = row["run_id"]
            if accession not in done and (data / "logs" / (accession + ".json")).is_file():
                build_one(data, row)
                done.add(accession)
        if pilot_run in done and not (results / ("pilot_" + pilot_run + ".json")).is_file():
            subprocess.run([sys.executable, "-B", str(SRC / "metasub_benchmark.py"),
                            "--data", str(data), "--out", str(results), "--device", args.device,
                            "--pilot-run", pilot_run], check=True)
        if all(row["run_id"] in done for row in rows):
            subprocess.run([sys.executable, "-B", str(SRC / "metasub_benchmark.py"),
                            "--data", str(data), "--out", str(results), "--device", args.device], check=True)
            print("Completed benchmark sweep and aggregate predictions", flush=True)
            return
        time.sleep(10)


if __name__ == "__main__":
    main()
