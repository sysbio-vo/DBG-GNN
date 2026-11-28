"""Stage checksum-verified ENA mates one library at a time, with a bounded read-ahead cache."""
import argparse
import csv
import fcntl
import json
from pathlib import Path
import shutil
import time

from download_run import download


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--cache-gib", type=float, default=10)
    args = parser.parse_args()
    data = args.data.resolve()
    cache = data / "downloads"
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / "producer.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (data / "cohort.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        for row in sorted(rows, key=lambda r: int(r["bytes_1"]) + int(r["bytes_2"])):
            run = row["run_id"]
            if (data / "logs" / (run + ".json")).exists():
                continue
            marker = cache / (run + ".verified")
            if marker.exists() and all((cache / row[f"url{i}"].rsplit("/", 1)[1]).is_file() for i in (1, 2)):
                continue
            total = int(row["bytes_1"]) + int(row["bytes_2"])
            while sum(p.stat().st_size for p in cache.glob("*.fastq.gz") if p.exists() and not p.name.startswith(run + "_")) + total > args.cache_gib * 2**30:
                time.sleep(5)
            if shutil.disk_usage(cache).free < total + 8 * 2**30:
                raise OSError("Insufficient staging space")
            started = time.monotonic()
            paths = download(data, row)
            marker.write_text(json.dumps({"paths": [p.name for p in paths], "seconds": round(time.monotonic()-started, 2)}))
            print(f"Verified {run} ({total:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
