"""Fetch one ENA pair from the frozen manifest. Verify size and published MD5 before rename."""
import argparse
import concurrent.futures
import csv
import hashlib
import shutil
from pathlib import Path
import subprocess
import time


def verify(path, size, md5):
    if not path.is_file() or path.stat().st_size != int(size):
        return False
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "md5").hexdigest() == md5


def fetch_mate(data, row, mate):
    url, size, md5 = row[f"url{mate}"], row[f"bytes_{mate}"], row[f"md5_{mate}"]
    path = data / "downloads" / url.rsplit("/", 1)[1]
    part = path.with_name(path.name + ".part")
    if verify(path, size, md5):
        return path
    for attempt in range(4):
        if verify(part, size, md5):
            part.replace(path)
            return path
        if part.exists() and part.stat().st_size >= int(size):
            # A completed transfer with the wrong MD5 cannot be repaired by resuming it.
            part.unlink()
            part.with_name(part.name + ".aria2").unlink(missing_ok=True)
        cmd = ["curl", "--fail", "--silent", "--show-error", "--location", "--continue-at", "-",
               "--connect-timeout", "30", "--speed-limit", "1024", "--speed-time", "120",
               "--retry", "4", "--retry-all-errors", "--output", str(part), url]
        if shutil.which("aria2c"):
            cmd = ["aria2c", "--quiet=true", "--max-connection-per-server=4", "--split=4", "--min-split-size=8M",
                   "--continue=true", "--file-allocation=none", "--allow-overwrite=true", "--auto-file-renaming=false",
                   "--max-tries=6", "--retry-wait=3", "--check-integrity=true", "--checksum=md5=" + md5,
                   "--dir=" + str(path.parent), "--out=" + part.name, url]
        completed = subprocess.run(cmd)
        if completed.returncode == 33 and part.exists():
            part.unlink()
        if verify(part, size, md5):
            part.replace(path)
            return path
        time.sleep(2 ** attempt)
    raise IOError(f"ENA mate failed size/MD5 check: {url}")


def download(data, row):
    (data / "downloads").mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        return list(pool.map(lambda i: fetch_mate(data, row, i), (1, 2)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("run")
    args = parser.parse_args()
    with (args.data / "cohort.csv").open() as f:
        row = next(r for r in csv.DictReader(f) if r["run_id"] == args.run)
    print(*download(args.data, row))
