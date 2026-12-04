"""Uniformly sample passing paired reads after strict GRCh38 screening with KneadData."""
import argparse
from collections import deque
from contextlib import contextmanager
import csv
import fcntl
import gzip
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import tempfile
import time

import numpy as np

from download_run import verify


def spot(header):
    token = header.split()[0]
    if not token.startswith(b"@"):
        raise ValueError("Invalid FASTQ header")
    token = token[1:]
    return token[:-2] if token.endswith((b"/1", b"/2")) else token


def record(handle):
    header = handle.readline()
    if not header:
        return None
    seq, plus, qual = (handle.readline() for _ in range(3))
    if not plus.startswith(b"+") or not seq.rstrip() or len(seq.rstrip()) != len(qual.rstrip()):
        raise ValueError("Invalid or truncated FASTQ")
    return header, seq, plus, qual


@contextmanager
def decompress(path):
    if not shutil.which("pigz"):
        with gzip.open(path, "rb") as handle:
            yield handle
        return
    process = subprocess.Popen(["pigz", "-p", "2", "-dc", str(path)], stdout=subprocess.PIPE)
    try:
        yield process.stdout
    finally:
        process.stdout.close()
        if process.wait() != 0:
            raise OSError(f"gzip stream failed: {path}")


def extract(paths, temp, indexes, library_depth):
    ranks = {int(idx): rank for rank, idx in enumerate(indexes)}
    positions = sorted(ranks)
    priorities = {}
    for mate, path in enumerate(paths, 1):
        output = temp / f"in{mate}.fastq"
        with decompress(path) as src, output.open("wb") as dest:
            previous = -1
            for i in positions:
                deque(islice(src, (i - previous - 1) * 4), maxlen=0)
                rec = record(src)
                if rec is None:
                    raise ValueError(f"{path}: missing source pair {i}")
                key = spot(rec[0])
                if mate == 1:
                    if key in priorities:
                        raise ValueError("Duplicate FASTQ identifier")
                    priorities[key] = ranks[i]
                elif priorities.get(key) != ranks[i]:
                    raise ValueError(f"Paired FASTQ identifiers differ at {i}")
                dest.write(b"@" + key + f"/{mate}\n".encode() + b"".join(rec[1:]))
                previous = i
            remaining = sum(1 for _ in src)
            if remaining != (library_depth - previous - 1) * 4:
                raise ValueError(f"ENA pair count and source FASTQ disagree: {path}")
    return priorities


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def clean_batch(temp, args, priorities, log, fastp_report, fastp_log):
    trimmed = [temp / f"trimmed{i}.fastq" for i in (1, 2)]
    fastp_cmd = [args.fastp, "-i", str(temp / "in1.fastq"), "-I", str(temp / "in2.fastq"),
                 "-o", str(trimmed[0]), "-O", str(trimmed[1]),
                 "--detect_adapter_for_pe", "--trim_poly_g", "--trim_poly_x",
                 "--disable_quality_filtering", "--disable_length_filtering", "--thread", "2",
                 "--json", str(fastp_report), "--html", str(temp / "fastp.html")]
    with fastp_log.open("w") as handle:
        subprocess.run(fastp_cmd, stdout=handle, stderr=subprocess.STDOUT, check=True)
    fastp_qc = json.loads(fastp_report.read_text())
    if fastp_qc["summary"]["before_filtering"]["total_reads"] != 2 * len(priorities):
        raise ValueError("fastp input count differs from selected candidate pairs")
    cmd = [args.kneaddata, "-i1", str(trimmed[0]), "-i2", str(trimmed[1]),
           "-o", str(temp), "--output-prefix", "screened", "-db", str(args.reference),
           "--bypass-trim", "--bypass-trf", "--decontaminate-pairs", "strict",
           "--bowtie2-options=--very-sensitive-local", "--remove-intermediate-output",
           "--threads", str(args.threads), "--log", str(log)]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if result.returncode:
        raise RuntimeError(f"KneadData failed, see {log}: {result.stdout[-3000:]}")
    paths = [temp / f"screened_paired_{mate}.fastq" for mate in (1, 2)]
    # Multithreaded Bowtie2 may return the two clean mates in different orders.
    by_mate = []
    for path in paths:
        reads = {}
        with path.open("rb") as handle:
            for rec in iter(lambda: record(handle), None):
                key = spot(rec[0])
                if key not in priorities or key in reads:
                    raise ValueError(f"Unexpected or duplicate surviving spot: {key!r}")
                reads[key] = b"".join(rec)
        by_mate.append(reads)
    if by_mate[0].keys() != by_mate[1].keys():
        raise ValueError("Strict KneadData outputs differ in biological spot membership")
    return ({priorities[key]: (one, by_mate[1][key]) for key, one in by_mate[0].items()}, fastp_qc)


def run(row, args):
    data = args.data
    run_id = row["run_id"]
    marker = data / "logs" / (run_id + ".json")
    paths = [data / "downloads" / row[f"url{i}"].rsplit("/", 1)[1] for i in (1, 2)]
    qc = data / "downloads" / (run_id + ".verified")
    # Download markers are written only after size/MD5 verification. Revalidate pilot/direct invocations.
    if not qc.exists() and not all(verify(p, row[f"bytes_{i}"], row[f"md5_{i}"]) for i,p in enumerate(paths,1)):
        raise ValueError(f"{run_id}: missing checksum-verified raw files")
    started = time.monotonic()
    depth = int(row["pair_count"])
    seed = int.from_bytes(hashlib.sha256(("2020:" + run_id).encode()).digest()[:16], "big")
    perm = np.arange(depth, dtype=np.int32 if depth <= np.iinfo(np.int32).max else np.int64)
    np.random.Generator(np.random.PCG64(seed)).shuffle(perm)
    received, screened, passed, batches = 0, 0, 0, []
    targets = [data / row[f"r{i}"] for i in (1, 2)]
    parts = [p.with_name(p.name + ".part") for p in targets]
    with parts[0].open("wb") as f1, parts[1].open("wb") as f2:
        with gzip.GzipFile(filename="", mode="wb", fileobj=f1, compresslevel=1, mtime=0) as o1, gzip.GzipFile(filename="", mode="wb", fileobj=f2, compresslevel=1, mtime=0) as o2:
            while received < args.pairs and screened < depth:
                count = min(depth-screened, max(3 * args.pairs, 300000), max(args.pairs - received, int((args.pairs-received)*1.5 * ((screened+1)/(passed+1) if screened else 1))))
                with tempfile.TemporaryDirectory(dir=data / "downloads", prefix=run_id + "_") as d:
                    temp = Path(d)
                    priorities = extract(paths, temp, perm[screened:screened+count], depth)
                    log = data / "logs" / f"{run_id}.kneaddata.{len(batches)+1}.log"
                    fastp_report = data / "logs" / f"{run_id}.fastp.{len(batches)+1}.json"
                    fastp_log = data / "logs" / f"{run_id}.fastp.{len(batches)+1}.log"
                    accepted, fastp_qc = clean_batch(temp, args, priorities, log, fastp_report, fastp_log)
                    batches.append({"screened": count, "passed": len(accepted), "log": log.name,
                                    "fastp_report": fastp_report.name,
                                    "fastp_passing_pairs": fastp_qc["summary"]["after_filtering"]["total_reads"] // 2,
                                    "adapter_trimmed_reads": fastp_qc["adapter_cutting"]["adapter_trimmed_reads"]})
                    screened += count
                    passed += len(accepted)
                    for rank in sorted(accepted)[:args.pairs-received]:
                        a, b = accepted[rank]
                        o1.write(a)
                        o2.write(b)
                        received += 1
    if received != args.pairs:
        raise ValueError(f"{run_id} has only {received} surviving pairs; see saved KneadData logs")
    for p, dest in zip(parts, targets):
        p.replace(dest)
    summary = dict(run_id=run_id, source_pairs=depth, screened_pairs=screened, passed_pairs=passed,
                   retained_pairs=received, batches=batches, seed=str(seed), rng="NumPy PCG64; shuffled source ordinal array",
                   numpy=np.__version__, reference=args.reference.name, bowtie2_options="--very-sensitive-local",
                   preprocessing="fastp 1.4.0: paired adapter detection, polyG/polyX tail trimming, no quality filter; then KneadData strict GRCh38 host screen",
                   host_filter="KneadData --decontaminate-pairs strict --bypass-trim --bypass-trf",
                   sha256_r1=digest(targets[0]), sha256_r2=digest(targets[1]),
                   wall_seconds=round(time.monotonic()-started, 2),
                   max_child_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    pending = marker.with_suffix(".json.part")
    pending.write_text(json.dumps(summary, indent=2) + "\n")
    pending.replace(marker)
    for p in paths:
        p.unlink()
    qc.unlink(missing_ok=True)
    print(f"{run_id}: {received:,} retained / {screened:,} screened", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--reference", type=Path, required=True, help="Bowtie2 reference basename")
    parser.add_argument("--kneaddata", default="kneaddata")
    parser.add_argument("--fastp", default="fastp")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--pairs", type=int, default=100000)
    parser.add_argument("--run", help="Process one already downloaded run")
    args = parser.parse_args()
    args.data = args.data.resolve()
    args.reference = args.reference.resolve()
    for name in ("logs", "reads", "downloads"):
        (args.data / name).mkdir(parents=True, exist_ok=True)
    with (args.data / "downloads" / "consumer.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (args.data / "cohort.csv").open() as f:
            rows = sorted(csv.DictReader(f), key=lambda r: int(r["pair_count"]))
        if args.run:
            rows = [next(r for r in rows if r["run_id"] == args.run)]
        while not all((args.data / "logs" / (r["run_id"]+".json")).exists() for r in rows):
            for row in rows:
                name = row["run_id"]
                if (args.data / "logs" / (name + ".json")).exists():
                    continue
                if args.run or (args.data / "downloads" / (name + ".verified")).exists():
                    run(row, args)
                    break
            else:
                time.sleep(3)


if __name__ == "__main__":
    main()
