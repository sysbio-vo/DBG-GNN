"""Count oriented words and observed adjacent k-mer transitions in paired FASTQ."""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
import os
import tempfile
from pathlib import Path

import numpy as np


KS = (4, 5)
DEPTH = 100_000
ENCODE = np.full(256, 4, dtype=np.uint8)
for code, base in enumerate(b"ACGT"):
    ENCODE[base] = ENCODE[ord(chr(base).lower())] = code


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def atomic_save(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            name = handle.name
            write(handle)
        os.replace(name, path)
    finally:
        if name:
            Path(name).unlink(missing_ok=True)


def read_cohort(data):
    with (data / "cohort.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or len({r["run_id"] for r in rows}) != len(rows):
        raise ValueError("expected a nonempty cohort with unique run IDs")
    if any(not r[key] for r in rows for key in ("city", "site", "r1", "r2", "fold")):
        raise ValueError("missing cohort fields")
    assignments = {}
    for row in rows:
        group = (row["city"], row["site"])
        if assignments.setdefault(group, row["fold"]) != row["fold"]:
            raise ValueError(f"site assigned to multiple folds: {group}")
    return rows


def fastq(path):
    with gzip.open(path, "rb") as handle:
        while header := handle.readline():
            seq = handle.readline().rstrip(b"\r\n")
            plus = handle.readline()
            qual = handle.readline().rstrip(b"\r\n")
            if not header.startswith(b"@") or not plus.startswith(b"+") or not seq or len(seq) != len(qual):
                raise ValueError(f"malformed FASTQ record in {path}: {header[:64]!r}")
            name = header.split()[0]
            if name.endswith((b"/1", b"/2")):
                name = name[:-2]
            yield name, seq


def read_pairs(r1, r2):
    for left, right in itertools.zip_longest(fastq(r1), fastq(r2)):
        if left is None or right is None or left[0] != right[0]:
            raise ValueError(f"FASTQ mates out of sync in {r1} and {r2}")
        yield left[1], right[1]


def count_batch(reads, spectra, edges):
    # A sentinel at each read boundary prevents mate-, record- and chunk-spanning words.
    bases = ENCODE[np.frombuffer(b"N".join(reads), dtype=np.uint8)]
    for k in (4, 5, 6):
        if bases.size < k:
            continue
        size = bases.size - k + 1
        codes = np.zeros(size, dtype=np.int32)
        valid = np.ones(size, dtype=bool)
        for offset in range(k):
            digit = bases[offset:offset + size]
            codes = 4 * codes + digit
            valid &= digit < 4
        spectra[k] += np.bincount(codes[valid], minlength=4**k)
        if k in edges:
            consecutive = valid[:-1] & valid[1:]
            src = codes[:-1][consecutive]
            dst = codes[1:][consecutive]
            transition = 4 * src + dst % 4
            edges[k] += np.bincount(transition, minlength=4**(k + 1))


def count_pairs(pairs):
    spectra = {k: np.zeros(4**k, dtype=np.int64) for k in (4, 5, 6)}
    edges = {k: np.zeros(4**(k + 1), dtype=np.int64) for k in KS}
    pending = []
    n_pairs = 0
    for left, right in pairs:
        n_pairs += 1
        pending.extend((left, right))
        if len(pending) == 2048:
            count_batch(pending, spectra, edges)
            pending.clear()
    if pending:
        count_batch(pending, spectra, edges)
    for k in KS:
        if not np.array_equal(edges[k], spectra[k + 1]):
            raise ValueError(f"edge counts disagree with the independent {k + 1}-mer spectrum")
    return spectra, edges, n_pairs


def build_one(data, row):
    accession = row["run_id"]
    r1, r2 = (data / row[key] for key in ("r1", "r2"))
    marker = data / "logs" / f"{accession}.json"
    qc = json.loads(marker.read_text())
    if qc["retained_pairs"] != DEPTH:
        raise ValueError(f"{accession}: acquisition did not certify {DEPTH} pairs")
    hashes = [digest(r1), digest(r2), digest(marker), digest(__file__)]
    if hashes[:2] != [qc["sha256_r1"], qc["sha256_r2"]]:
        raise ValueError(f"{accession}: screened FASTQ checksum differs from the acquisition log")
    out = data / "graphs" / f"{accession}.npz"
    if out.exists():
        with np.load(out) as prior:
            if list(prior["input_sha256"]) == hashes:
                return out
    spectra, edges, n = count_pairs(read_pairs(r1, r2))
    if n != DEPTH:
        raise ValueError(f"{accession}: found {n} pairs, expected {DEPTH}")
    values = {f"counts_{k}": v for k, v in spectra.items()}
    values.update({f"edges_{k}": v for k, v in edges.items()})
    atomic_save(out, lambda f: np.savez_compressed(f, **values, pairs=n, input_sha256=hashes))
    print(f"{accession}: {n} read pairs; exact edge/spectrum match; saved {out}", flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--ready-only", action="store_true", help="process only completed acquisitions")
    group.add_argument("--run-id", help="process a single cohort accession")
    args = parser.parse_args()
    rows = read_cohort(args.data)
    if args.run_id and args.run_id not in {r["run_id"] for r in rows}:
        parser.error("unknown cohort accession")
    for row in rows:
        if args.run_id and row["run_id"] != args.run_id:
            continue
        if args.ready_only and not (args.data / "logs" / (row["run_id"] + ".json")).exists():
            continue
        build_one(args.data, row)


if __name__ == "__main__":
    main()
