"""Build per-swab minimizer graphs from the adapter-trimmed 100k-pair reads.

Nodes: (m=9)-mer window minimizers (w=11 consecutive m-mers, so each window spans 19 bp),
ordered by a fixed 64-bit hash. Node count = number of super-k-mers (runs of consecutive
windows sharing a minimizer). Directed edge a->b counts how often minimizer b directly
follows minimizer a within a read. Unlike a de Bruijn graph, these edges record which words
co-occur on the same molecule, information absent from any k-mer count table of length <= m.
"""
import argparse
import csv
import gzip
import hashlib
from pathlib import Path

import numpy as np

M, W = 9, 11
ENC = np.full(256, 4, dtype=np.uint8)
for _i, _b in enumerate(b"ACGT"):
    ENC[_b] = _i


def read_bases(r1, r2):
    seqs = []
    for path in (r1, r2):
        with gzip.open(path, "rb") as handle:
            seqs.extend(line.rstrip(b"\r\n") for i, line in enumerate(handle) if i % 4 == 1)
    return ENC[np.frombuffer(b"N".join(seqs), dtype=np.uint8)]


def mix(x):
    x = x + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def minimizer_graph(bases, m=M, w=W):
    size = bases.size - m + 1
    codes = np.zeros(size, dtype=np.int64)
    bad = np.zeros(size, dtype=bool)
    for off in range(m):
        digit = bases[off:off + size]
        codes = codes * 4 + (digit & 3)
        bad |= digit > 3
    with np.errstate(over="ignore"):
        h = mix(codes.astype(np.uint64))
    h[bad] = np.iinfo(np.uint64).max
    windows = np.lib.stride_tricks.sliding_window_view(h, w)
    pos = windows.argmin(1) + np.arange(windows.shape[0])
    badw = np.lib.stride_tricks.sliding_window_view(bad, w).any(1)
    mins = codes[pos]
    valid = ~badw
    contiguous = valid[1:] & valid[:-1]          # consecutive windows of the same read
    change = mins[1:] != mins[:-1]
    run_start = valid.copy()
    run_start[1:] &= ~contiguous | change
    node_counts = np.bincount(mins[run_start], minlength=4 ** m)
    step = contiguous & change
    pair = mins[:-1][step] * 4 ** m + mins[1:][step]
    edges, edge_counts = np.unique(pair, return_counts=True)
    return node_counts.astype(np.int32), (edges // 4 ** m).astype(np.int32), (edges % 4 ** m).astype(np.int32), edge_counts.astype(np.int32)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--m", type=int, default=M)
    ap.add_argument("--w", type=int, default=W)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader((args.data / "cohort.csv").open(newline="")))
    for row in rows:
        target = args.out / f"{row['run_id']}.npz"
        if target.exists():
            continue
        nodes, src, dst, ecount = minimizer_graph(read_bases(args.data / row["r1"], args.data / row["r2"]), args.m, args.w)
        np.savez_compressed(target, node_counts=nodes, src=src, dst=dst, edge_counts=ecount,
                            m=args.m, w=args.w, r1_sha256=hashlib.sha256((args.data / row["r1"]).read_bytes()).hexdigest())
        print(f"{row['run_id']}: {np.count_nonzero(nodes):,} nodes, {src.size:,} edges "
              f"({np.sum(ecount >= 2):,} seen twice or more)", flush=True)


if __name__ == "__main__":
    main()
