"""At which k does the de Bruijn graph stop being complete? Measured on the prepared reads.

For each word length m: share of the 4^m possible words seen in a sample. Nodes of a graph with
k-mer nodes are the k-mers; its edges are the (k+1)-mers.

    python benchmarks/metasub/pooled_standardisation/graph_saturation.py DATA_WITH_READS SRR27257711 SRR27257401 SRR27257601 SRR27258085
"""
import gzip, itertools, sys
import numpy as np
DATA, runs = sys.argv[1], sys.argv[2:]
ENC = np.full(256, 4, dtype=np.uint8)
for c, b in enumerate(b"ACGT"): ENC[b] = c
MS = range(5, 15)

def words(run):
    seqs = []
    for mate in (1, 2):
        with gzip.open(f"{DATA}/reads/{run}_{mate}.fastq.gz", "rb") as h:
            seqs += [l.rstrip(b"\n") for l in itertools.islice(h, 1, None, 4)]
    codes = ENC[np.frombuffer(b"N".join(seqs), dtype=np.uint8)]
    out = {}
    for m in MS:
        n = codes.size - m + 1; w = np.zeros(n, dtype=np.int64); ok = np.ones(n, dtype=bool)
        for o in range(m):
            d = codes[o:o + n]; w = 4 * w + d; ok &= d < 4
        out[m] = np.unique(w[ok])
    return out

S = {r: words(r) for r in runs}
print("share of all possible words present, per sample (%):")
print("  m   possible   " + "  ".join(f"{r[-5:]:>7s}" for r in runs) + "   shared by two samples (Jaccard, first vs others)")
for m in MS:
    row = [len(S[r][m]) / 4**m * 100 for r in runs]
    jac = [len(np.intersect1d(S[runs[0]][m], S[r][m], assume_unique=True)) / len(np.union1d(S[runs[0]][m], S[r][m])) for r in runs[1:]]
    print(f" {m:2d} {4**m:10d}   " + "  ".join(f"{x:7.2f}" for x in row) + "   " + " ".join(f"{j:.2f}" for j in jac))
print("\ngraph with k-mer nodes: nodes present (%), edges present (%), mean outgoing edges per node (4 = complete, 1 = a simple path); sample", runs[0])
for k in range(5, 14):
    n, e = len(S[runs[0]][k]), len(S[runs[0]][k + 1])
    print(f"  k={k:2d}: nodes {n / 4**k * 100:6.2f}%   edges {e / 4**(k + 1) * 100:6.2f}%   out-degree {e / n:.2f}   nodes {n:,}  edges {e:,}")
