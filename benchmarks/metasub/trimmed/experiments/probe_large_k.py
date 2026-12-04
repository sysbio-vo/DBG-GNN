"""Feasibility probe for larger-k de Bruijn graphs on the adapter-trimmed 100k-pair swabs.

For one swab per city, reports per k: observed nodes/edges, branching, how far unitig
compaction would shrink the graph, solid (count>=2) sparsification, a minimizer graph,
and how much edge-set difference is sampling noise (two halves of one swab vs two cities).
Optionally times one exact k=11 GCN forward/backward on the GPU with the paper's model.
"""
import argparse
import csv
import gzip
import json
import time
from pathlib import Path

import numpy as np

ENC = np.full(256, 4, dtype=np.uint8)
for i, b in enumerate(b"ACGT"):
    ENC[b] = i


def load(r1, r2, limit=None):
    seqs = []
    for path in (r1, r2):
        with gzip.open(path, "rb") as h:
            for i, line in enumerate(h):
                if i % 4 == 1:
                    seqs.append(line.rstrip())
    n = len(seqs) // 2
    pairs = list(zip(seqs[:n], seqs[n:]))
    return pairs[:limit] if limit else pairs


def kmer_codes(reads, k):
    """All valid k-mer codes (uint64) not spanning read boundaries or non-ACGT."""
    bases = ENC[np.frombuffer(b"N".join(reads), dtype=np.uint8)]
    size = bases.size - k + 1
    codes = np.zeros(size, dtype=np.uint64)
    bad = np.zeros(size, dtype=bool)
    for off in range(k):
        d = bases[off:off + size]
        codes = (codes << np.uint64(2)) | d.astype(np.uint64) & np.uint64(3)
        bad |= d > 3
    return codes[~bad]


def graph_stats(reads, k, solid=1):
    nodes, ncount = np.unique(kmer_codes(reads, k), return_counts=True)
    edges, ecount = np.unique(kmer_codes(reads, k + 1), return_counts=True)
    mask = np.uint64(4 ** k - 1)
    if solid > 1:
        nodes = nodes[ncount >= solid]
        edges = edges[ecount >= solid]
        src, dst = edges >> np.uint64(2), edges & mask
        keep = np.isin(src, nodes) & np.isin(dst, nodes)
        edges = edges[keep]
    src, dst = edges >> np.uint64(2), edges & mask
    us, outd = np.unique(src, return_counts=True)
    vs, ind = np.unique(dst, return_counts=True)
    o = outd[np.searchsorted(us, src)]
    i = ind[np.searchsorted(vs, dst)]
    compactable = int(np.sum((o == 1) & (i == 1) & (src != dst)))
    return {"k": k, "solid": solid, "nodes": int(nodes.size), "edges": int(edges.size),
            "node_universe_frac": nodes.size / 4.0 ** k,
            "singleton_node_frac": float(np.mean(ncount == 1)) if solid == 1 else None,
            "mean_outdeg": edges.size / max(us.size, 1),
            "branching_node_frac": float(np.mean(outd > 1)),
            "unitigs": int(nodes.size - compactable),
            "compaction_factor": nodes.size / max(nodes.size - compactable, 1)}, edges


def minimizer_graph(reads, m, w):
    """Nodes = window minimizers (m-mers, hashed order); edges = consecutive distinct minimizers in a read."""
    bases = ENC[np.frombuffer(b"N".join(reads), dtype=np.uint8)]
    size = bases.size - m + 1
    codes = np.zeros(size, dtype=np.uint64)
    bad = np.zeros(size, dtype=bool)
    for off in range(m):
        d = bases[off:off + size]
        codes = (codes << np.uint64(2)) | d.astype(np.uint64) & np.uint64(3)
        bad |= d > 3
    h = (codes * np.uint64(0x9E3779B97F4A7C15)) ^ (codes >> np.uint64(7))
    h[bad] = np.iinfo(np.uint64).max
    win = np.lib.stride_tricks.sliding_window_view(h, w)
    arg = win.argmin(1) + np.arange(win.shape[0])
    badw = np.lib.stride_tricks.sliding_window_view(bad, w).any(1)
    mins = codes[arg]
    contiguous = ~badw[:-1] & ~badw[1:]
    change = contiguous & (mins[:-1] != mins[1:])
    e = np.unique(np.stack([mins[:-1][change], mins[1:][change]], 1), axis=0)
    return {"m": m, "w": w, "span_bp": m + w - 1, "nodes": int(np.unique(mins[~badw]).size),
            "edges": int(len(e)), "node_universe": 4 ** m}


def jaccard(a, b):
    return np.intersect1d(a, b, assume_unique=True).size / np.union1d(a, b).size


def gpu_probe(reads, k, sub_k=2):
    import torch
    import model_zoo
    from torch_geometric.data import Batch, Data
    nodes, _ = np.unique(kmer_codes(reads, k), return_counts=True)
    edges, ecount = np.unique(kmer_codes(reads, k + 1), return_counts=True)
    src, dst = edges >> np.uint64(2), edges & np.uint64(4 ** k - 1)
    ei = np.stack([np.searchsorted(nodes, src), np.searchsorted(nodes, dst)])
    # sub_k-mer composition of each node label (vectorised version of sub_k_mer_freq), unnormalised
    digits = np.stack([(nodes >> np.uint64(2 * (k - 1 - j))) & np.uint64(3) for j in range(k)], 1).astype(np.int64)
    sub = np.zeros(len(nodes), dtype=np.int64)
    x = np.zeros((len(nodes), 4 ** sub_k), dtype=np.float32)
    for start in range(k - sub_k + 1):
        sub[:] = 0
        for j in range(sub_k):
            sub = sub * 4 + digits[:, start + j]
        np.add.at(x, (np.arange(len(nodes)), sub), 1)
    g = Data(x=torch.from_numpy(x), edge_index=torch.from_numpy(ei.astype(np.int64)),
             edge_weight=torch.from_numpy((ecount / ecount.max()).astype(np.float32)))
    out = {}
    for conv in ("gcn", "gat"):
        model = model_zoo.GCN_MLP(x.shape[1], 4, seed=2020, convolution=conv).cuda()
        opt = torch.optim.Adam(model.parameters(), lr=0.01)
        for n_graphs in (1, 4):
            batch = Batch.from_data_list([g] * n_graphs).cuda()
            y = torch.zeros(n_graphs, dtype=torch.long, device="cuda")
            torch.cuda.reset_peak_memory_stats()
            times = []
            try:
                for rep in range(4):
                    torch.cuda.synchronize(); t = time.perf_counter()
                    opt.zero_grad()
                    loss = torch.nn.functional.cross_entropy(
                        model(batch.x, batch.edge_index, batch.edge_weight, batch.batch), y)
                    loss.backward(); opt.step()
                    torch.cuda.synchronize(); times.append(time.perf_counter() - t)
                out[f"{conv}_{n_graphs}graphs"] = {"step_s": min(times[1:]),
                                                   "peak_GB": torch.cuda.max_memory_allocated() / 1e9}
            except torch.OutOfMemoryError:
                out[f"{conv}_{n_graphs}graphs"] = "CUDA out of memory (8 GB card)"
            print(conv, n_graphs, out[f"{conv}_{n_graphs}graphs"], flush=True)
            del batch
            loss = None
            torch.cuda.empty_cache()
        del model, opt
        torch.cuda.empty_cache()
    out["nodes"], out["edges"] = int(len(nodes)), int(edges.size)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--skip-graphs", action="store_true", help="skip per-k graph stats and noise control")
    a = p.parse_args()
    rows = list(csv.DictReader((a.data / "cohort.csv").open()))
    picks = {}
    for r in rows:
        picks.setdefault(r["city"], r)
    report = {"samples": {c: r["run_id"] for c, r in picks.items()}, "graphs": [], "solid": [],
              "minimizer": [], "noise": [], "gpu": None}
    reads = {c: load(a.data / r["r1"], a.data / r["r2"]) for c, r in picks.items()}
    flat = {c: [s for pair in v for s in pair] for c, v in reads.items()}
    def save():
        a.out.write_text(json.dumps(report, indent=2) + "\n")
    for c in picks:
        for k in () if a.skip_graphs else (11, 13, 15, 21):
            s, _ = graph_stats(flat[c], k)
            report["graphs"].append({"city": c, **s})
            print(c, s, flush=True)
        for k in (11, 15):
            s, _ = graph_stats(flat[c], k, solid=2)
            report["solid"].append({"city": c, **s})
        for m, w in ((9, 11), (11, 11)):
            report["minimizer"].append({"city": c, **minimizer_graph(flat[c], m, w)})
        save()
    cities = list(picks)
    for k in () if a.skip_graphs else (9, 10, 11, 13):
        def edgeset(seqs):
            return np.unique(kmer_codes(seqs, k + 1))
        halves = {c: (edgeset([s for p in reads[c][:50000] for s in p]),
                      edgeset([s for p in reads[c][50000:] for s in p])) for c in cities}
        within = [jaccard(*halves[c]) for c in cities]
        between = [jaccard(halves[x][0], halves[y][0]) for i, x in enumerate(cities) for y in cities[i + 1:]]
        report["noise"].append({"k": k, "edge_jaccard_same_swab_halves": float(np.mean(within)),
                                "edge_jaccard_different_cities": float(np.mean(between))})
        print(report["noise"][-1], flush=True)
    if a.gpu:
        report["gpu"] = gpu_probe(flat[cities[0]], 11)
    save()


if __name__ == "__main__":
    main()
