"""Checks that distinguish the benchmark from legacy N-bridging and score selection."""
import itertools
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from metasub_benchmark import PRIMARY, features, graph_fit, make_graph, paired_contrast, validate_folds
from metasub_graphs import count_pairs
from model_zoo import GCN_MLP


def test_independent_spectra_with_ambiguous_bases_and_mate_boundaries():
    pairs = [(b"AAACTGNAACT", b"TGCA"), (b"CCGGGTT", b"actgnGGGTT")]
    spectra, edges, n = count_pairs(iter(pairs))
    assert n == len(pairs)
    reads = [seq.decode().upper() for pair in pairs for seq in pair]
    for k in (4, 5, 6):
        counts = Counter(seq[i:i+k] for seq in reads for i in range(len(seq)-k+1)
                         if set(seq[i:i+k]) <= set("ACGT"))
        words = ["".join(word) for word in itertools.product("ACGT", repeat=k)]
        np.testing.assert_array_equal(spectra[k], [counts[word] for word in words])
    sample = {f"counts_{k}": x for k, x in spectra.items()}
    for k, v in edges.items():
        sample[f"edges_{k}"] = v
        np.testing.assert_array_equal(v, spectra[k+1])
        graph = make_graph(sample, k, features(k, 2))
        nodes = np.flatnonzero(spectra[k])
        src, dst = nodes[graph.edge_index.numpy()]
        transitions = 4*src + dst % 4
        np.testing.assert_array_equal(src % (4**(k-1)), dst//4)
        np.testing.assert_allclose(graph.edge_weight, spectra[k+1][transitions]/spectra[k+1].max())
        assert np.all(graph.x.sum(axis=1).numpy() == k-1)


def test_weighted_gat_uses_edge_values_and_both_models_update():
    spectra, edges, _ = count_pairs([(b"ACGTGCGCGCGCGACG", b"GCGACGAAAAT")])
    stats = {f"counts_{k}": v for k, v in spectra.items()}
    stats.update({f"edges_{k}": v for k, v in edges.items()})
    graph = make_graph(stats, 4, features(4, 2))
    model = GCN_MLP(16, 2, seed=2020, convolution="gat").eval()
    batch = torch.zeros(graph.num_nodes, dtype=torch.long)
    _, weighted = model(graph.x, graph.edge_index, graph.edge_weight, batch, return_embedding=True)
    _, unit = model(graph.x, graph.edge_index, torch.ones_like(graph.edge_weight), batch, return_embedding=True)
    assert not torch.allclose(weighted, unit)
    for name in ("gcn_k4_s2", "gat_k4_s2"):
        prob, emb, curve, _ = graph_fit([graph, graph, graph], np.array([0, 1, 0]), [0, 1], [2],
                                        2, name, 2020, 2, "cpu")
        assert prob.shape == (1, 2) and emb.shape == (1, 32) and curve.shape == (2, 2)
        assert np.isfinite(curve).all() and np.isclose(prob.sum(), 1)


def test_station_bootstrap_and_folds():
    rows = [{"run_id": f"{city}_{fold}", "city": city, "site": f"site{fold}", "fold": str(fold)}
            for city in ("X", "Y") for fold in range(5)]
    folds, _, cities = validate_folds(rows)
    assert len(folds) == 10 and cities == ["X", "Y"]
    predictions = []
    for name in PRIMARY:
        for row in rows:
            p = dict(row, model=name)
            p["predicted"] = p["city"] if name == PRIMARY[0] else {"X": "Y", "Y": "X"}[p["city"]]
            predictions.append(p)
    score = paired_contrast(rows, predictions, n_boot=100)
    assert score["ci_low"] == score["diff"] == score["ci_high"] == 1
