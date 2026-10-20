"""Synthetic checks for node features, edge normalization, and a tiny training run.

Run with the env that has torch and torch_geometric:
  python tests/test_dbg_model.py
"""
import gzip
import json
import os
import pickle
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from node_embedding_methods.sub_k_mer_freq import (  # noqa: E402
    kmer_to_index,
    rope_kmer_embedding,
    subkmer_frequencies_in_kmer,
    subkmer_frequencies_in_kmer_positional,
)


def _binary_macro_f1(features, labels) -> float:
    """Logistic regression. Identical class-conditional features stay near chance."""
    x = np.concatenate([np.stack(features), np.ones((len(features), 1))], axis=1)
    y = np.asarray(labels, dtype=np.float64)
    weight = np.zeros(x.shape[1])
    for _ in range(400):
        logit = np.clip(x @ weight, -20, 20)
        prob = 1 / (1 + np.exp(-logit))
        weight -= 0.8 * (x.T @ (prob - y) / len(y))
    guess = (x @ weight > 0).astype(int)
    scores = []
    for cls in (0, 1):
        tp = np.sum((guess == cls) & (y == cls))
        fp = np.sum((guess == cls) & (y != cls))
        fn = np.sum((guess != cls) & (y == cls))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall))
    return float(sum(scores) / 2)


class KmerFeatureTests(unittest.TestCase):
    def test_index_distinguishes_order_and_n(self):
        self.assertEqual(kmer_to_index("AC"), 1)
        self.assertEqual(kmer_to_index("CA"), 4)
        self.assertNotEqual(kmer_to_index("AT"), kmer_to_index("TA"))
        self.assertEqual(kmer_to_index("AN", skip_N=False), 4)

    def test_rope_beats_bag_when_only_order_changes(self):
        # Same dinucleotide multiset, different order.
        left, right = "AACA", "ACAA"
        kwargs = dict(subkmer_len=2, skip_N=True, normalize=True)
        bag_left = subkmer_frequencies_in_kmer(left, **kwargs)
        bag_right = subkmer_frequencies_in_kmer(right, **kwargs)
        self.assertTrue(np.allclose(bag_left, bag_right))
        self.assertFalse(np.allclose(
            subkmer_frequencies_in_kmer_positional(left, **kwargs),
            subkmer_frequencies_in_kmer_positional(right, **kwargs)))
        rope_left = rope_kmer_embedding(left, **kwargs)
        rope_right = rope_kmer_embedding(right, **kwargs)
        self.assertFalse(np.allclose(rope_left, rope_right))
        self.assertTrue(np.allclose(rope_left, rope_kmer_embedding(left, **kwargs)))

        rows = {"bag": [], "pos": [], "rope": []}
        labels = []
        for _ in range(16):
            for label, kmer in ((0, left), (1, right)):
                rows["bag"].append(subkmer_frequencies_in_kmer(kmer, **kwargs))
                rows["pos"].append(subkmer_frequencies_in_kmer_positional(kmer, **kwargs))
                rows["rope"].append(rope_kmer_embedding(kmer, **kwargs))
                labels.append(label)
        bag_f1 = _binary_macro_f1(rows["bag"], labels)
        pos_f1 = _binary_macro_f1(rows["pos"], labels)
        rope_f1 = _binary_macro_f1(rows["rope"], labels)
        self.assertGreater(rope_f1, bag_f1 + 0.3)
        self.assertGreater(pos_f1, bag_f1 + 0.3)
        self.assertGreater(rope_f1, 0.9)


class GraphBuildTests(unittest.TestCase):
    def test_pairs_mates_and_leaves_subsampled_names_alone(self):
        from create_dbgs_cli import group_paired_samples, output_stem

        groups = group_paired_samples([
            "/data/CAMDA20_MetaSUB_CSD16_NYC_005_1.fastq.gz",
            "/data/CAMDA20_MetaSUB_CSD16_NYC_005_2.fastq.gz",
            "/data/CAMDA20_MetaSUB_CSD16_NYC_005_1_subsampled_20_percent.fastq",
        ])
        self.assertEqual(len(groups), 2)
        paired = [group for group in groups if len(group) == 2][0]
        self.assertEqual(output_stem(paired), "CAMDA20_MetaSUB_CSD16_NYC_005")

    def _edge_weight(self, graph, src, dst):
        weight = graph.weight.view(-1)
        for edge in range(graph.edge_index.shape[1]):
            if graph.kmer[int(graph.edge_index[0, edge])] == src and graph.kmer[int(graph.edge_index[1, edge])] == dst:
                return float(weight[edge])
        self.fail(f"missing edge {src}->{dst}")

    def _weights(self, graph):
        weight = graph.weight.view(-1)
        found = {}
        for edge in range(graph.edge_index.shape[1]):
            key = (graph.kmer[int(graph.edge_index[0, edge])], graph.kmer[int(graph.edge_index[1, edge])])
            found[key] = float(weight[edge])
        return found

    def test_source_norm_keeps_rare_edges_and_ignores_depth(self):
        from create_dbgs_cli import build_graph_max

        seqs = ["ACGTAC"] * 20 + ["GGGGGG"]
        with tempfile.TemporaryDirectory() as tmp:
            build_graph_max("rare", 0, seqs, outdir=tmp, kmer_len=4, normalization_method="source",
                            node_feature_method="rope", normalize_node_features=True)
            build_graph_max("rare_max", 0, seqs, outdir=tmp, kmer_len=4, normalization_method="max",
                            node_feature_method="subkmer_freq")
            build_graph_max("deep", 0, seqs * 4, outdir=tmp, kmer_len=4, normalization_method="source",
                            node_feature_method="rope")
            with open(Path(tmp) / "rare.labeled_dbg", "rb") as handle:
                source = pickle.load(handle)
            with open(Path(tmp) / "rare_max.labeled_dbg", "rb") as handle:
                max_norm = pickle.load(handle)
            with open(Path(tmp) / "deep.labeled_dbg", "rb") as handle:
                deep = pickle.load(handle)

        self.assertEqual(source.x.shape[1], 32)
        self.assertEqual(len(source.kmer), source.num_nodes)
        self.assertAlmostEqual(self._edge_weight(source, "GGGG", "GGGG"), 1.0)
        self.assertLess(self._edge_weight(max_norm, "GGGG", "GGGG"), 0.2)
        totals = {}
        source_weights = source.weight.view(-1)
        for edge in range(source.edge_index.shape[1]):
            src = source.kmer[int(source.edge_index[0, edge])]
            totals[src] = totals.get(src, 0.0) + float(source_weights[edge])
        for total in totals.values():
            self.assertAlmostEqual(total, 1.0, places=5)
        self.assertEqual(self._weights(source).keys(), self._weights(deep).keys())
        for key, value in self._weights(source).items():
            self.assertAlmostEqual(value, self._weights(deep)[key], places=5)


def _biased_reads(seed, weights, n_reads=12, length=80):
    rng = random.Random(seed)
    alphabet = "ACGT"
    return ["".join(rng.choices(alphabet, weights=weights, k=length)) for _ in range(n_reads)]


def _write_fastq(path, reads):
    with open(path, "w") as handle:
        for index, read in enumerate(reads):
            handle.write(f"@r{index}\n{read}\n+\n{'I' * len(read)}\n")


class TrainingTests(unittest.TestCase):
    def test_two_communities_separate(self):
        env = os.environ.copy()
        env["PYTHONPATH"] = str(SRC)
        env["MPLBACKEND"] = "Agg"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reads_dir = root / "reads"
            graph_dir = root / "graphs"
            plot_dir = root / "plots"
            reads_dir.mkdir()
            graph_dir.mkdir()
            cities = {
                "AAA": [0.45, 0.05, 0.05, 0.45],
                "GGG": [0.05, 0.45, 0.45, 0.05],
            }
            stems = []
            for city, weights in cities.items():
                for sample in range(4):
                    stem = f"CAMDA20_MetaSUB_CSD16_{city}_{sample:03d}"
                    stems.append(stem)
                    _write_fastq(
                        reads_dir / f"{stem}_1.fastq",
                        _biased_reads(sample + (0 if city == "AAA" else 100), weights),
                    )
            # Same vector for every sample, so the function channel cannot encode the city.
            function_tsv = root / "functions.tsv"
            with open(function_tsv, "w") as handle:
                handle.write("sample\tf0\tf1\n")
                for stem in stems:
                    handle.write(f"{stem}\t1\t0\n")

            subprocess.check_call([
                sys.executable, str(SRC / "create_dbgs_cli.py"),
                "--indir", str(reads_dir),
                "--outdir", str(graph_dir),
                "--kmer_len", "4",
                "--subkmer_len", "2",
                "--node_feature_method", "rope",
                "--normalization_method", "source",
                "--normalize_node_features",
                "--threads", "1",
            ], env=env, cwd=str(SRC))
            built = list(graph_dir.glob("*.labeled_dbg"))
            self.assertEqual(len(built), 8)
            with open(graph_dir / "code_to_id.json") as handle:
                code_to_id = json.load(handle)
            self.assertEqual(code_to_id["AAA"], 0)
            self.assertEqual(code_to_id["GGG"], 1)

            outfile = root / "model.pkl"
            subprocess.check_call([
                sys.executable, str(SRC / "train_gnn_cli.py"),
                "--indir", str(graph_dir),
                "--outfile", str(outfile),
                "--plots_outdir", str(plot_dir),
                "--n_folds", "2",
                "--n_epochs", "30",
                "--patience", "30",
                "--train_batch_size", "4",
                "--shuffle_train",
                "--function_tsv", str(function_tsv),
                "--seed", "1",
            ], env=env, cwd=str(SRC))
            with open(outfile, "rb") as handle:
                result = pickle.load(handle)
        self.assertEqual(result["func_dim"], 2)
        self.assertEqual(tuple(result["oof_embedding"].shape), (8, 32))
        self.assertGreaterEqual(result["macro_f1"], 0.75)
        self.assertGreaterEqual(result["baseline_edge_mean"], 0.75)

    def test_gzipped_fastq_is_decoded(self):
        from utils.utils import get_reads_from_gzed_fq

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.fastq.gz"
            with gzip.open(path, "wt") as handle:
                handle.write("@r0\nACGTACGT\n+\nIIIIIIII\n")
            self.assertEqual(get_reads_from_gzed_fq(str(path)), ["ACGTACGT"])


if __name__ == "__main__":
    unittest.main()
