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

    def test_class_code_is_city_or_library(self):
        from utils.utils import sample_class_code

        self.assertEqual(
            sample_class_code("CAMDA20_MetaSUB_CSD16_BCN_012_1_kneaddata_subsampled_20_percent.fastq"),
            "BCN",
        )
        self.assertEqual(
            sample_class_code("CAMDA20_MetaSUB_CSD16_NYC_005_1.fastq.gz"),
            "NYC",
        )
        self.assertEqual(
            sample_class_code("haib17CEM5241_HMGMHCCXY_SL343499_1.fastq.gz"),
            "SL343499",
        )
        self.assertEqual(
            sample_class_code("haib17CEM5241_HMGMHCCXY_SL343499_2.fastq.gz"),
            "SL343499",
        )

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

    def test_unitigs_collapse_a_chain_and_keep_the_fork(self):
        from create_dbgs_cli import build_graph_max

        forbidden = {"TCGT", "CGTA", "GTAA", "GTAC"}
        sequence = list("ACGT")
        used = {"ACGT"}
        while len(used) < 12:
            extended = False
            for base in "ACGT":
                kmer = "".join(sequence[-3:]) + base
                if kmer not in used and kmer not in forbidden:
                    used.add(kmer)
                    sequence.append(base)
                    extended = True
                    break
            if not extended:
                break
        background = "".join(sequence)
        fork = ["TCGTAA"] * 4 + ["TCGTAC"] * 4
        with tempfile.TemporaryDirectory() as tmp:
            build_graph_max(
                "CAMDA20_MetaSUB_CSD16_BBB_000", 1, [background] + fork,
                outdir=tmp, kmer_len=4, normalization_method="source",
                node_feature_method="rope", normalize_node_features=True,
                compact_unitigs=True,
            )
            with open(Path(tmp) / "CAMDA20_MetaSUB_CSD16_BBB_000.labeled_dbg", "rb") as handle:
                graph = pickle.load(handle)
        self.assertEqual(graph.num_nodes, 4)
        self.assertEqual(graph.num_edges, 2)
        self.assertEqual(graph.x.shape[1], 34)
        weights = [float(item) for item in graph.weight.view(-1)]
        self.assertEqual(weights, [1.0, 1.0])
        long_unitigs = [float(item) for item in graph.x[:, -2] if float(item) > 3]
        self.assertEqual(len(long_unitigs), 1)
        with tempfile.TemporaryDirectory() as tmp:
            build_graph_max(
                "CAMDA20_MetaSUB_CSD16_AAA_000", 0, [background, "TCGTAA"],
                outdir=tmp, kmer_len=4, normalization_method="source",
                node_feature_method="rope", normalize_node_features=True,
                compact_unitigs=True,
            )
            with open(Path(tmp) / "CAMDA20_MetaSUB_CSD16_AAA_000.labeled_dbg", "rb") as handle:
                path_graph = pickle.load(handle)
        self.assertEqual(path_graph.num_nodes, 2)
        self.assertEqual(path_graph.num_edges, 0)
        self.assertEqual(int(path_graph.weight.numel()), 0)

    def test_min_count_drops_a_singleton(self):
        from create_dbgs_cli import build_graph_max

        with tempfile.TemporaryDirectory() as tmp:
            build_graph_max(
                "rare", 0, ["AAAAA", "AAAAA", "CCCC"], outdir=tmp, kmer_len=4,
                node_feature_method="rope", min_count=2,
            )
            with open(Path(tmp) / "rare.labeled_dbg", "rb") as handle:
                graph = pickle.load(handle)
        self.assertEqual(graph.kmer, ["AAAA"])
        self.assertEqual(graph.num_edges, 1)

    def test_branches_keep_junction_probability_on_a_shared_vocabulary(self):
        from create_dbgs_cli import align_to_shared_vocabulary, build_graph_max

        def reads(arm_counts):
            exits = {"A": "AC", "C": "AC", "G": "AG"}
            sequences = []
            for arm, count in arm_counts.items():
                for index in range(count):
                    sequences.append("TACGT" + arm + exits[arm][index % 2])
            return sequences

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_graph_max(
                "heavy_a", 0, reads({"A": 8, "C": 2, "G": 2}), outdir=tmp, kmer_len=4,
                node_feature_method="rope", normalize_node_features=True,
                compact_unitigs=True, branch_only=True,
            )
            build_graph_max(
                "heavy_c", 1, reads({"A": 2, "C": 8, "G": 2}), outdir=tmp, kmer_len=4,
                node_feature_method="rope", normalize_node_features=True,
                compact_unitigs=True, branch_only=True,
            )
            with open(root / "heavy_a.labeled_dbg", "rb") as handle:
                heavy_a = pickle.load(handle)
            with open(root / "heavy_c.labeled_dbg", "rb") as handle:
                heavy_c = pickle.load(handle)
        self.assertEqual(heavy_a.num_nodes, 4)
        self.assertEqual(heavy_a.num_edges, 3)
        self.assertAlmostEqual(self._edge_weight(heavy_a, "TACGT", "ACGTA"), 8 / 12)
        self.assertAlmostEqual(self._edge_weight(heavy_a, "TACGT", "ACGTC"), 2 / 12)
        self.assertAlmostEqual(self._edge_weight(heavy_a, "TACGT", "ACGTG"), 2 / 12)
        aligned = align_to_shared_vocabulary([heavy_a, heavy_c])
        self.assertEqual(aligned[0].kmer, aligned[1].kmer)
        self.assertEqual(len(aligned[0].kmer), 4)
        self.assertGreater(
            self._edge_weight(aligned[0], "TACGT", "ACGTA"),
            self._edge_weight(aligned[1], "TACGT", "ACGTA"),
        )

    def test_skip_n_links_kept_kmers_and_keeps_isolated_nodes(self):
        from create_dbgs_cli import build_graph_max

        with tempfile.TemporaryDirectory() as tmp:
            build_graph_max(
                "gap", 0, ["ACGTNACGT"], outdir=tmp, kmer_len=4,
                normalization_method="source", node_feature_method="rope",
                normalize_node_features=True, skip_N=True,
            )
            build_graph_max(
                "alone", 0, ["AAAA"], outdir=tmp, kmer_len=4,
                normalization_method="source", node_feature_method="rope",
                skip_N=True,
            )
            build_graph_max(
                "with_n", 0, ["ACGTNAC"], outdir=tmp, kmer_len=4,
                normalization_method="source", node_feature_method="subkmer_freq",
                skip_N=False,
            )
            with open(Path(tmp) / "gap.labeled_dbg", "rb") as handle:
                gap = pickle.load(handle)
            with open(Path(tmp) / "alone.labeled_dbg", "rb") as handle:
                alone = pickle.load(handle)
            with open(Path(tmp) / "with_n.labeled_dbg", "rb") as handle:
                with_n = pickle.load(handle)
        self.assertAlmostEqual(self._edge_weight(gap, "ACGT", "ACGT"), 1.0)
        self.assertEqual(alone.num_nodes, 1)
        self.assertEqual(alone.num_edges, 0)
        self.assertEqual(alone.kmer, ["AAAA"])
        self.assertEqual(with_n.num_nodes, 4)

    def test_packed_k31_matches_distinct_kmers(self):
        from create_dbgs_cli import build_graph_max

        k = 31
        rng = random.Random(1)
        reads = ["".join(rng.choices("ACGT", k=80)) for _ in range(200)]
        distinct = {
            read[start:start + k]
            for read in reads
            for start in range(len(read) - k + 1)
        }
        with tempfile.TemporaryDirectory() as tmp:
            build_graph_max(
                "k31", 0, reads, outdir=tmp, kmer_len=k,
                normalization_method="source", node_feature_method="rope",
                normalize_node_features=True, skip_N=True,
            )
            with open(Path(tmp) / "k31.labeled_dbg", "rb") as handle:
                graph = pickle.load(handle)
        self.assertEqual(graph.num_nodes, len(distinct))
        self.assertEqual(len(graph.kmer), graph.num_nodes)
        self.assertEqual(graph.x.shape[1], 32)
        totals = {}
        weights = graph.weight.view(-1)
        for edge in range(graph.edge_index.shape[1]):
            src = graph.kmer[int(graph.edge_index[0, edge])]
            self.assertEqual(len(src), k)
            totals[src] = totals.get(src, 0.0) + float(weights[edge])
        for total in totals.values():
            self.assertAlmostEqual(total, 1.0, places=5)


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


class CohortGraphTests(unittest.TestCase):
    def test_one_graph_keeps_a_column_per_sample(self):
        from cohort_graph import build_cohort_graph, seeded_neighborhood

        reads = ["ACGTACGTACGTACGTACGT"]
        graph = build_cohort_graph({"alpha": reads, "beta": reads}, k=4)
        self.assertEqual(graph.abundance.shape[1], 2)
        self.assertEqual(graph.x.shape[1], 8)
        self.assertGreater(float(graph.abundance[:, 0].sum()), 0)
        self.assertGreater(float(graph.abundance[:, 1].sum()), 0)
        self.assertTrue(seeded_neighborhood(graph, graph.unitig[0][:4], hops=0))

    def test_held_out_genome_is_labeled_on_the_joint_graph(self):
        from branch_tasks import evaluate_cohort, label_unitigs, simulate_cohort
        from cohort_graph import build_cohort_graph

        samples, truth = simulate_cohort(
            n_genomes=2, length=500, reads_per_genome=40, k=15, seed=2,
        )
        graph = build_cohort_graph(samples, k=truth["k"])
        labels, owners = label_unitigs(graph.unitig, truth, graph.abundance, graph.sample_names)
        self.assertGreater(int((labels == 0).sum()), 0)
        self.assertGreater(int((labels == 1).sum()), 0)
        self.assertGreater(int((labels == 2).sum()), 0)
        scores = evaluate_cohort(graph, labels, owners, truth["held_out"])
        self.assertGreater(scores["n_test"], 0)
        self.assertGreaterEqual(scores["logistic_macro_f1"], 0.0)
        self.assertGreaterEqual(scores["n_variant_seeds"], 1)


class FlankGraphTests(unittest.TestCase):
    def test_extension_past_the_bait_keeps_both_alleles_and_drops_decoys(self):
        from branch_tasks import _dna, _kmers_covering, _reads, _snp
        from flank_graph import kmer_fraction, local_unitig_graph, recruit_flanks

        genome = _dna(random.Random(1), 400)
        snp_at = 200
        varied = _snp(genome, snp_at)
        k = 21
        bait = genome[snp_at - 40:snp_at]
        ancestral_only = _kmers_covering(genome, snp_at, k) - _kmers_covering(varied, snp_at, k)
        variant_only = _kmers_covering(varied, snp_at, k) - _kmers_covering(genome, snp_at, k)
        self.assertTrue(ancestral_only)
        self.assertTrue(variant_only)
        self.assertTrue(all(kmer not in bait for kmer in variant_only))

        # The bait read ends on the SNP, so the allele is only on the next read.
        downstream_at = snp_at - k
        down_ancestral = genome[downstream_at:downstream_at + 80]
        down_variant = varied[downstream_at:downstream_at + 80]
        self.assertNotIn(bait, down_ancestral)
        self.assertNotIn(bait, down_variant)

        decoy_genome = _dna(random.Random(2), 400)
        decoys = _reads(decoy_genome, 20, 80, random.Random(3), 0.0)
        self.assertTrue(all(bait not in seq for seq in decoys))

        records = [
            ((bait,), "locus"),
            ((down_ancestral,), "locus"),
            ((down_variant,), "locus"),
        ]
        records.extend(((seq,), "decoy") for seq in decoys)
        # Background reads from the locus. Far-away reads must stay unrecruited
        # except through the two tip rounds, and every kept spelling is real sequence.
        records.extend(
            ((seq,), "locus") for seq in _reads(genome, 30, 80, random.Random(4), 0.0)
        )
        records.extend(
            ((seq,), "locus") for seq in _reads(varied, 30, 80, random.Random(5), 0.0)
        )

        recruited = recruit_flanks(records, bait, k=k, steps=2)
        self.assertFalse(recruited.stopped)
        self.assertEqual(sum(tag == "decoy" for tag in recruited.tags), 0)
        self.assertTrue(any(seq == down_variant for seq in recruited.windows))

        graph = local_unitig_graph(recruited.windows, k)
        self.assertGreater(graph.n_nodes, 0)
        self.assertEqual(kmer_fraction(ancestral_only, graph.spellings), 1.0)
        self.assertEqual(kmer_fraction(variant_only, graph.spellings), 1.0)
        for spelling in graph.spellings:
            self.assertTrue(spelling in genome or spelling in varied)

    def test_absent_bait_recruits_nothing(self):
        from flank_graph import local_unitig_graph, recruit_flanks

        records = [(("ACGT" * 20,), "locus"), (("TGCA" * 20,), "locus")]
        recruited = recruit_flanks(records, "N" * 40, k=21, steps=2)
        self.assertEqual(recruited.n_reads, 0)
        self.assertEqual(recruited.windows, [])
        self.assertFalse(recruited.stopped)
        graph = local_unitig_graph(recruited.windows, 21)
        self.assertEqual(graph.n_nodes, 0)
        self.assertEqual(graph.n_edges, 0)
        self.assertEqual(graph.longest, 0)

    def test_mate_jump_ignores_a_middle_match(self):
        from flank_graph import local_unitig_graph, recruit_flanks

        k = 21
        read1 = "AC" * 60
        bait = "AC" * 20
        read2 = ("G" * 30) + ("T" * 40) + ("G" * 30)
        self.assertIn(bait, read1)
        self.assertNotIn(bait, read2)

        def kmers(seq):
            return {seq[index:index + k] for index in range(len(seq) - k + 1)}

        self.assertFalse(kmers(read1) & kmers(read2))
        marker = "AAACCCGGGTTTAAACCCGGGT"
        decoy = ("T" * 30) + marker + ("T" * 30)
        # The decoy shares the mate's middle k-mer and neither of its end k-mers.
        self.assertIn("T" * k, decoy)
        self.assertNotIn(read2[:k], decoy)
        self.assertNotIn(read2[-k:], decoy)

        records = [((read1, read2), "pair"), ((decoy,), "decoy")]
        recruited = recruit_flanks(records, bait, k=k, steps=2)
        self.assertFalse(recruited.stopped)
        self.assertIn(read2, recruited.windows)
        self.assertTrue(all(marker not in seq for seq in recruited.windows))
        graph = local_unitig_graph(recruited.windows, k)
        self.assertTrue(any("T" * k in spelling for spelling in graph.spellings))
        self.assertTrue(all(marker not in spelling for spelling in graph.spellings))

    def test_recruitment_stops_at_the_read_cap(self):
        from flank_graph import recruit_flanks

        bait = "ACGT" * 10
        records = [((bait + "ACGT"), "x") for _ in range(5)]
        recruited = recruit_flanks(records, bait, k=4, steps=2, max_reads=2)
        self.assertTrue(recruited.stopped)
        self.assertLessEqual(recruited.n_reads, 2)
        self.assertEqual(recruited.per_round, [2])


class NovelFlankTests(unittest.TestCase):
    def test_one_hop_keeps_the_allele_and_drops_the_shared_tip(self):
        from branch_tasks import _dna
        from flank_graph import local_unitig_graph, recruit_flanks
        from novel_flank import (
            cut_unitigs,
            flank_pass,
            held_out_alleles,
            kmers_found_in,
            mutate,
            score_spellings,
            spelling_kmers,
        )

        genome = _dna(random.Random(1), 250)
        k = 21
        bait = genome[20:60]
        snp_at = 80
        catalog = mutate(genome, [snp_at])
        held = held_out_alleles(genome, catalog, [snp_at], k)
        self.assertTrue(held)
        self.assertTrue(all(kmer not in catalog for kmer in held))

        # Round 0 ends on a tip. Round 1 has the true continuation and a second
        # genome that shares that tip and then diverges, so the allele is a
        # separate unitig from the shared branch.
        bait_read = genome[20:140]
        tip = bait_read[-k:]
        true_extension = genome[140 - k:200]
        alt = next(base for base in "ACGT" if base != genome[140])
        body = _dna(random.Random(2), 60)
        decoy = tip + alt + body
        self.assertIn(bait, bait_read)
        self.assertTrue(all(kmer in bait_read for kmer in held))
        self.assertNotIn(bait, decoy)
        self.assertNotIn(bait, true_extension)
        self.assertTrue(spelling_kmers([body], k).isdisjoint(spelling_kmers([genome], k)))

        recruited = recruit_flanks(
            [((bait_read,), "locus"), ((true_extension,), "locus"), ((decoy,), "decoy")],
            bait, k=k, steps=1,
        )
        self.assertFalse(recruited.stopped)
        self.assertIn(decoy, recruited.windows)
        spellings = local_unitig_graph(recruited.windows, k).spellings
        self.assertGreater(len(spellings), 1)
        blocked = kmers_found_in(spelling_kmers(spellings, k), [body], k)
        self.assertTrue(blocked)
        before = score_spellings(spellings, k, held, spelling_kmers([genome], k), blocked)
        kept = cut_unitigs(spellings, k, blocked)
        after = score_spellings(kept, k, held, spelling_kmers([genome], k), blocked)
        self.assertEqual(after["heldout_recall"], 1.0)
        self.assertTrue(all(body[0:k] not in spelling for spelling in kept))
        verdict = flank_pass(recruited.n_reads, recruited.stopped, before, after)
        self.assertTrue(verdict["bars"]["cut"])
        self.assertGreater(verdict["other_removed"], verdict["allele_removed"])


class BubbleTrackTests(unittest.TestCase):
    def test_each_planted_bubble_gets_its_label_and_shallow_abstains(self):
        from bubble_track import STRAIN, evaluate_schedule

        deep = evaluate_schedule(n_per_class=1, n_samples=8, shallow=False, seed=1)
        self.assertGreaterEqual(deep["recalls"]["strain"], 0.8)
        self.assertGreaterEqual(deep["recalls"]["repeat"], 0.8)
        self.assertGreaterEqual(deep["recalls"]["error"], 0.8)
        self.assertGreater(deep["n_strain_calls"], 0)

        shallow = evaluate_schedule(n_per_class=1, n_samples=8, shallow=True, seed=1)
        self.assertEqual(shallow["n_strain_calls"], 0)
        few = evaluate_schedule(n_per_class=1, n_samples=2, shallow=True, seed=1)
        self.assertEqual(few["n_strain_calls"], 0)
        self.assertEqual(shallow["recalls"][STRAIN], 0.0)


if __name__ == "__main__":
    unittest.main()
