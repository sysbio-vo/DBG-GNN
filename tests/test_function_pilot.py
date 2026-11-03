"""Identifier mapping, fragments, split integrity, graphs, and label leakage.

Run with the gnn environment:
  python tests/test_function_pilot.py
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from function_pilot.decide import decide  # noqa: E402
from function_pilot.features import neighbor_term_scores  # noqa: E402
from function_pilot.fragments import make_fragments  # noqa: E402
from function_pilot.graph import degree_sequence, filter_edges, shuffle_edges  # noqa: E402
from function_pilot.io_string import Edge, load_undirected_edges, map_string_to_uniprot  # noqa: E402
from function_pilot.ontology import ancestor_table, parse_obo, propagate  # noqa: E402
from function_pilot.splits import assert_split_integrity, assign_splits  # noqa: E402


class MappingTests(unittest.TestCase):
    def test_one_to_one_uniprot_ac_is_kept(self):
        aliases = [
            ("s1", "P1", "UniProt_AC"),
            ("s2", "P2", "UniProt_AC"),
            ("s1", "thrA", "UniProt_GN_Name"),
        ]
        result = map_string_to_uniprot(aliases, {"s1", "s2", "s3"})
        self.assertEqual(result.string_to_uniprot, {"s1": "P1", "s2": "P2"})
        self.assertEqual(result.n_unmapped, 1)
        self.assertEqual(result.n_ambiguous, 0)

    def test_many_accessions_keep_the_gaf_one(self):
        aliases = [
            ("s1", "P1", "UniProt_AC"),
            ("s1", "P2", "UniProt_AC"),
        ]
        result = map_string_to_uniprot(aliases, {"s1"}, {"P2"})
        self.assertEqual(result.string_to_uniprot, {"s1": "P2"})

    def test_unresolved_and_reverse_collisions_are_dropped(self):
        aliases = [
            ("s1", "P1", "UniProt_AC"),
            ("s1", "P2", "UniProt_AC"),
            ("s2", "P3", "UniProt_AC"),
            ("s3", "P3", "UniProt_AC"),
        ]
        result = map_string_to_uniprot(aliases, {"s1", "s2", "s3"}, set())
        self.assertEqual(result.string_to_uniprot, {})
        self.assertEqual(result.n_ambiguous, 3)


class FragmentTests(unittest.TestCase):
    def test_short_proteins_are_excluded(self):
        fragments = make_fragments({"p": "A" * 40}, lengths=(50, 100), min_len=50)
        self.assertEqual(fragments, [])

    def test_identical_windows_are_not_repeated(self):
        fragments = make_fragments({"p": "A" * 50}, lengths=(50,), min_len=50)
        self.assertEqual(len(fragments), 1)
        self.assertEqual(fragments[0].start, 0)
        self.assertEqual(fragments[0].end, 50)
        self.assertEqual(len(fragments[0].sequence), 50)

    def test_three_positions_on_a_long_protein(self):
        sequence = "N" * 20 + "M" * 20 + "C" * 20
        fragments = make_fragments({"p": sequence}, lengths=(20,), min_len=20)
        positions = {frag.position: frag.sequence for frag in fragments}
        self.assertEqual(set(positions), {"nterm", "middle", "cterm"})
        self.assertEqual(positions["nterm"], "N" * 20)
        self.assertEqual(positions["cterm"], "C" * 20)


class SplitTests(unittest.TestCase):
    def test_cluster_mates_share_a_split(self):
        cluster_of = {f"p{i}": f"c{i // 3}" for i in range(30)}
        split_of = assign_splits(cluster_of, seed=20261103)
        assert_split_integrity(cluster_of, split_of)
        self.assertEqual(split_of["p0"], split_of["p1"])
        self.assertEqual(split_of["p0"], split_of["p2"])
        self.assertTrue({"train", "val", "test"} <= set(split_of.values()))

    def test_mixed_cluster_is_rejected(self):
        cluster_of = {"a": "c1", "b": "c1"}
        with self.assertRaises(AssertionError):
            assert_split_integrity(cluster_of, {"a": "train", "b": "test"})


class GraphTests(unittest.TestCase):
    def test_directed_pairs_dedup_to_the_higher_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "links.tsv"
            path.write_text(
                "protein1 protein2 neighborhood fusion cooccurence coexpression "
                "experimental database textmining combined_score\n"
                "A B 0 0 0 0 0 10 0 200\n"
                "B A 0 0 0 0 0 10 0 500\n"
                "A A 0 0 0 0 0 0 0 900\n"
                "A C 0 0 0 0 0 0 0 100\n",
                encoding="utf-8",
            )
            edges = load_undirected_edges(path, min_score=150)
            self.assertEqual(len(edges), 1)
            self.assertEqual({edges[0].a, edges[0].b}, {"A", "B"})
            self.assertEqual(edges[0].score, 500)
            self.assertEqual(edges[0].channels["database"], 10)

    def test_channel_ablation_drops_database_edges(self):
        edges = [
            Edge("A", "B", 400, {"database": 10, "textmining": 0, "neighborhood": 0}),
            Edge("A", "C", 400, {"database": 0, "textmining": 20, "neighborhood": 0}),
        ]
        kept = filter_edges(edges, drop_positive=("database",))
        self.assertEqual(len(kept), 1)
        self.assertEqual({kept[0].a, kept[0].b}, {"A", "C"})

    def test_shuffle_preserves_degree(self):
        edges = [
            Edge("A", "B", 400, {}),
            Edge("A", "C", 500, {}),
            Edge("B", "D", 600, {}),
            Edge("C", "D", 700, {}),
            Edge("A", "D", 800, {}),
            Edge("B", "C", 900, {}),
        ]
        shuffled = shuffle_edges(edges, seed=1, nswap_mult=20)
        self.assertEqual(degree_sequence(edges), degree_sequence(shuffled))


class LeakageTests(unittest.TestCase):
    def test_shuffling_test_labels_does_not_change_neighbour_features(self):
        adjacency = {"query": [("train1", 1000), ("test1", 900)]}
        terms = ["GO:1", "GO:2"]
        train_ids = {"train1"}
        labels_a = {"train1": {"GO:1"}, "test1": {"GO:2"}}
        labels_b = {"train1": {"GO:1"}, "test1": {"GO:9"}}
        train_a = {key: value for key, value in labels_a.items() if key in train_ids}
        train_b = {key: value for key, value in labels_b.items() if key in train_ids}
        scores_a = neighbor_term_scores("query", adjacency, train_a, terms)
        scores_b = neighbor_term_scores("query", adjacency, train_b, terms)
        self.assertEqual(scores_a, scores_b)
        self.assertGreater(scores_a[0], 0.0)
        self.assertEqual(scores_a[1], 0.0)

    def test_query_labels_are_not_read(self):
        adjacency = {"query": [("train1", 1000)]}
        terms = ["GO:1"]
        scores = neighbor_term_scores(
            "query",
            adjacency,
            {"train1": set(), "query": {"GO:1"}},
            terms,
        )
        self.assertEqual(scores, [0.0])


class OntologyTests(unittest.TestCase):
    def test_propagation_drops_the_mf_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "go.obo"
            path.write_text(
                "[Term]\n"
                "id: GO:0003674\n"
                "name: molecular_function\n"
                "namespace: molecular_function\n"
                "\n"
                "[Term]\n"
                "id: GO:0003824\n"
                "name: catalytic activity\n"
                "namespace: molecular_function\n"
                "is_a: GO:0003674 ! molecular_function\n"
                "\n"
                "[Term]\n"
                "id: GO:0016491\n"
                "name: oxidoreductase activity\n"
                "namespace: molecular_function\n"
                "is_a: GO:0003824 ! catalytic activity\n",
                encoding="utf-8",
            )
            ontology = parse_obo(path)
            ancestors = ancestor_table(ontology)
            expanded = propagate({"GO:0016491"}, ancestors, {"GO:0003674"})
            self.assertEqual(expanded, {"GO:0016491", "GO:0003824"})


class DecideTests(unittest.TestCase):
    def test_shuffle_matching_the_gain_is_no_go(self):
        label, _reason = decide(0.20, 0.28, 0.27, 200, 0.08, 0.5)
        self.assertEqual(label, "NO-GO")

    def test_oracle_gain_without_realistic_mapping_is_conditional(self):
        label, _reason = decide(0.20, 0.28, 0.21, 200, 0.01, 0.1)
        self.assertEqual(label, "CONDITIONAL GO")


if __name__ == "__main__":
    unittest.main()
