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

from function_pilot.association import association_gate, distinct_parent_positives  # noqa: E402
from function_pilot.candidates import (  # noqa: E402
    CandidateSet,
    Hit,
    compatibility_weights,
    exclude_targets,
    parent_rank,
    select_candidates,
)
from function_pilot.catalog import _safe_id, holdout_targets, taxid_of, tophit_term_scores  # noqa: E402
from function_pilot.candidates import coverage_ok  # noqa: E402
from function_pilot.decide import decide, decide_candidates, decide_catalog, decide_representation  # noqa: E402
from function_pilot.metrics import coverage_at_precision  # noqa: E402
from function_pilot.fragment_graph import build_weighted_edges, overlap_pairs, pair_key  # noqa: E402
from function_pilot.features import neighbor_term_scores  # noqa: E402
from function_pilot.fragments import make_fragments, make_matched_crops  # noqa: E402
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

    def test_matched_crops_are_contained_and_paired(self):
        sequence = "N" * 80 + "M" * 80 + "C" * 80
        crops = make_matched_crops({"p": sequence}, inner=50, outer=200)
        self.assertEqual(len(crops), 3)
        positions = {crop.position for crop in crops}
        self.assertEqual(positions, {"nterm", "middle", "cterm"})
        for crop in crops:
            self.assertEqual(crop.inner.protein_id, "p")
            self.assertEqual(crop.outer.length, 200)
            self.assertEqual(crop.inner.length, 50)
            self.assertGreaterEqual(crop.inner.start, crop.outer.start)
            self.assertLessEqual(crop.inner.end, crop.outer.end)
            self.assertEqual(crop.inner.sequence, sequence[crop.inner.start:crop.inner.end])
            self.assertEqual(crop.outer.sequence[crop.inner.start - crop.outer.start:crop.inner.end - crop.outer.start], crop.inner.sequence)

    def test_matched_crops_drop_short_proteins(self):
        self.assertEqual(make_matched_crops({"p": "A" * 199}, inner=50, outer=200), [])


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

    def test_failed_association_gate_is_no_go(self):
        label, reason = decide_candidates(False, "no signal", 0.0, 0.9, None, None)
        self.assertEqual(label, "NO-GO")
        self.assertIn("retrieval", reason)

    def test_catalog_go_needs_auprc_and_coverage(self):
        label, reason = decide_catalog(0.20, 0.28, 0.21, 0.40, 0.55, 200)
        self.assertEqual(label, "GO")
        self.assertIn("do not train a gnn", reason.lower())

    def test_catalog_auprc_without_coverage_is_conditional(self):
        label, _reason = decide_catalog(0.20, 0.28, 0.21, 0.50, 0.40, 200)
        self.assertEqual(label, "CONDITIONAL GO")

    def test_catalog_shuffle_or_no_gain_is_no_go(self):
        shuffle_label, _reason = decide_catalog(0.20, 0.28, 0.27, 0.40, 0.55, 200)
        self.assertEqual(shuffle_label, "NO-GO")
        miss_label, reason = decide_catalog(0.20, 0.21, 0.10, 0.40, 0.55, 200)
        self.assertEqual(miss_label, "NO-GO")
        self.assertIn("done", reason.lower())

    def test_representation_no_length_gap_is_no_go(self):
        label, reason = decide_representation(0.55, 0.58, 0.20, 0.10, 500)
        self.assertEqual(label, "NO-GO")
        self.assertIn("h-net", reason.lower())

    def test_representation_gap_with_mmseqs_tie_is_no_go(self):
        label, reason = decide_representation(0.40, 0.55, 0.39, 0.10, 500)
        self.assertEqual(label, "NO-GO")
        self.assertIn("mmseqs", reason.lower())

    def test_representation_gap_and_esm_lead_is_conditional(self):
        label, reason = decide_representation(0.40, 0.55, 0.20, 0.10, 500)
        self.assertEqual(label, "CONDITIONAL GO")
        self.assertIn("do not train h-net", reason.lower())


class CatalogHelperTests(unittest.TestCase):
    def test_fasta_ids_drop_pipes(self):
        self.assertEqual(_safe_id("ref|Escherichia_coli|contig|0"), "ref__Escherichia_coli__contig__0")

    def test_holdout_drops_the_query_species(self):
        species_of = {"511145.a": "Escherichia_coli", "169963.b": "Listeria_monocytogenes"}
        allowed = holdout_targets(species_of, "Escherichia_coli")
        self.assertEqual(allowed, {"169963.b"})
        self.assertEqual(taxid_of("511145.b0001"), "511145")

    def test_fraction_and_percent_qcov_both_pass(self):
        self.assertTrue(coverage_ok(0.88, 50.0))
        self.assertTrue(coverage_ok(88.0, 50.0))
        self.assertFalse(coverage_ok(0.40, 50.0))

    def test_tophit_scores_stay_zero_without_candidates(self):
        import numpy as np

        from function_pilot.candidates import CandidateSet

        queries = ["orf1"]
        candidates = {"orf1": CandidateSet("orf1", (), ())}
        scores = tophit_term_scores(candidates, {"511145.a": {"GO:1"}}, ["GO:1"], queries)
        self.assertEqual(scores.shape, (1, 1))
        self.assertEqual(float(scores[0, 0]), 0.0)


class CoveragePrecisionTests(unittest.TestCase):
    def test_coverage_at_precision_picks_the_loosest_passing_threshold(self):
        import numpy as np

        y_true = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=np.int32)
        y_score = np.array(
            [[0.9, 0.1], [0.8, 0.2], [0.1, 0.9], [0.6, 0.4]],
            dtype=np.float32,
        )
        packed = coverage_at_precision(y_true, y_score, 0.5)
        self.assertTrue(packed["achieved"])
        self.assertGreater(packed["coverage"], 0.0)


class CandidateTests(unittest.TestCase):
    def test_weights_are_not_built_from_a_parent_id(self):
        hits = [
            Hit("f1", "P_other", 40.0, 0.9, 1e-6, 50.0),
            Hit("f1", "P_parent", 100.0, 1.0, 1e-20, 200.0),
        ]
        selected = select_candidates(hits, ["f1"], top_k=5, max_evalue=1.0, min_qcov=50.0, temperature=10.0)
        self.assertIsNone(parent_rank(selected["f1"], "P_missing"))
        self.assertEqual(parent_rank(selected["f1"], "P_parent"), 1)
        dropped = exclude_targets(selected, {"f1": {"P_parent"}}, temperature=10.0)
        self.assertIsNone(parent_rank(dropped["f1"], "P_parent"))
        self.assertEqual(dropped["f1"].hits[0].target, "P_other")

    def test_empty_candidate_set_is_preserved(self):
        selected = select_candidates([], ["f1"], top_k=5)
        self.assertTrue(selected["f1"].empty)
        self.assertEqual(compatibility_weights([], 10.0), [])

    def test_coverage_fraction_and_percent(self):
        hits = [Hit("f1", "P1", 90.0, 0.8, 1e-5, 40.0)]
        selected = select_candidates(hits, ["f1"], min_qcov=50.0, max_evalue=1.0)
        self.assertFalse(selected["f1"].empty)
        percent = [Hit("f1", "P1", 90.0, 80.0, 1e-5, 40.0)]
        selected_p = select_candidates(percent, ["f1"], min_qcov=50.0, max_evalue=1.0)
        self.assertFalse(selected_p["f1"].empty)


class WeightedGraphTests(unittest.TestCase):
    def test_w_uses_string_scores_not_shared_candidates(self):
        candidates = {
            "f1": CandidateSet("f1", (Hit("f1", "A", 100, 1, 0, 10),), (1.0,)),
            "f2": CandidateSet("f2", (Hit("f2", "B", 100, 1, 0, 10),), (1.0,)),
            "f3": CandidateSet("f3", (Hit("f3", "A", 100, 1, 0, 10),), (1.0,)),
        }
        edges = [Edge("A", "B", 400, {})]
        weights = build_weighted_edges(candidates, edges, min_w=0.0)
        self.assertEqual(weights[pair_key("f1", "f2")], 400.0)
        self.assertNotIn(pair_key("f1", "f3"), weights)
        overlap = overlap_pairs(candidates)
        self.assertIn(pair_key("f1", "f3"), overlap)
        self.assertNotIn(pair_key("f1", "f2"), overlap)

    def test_empty_candidates_make_no_edges(self):
        candidates = {
            "f1": CandidateSet("f1", (), ()),
            "f2": CandidateSet("f2", (Hit("f2", "A", 100, 1, 0, 10),), (1.0,)),
        }
        weights = build_weighted_edges(candidates, [Edge("A", "B", 400, {})], min_w=0.0)
        self.assertEqual(weights, {})

    def test_distinct_parent_positives_skip_same_parent(self):
        from function_pilot.fragments import Fragment

        fragments = [
            Fragment("f1", "P", 50, 0, 50, "nterm", "A" * 50),
            Fragment("f2", "P", 50, 10, 60, "middle", "A" * 50),
            Fragment("f3", "Q", 50, 0, 50, "nterm", "C" * 50),
        ]
        positives = distinct_parent_positives(fragments, [Edge("P", "Q", 400, {})])
        self.assertEqual(positives, [pair_key("f1", "f3"), pair_key("f2", "f3")])


class RepresentationTests(unittest.TestCase):
    def test_pool_by_protein_means_crops(self):
        import numpy as np

        from function_pilot.representation import pool_by_protein

        proteins, pooled = pool_by_protein(
            ["p1", "p1", "p2"],
            np.array([[1.0, 0.0], [3.0, 0.0], [0.0, 4.0]]),
        )
        self.assertEqual(proteins, ["p1", "p2"])
        np.testing.assert_allclose(pooled[0], [2.0, 0.0])
        np.testing.assert_allclose(pooled[1], [0.0, 4.0])

    def test_aa_interval_is_one_based_inclusive(self):
        from function_pilot.representation import aa_interval

        self.assertEqual(aa_interval(0, 50), (1, 50))
        self.assertEqual(aa_interval(150, 200), (151, 200))

    def test_domain_overlap_vs_miss(self):
        from family_feasibility.categories import CategoryCall, Region
        from family_feasibility.categories import gold_for_interval
        from function_pilot.representation import aa_interval

        call = CategoryCall(
            category="A",
            best_family="PF00001",
            best_score=40.0,
            regions=(Region("A", ("PF00001",), "PF00001", 40.0, 10, 80),),
            multi_domain=False,
            reason="trusted",
        )
        overlap = gold_for_interval(call, *aa_interval(0, 50))
        miss = gold_for_interval(call, *aa_interval(150, 200))
        self.assertEqual(overlap["status"], "domain")
        self.assertEqual(overlap["family"], "PF00001")
        self.assertEqual(miss["status"], "single_family_gene")
        self.assertEqual(miss["family"], "PF00001")


class AssociationGateTests(unittest.TestCase):
    def test_gate_requires_shuffle_and_baseline_margins(self):
        passed, _reason = association_gate(0.40, 0.20, 0.30, 0.10, 200)
        self.assertTrue(passed)
        failed, _reason = association_gate(0.40, 0.38, 0.30, 0.10, 200)
        self.assertFalse(failed)


if __name__ == "__main__":
    unittest.main()
