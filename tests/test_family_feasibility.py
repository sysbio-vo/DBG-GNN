"""Rules, leakage, and the decision cutoff for the family-feasibility study.

Run with the gnn environment:
  python tests/test_family_feasibility.py
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from family_feasibility.categories import (  # noqa: E402
    DomainHit,
    classify_hits,
    gold_for_interval,
)
from family_feasibility.decide import decide  # noqa: E402
from family_feasibility.genes import (  # noqa: E402
    Gene,
    attach_neighbors,
    fragment_sequence,
    map_fragments_to_reference,
    protein_interval_on_cds,
)
from family_feasibility.metrics import classification_scores  # noqa: E402
from family_feasibility.models import (  # noqa: E402
    FEATURE_NAMES,
    PairModel,
    assert_features_hide_label,
    build_local_graph,
    feature_row,
    fit_pair_model,
    forbidden_edge_kinds,
    neighbor_prediction,
    prior_prediction,
    sequence_candidates,
    sequence_prediction,
)
from family_feasibility.categories import CategoryCall, Region  # noqa: E402
from family_feasibility.dbg import neighbor_recovery, within_one_hop  # noqa: E402


def hit(family, score, clan, start, end, ga=25.0, nc=20.0, coverage=0.8):
    return DomainHit(family, clan, score, ga, nc, coverage, start, end)


class CategoryTests(unittest.TestCase):
    def test_same_family_repeats_are_not_competition(self):
        call = classify_hits([
            hit("PF0001", 40, "CL1", 1, 40),
            hit("PF0001", 30, "CL1", 80, 120),
        ], length_aa=150, partial=False)
        self.assertEqual(call.category, "A")
        self.assertEqual(call.competing, ())

    def test_nonoverlapping_domains_stay_confident(self):
        call = classify_hits([
            hit("PF0001", 80, "CL1", 1, 50),
            hit("PF0002", 70, "CL2", 100, 160),
        ], length_aa=200, partial=False)
        self.assertEqual(call.category, "A")
        self.assertEqual(len(call.regions), 2)

    def test_same_clan_overlap_is_broad_not_a_different_family(self):
        call = classify_hits([
            hit("PF0001", 40, "CL1", 10, 80),
            hit("PF0002", 38, "CL1", 12, 82),
        ], length_aa=120, partial=False)
        self.assertEqual(call.category, "B")
        self.assertEqual(set(call.competing), {"PF0001", "PF0002"})

    def test_different_clans_are_competing_families(self):
        call = classify_hits([
            hit("PF0001", 40, "CL1", 10, 80),
            hit("PF0002", 37, "CL2", 12, 82),
        ], length_aa=120, partial=False)
        self.assertEqual(call.category, "C")

    def test_a_weaker_hit_does_not_count_as_competition(self):
        call = classify_hits([
            hit("PF0001", 100, "CL1", 10, 80),
            hit("PF0002", 40, "CL2", 12, 82),
        ], length_aa=120, partial=False)
        self.assertEqual(call.category, "A")
        self.assertEqual(call.best_family, "PF0001")

    def test_short_and_partial_proteins_are_category_e(self):
        short = classify_hits([hit("PF0001", 40, "CL1", 1, 20)], length_aa=30, partial=False)
        partial = classify_hits([], length_aa=80, partial=True)
        self.assertEqual(short.category, "E")
        self.assertEqual(partial.category, "E")

    def test_partial_protein_with_a_full_domain_is_not_discarded(self):
        call = classify_hits([hit("PF0001", 40, "CL1", 1, 40)], length_aa=80, partial=True)
        self.assertEqual(call.category, "A")

    def test_no_trusted_hit_on_a_long_protein_is_category_d(self):
        call = classify_hits([hit("PF0001", 10, "CL1", 1, 40, ga=25)], length_aa=200, partial=False)
        self.assertEqual(call.category, "D")

    def test_score_ratio_changes_a_borderline_rival(self):
        hits = [
            hit("PF0001", 40, "CL1", 10, 80),
            hit("PF0002", 33, "CL2", 12, 82),
        ]
        self.assertEqual(classify_hits(hits, 120, False, score_ratio=0.9).category, "A")
        self.assertEqual(classify_hits(hits, 120, False, score_ratio=0.8).category, "C")

    def test_gold_follows_the_overlapped_domain_only(self):
        call = classify_hits([
            hit("PF0001", 80, "CL1", 1, 40),
            hit("PF0002", 70, "CL2", 80, 120),
        ], length_aa=150, partial=False)
        covered = gold_for_interval(call, 80, 120)
        missed = gold_for_interval(call, 50, 70)
        self.assertEqual(covered["family"], "PF0002")
        # The gap between two domains is not assigned to either family.
        self.assertEqual(missed["status"], "no_gold")
        self.assertIsNone(missed["family"])

    def test_natural_competition_is_not_given_a_gold_label(self):
        call = classify_hits([
            hit("PF0001", 40, "CL1", 10, 80),
            hit("PF0002", 39, "CL2", 12, 82),
        ], length_aa=120, partial=False)
        gold = gold_for_interval(call, 10, 80)
        self.assertEqual(gold["status"], "naturally_ambiguous")
        self.assertIsNone(gold["family"])


class SplitAndLeakageTests(unittest.TestCase):
    def test_neighbors_do_not_cross_a_contig_break(self):
        genes = [
            Gene("a", "frag", "g", "r", "c1", 1, 100, 1, 30, False, 100, "M"),
            Gene("b", "frag", "g", "r", "c1", 120, 200, 1, 30, False, 100, "M"),
            Gene("c", "frag", "g", "r", "c2", 1, 80, 1, 30, False, 80, "M"),
        ]
        attach_neighbors(genes, max_gap=1000)
        self.assertEqual(genes[0].neighbor_ids, ("b",))
        self.assertEqual(genes[2].neighbor_ids, ())

    def test_fragment_coordinates_map_back_to_the_reference_cds(self):
        reference = [
            Gene("refseq|g|p1", "refseq", "g", "rep", "refseq|g|rep", 1000, 1600, 1, 200, False, 5000, "M"),
        ]
        fragment = [
            Gene("frag|g|1", "frag_2000", "g", "rep", "frag|g|ctg", 1100, 1400, 1, 100, True, 500, "M"),
        ]
        map_fragments_to_reference(fragment, reference)
        self.assertEqual(fragment[0].mapped_gene_id, "refseq|g|p1")
        self.assertEqual(protein_interval_on_cds(1000, 1600, 1, 1100, 1400), (34, 133))

    def test_training_pairs_exclude_the_held_out_genome(self):
        def gene(genome, index, start):
            return {
                "gene_id": f"refseq|{genome}|{index}",
                "dataset": "refseq",
                "genome_id": genome,
                "start": start,
                "neighbor_ids": (),
            }
        genes = [gene("train", 0, 1), gene("train", 1, 500), gene("test", 0, 1), gene("test", 1, 500)]
        genes[0]["neighbor_ids"] = (genes[1]["gene_id"],)
        genes[1]["neighbor_ids"] = (genes[0]["gene_id"],)
        genes[2]["neighbor_ids"] = (genes[3]["gene_id"],)
        genes[3]["neighbor_ids"] = (genes[2]["gene_id"],)
        calls = {}
        for item, family in zip(genes, ("PF1", "PF2", "PF9", "PF8")):
            calls[item["gene_id"]] = CategoryCall(
                "A", family, 40.0,
                (Region("A", (family,), family, 40.0, 1, 50),),
                False, "test",
            )
        model = fit_pair_model(genes, calls, {"train"})
        self.assertEqual(model.ordered[("PF1", "PF2")], 1)
        self.assertEqual(model.ordered[("PF9", "PF8")], 0)
        self.assertNotIn("PF9", model.freq)

    def test_feature_row_and_graph_do_not_carry_the_gold_accession(self):
        model = PairModel()
        model.add_gene("PF1")
        model.add_pair("PF2", "PF1")
        candidates = sequence_candidates([
            hit("PF1", 40, "CL1", 1, 40),
            hit("PF3", 38, "CL2", 1, 40),
        ])
        row = feature_row(candidates[0], candidates, ["PF2"], [], model, False, 100, 2000, None)
        assert_features_hide_label(row, "PF1")
        self.assertEqual(len(FEATURE_NAMES), len(row))
        graph = build_local_graph(candidates, ["PF2"], [], model, False, 100, 2000, None, {"PF1": "CL1", "PF3": "CL2"})
        self.assertTrue(forbidden_edge_kinds().isdisjoint(graph["edge_kinds"]))
        self.assertNotIn("PF1-is-gold", graph["edge_kinds"])

    def test_neighbor_model_uses_training_counts_not_the_query_label(self):
        model = PairModel()
        model.add_pair("PFN", "PF_TRUE")
        model.freq["PF_TRUE"] = 1
        model.freq["PF_WRONG"] = 50
        candidates = sequence_candidates([
            hit("PF_WRONG", 40, "CL1", 1, 50),
            hit("PF_TRUE", 38, "CL2", 1, 50),
        ])
        self.assertEqual(sequence_prediction(candidates), "PF_WRONG")
        self.assertEqual(prior_prediction(candidates, model), "PF_WRONG")
        self.assertEqual(neighbor_prediction(candidates, ["PFN"], [], model), "PF_TRUE")

    def test_unitig_window_stays_connected_when_reads_overlap(self):
        sequence = ("ATG" + "GCT" * 40 + "TAA") * 4
        high = neighbor_recovery(sequence, k=11, read_length=31, keep_every=1)
        self.assertTrue(high["connected"])
        self.assertGreater(high["n_unitigs"], 0)
        # The hop helper itself distinguishes a broken graph from a joined one.
        self.assertFalse(within_one_hop([0], [2], [(0, 1, 1.0)]))
        self.assertTrue(within_one_hop([0], [1], [(0, 1, 1.0)]))


class DecisionTests(unittest.TestCase):
    def test_rare_problem_without_a_context_gain_is_no_go(self):
        label, _reason = decide(0.001, 0.0, 100, 0.0, 0.0)
        self.assertEqual(label, "NO-GO")

    def test_context_without_a_gnn_gain_is_no_go(self):
        label, _reason = decide(0.05, 0.10, 80, 0.0, 0.2)
        self.assertEqual(label, "NO-GO")

    def test_context_gain_with_no_gnn_estimate_is_conditional(self):
        label, _reason = decide(0.05, 0.10, 80, None, None)
        self.assertEqual(label, "CONDITIONAL GO")

    def test_all_three_bars_is_go(self):
        label, _reason = decide(0.05, 0.10, 80, 0.05, 1.0)
        self.assertEqual(label, "GO")


class MetricTests(unittest.TestCase):
    def test_macro_f1_does_not_ignore_a_missed_family(self):
        scores = classification_scores(["PF1", "PF1", "PF2"], ["PF1", "PF1", "PF1"])
        self.assertEqual(scores["accuracy"], 2 / 3)
        self.assertLess(scores["macro_f1"], scores["accuracy"])

    def test_fragment_lengths_cover_the_replicon(self):
        import numpy as np

        chunks = list(fragment_sequence("ACGT" * 1000, 500, np.random.default_rng(0)))
        self.assertEqual(sum(len(chunk) for _offset, chunk in chunks), 4000)
        self.assertEqual(chunks[0][0], 0)


if __name__ == "__main__":
    unittest.main()
