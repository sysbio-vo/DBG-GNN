"""Unitig class labels, hard negatives, and the frozen Stage-1 gate.

Run with the gnn environment:
  python tests/test_strain_rewiring.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from strain_rewiring.decide import decide_strain_rewiring  # noqa: E402
from strain_rewiring.evaluate import (  # noqa: E402
    FEATURE_NAMES,
    classify_unitig,
    kmer_set,
    make_pairs,
    pair_features,
)
from strain_rewiring.simulate import N_STRAINS  # noqa: E402


class DecideTests(unittest.TestCase):
    def test_coverage_already_solving_is_no_go(self):
        label, reason = decide_strain_rewiring(0.82, 0.51, 0.50, 0.84, 80, 160)
        self.assertEqual(label, "NO-GO")
        self.assertIn("coverage", reason.lower())

    def test_no_signal_is_no_go(self):
        label, reason = decide_strain_rewiring(0.48, 0.50, 0.49, 0.51, 80, 160)
        self.assertEqual(label, "NO-GO")
        self.assertIn("do not learn", reason.lower())

    def test_topology_add_on_is_conditional(self):
        label, reason = decide_strain_rewiring(0.60, 0.52, 0.68, 0.70, 80, 160)
        self.assertEqual(label, "CONDITIONAL GO")
        self.assertIn("do not train a gnn", reason.lower())

    def test_too_few_pairs_is_conditional(self):
        label, _reason = decide_strain_rewiring(0.90, 0.50, 0.50, 0.90, 5, 10)
        self.assertEqual(label, "CONDITIONAL GO")


class MappingTests(unittest.TestCase):
    def test_unique_island_is_accessory_and_snp_is_core(self):
        k = 7
        core_a = "AAAAAAAAAA" + "ACGTACG" + "TTTTTTTTTT"
        core_b = "AAAAAAAAAA" + "GGGGGGG" + "TTTTTTTTTT"
        island_a = "CCCCCCCCCCCCCCCC"
        island_b = "GGGGGGGGGGGGGGGG"
        kmer_sets = {
            "genome": [kmer_set(core_a + island_a, k), kmer_set(core_b + island_b, k), set()],
            "island": [kmer_set(island_a, k), kmer_set(island_b, k), set()],
            "shared_island": set(),
            "decoy": set(),
            "core": [kmer_set(core_a, k), kmer_set(core_b, k), set()],
        }
        acc = classify_unitig(island_a, kmer_sets, k)
        core = classify_unitig("ACGTACG", kmer_sets, k)
        shared = classify_unitig("AAAAAAAAAA", kmer_sets, k)
        self.assertEqual(acc, {"class": "accessory", "strain": 0})
        self.assertEqual(core, {"class": "core", "strain": 0})
        self.assertEqual(shared["class"], "shared")

    def test_hard_negatives_are_other_strains_not_shared(self):
        labels = [
            {"class": "accessory", "strain": 0},
            {"class": "core", "strain": 0},
            {"class": "core", "strain": 1},
            {"class": "shared", "strain": None},
            {"class": "decoy", "strain": None},
        ]
        pairs, y = make_pairs(labels)
        self.assertEqual(set(pairs), {(0, 1), (0, 2)})
        self.assertEqual(list(y), [1, 0])

    def test_pair_features_have_no_strain_slot(self):
        import numpy as np

        abundance = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
        tetras = np.eye(3, 256)
        gc = np.array([0.5, 0.4, 0.5])
        degree = np.array([1.0, 1.0, 2.0])
        outgoing = [[], [], []]
        incoming = [[], [], []]
        vec = pair_features(0, 2, abundance, tetras, gc, degree, outgoing, incoming, {})
        self.assertEqual(len(vec), len(FEATURE_NAMES))
        self.assertEqual(len(FEATURE_NAMES), 10)
        self.assertTrue(np.all(np.isfinite(vec)))


class ScheduleTests(unittest.TestCase):
    def test_independent_schedule_has_an_absent_and_a_low_strain(self):
        from strain_rewiring.simulate import COVARIATE, INDEPENDENT

        self.assertEqual(INDEPENDENT.shape, (N_STRAINS, 8))
        self.assertEqual(float(INDEPENDENT[0, -1]), 0.0)
        self.assertLess(float(INDEPENDENT[2, 0]), 3.0)
        self.assertGreater(float(COVARIATE.min()), 5.0)


if __name__ == "__main__":
    unittest.main()
