"""Correctness checks for the synthetic gene-function prototype.

Run with the environment that has torch:
  python tests/test_gene_function.py
"""
import copy
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from gene_function.data import (  # noqa: E402
    EDGE_DIM,
    FUSION_DIM,
    SEQ_DIM,
    GenerateConfig,
    Relation,
    assert_no_label_leakage,
    background_examples,
    branch_decoys,
    build_unitig_graph,
    dump_bio_tsv,
    expand_one_hop,
    generate_cohort,
    kmer_fraction,
    kmer_set,
    load_bio_tsv,
    make_records,
    relations_from_records,
    tiling_reads,
)
from gene_function.engine import train_one  # noqa: E402
from gene_function.metrics import classification_scores  # noqa: E402
from gene_function.models import (  # noqa: E402
    TRAINABLE,
    BioEncoder,
    DirectedMPNN,
    FusionHead,
    GATLayer,
    SeqCondEncoder,
    SequenceEdgeLayer,
    SumLayer,
    TaskModel,
    neighbor_vote,
)


class GraphAndLeakageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = GenerateConfig(
            n_train=2, n_val=1, n_test=1, genes_per_genome=4, seed=2,
        )
        cls.cohort = generate_cohort(cls.config)

    def test_unitig_graph_comes_from_the_existing_compactor(self):
        record = self.cohort.records[0]
        reads = tiling_reads(record.genome, self.config.read_length, copies=2)
        reads.extend(branch_decoys(record.genome, self.config.k, self.config.gene_length, np.random.default_rng(0)))
        unitigs, edges = build_unitig_graph(reads, self.config.k)
        self.assertGreaterEqual(len(unitigs), 2)
        self.assertTrue(all(len(unitig["spelling"]) >= self.config.k for unitig in unitigs))
        for src, dst, weight in edges:
            self.assertIsInstance(src, int)
            self.assertIsInstance(dst, int)
            self.assertGreaterEqual(weight, 0.0)
            self.assertNotEqual(unitigs[src]["spelling"], "")
            # Directed link: the source unitig ends on the k-mer the destination starts with.
            self.assertEqual(
                unitigs[src]["spelling"][-self.config.k:],
                unitigs[dst]["spelling"][:self.config.k],
            )

    def test_orf_unitigs_cover_the_gene_and_not_only_the_junction(self):
        k = self.config.k
        for example, record in zip(self.cohort.examples, self.cohort.records):
            self.assertEqual(example.gene_id, record.gene_id)
            self.assertGreaterEqual(example.n_mapped, 1)
            covered = set()
            for spelling, on_target in zip(example.graph.spellings, example.graph.target_mask.tolist()):
                if on_target:
                    self.assertGreaterEqual(kmer_fraction(spelling, record.sequence, k), 0.5)
                    covered |= kmer_set(spelling, k)
            gene_kmers = kmer_set(record.sequence, k)
            self.assertGreater(len(gene_kmers & covered) / len(gene_kmers), 0.9)
            self.assertEqual(example.seq_feat.shape, (SEQ_DIM,))
            self.assertEqual(example.fusion_feat.shape, (FUSION_DIM,))
            self.assertEqual(example.graph.x.shape[1], SEQ_DIM + 8)
            self.assertEqual(example.graph.edge_attr.shape[1], EDGE_DIM)

    def test_internal_branch_splits_one_gene_across_unitigs(self):
        rng = np.random.default_rng(1)
        # Repeat-free enough for a short string: draw from the first training gene and cut it.
        gene = self.cohort.records[0].sequence
        k = self.config.k
        reads = tiling_reads(gene, 36, copies=2)
        reads.extend(branch_decoys(gene, k, block=len(gene) // 2, rng=rng))
        unitigs, _edges = build_unitig_graph(reads, k)
        covering = [
            unitig["spelling"] for unitig in unitigs
            if kmer_fraction(unitig["spelling"], gene, k) >= 0.5
        ]
        self.assertGreaterEqual(len(covering), 2)
        covered = set()
        for spelling in covering:
            covered |= kmer_set(spelling, k)
        self.assertGreater(len(covered & kmer_set(gene, k)) / len(kmer_set(gene, k)), 0.8)

    def test_one_hop_does_not_pull_a_node_two_steps_away(self):
        edges = [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0)]
        self.assertEqual(expand_one_hop([1], edges), [0, 1, 2])

    def test_shuffling_test_labels_does_not_change_relations(self):
        records = make_records(self.config)
        before = _relation_key(relations_from_records(records))
        shuffled = copy.deepcopy(records)
        for record in shuffled:
            if record.split == "test":
                record.label = (record.label + 1) % 4
        after = _relation_key(relations_from_records(shuffled))
        self.assertEqual(before, after)
        for relation in relations_from_records(records):
            self.assertFalse(relation.src.startswith("g") and relation.dst.startswith("P"))
            self.assertNotIn(relation.relation, {"has_function", "function_label", "label"})
        held = [record for record in records if record.split == "train" and record.family_id == "F3"]
        self.assertEqual(held, [])

    def test_tsv_roundtrip_and_forbidden_relation(self):
        relations = self.cohort.relations
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dump_bio_tsv(relations, root / "entities.tsv", root / "relations.tsv")
            _entities, loaded = load_bio_tsv(root / "entities.tsv", root / "relations.tsv")
            self.assertEqual(_relation_key(loaded), _relation_key(relations))
            with open(root / "relations.tsv", "a", encoding="utf-8") as handle:
                handle.write("g0_g0\tP0\thas_function\tfunction_label\t1\n")
            with self.assertRaises(ValueError):
                load_bio_tsv(root / "entities.tsv", root / "relations.tsv")
        with self.assertRaises(ValueError):
            assert_no_label_leakage([
                Relation("g0_g0", "P0", "in_pathway", "training_catalog", 1.0),
            ])

    def test_missing_coverage_keeps_edges_and_sets_the_flag(self):
        example = self.cohort.examples[0]
        changed = background_examples(self.cohort, [example], "missing_coverage", level=1, seed=0)[0]
        self.assertTrue(changed.missing_coverage)
        self.assertTrue(torch.equal(changed.graph.edge_index, example.graph.edge_index))
        self.assertTrue(torch.all(changed.graph.x[:, SEQ_DIM + 3] == 1))
        self.assertTrue(torch.all(changed.graph.x[:, SEQ_DIM + 2] == 0))

    def test_same_data_seed_rebuilds_the_same_gene(self):
        other = generate_cohort(self.config)
        self.assertEqual(other.records[0].sequence, self.cohort.records[0].sequence)
        self.assertEqual(other.records[-1].label, self.cohort.records[-1].label)


class OperatorTests(unittest.TestCase):
    def test_directed_sum_does_not_send_a_message_backwards(self):
        layer = SumLayer(2)
        with torch.no_grad():
            layer.msg.weight.copy_(torch.eye(2))
            layer.msg.bias.zero_()
        hidden = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
        forward = layer(hidden, torch.tensor([[0], [1]]))
        reverse = layer(hidden, torch.tensor([[1], [0]]))
        self.assertEqual(forward[0].abs().sum().item(), 0.0)
        self.assertAlmostEqual(forward[1, 0].item(), 1.0)
        self.assertFalse(torch.allclose(forward, reverse))

    def test_readout_averages_only_target_unitigs(self):
        encoder = DirectedMPNN(2, 2, n_layers=1)
        with torch.no_grad():
            encoder.in_proj.weight.copy_(torch.eye(2))
            encoder.in_proj.bias.zero_()
            encoder.layers[0].msg.weight.zero_()
            encoder.layers[0].msg.bias.zero_()
        features = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        mask = torch.tensor([True, False, True])
        pooled = encoder(features, torch.zeros((2, 0), dtype=torch.long), mask)
        self.assertTrue(torch.allclose(pooled, torch.tensor([1.0, 0.5])))

    def test_empty_target_and_bad_edge_index(self):
        encoder = DirectedMPNN(2, 4)
        features = torch.ones(2, 2)
        empty = encoder(features, torch.zeros((2, 0), dtype=torch.long), torch.zeros(2, dtype=torch.bool))
        self.assertTrue(torch.all(empty == 0))
        with self.assertRaises(ValueError):
            encoder(features, torch.tensor([[0], [5]]), torch.tensor([True, False]))

    def test_sequence_edge_gate_ignores_hidden_state_and_sees_the_extension(self):
        layer = SequenceEdgeLayer(2, 2)
        with torch.no_grad():
            layer.gate.weight.zero_()
            layer.gate.bias.zero_()
            layer.gate.weight[0, 0] = 1.0
            layer.msg.weight.copy_(torch.eye(2))
        edge_attr = torch.tensor([[2.0, 0.0], [-2.0, 0.0]])
        gates = layer.gates(edge_attr)
        self.assertGreater(abs(gates[0] - gates[1]).item(), 0.5)
        hidden_a = torch.tensor([[1.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
        hidden_b = torch.tensor([[0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
        edges = torch.tensor([[0, 0], [1, 2]])
        self.assertTrue(torch.equal(layer.gates(edge_attr), gates))
        self.assertFalse(torch.allclose(layer(hidden_a, edges, edge_attr), layer(hidden_b, edges, edge_attr)))

    def test_seqcond_gates_differ_for_two_extensions_from_one_source(self):
        encoder = SeqCondEncoder(node_dim=4, seq_dim=2, edge_dim=2, hidden=2, n_buckets=5, n_layers=1)
        layer = encoder.layers[0]
        with torch.no_grad():
            layer.z_lin.weight.zero_()
            layer.z_lin.bias.zero_()
            layer.z_lin.weight[0, 4] = 1.0  # first extension coordinate, after the two sequence vectors
            layer.gate_lin.weight.zero_()
            layer.gate_lin.bias.zero_()
            layer.gate_lin.weight[0, 0] = 1.0
        features = torch.zeros(3, 4)
        edges = torch.tensor([[0, 0], [1, 2]])
        edge_attr = torch.tensor([[1.0, 0.0], [4.0, 0.0]])
        gates = encoder.first_gates(features, edges, edge_attr)
        self.assertEqual(tuple(gates.shape), (2, 1))
        expected = torch.sigmoid(torch.tensor([[1.0], [4.0]]))
        self.assertTrue(torch.allclose(gates, expected, atol=1e-5))
        self.assertGreater(abs(gates[0] - gates[1]).item(), 0.2)

    def test_gat_incoming_weights_sum_to_one(self):
        layer = GATLayer(4)
        hidden = torch.randn(3, 4)
        edges = torch.tensor([[0, 1], [2, 2]])
        alpha = layer.attention(hidden, edges)
        self.assertAlmostEqual(float(alpha.sum()), 1.0, places=5)
        # Both edges enter node 2, so each is a share of that node only.
        self.assertAlmostEqual(float(alpha.sum()), 1.0, places=5)

    def test_fusion_gate_is_a_probability_and_matches_the_head(self):
        head = FusionHead(dbg_dim=8, bio_dim=9, hidden=8, n_classes=4, mode="gate")
        dbg = torch.randn(5, 8)
        bio = torch.randn(5, 9)
        logits = head(dbg, bio)
        self.assertEqual(tuple(logits.shape), (5, 4))
        projected_dbg = head.dbg_proj(dbg)
        projected_bio = head.bio_proj(bio)
        alpha = head.alpha(projected_dbg, projected_bio)
        self.assertEqual(tuple(alpha.shape), (5, 1))
        self.assertTrue(torch.all((alpha >= 0) & (alpha <= 1)))
        fused, alpha_again = head.fuse(dbg, bio)
        self.assertTrue(torch.allclose(alpha, alpha_again))
        self.assertTrue(torch.allclose(fused, alpha * projected_dbg + (1 - alpha) * projected_bio))
        concat = FusionHead(8, 9, 8, 4, mode="concat")
        self.assertEqual(tuple(concat(dbg, bio).shape), (5, 4))

    def test_isolated_bio_node_is_zero_with_a_missing_flag(self):
        encoder = BioEncoder(bio_dim=19, hidden=4, n_relations=3, n_layers=1)
        with torch.no_grad():
            encoder.in_proj.weight.zero_()
            encoder.in_proj.bias.fill_(1.0)
            for transform in encoder.rel:
                transform.weight.zero_()
        features = torch.zeros(4, 19)
        # pathway 3 -> family 2 -> gene 1. Gene 0 has no edge.
        edges = torch.tensor([[3, 2], [2, 1]])
        types = torch.tensor([0, 1])
        missing = torch.tensor([1.0, 0.0])
        isolated = torch.tensor([True, False])
        encoded = encoder(features, edges, types, n_genes=2, missing_family=missing, isolated=isolated)
        self.assertEqual(tuple(encoded.shape), (2, 5))
        self.assertTrue(torch.all(encoded[0, :-1] == 0))
        self.assertEqual(encoded[0, -1].item(), 1.0)
        self.assertTrue(torch.all(encoded[1, :-1] == 1))
        self.assertEqual(encoded[1, -1].item(), 0.0)

    def test_neighbor_vote_uses_training_family_and_ignores_query_labels(self):
        from types import SimpleNamespace
        train = [
            SimpleNamespace(label=0, family_id="F0"),
            SimpleNamespace(label=0, family_id="F0"),
            SimpleNamespace(label=1, family_id="F1"),
        ]
        query = [
            SimpleNamespace(label=3, family_id="F0"),
            SimpleNamespace(label=3, family_id="F3"),
            SimpleNamespace(label=3, family_id=None),
        ]
        self.assertEqual(neighbor_vote(train, query).tolist(), [0, 0, 0])


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cohort = generate_cohort(GenerateConfig(
            n_train=2, n_val=1, n_test=1, genes_per_genome=4, seed=3,
        ))

    def test_reproducible_loss_under_a_fixed_seed(self):
        _model_a, info_a = train_one("sequence", self.cohort, seed=0, epochs=2, lr=1e-3, hidden=16)
        _model_b, info_b = train_one("sequence", self.cohort, seed=0, epochs=2, lr=1e-3, hidden=16)
        self.assertAlmostEqual(info_a["last_train_loss"], info_b["last_train_loss"], places=5)
        self.assertEqual(info_a["best_epoch"], info_b["best_epoch"])

    def test_every_model_trains_and_scores_are_finite(self):
        test_examples = [example for example in self.cohort.examples if example.split == "test"]
        labels = [example.label for example in test_examples]
        for kind in TRAINABLE:
            model, info = train_one(kind, self.cohort, seed=0, epochs=2, lr=1e-3, hidden=16)
            self.assertTrue(torch.isfinite(torch.tensor(info["last_train_loss"])))
            model.eval()
            with torch.no_grad():
                logits = model(test_examples, self.cohort.bio)
            self.assertTrue(torch.isfinite(logits).all())
            self.assertEqual(tuple(logits.shape), (len(test_examples), 4))
            scores = classification_scores(labels, logits.argmax(dim=-1).tolist())
            self.assertTrue(scores["macro_f1"] == scores["macro_f1"])
            self.assertGreaterEqual(scores["accuracy"], 0.0)
            self.assertLessEqual(scores["accuracy"], 1.0)
        # The sequence-conditioned fusion model is one of TRAINABLE; gates must be finite too.
        model = TaskModel("fusion_gate_seqcond", self.cohort.dims, hidden=16)
        with torch.no_grad():
            gates = model.gate_values(test_examples)
        self.assertEqual(len(gates), len(test_examples))
        for gate in gates:
            if gate.numel():
                self.assertTrue(torch.isfinite(gate).all())
                self.assertTrue(torch.all((gate >= 0) & (gate <= 1)))


def _relation_key(relations) -> list[tuple]:
    return [
        (item.src, item.dst, item.relation, item.evidence, round(item.confidence, 6))
        for item in relations
    ]


if __name__ == "__main__":
    unittest.main()
