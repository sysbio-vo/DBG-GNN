"""Small encoders for the gene-function ablation.

Every graph encoder aggregates incoming directed edges and adds a residual.
The sequence-conditioned operator uses an independent sigmoid per edge, so it
can suppress every incoming message. A softmax attention baseline cannot.
"""
from __future__ import annotations

import torch
from torch import nn

from gene_function.data import Example, N_CLASSES


def _check_graph(x: torch.Tensor, edge_index: torch.Tensor, target_mask: torch.Tensor) -> None:
    if x.ndim != 2:
        raise ValueError(f"node features must be rank 2, got {tuple(x.shape)}")
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(f"edge_index must have shape [2, E], got {tuple(edge_index.shape)}")
    n_nodes = x.shape[0]
    if target_mask.shape != (n_nodes,):
        raise ValueError("target mask does not match the node count")
    if edge_index.numel() == 0:
        return
    if int(edge_index.min()) < 0 or int(edge_index.max()) >= n_nodes:
        raise ValueError("edge_index points outside the node list")


def masked_mean(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if h.numel() == 0 or int(mask.sum()) == 0:
        width = h.shape[-1] if h.ndim == 2 else 0
        return h.new_zeros(width)
    return h[mask].mean(dim=0)


class SumLayer(nn.Module):
    """Sum of transformed incoming states. Optional support rescales amplitude.

    Support is a non-negative edge statistic. It cannot zero a message on its own:
    the factor is ``1 + support``.
    """

    def __init__(self, hidden: int):
        super().__init__()
        self.msg = nn.Linear(hidden, hidden)

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_support: torch.Tensor | None = None,
    ) -> torch.Tensor:
        agg = h.new_zeros(h.shape)
        if edge_index.numel() == 0:
            return agg
        src, dst = edge_index[0], edge_index[1]
        msg = self.msg(h[src])
        if edge_support is not None:
            msg = msg * (1.0 + edge_support.to(msg.dtype).unsqueeze(-1))
        agg.index_add_(0, dst, msg)
        return agg


class DirectedMPNN(nn.Module):
    """Conventional directed message passing. Incoming messages are summed."""

    def __init__(self, node_dim: int, hidden: int, n_layers: int = 2):
        super().__init__()
        self.in_proj = nn.Linear(node_dim, hidden)
        self.layers = nn.ModuleList(SumLayer(hidden) for _ in range(n_layers))

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        target_mask: torch.Tensor,
        edge_support: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _check_graph(x, edge_index, target_mask)
        if x.shape[0] == 0:
            return x.new_zeros(self.in_proj.out_features)
        h = self.in_proj(x)
        for layer in self.layers:
            h = h + torch.relu(layer(h, edge_index, edge_support))
        return masked_mean(h, target_mask)


class GATLayer(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.msg = nn.Linear(hidden, hidden, bias=False)
        self.score = nn.Linear(2 * hidden, 1, bias=False)
        self.support = nn.Linear(1, 1, bias=False)

    def attention(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_support: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if edge_index.numel() == 0:
            return h.new_zeros(0)
        src, dst = edge_index[0], edge_index[1]
        transformed = self.msg(h)
        raw = self.score(torch.cat([transformed[src], transformed[dst]], dim=-1)).squeeze(-1)
        if edge_support is not None:
            raw = raw + self.support(edge_support.to(raw.dtype).unsqueeze(-1)).squeeze(-1)
        raw = torch.nn.functional.leaky_relu(raw, 0.2)
        return _softmax_incoming(raw, dst, h.shape[0])

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_support: torch.Tensor | None = None,
    ) -> torch.Tensor:
        agg = h.new_zeros(h.shape)
        if edge_index.numel() == 0:
            return agg
        src, dst = edge_index[0], edge_index[1]
        alpha = self.attention(h, edge_index, edge_support).unsqueeze(-1)
        agg.index_add_(0, dst, alpha * self.msg(h[src]))
        return agg


class GATEncoder(nn.Module):
    """Softmax attention over incoming edges. The weights on one node sum to 1."""

    def __init__(self, node_dim: int, hidden: int, n_layers: int = 2):
        super().__init__()
        self.in_proj = nn.Linear(node_dim, hidden)
        self.layers = nn.ModuleList(GATLayer(hidden) for _ in range(n_layers))

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        target_mask: torch.Tensor,
        edge_support: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _check_graph(x, edge_index, target_mask)
        if x.shape[0] == 0:
            return x.new_zeros(self.in_proj.out_features)
        h = self.in_proj(x)
        for layer in self.layers:
            h = h + torch.relu(layer(h, edge_index, edge_support))
        return masked_mean(h, target_mask)


def _softmax_incoming(scores: torch.Tensor, dst: torch.Tensor, n_nodes: int) -> torch.Tensor:
    if scores.numel() == 0:
        return scores
    maxes = torch.full((n_nodes,), -1e9, device=scores.device, dtype=scores.dtype)
    maxes.scatter_reduce_(0, dst, scores, reduce="amax", include_self=True)
    exp = (scores - maxes[dst]).exp()
    denom = scores.new_zeros(n_nodes)
    denom.index_add_(0, dst, exp)
    return exp / denom[dst].clamp_min(1e-12)


class SequenceEdgeLayer(nn.Module):
    """Gate from the transition features only: sigmoid(f(z_uv)), then g W h_u."""

    def __init__(self, hidden: int, edge_dim: int):
        super().__init__()
        self.msg = nn.Linear(hidden, hidden, bias=False)
        self.gate = nn.Linear(edge_dim, 1)

    def gates(self, edge_attr: torch.Tensor) -> torch.Tensor:
        if edge_attr.numel() == 0:
            return edge_attr.new_zeros(0, 1)
        return torch.sigmoid(self.gate(edge_attr))

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        agg = h.new_zeros(h.shape)
        if edge_index.numel() == 0:
            return agg
        src, dst = edge_index[0], edge_index[1]
        msg = self.gates(edge_attr) * self.msg(h[src])
        agg.index_add_(0, dst, msg)
        return agg


class SequenceEdgeEncoder(nn.Module):
    def __init__(self, node_dim: int, edge_dim: int, hidden: int, n_layers: int = 2):
        super().__init__()
        self.in_proj = nn.Linear(node_dim, hidden)
        self.layers = nn.ModuleList(SequenceEdgeLayer(hidden, edge_dim) for _ in range(n_layers))

    def first_gates(self, edge_attr: torch.Tensor) -> torch.Tensor:
        return self.layers[0].gates(edge_attr)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        target_mask: torch.Tensor,
    ) -> torch.Tensor:
        _check_graph(x, edge_index, target_mask)
        if edge_attr.shape[0] != edge_index.shape[1]:
            raise ValueError("edge_attr rows must match the edge count")
        if x.shape[0] == 0:
            return x.new_zeros(self.in_proj.out_features)
        h = self.in_proj(x)
        for layer in self.layers:
            h = h + torch.relu(layer(h, edge_index, edge_attr))
        return masked_mean(h, target_mask)


class SeqCondLayer(nn.Module):
    """z_uv from sequence and extension features; independent sigmoid gate.

    W_b is selected by the first extension base, plus one bucket for an
    ambiguous or empty unitig extension. z_uv still sees the longer extension.
    """

    def __init__(self, seq_dim: int, edge_dim: int, hidden: int, n_buckets: int):
        super().__init__()
        self.seq_dim = seq_dim
        self.z_lin = nn.Linear(2 * seq_dim + edge_dim, hidden)
        self.gate_lin = nn.Linear(hidden + 2 * hidden, 1)
        self.transitions = nn.ModuleList(
            nn.Linear(hidden, hidden, bias=False) for _ in range(n_buckets)
        )

    def transition(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        seq = x[:, :self.seq_dim]
        return torch.relu(self.z_lin(torch.cat([seq[src], seq[dst], edge_attr], dim=-1)))

    def gates(
        self,
        h: torch.Tensor,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        if edge_index.numel() == 0:
            return h.new_zeros(0, 1)
        src, dst = edge_index[0], edge_index[1]
        z = self.transition(x, edge_index, edge_attr)
        return torch.sigmoid(self.gate_lin(torch.cat([z, h[src], h[dst]], dim=-1)))

    def forward(
        self,
        h: torch.Tensor,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        edge_bucket: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        agg = h.new_zeros(h.shape)
        gates = self.gates(h, x, edge_index, edge_attr)
        if edge_index.numel() == 0:
            return agg, gates
        src, dst = edge_index[0], edge_index[1]
        if int(edge_bucket.max()) >= len(self.transitions) or int(edge_bucket.min()) < 0:
            raise ValueError("edge bucket is outside the transition tables")
        h_src = h[src]
        msg = h_src.new_zeros(h_src.shape)
        for bucket, transform in enumerate(self.transitions):
            chosen = edge_bucket == bucket
            if bool(chosen.any()):
                msg[chosen] = transform(h_src[chosen])
        msg = gates * msg
        agg.index_add_(0, dst, msg)
        return agg, gates


class SeqCondEncoder(nn.Module):
    def __init__(self, node_dim: int, seq_dim: int, edge_dim: int, hidden: int, n_buckets: int, n_layers: int = 2):
        super().__init__()
        self.in_proj = nn.Linear(node_dim, hidden)
        self.layers = nn.ModuleList(
            SeqCondLayer(seq_dim, edge_dim, hidden, n_buckets) for _ in range(n_layers)
        )

    def first_gates(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        h = self.in_proj(x) if x.shape[0] else x.new_zeros(0, self.in_proj.out_features)
        return self.layers[0].gates(h, x, edge_index, edge_attr)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        edge_bucket: torch.Tensor,
        target_mask: torch.Tensor,
        return_gates: bool = False,
    ):
        _check_graph(x, edge_index, target_mask)
        if edge_attr.shape[0] != edge_index.shape[1] or edge_bucket.shape[0] != edge_index.shape[1]:
            raise ValueError("edge features do not match the edge count")
        if x.shape[0] == 0:
            empty = x.new_zeros(self.in_proj.out_features)
            if return_gates:
                return empty, x.new_zeros(0, 1)
            return empty
        h = self.in_proj(x)
        collected = []
        for layer in self.layers:
            update, gates = layer(h, x, edge_index, edge_attr, edge_bucket)
            collected.append(gates)
            h = h + torch.relu(update)
        pooled = masked_mean(h, target_mask)
        if return_gates:
            return pooled, collected[0]
        return pooled


class BioEncoder(nn.Module):
    """Typed messages: pathway to family, family to gene, gene adjacency.

    An isolated gene is a zero vector plus a missing-annotation flag. Gene
    sequences are not written back onto family nodes.
    """

    def __init__(self, bio_dim: int, hidden: int, n_relations: int = 3, n_layers: int = 2):
        super().__init__()
        self.hidden = hidden
        self.in_proj = nn.Linear(bio_dim, hidden)
        self.rel = nn.ModuleList(nn.Linear(hidden, hidden, bias=False) for _ in range(n_relations))
        self.n_layers = n_layers

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor, n_genes: int, missing_family: torch.Tensor, isolated: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2:
            raise ValueError("bio node features must be rank 2")
        if n_genes > x.shape[0]:
            raise ValueError("more genes than bio nodes")
        if edge_index.numel() and int(edge_index.max()) >= x.shape[0]:
            raise ValueError("bio edge points outside the node table")
        h = self.in_proj(x)
        for _ in range(self.n_layers):
            agg = h.new_zeros(h.shape)
            if edge_index.numel():
                src, dst = edge_index[0], edge_index[1]
                msg = h.new_zeros(src.shape[0], h.shape[1])
                for rel, transform in enumerate(self.rel):
                    chosen = edge_type == rel
                    if bool(chosen.any()):
                        msg[chosen] = transform(h[src[chosen]])
                agg.index_add_(0, dst, msg)
            h = h + torch.relu(agg)
        gene_h = h[:n_genes].clone()
        gene_h[isolated[:n_genes]] = 0
        flag = missing_family[:n_genes].unsqueeze(-1)
        # Isolated nodes keep a zero state. The flag is 1 when no family link exists,
        # including genes that still have a genomic neighbor.
        gene_h = torch.where(isolated[:n_genes].unsqueeze(-1), torch.zeros_like(gene_h), gene_h)
        return torch.cat([gene_h, flag], dim=-1)


class SequenceMLP(nn.Module):
    def __init__(self, seq_dim: int, hidden: int, n_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(seq_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        if seq.ndim != 2:
            raise ValueError("sequence features must be [batch, dim]")
        return self.net(seq)


class FeatureFusionMLP(nn.Module):
    def __init__(self, fusion_dim: int, hidden: int, n_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(fusion_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2:
            raise ValueError("fusion features must be [batch, dim]")
        return self.net(features)


class FusionHead(nn.Module):
    def __init__(self, dbg_dim: int, bio_dim: int, hidden: int, n_classes: int, mode: str):
        super().__init__()
        if mode not in ("gate", "concat"):
            raise ValueError(f"fusion mode must be gate or concat, got {mode}")
        self.mode = mode
        self.dbg_proj = nn.Linear(dbg_dim, hidden)
        self.bio_proj = nn.Linear(bio_dim, hidden)
        self.gate = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.concat = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU())
        self.head = nn.Linear(hidden, n_classes)

    def alpha(self, h_dbg: torch.Tensor, h_bio: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.gate(torch.cat([h_dbg, h_bio], dim=-1)))

    def fuse(self, h_dbg: torch.Tensor, h_bio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        dbg = self.dbg_proj(h_dbg)
        bio = self.bio_proj(h_bio)
        if self.mode == "gate":
            alpha = self.alpha(dbg, bio)
            return alpha * dbg + (1.0 - alpha) * bio, alpha
        return self.concat(torch.cat([dbg, bio], dim=-1)), None

    def forward(self, h_dbg: torch.Tensor, h_bio: torch.Tensor) -> torch.Tensor:
        fused, _alpha = self.fuse(h_dbg, h_bio)
        return self.head(fused)


class TaskModel(nn.Module):
    """One ablation. ``kind`` selects which evidence and which DBG operator."""

    def __init__(self, kind: str, dims, hidden: int = 32):
        super().__init__()
        self.kind = kind
        self.hidden = hidden
        n_classes = dims.n_classes
        bio_out = hidden + 1
        if kind == "sequence":
            self.sequence = SequenceMLP(dims.seq_dim, hidden, n_classes)
        elif kind == "feature_fusion":
            self.fusion_mlp = FeatureFusionMLP(dims.fusion_dim, hidden, n_classes)
        elif kind == "bio":
            self.bio = BioEncoder(dims.bio_dim, hidden, dims.n_relations)
            self.head = nn.Linear(bio_out, n_classes)
        elif kind in ("dbg_mpnn", "dbg_gat", "dbg_seq_edge", "dbg_seqcond"):
            self.dbg = _dbg_encoder(kind, dims, hidden)
            self.head = nn.Linear(hidden, n_classes)
        elif kind in (
            "fusion_concat_mpnn", "fusion_gate_mpnn",
            "fusion_concat_seqcond", "fusion_gate_seqcond",
        ):
            dbg_kind = "dbg_seqcond" if kind.endswith("seqcond") else "dbg_mpnn"
            mode = "gate" if "_gate_" in kind else "concat"
            self.dbg = _dbg_encoder(dbg_kind, dims, hidden)
            self.bio = BioEncoder(dims.bio_dim, hidden, dims.n_relations)
            self.fuse = FusionHead(hidden, bio_out, hidden, n_classes, mode)
        else:
            raise ValueError(f"unknown model {kind}")

    def encode_dbg(self, graphs, return_gates: bool = False):
        hidden = []
        gates = []
        for graph in graphs:
            support = _edge_support(graph)
            if self.dbg.__class__ is DirectedMPNN:
                hidden.append(self.dbg(graph.x, graph.edge_index, graph.target_mask, support))
            elif self.dbg.__class__ is GATEncoder:
                hidden.append(self.dbg(graph.x, graph.edge_index, graph.target_mask, support))
            elif self.dbg.__class__ is SequenceEdgeEncoder:
                hidden.append(self.dbg(graph.x, graph.edge_index, graph.edge_attr, graph.target_mask))
            else:
                encoded = self.dbg(
                    graph.x, graph.edge_index, graph.edge_attr, graph.edge_bucket,
                    graph.target_mask, return_gates=return_gates,
                )
                if return_gates:
                    vector, gate = encoded
                    hidden.append(vector)
                    gates.append(gate)
                else:
                    hidden.append(encoded)
        stacked = torch.stack(hidden) if hidden else torch.zeros(0, self.hidden)
        if return_gates:
            return stacked, gates
        return stacked

    def encode_bio(self, bio, n_examples: int) -> torch.Tensor:
        return self.bio(
            bio.x, bio.edge_index, bio.edge_type,
            n_genes=bio.missing_family.shape[0],
            missing_family=bio.missing_family,
            isolated=bio.isolated,
        )

    def forward(self, examples: list[Example], bio) -> torch.Tensor:
        if not examples:
            raise ValueError("empty example list")
        if self.kind == "sequence":
            return self.sequence(torch.stack([example.seq_feat for example in examples]))
        if self.kind == "feature_fusion":
            return self.fusion_mlp(torch.stack([example.fusion_feat for example in examples]))
        if self.kind == "bio":
            gene_h = self.encode_bio(bio, len(examples))
            index = torch.tensor([example.bio_node for example in examples], dtype=torch.long)
            return self.head(gene_h[index])
        if self.kind.startswith("dbg_"):
            return self.head(self.encode_dbg([example.graph for example in examples]))
        gene_h = self.encode_bio(bio, len(examples))
        index = torch.tensor([example.bio_node for example in examples], dtype=torch.long)
        dbg_h = self.encode_dbg([example.graph for example in examples])
        return self.fuse(dbg_h, gene_h[index])

    def gate_values(self, examples: list[Example]) -> list[torch.Tensor]:
        if not hasattr(self, "dbg") or not isinstance(self.dbg, SeqCondEncoder):
            return []
        _hidden, gates = self.encode_dbg([example.graph for example in examples], return_gates=True)
        return gates


def _edge_support(graph) -> torch.Tensor:
    if graph.edge_attr.numel() == 0:
        return graph.x.new_zeros(graph.edge_index.shape[1])
    return graph.edge_attr[:, -1]


def _dbg_encoder(kind: str, dims, hidden: int) -> nn.Module:
    if kind == "dbg_mpnn":
        return DirectedMPNN(dims.node_dim, hidden)
    if kind == "dbg_gat":
        return GATEncoder(dims.node_dim, hidden)
    if kind == "dbg_seq_edge":
        return SequenceEdgeEncoder(dims.node_dim, dims.edge_dim, hidden)
    if kind == "dbg_seqcond":
        return SeqCondEncoder(dims.node_dim, dims.seq_dim, dims.edge_dim, hidden, dims.n_buckets)
    raise ValueError(kind)


TRAINABLE = (
    "sequence",
    "dbg_mpnn",
    "dbg_gat",
    "dbg_seq_edge",
    "dbg_seqcond",
    "bio",
    "feature_fusion",
    "fusion_concat_mpnn",
    "fusion_gate_mpnn",
    "fusion_concat_seqcond",
    "fusion_gate_seqcond",
)
FULL_MODEL = "fusion_gate_seqcond"


def neighbor_vote(train_examples: list[Example], query: list[Example]) -> torch.Tensor:
    """Majority training label among genes that share a protein family.

    Genomic neighbors of a held-out genome are not in the training set, so
    they cast no vote. A gene with no training family match uses the global
    training majority.
    """
    if not train_examples:
        raise ValueError("neighbor vote needs training genes")
    labels = [example.label for example in train_examples]
    global_vote = _majority(labels)
    by_family: dict[str, list[int]] = {}
    for example in train_examples:
        if example.family_id:
            by_family.setdefault(example.family_id, []).append(example.label)
    votes = []
    for example in query:
        pool = by_family.get(example.family_id or "", [])
        votes.append(_majority(pool) if pool else global_vote)
    return torch.tensor(votes, dtype=torch.long)


def majority_predict(train_examples: list[Example], n_query: int) -> torch.Tensor:
    if not train_examples:
        raise ValueError("majority baseline needs training genes")
    vote = _majority([example.label for example in train_examples])
    return torch.full((n_query,), vote, dtype=torch.long)


def _majority(labels: list[int]) -> int:
    counts = [0] * N_CLASSES
    for label in labels:
        counts[int(label)] += 1
    return max(range(N_CLASSES), key=lambda cls: (counts[cls], -cls))
