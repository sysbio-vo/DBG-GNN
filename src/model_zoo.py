from functools import partial

import torch
import torch.nn.functional as F
from torch.nn import ReLU, Linear
from torch_geometric.nn import (
    GATConv, GCNConv, GlobalAttention, global_add_pool, global_max_pool, global_mean_pool,
)
from torch_geometric.utils import add_remaining_self_loops


class GCN_MLP(torch.nn.Module):
    def __init__(self, num_features, num_classes, hidden_channels: int = 32, 
                 mlp_hidden_channels: int = 64, seed: int = 12345, func_dim: int = 0,
                 readout: str = "mean", convolution: str = "gcn"):
        super(GCN_MLP, self).__init__()
        torch.manual_seed(seed)
        self.func_dim = func_dim
        self.readout = readout
        if readout == "attention":
            self.attention = GlobalAttention(Linear(hidden_channels, 1))
        elif readout not in ("mean", "max", "sum"):
            raise ValueError(f"readout must be mean, max, sum, or attention, got {readout}")
        self.convolution = convolution
        if convolution == "gcn":
            conv = GCNConv
        elif convolution == "gat":
            conv = partial(GATConv, edge_dim=1, add_self_loops=False)
        else:
            raise ValueError(f"unknown convolution: {convolution}")
        self.conv1 = conv(num_features, hidden_channels)
        self.conv2 = conv(hidden_channels, hidden_channels)
        self.conv3 = conv(hidden_channels, hidden_channels)

        self.relu = ReLU()

        self.lin_layer1 = Linear(hidden_channels + func_dim, mlp_hidden_channels)
        self.lin_layer2 = Linear(mlp_hidden_channels, mlp_hidden_channels)
        self.lin_layer3 = Linear(mlp_hidden_channels, mlp_hidden_channels)

        self.lin_layer4 = Linear(mlp_hidden_channels, num_classes)

    def forward(self, x, edge_index, edge_weight, batch, func=None, return_embedding=False):
        if getattr(self, "convolution", "gcn") == "gat":
            # Preserve observed homopolymer counts when adding missing identity edges.
            edge_index, edge_weight = add_remaining_self_loops(
                edge_index, edge_weight.view(-1), fill_value=1.0, num_nodes=x.size(0))
            edge_weight = edge_weight.view(-1, 1)
        # 1. Obtain node embeddings 
        x = self.conv1(x, edge_index, edge_weight)
        x = x.relu()
        x = self.conv2(x, edge_index, edge_weight)
        x = x.relu()
        x = self.conv3(x, edge_index, edge_weight)

        # 2. Readout layer. This vector is the sample embedding.
        # Mean divides a rare path by the node count. Sum keeps its contribution.
        if self.readout == "max":
            pooled = global_max_pool(x, batch)
        elif self.readout == "sum":
            # A rare path stays O(1) in the sum. Mean divides it by the node count.
            pooled = global_add_pool(x, batch)
        elif self.readout == "attention":
            pooled = self.attention(x, batch)
        else:
            pooled = global_mean_pool(x, batch)
        features = pooled
        if self.func_dim:
            if func is None:
                func = pooled.new_zeros(pooled.size(0), self.func_dim)
            features = torch.cat([pooled, func], dim=-1)

        # 3. Apply a final classifier
        x = F.dropout(features, p=0.5, training=self.training)
        
        x = self.lin_layer1(x)
        x = self.relu(x)
        x = self.lin_layer2(x)
        x = self.relu(x)
        x = self.lin_layer3(x)
        x = self.relu(x)
        x = self.lin_layer4(x)

        if return_embedding:
            return x, pooled
        return x


class GCN(torch.nn.Module):
    def __init__(self, num_features, num_classes, hidden_channels: int = 32, seed: int = 12345):
        super(GCN, self).__init__()
        torch.manual_seed(seed)
        self.conv1 = GCNConv(num_features, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.conv3 = GCNConv(hidden_channels, hidden_channels)
        self.lin = Linear(hidden_channels, num_classes)

    def forward(self, x, edge_index, edge_weight, batch):
        # 1. Obtain node embeddings 
        x = self.conv1(x, edge_index, edge_weight)
        x = x.relu()
        x = self.conv2(x, edge_index, edge_weight)
        x = x.relu()
        x = self.conv3(x, edge_index, edge_weight)

        # 2. Readout layer
        x = global_mean_pool(x, batch)  # [batch_size, hidden_channels]

        # 3. Apply a final classifier
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.lin(x)
        
        return x
    
class GAT(torch.nn.Module):
    def __init__(self, num_node_features, hidden_channels, num_classes):
        super(GAT, self).__init__()
        torch.manual_seed(112233)
        self.conv1 = GATConv(num_node_features, hidden_channels, edge_dim=1)
        self.conv2 = GATConv(hidden_channels, hidden_channels, edge_dim=1)
        self.conv3 = GATConv(hidden_channels, hidden_channels, edge_dim=1)
        self.lin = Linear(hidden_channels, num_classes)

    def forward(self, x, edge_index, batch):
        # 1. Obtain node embeddings 
        x = self.conv1(x, edge_index)
        x = x.relu()
        x = self.conv2(x, edge_index)
        x = x.relu()
        x = self.conv3(x, edge_index)

        # 2. Readout layer
        x = global_mean_pool(x, batch)  # [batch_size, hidden_channels]
        graph_embedding = x

        # 3. Apply a final classifier
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.lin(x)
        
        return x, graph_embedding


