import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, MessagePassing

class TrustPropagationLayer(MessagePassing):
    """
    Simulates the "Chain-of-Trust" mechanism.
    nodes propagate their "trust" (or reputation) scores to neighbors.
    If a node is connected to many high-trust nodes, its trust increases.
    If connected to fraud/suspicious nodes, trust decreases.
    """
    def __init__(self, in_channels, out_channels):
        super().__init__(aggr='mean') # Mean aggregation approximates consensus
        self.lin = nn.Linear(in_channels, out_channels)
        
    def forward(self, x, edge_index):
        # x has shape [N, in_channels]
        # edge_index has shape [2, E]
        
        # 1. Transform node features
        x = self.lin(x)
        
        # 2. Propagate messages
        return self.propagate(edge_index, x=x)

    def message(self, x_j):
        # x_j has shape [E, out_channels]
        # In a real trust model, we might weight this by edge attributes (similarity)
        # Here we just pass the neighbor's transformed feature (representing their trust vote)
        return x_j

class ChainOfTrustGNN(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        
        # 1. Feature Embedding (Increased capacity)
        self.conv1 = GCNConv(num_features, 128)
        
        # 2. Trust Propagation Layer (The "Blockchain" simulation part)
        self.trust_layer = TrustPropagationLayer(128, 64)
        
        # 3. Intermediate GNN Layer (New)
        self.conv2 = GCNConv(64, 32)
        
        # 4. Final Classification
        self.out = nn.Linear(32, 1)
        
    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        
        # Layer 1: Embedding
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.3, training=self.training)
        
        # Layer 2: Trust Propagation
        x = self.trust_layer(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.3, training=self.training)
        
        # Layer 3: Refinement
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        
        # Output: Logits (raw scores)
        x = self.out(x)
        return x.squeeze()
