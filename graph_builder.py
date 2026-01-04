import torch
from torch_geometric.data import Data
import pandas as pd
import numpy as np
from tqdm import tqdm

def build_trust_graph(df, max_nodes=10000):
    """
    Constructs a graph from the dataframe.
    
    Args:
        df: Preprocessed dataframe containing transaction data.
        max_nodes: Limit number of nodes for memory feasibility in this demo.
        
    Returns:
        pyg_data: A torch_geometric Data object.
    """
    print(f"Building graph with top {max_nodes} transactions...")
    
    # Sort by time to respect temporal order if needed (TransactionDT)
    if 'TransactionDT' in df.columns:
        df = df.sort_values('TransactionDT').reset_index(drop=True)
        
    # Slice to max_nodes
    df_small = df.head(max_nodes).copy()
    
    # 1. Define Nodes
    # Features: Drop Target and IDs that are not features
    target_col = 'isFraud'
    drop_cols = ['TransactionID', 'TransactionDT', target_col]
    feature_cols = [c for c in df_small.columns if c not in drop_cols]
    
    x = torch.tensor(df_small[feature_cols].values, dtype=torch.float)
    y = torch.tensor(df_small[target_col].values, dtype=torch.float)
    
    # 2. Define Edges (The "Trust" / "Sybil" connections)
    # We connect transactions that share critical entities:
    # - card1 (User ID often)
    # - DeviceInfo (if available and reliable)
    # - IP address (addr1/addr2 proxies)
    
    # Using a dictionary approach to find shared attributes O(N)
    
    edge_index_set = set()
    
    # Entities to check for shared values
    # In IEEE-CIS: card1 is a strong candidate for User identity
    shared_cols = ['card1', 'card2', 'addr1'] 
    # Add 'device_id' or others if they exist and are preprocessed
    
    print("Generating edges based on shared attributes...")
    for col in shared_cols:
        if col not in df_small.columns:
            continue
            
        # Group indices by value
        # value -> [idx1, idx2, ...]
        groups = df_small.groupby(col).groups
        
        for val, indices in groups.items():
            indices = list(indices)
            if len(indices) > 1:
                # Create edges between all pairs in this group (clique)
                # Or just sequential to save memory (chain)
                # Let's do a chain for sparsity: i -> i+1
                # Or fully connected if group is small.
                # For GNN, simple connections are enough to propagate info.
                
                # Let's connect every node to the previous node in time within the same group
                for i in range(len(indices) - 1):
                    u, v = indices[i], indices[i+1]
                    edge_index_set.add((u, v))
                    edge_index_set.add((v, u)) # Undirected
    
    if not edge_index_set:
        print("Warning: No edges found. Adding self-loops.")
        for i in range(len(df_small)):
            edge_index_set.add((i, i))
            
    # Convert to tensor
    edge_index_list = list(edge_index_set)
    edge_index = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous()
    
    print(f"Graph constructed: {x.shape[0]} nodes, {edge_index.shape[1]} edges.")
    
    return Data(x=x, edge_index=edge_index, y=y)

if __name__ == "__main__":
    # Test logic with dummy data
    dummy_data = pd.DataFrame({
        'TransactionID': [1, 2, 3, 4],
        'TransactionDT': [100, 200, 300, 400],
        'isFraud': [0, 0, 1, 0],
        'card1': [1000, 1000, 2000, 1000],
        'card2': [50, 50, 60, 50],
        'addr1': [1, 1, 2, 1],
        'feature1': [0.1, 0.2, 0.3, 0.4]
    })
    
    data = build_trust_graph(dummy_data)
    print(data)
