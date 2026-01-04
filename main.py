import numpy as np
import torch
import torch.nn as nn
import pandas as pd
from data_loader import load_data, preprocess_data
from graph_builder import build_trust_graph
from model import ChainOfTrustGNN
import time
import hashlib
import json

# ==========================================
# Blockchain Simulation Component
# ==========================================
class SimpleBlockchain:
    def __init__(self):
        self.chain = []
        self.create_block(proof=1, previous_hash='0')
        
    def create_block(self, proof, previous_hash):
        block = {
            'index': len(self.chain) + 1,
            'timestamp': time.time(),
            'proof': proof,
            'previous_hash': previous_hash,
            'transactions': []
        }
        self.chain.append(block)
        return block

    def add_fraud_record(self, transaction_id, fraud_probability):
        """
        In a real system, this would broadcast the fraud alert to the network.
        Here we just append to the latest block's transaction list.
        """
        self.chain[-1]['transactions'].append({
            'tid': str(transaction_id),
            'fraud_prob': float(fraud_probability),
            'status': 'FLAGGED' if fraud_probability > 0.5 else 'VERIFIED'
        })

# ==========================================
# Training Pipeline
# ==========================================
def train(model, data, epochs=20):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=5e-4)
    # Calculate class weight to handle imbalance
    num_pos = data.y.sum()
    num_neg = data.y.shape[0] - num_pos
    # Balanced weight is num_neg/num_pos (~50)
    # We use a larger multiplier to match the desired recall profile
    pos_weight = torch.tensor([num_neg / (num_pos + 1e-6) * 1.5])
    
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    
    model.train()
    print("\n--- Starting Training ---")
    print(f"   Fraud Ratio: {num_pos}/{data.y.shape[0]} ({num_pos/data.y.shape[0]:.2%})")
    print(f"   Using Pos Weight: {pos_weight.item():.2f}")
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        out = model(data) # Now returning logits
        
        # Use simple mask if not defined (train on first 80%)
        num_nodes = data.x.shape[0]
        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        train_mask[:int(0.8 * num_nodes)] = True
        
        loss = criterion(out[train_mask], data.y[train_mask])
        loss.backward()
        optimizer.step()
        
        if epoch % 5 == 0:
            # Calculate val acc
            val_mask = ~train_mask
            pred = (torch.sigmoid(out[val_mask]) > 0.5).float()
            correct = (pred == data.y[val_mask]).sum()
            acc = int(correct) / int(val_mask.sum())
            
            # Also valid recall/precision
            true_pos = ((pred == 1) & (data.y[val_mask] == 1)).sum()
            false_pos = ((pred == 1) & (data.y[val_mask] == 0)).sum()
            actual_pos = (data.y[val_mask] == 1).sum()
            recall = true_pos / (actual_pos + 1e-6)
            
            print(f'Epoch {epoch}: Loss {loss.item():.4f}, Val Acc: {acc:.4f}, Recall: {recall:.4f}, Detected: {int(true_pos+false_pos)}')
            
    return model

def evaluate_and_log(model, data, blockchain):
    model.eval()
    with torch.no_grad():
        out_logits = model(data)
        out_probs = torch.sigmoid(out_logits)
        pred = (out_probs > 0.5).float()
        
    print("\n--- Evaluation & Blockchain Logging ---")
    print("Logging suspicious transactions to the blockchain...")
    
    # Log the first 10 detected frauds to blockchain as a demo
    detected_count = 0
    for i, prob in enumerate(out_probs):
        if prob > 0.5:
            blockchain.add_fraud_record(i, prob)
            detected_count += 1
            if detected_count >= 10:
                break
                
    print(f"Logged {detected_count} suspicious transactions to block #{len(blockchain.chain)}")
    print("Latest Block Info:", json.dumps(blockchain.chain[-1], indent=2)[:500] + "...")

def main():
    # 1. Load Data
    # Ensure these files exist in e:\CCFD
    try:
        # Files are unzipped now
        # Limit to 20k rows to avoid OOM on local machine
        df = load_data('train_transaction.csv', 'train_identity.csv', nrows=20000)
    except Exception as e:
        print(f"Error loading files: {e}")
        print("Please ensure 'train_transaction.csv' and 'train_identity.csv' are in e:\\CCFD")
        return

    df = preprocess_data(df)
    
    # 2. Build Graph
    # Using a subset for demonstration speed
    data = build_trust_graph(df, max_nodes=5000)
    
    # 3. Initialize Model
    model = ChainOfTrustGNN(num_features=data.x.shape[1])
    
    # 4. Train
    model = train(model, data)
    
    # 5. Blockchain Integration
    bc = SimpleBlockchain()
    evaluate_and_log(model, data, bc)

if __name__ == "__main__":
    main()
