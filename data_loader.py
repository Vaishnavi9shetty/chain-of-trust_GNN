import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

def load_data(transaction_path, identity_path, nrows=None):
    """
    Loads and merges the IEEE-CIS Fraud Detection dataset from zip files.
    """
    print(f"Loading {transaction_path}...")
    # pandas can read directly from zip if it contains a single csv
    df_trans = pd.read_csv(transaction_path, nrows=nrows)
    
    print(f"Loading {identity_path}...")
    # Identity is smaller, but we can limit it too if matching, but merges handle it.
    # We load full identity or filtering? 
    # Usually easier to load full identity as it's small, or just load what matches.
    # For now, load full identity (26MB is fine).
    df_id = pd.read_csv(identity_path)
    
    print("Merging datasets...")
    # Left join on TransactionID
    df = df_trans.merge(df_id, on='TransactionID', how='left')
    
    return df

def preprocess_data(df):
    """
    Preprocesses the data:
    - Fills NaNs
    - Label encodes categorical features
    - Normalizes numerical features (optional, but good for GNN)
    """
    print("Preprocessing data...")
    
    # Identify categorical columns (usually string or with specific naming convention in this dataset)
    # For IEEE-CIS, columns like ProductCD, card1-6, addr1-2, P_emaildomain, R_emaildomain, M1-9 are categorical
    # Identity columns id_12 to id_38 are also often categorical
    
    # For a simplified reliable run, we'll auto-detect object columns and label encode them
    cat_cols = df.select_dtypes(include=['object']).columns
    
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = df[col].astype(str)
        df[col] = le.fit_transform(df[col])
        
    # Fill remaining NaNs (numerical) with 0 or mean
    df = df.fillna(0)
    
    # Simple feature selection for the graph
    # We keep TransactionID, isFraud (target), and some features for the node embeddings
    # Dropping TransactionID from features but keeping as index if needed
    
    return df

if __name__ == "__main__":
    # Test run
    try:
        df = load_data('train_transaction.csv.zip', 'train_identity.csv.zip')
        df = preprocess_data(df)
        print(f"Data loaded and preprocessed. Shape: {df.shape}")
        print(df.head())
    except Exception as e:
        print(f"Error during test run: {e}")
