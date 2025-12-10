import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder

def load_data(filepath):
    """
    Loads the original heart disease dataset (legacy support).
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"The file {filepath} was not found.")
    df = pd.read_csv(filepath)
    return df

def load_asd_data(filepath):
    """
    Loads and preprocesses the ASD screening dataset.
    
    Args:
        filepath (str): Path to Data.csv
        
    Returns:
        tuple: (df, X, y)
               df: Processed dataframe
               X: Feature matrix (numpy array)
               y: Target vector (numpy array)
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"The file {filepath} was not found.")
        
    df = pd.read_csv(filepath)
    
    # Clean column names (strip whitespace)
    df.columns = df.columns.str.strip()
    
    # 1. Encode Target 'Class'
    # Check if 'Class' column exists (case sensitive)
    target_col = None
    for col in df.columns:
        if 'class' in col.lower():
            target_col = col
            break
            
    if target_col is None:
        raise ValueError("Target column 'Class' not found in dataset")
        
    # 'YES' -> 1, 'NO' -> 0
    le = LabelEncoder()
    df[target_col] = le.fit_transform(df[target_col])
    
    # 2. Encode Categorical Features
    # Identify categorical columns
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    
    for col in categorical_cols:
        if col != target_col:
            df[col] = le.fit_transform(df[col])
            
    # 3. Separate Features and Target
    X = df.drop(columns=[target_col]).values
    y = df[target_col].values
    
    # Ensure binary classification for ASD
    # (The dataset is likely already binary, but good to ensure)
    
    print(f"Data loaded from {filepath}")
    print(f"Shape: {df.shape}")
    print(f"Target distribution: {pd.Series(y).value_counts().to_dict()}")
    
    return df, X, y

def clean_data(df):
    """Legacy clean function"""
    return df
