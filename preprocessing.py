"""
Data Preprocessing Module
Handles data cleaning, missing value imputation, and feature engineering
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values in the dataset.
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with handled missing values
    """
    df_processed = df.copy()
    
    # Drop rows with missing financial data
    df_processed = df_processed.dropna(subset=['total_commitments', 'total_disbursements'])
    
    # Fill missing categorical values
    if 'donors_iso2' in df_processed.columns:
        df_processed['donors_iso2'].fillna('UNKNOWN', inplace=True)
    if 'ad_sector_names' in df_processed.columns:
        df_processed['ad_sector_names'].fillna('UNKNOWN', inplace=True)
    if 'status' in df_processed.columns:
        df_processed['status'].fillna('UNKNOWN', inplace=True)
    
    return df_processed


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create new features from existing data.
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with engineered features
    """
    df_processed = df.copy()
    
    # Duration of project
    if 'transactions_start_year' in df_processed.columns and 'transactions_end_year' in df_processed.columns:
        df_processed['transactions_start_year'] = pd.to_numeric(df_processed['transactions_start_year'], errors='coerce')
        df_processed['transactions_end_year'] = pd.to_numeric(df_processed['transactions_end_year'], errors='coerce')
        df_processed['project_duration'] = df_processed['transactions_end_year'] - df_processed['transactions_start_year']
        df_processed['project_duration'].fillna(0, inplace=True)
        df_processed['project_duration'] = df_processed['project_duration'].clip(lower=0)
    
    # Convert financial columns to numeric
    df_processed['total_commitments'] = pd.to_numeric(df_processed['total_commitments'], errors='coerce')
    df_processed['total_disbursements'] = pd.to_numeric(df_processed['total_disbursements'], errors='coerce')
    
    # Remove rows with invalid financial data
    df_processed = df_processed.dropna(subset=['total_commitments', 'total_disbursements'])
    
    # Calculate financial metrics
    df_processed['disbursement_rate'] = df_processed['total_disbursements'] / (df_processed['total_commitments'] + 1)
    df_processed['commitment_log'] = np.log1p(df_processed['total_commitments'])
    df_processed['disbursement_log'] = np.log1p(df_processed['total_disbursements'])
    
    # Count features (if multiple values separated by semicolons)
    if 'donors_iso2' in df_processed.columns:
        df_processed['num_donors'] = df_processed['donors_iso2'].apply(
            lambda x: len(str(x).split(';')) if pd.notna(x) else 1
        )
    if 'ad_sector_names' in df_processed.columns:
        df_processed['num_sectors'] = df_processed['ad_sector_names'].apply(
            lambda x: len(str(x).split(';')) if pd.notna(x) else 1
        )
    
    return df_processed


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Main preprocessing pipeline.
    
    Args:
        df: Raw input DataFrame
        
    Returns:
        Preprocessed DataFrame
    """
    print("\n" + "="*80)
    print("DATA PREPROCESSING")
    print("="*80)
    
    print("\nHandling missing values...")
    df_processed = handle_missing_values(df)
    
    print("\nEngineering features...")
    df_processed = engineer_features(df_processed)
    
    print(f"\nProcessed dataset shape: {df_processed.shape}")
    
    return df_processed


def get_clustering_features(df: pd.DataFrame) -> list:
    """
    Get list of features to use for clustering.
    
    Args:
        df: Preprocessed DataFrame
        
    Returns:
        List of feature column names
    """
    clustering_features = [
        'total_commitments',
        'total_disbursements',
        'disbursement_rate',
        'commitment_log',
        'disbursement_log'
    ]
    
    # Add optional features if they exist
    if 'project_duration' in df.columns:
        clustering_features.append('project_duration')
    if 'num_donors' in df.columns:
        clustering_features.append('num_donors')
    if 'num_sectors' in df.columns:
        clustering_features.append('num_sectors')
    
    # Filter to only existing columns
    clustering_features = [f for f in clustering_features if f in df.columns]
    
    return clustering_features


def prepare_feature_matrix(df: pd.DataFrame, features: list) -> pd.DataFrame:
    """
    Prepare feature matrix for modeling.
    
    Args:
        df: Input DataFrame
        features: List of feature column names
        
    Returns:
        Cleaned feature matrix
    """
    X = df[features].copy()
    
    # Remove any remaining NaN or infinite values
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median())
    
    return X


def encode_categorical_features(df: pd.DataFrame, features: list) -> tuple:
    """
    Encode categorical features for classification.
    
    Args:
        df: Input DataFrame
        features: List of current feature names
        
    Returns:
        Tuple of (updated DataFrame, updated features list, encoder dict)
    """
    df_encoded = df.copy()
    le_dict = {}
    updated_features = features.copy()
    
    if 'status' in df_encoded.columns:
        le_status = LabelEncoder()
        df_encoded['status_encoded'] = le_status.fit_transform(df_encoded['status'].astype(str))
        updated_features.append('status_encoded')
        le_dict['status'] = le_status
    
    return df_encoded, updated_features, le_dict

