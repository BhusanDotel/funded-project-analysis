"""
Data Loading Module
Handles loading data from various sources (local files, Google Colab uploads)
"""

import pandas as pd


def load_csv_local(filepath: str) -> pd.DataFrame:
    """
    Load a CSV file from local filesystem.
    
    Args:
        filepath: Path to the CSV file
        
    Returns:
        DataFrame containing the loaded data
    """
    df = pd.read_csv(filepath)
    return df


def load_csv_colab():
    """
    Load a CSV file via Google Colab file upload.
    
    Returns:
        DataFrame containing the loaded data
    """
    try:
        from google.colab import files
        print("Please upload your CSV file:")
        uploaded = files.upload()
        filename = list(uploaded.keys())[0]
        df = pd.read_csv(filename)
        return df
    except ImportError:
        raise ImportError("This function is only available in Google Colab environment")


def display_data_overview(df: pd.DataFrame) -> None:
    """
    Display initial overview of the dataset.
    
    Args:
        df: Input DataFrame
    """
    print("\n📌 Shape:", df.shape)
    print("\n📌 Column Info:")
    print(df.info())
    print("\n📌 Missing Values:")
    print(df.isnull().sum())
    print("\n📌 Summary Statistics:")
    print(df.describe(include='all').T)
    print("\nColumn Names:")
    print(df.columns.tolist())
    print("\nData Types:")
    print(df.dtypes)
    print("\nFirst few rows:")
    print(df.head())

