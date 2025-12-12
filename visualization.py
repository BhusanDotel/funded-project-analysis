"""
Visualization Module
Handles all plotting and visualization functions
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix


def setup_plot_style():
    """Set up the plotting style."""
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (12, 6)


def plot_missing_values_heatmap(df: pd.DataFrame, save_path: str = None) -> None:
    """
    Plot heatmap of missing values.
    
    Args:
        df: Input DataFrame
        save_path: Optional path to save the figure
    """
    plt.figure(figsize=(10, 5))
    sns.heatmap(df.isnull(), cbar=False, cmap="magma")
    plt.title("Missing Values Heatmap")
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_status_distribution(df: pd.DataFrame, save_path: str = None) -> None:
    """
    Plot distribution of project status.
    
    Args:
        df: Input DataFrame
        save_path: Optional path to save the figure
    """
    plt.figure(figsize=(7, 5))
    sns.countplot(data=df, x='status', palette='viridis')
    plt.title("Distribution of Project Status")
    plt.xticks(rotation=45)
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(df['status'].value_counts(normalize=True) * 100)


def plot_top_donors_sectors(df: pd.DataFrame, save_path: str = None) -> None:
    """
    Plot top donors and sectors.
    
    Args:
        df: Input DataFrame
        save_path: Optional path to save the figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    df['donors_iso2'].value_counts().head(10).plot(kind='bar', ax=axes[0], color="dodgerblue")
    axes[0].set_title("Top 10 Donor Countries")
    
    df['ad_sector_names'].value_counts().head(10).plot(kind='bar', ax=axes[1], color="seagreen")
    axes[1].set_title("Top 10 Sectors")
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_numerical_distributions(df: pd.DataFrame, columns: list, save_path: str = None) -> None:
    """
    Plot distributions and outlier checks for numerical columns.
    
    Args:
        df: Input DataFrame
        columns: List of numerical column names
        save_path: Optional path prefix to save figures
    """
    for col in columns:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        sns.histplot(df[col], kde=True, ax=axes[0])
        axes[0].set_title(f"Distribution of {col}")
        
        sns.boxplot(x=df[col], ax=axes[1])
        axes[1].set_title(f"Outlier Check: {col}")
        
        plt.tight_layout()
        if save_path:
            plt.savefig(f"{save_path}_{col}.png", dpi=300, bbox_inches='tight')
        plt.show()


def plot_elbow_curve(k_range: range, inertias: list, save_path: str = 'elbow_method.png') -> None:
    """
    Plot elbow curve for K-Means clustering.
    
    Args:
        k_range: Range of K values
        inertias: List of inertia values
        save_path: Path to save the figure
    """
    plt.figure(figsize=(10, 6))
    plt.plot(k_range, inertias, 'bo-', linewidth=2, markersize=8)
    plt.xlabel('Number of Clusters (k)', fontsize=12)
    plt.ylabel('Inertia (Within-Cluster Sum of Squares)', fontsize=12)
    plt.title('Elbow Method for Optimal K', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.xticks(k_range)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"\n✓ Elbow curve saved as: {save_path}")


def plot_cluster_visualization(df: pd.DataFrame, save_path: str = 'cluster_visualization.png') -> None:
    """
    Visualize clusters using scatter plots.
    
    Args:
        df: DataFrame with cluster assignments
        save_path: Path to save the figure
    """
    print("\n" + "="*80)
    print("CLUSTER VISUALIZATION")
    print("="*80)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot 1: Commitment vs Disbursement
    scatter1 = axes[0].scatter(
        df['total_commitments'],
        df['total_disbursements'],
        c=df['cluster'],
        cmap='viridis',
        alpha=0.6,
        edgecolors='black',
        linewidth=0.5
    )
    axes[0].set_xlabel('Total Commitments ($)', fontsize=11)
    axes[0].set_ylabel('Total Disbursements ($)', fontsize=11)
    axes[0].set_title('Clusters: Commitments vs Disbursements', fontsize=12, fontweight='bold')
    axes[0].set_xscale('log')
    axes[0].set_yscale('log')
    plt.colorbar(scatter1, ax=axes[0], label='Cluster')
    
    # Plot 2: Commitment (log) vs Disbursement Rate
    scatter2 = axes[1].scatter(
        df['commitment_log'],
        df['disbursement_rate'],
        c=df['cluster'],
        cmap='viridis',
        alpha=0.6,
        edgecolors='black',
        linewidth=0.5
    )
    axes[1].set_xlabel('Log(Total Commitments)', fontsize=11)
    axes[1].set_ylabel('Disbursement Rate', fontsize=11)
    axes[1].set_title('Clusters: Log Commitments vs Disbursement Rate', fontsize=12, fontweight='bold')
    plt.colorbar(scatter2, ax=axes[1], label='Cluster')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"\n✓ Cluster visualization saved as: {save_path}")


def plot_confusion_matrices(y_test, predictions: dict, n_clusters: int, 
                           save_path: str = 'confusion_matrices.png') -> None:
    """
    Plot confusion matrices for classification models.
    
    Args:
        y_test: True labels
        predictions: Dictionary of model predictions
        n_clusters: Number of clusters/classes
        save_path: Path to save the figure
    """
    print("\n" + "="*80)
    print("CONFUSION MATRICES")
    print("="*80)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Logistic Regression Confusion Matrix
    cm_lr = confusion_matrix(y_test, predictions['logistic_regression'])
    sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=range(n_clusters), yticklabels=range(n_clusters))
    axes[0].set_title('Logistic Regression - Confusion Matrix', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('True Cluster', fontsize=11)
    axes[0].set_xlabel('Predicted Cluster', fontsize=11)
    
    # Random Forest Confusion Matrix
    cm_rf = confusion_matrix(y_test, predictions['random_forest'])
    sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Greens', ax=axes[1],
                xticklabels=range(n_clusters), yticklabels=range(n_clusters))
    axes[1].set_title('Random Forest - Confusion Matrix', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('True Cluster', fontsize=11)
    axes[1].set_xlabel('Predicted Cluster', fontsize=11)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"\n✓ Confusion matrices saved as: {save_path}")


def plot_feature_importance(feature_importance: pd.DataFrame, 
                           save_path: str = 'feature_importance.png') -> None:
    """
    Plot feature importance from Random Forest.
    
    Args:
        feature_importance: DataFrame with feature importance
        save_path: Path to save the figure
    """
    print("\n" + "="*80)
    print("FEATURE IMPORTANCE")
    print("="*80)
    
    print("\n", feature_importance.to_string(index=False))
    
    plt.figure(figsize=(10, 6))
    plt.barh(feature_importance['Feature'], feature_importance['Importance'], color='steelblue')
    plt.xlabel('Importance', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    plt.title('Feature Importance - Random Forest', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"\n✓ Feature importance plot saved as: {save_path}")

