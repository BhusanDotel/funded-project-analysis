"""
Clustering Module
Handles K-Means clustering and elbow method for optimal K selection
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def find_optimal_k(X_scaled: np.ndarray, k_range: range = range(2, 11)) -> tuple:
    """
    Find optimal K using elbow method.
    
    Args:
        X_scaled: Scaled feature matrix
        k_range: Range of K values to test
        
    Returns:
        Tuple of (inertias list, suggested optimal K)
    """
    print("\n" + "="*80)
    print("ELBOW METHOD - FINDING OPTIMAL K")
    print("="*80)
    
    inertias = []
    
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        inertias.append(kmeans.inertia_)
        print(f"K={k}: Inertia={kmeans.inertia_:.2f}")
    
    # Calculate elbow point using rate of change
    diffs = np.diff(inertias)
    diffs2 = np.diff(diffs)
    elbow_k = np.argmax(diffs2) + 3  # +3 because we start from k=2 and use second derivative
    
    print(f"\n🎯 SUGGESTED OPTIMAL K: {elbow_k}")
    print("\nNote: Please visually inspect the elbow curve to confirm the optimal k")
    
    return inertias, elbow_k


def perform_kmeans_clustering(X_scaled: np.ndarray, n_clusters: int) -> np.ndarray:
    """
    Perform K-Means clustering.
    
    Args:
        X_scaled: Scaled feature matrix
        n_clusters: Number of clusters
        
    Returns:
        Cluster labels
    """
    print("\n" + "="*80)
    print("K-MEANS CLUSTERING")
    print("="*80)
    
    print(f"\nPerforming K-Means with k={n_clusters}...")
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_scaled)
    
    print(f"\n✓ Clustering completed!")
    
    return cluster_labels


def analyze_clusters(df: pd.DataFrame, n_clusters: int) -> dict:
    """
    Analyze and describe clusters.
    
    Args:
        df: DataFrame with cluster assignments
        n_clusters: Number of clusters
        
    Returns:
        Dictionary of cluster descriptions
    """
    print("\n" + "="*80)
    print("CLUSTER ANALYSIS")
    print("="*80)
    
    cluster_descriptions = {}
    
    for cluster_id in range(n_clusters):
        cluster_data = df[df['cluster'] == cluster_id]
        
        print(f"\n{'='*60}")
        print(f"CLUSTER {cluster_id} (n={len(cluster_data)})")
        print(f"{'='*60}")
        
        # Financial characteristics
        avg_commitment = cluster_data['total_commitments'].mean()
        avg_disbursement = cluster_data['total_disbursements'].mean()
        avg_rate = cluster_data['disbursement_rate'].mean()
        
        print(f"\nFinancial Profile:")
        print(f"  Average Commitment: ${avg_commitment:,.2f}")
        print(f"  Average Disbursement: ${avg_disbursement:,.2f}")
        print(f"  Average Disbursement Rate: {avg_rate:.2%}")
        
        # Determine cluster characteristics
        if avg_commitment > df['total_commitments'].median():
            size_desc = "High-Value"
        else:
            size_desc = "Low-Value"
        
        if avg_rate > 0.8:
            performance_desc = "High Disbursement"
        elif avg_rate > 0.5:
            performance_desc = "Moderate Disbursement"
        else:
            performance_desc = "Low Disbursement"
        
        description = f"{size_desc} Projects with {performance_desc} Rate"
        cluster_descriptions[cluster_id] = description
        
        print(f"\n🏷️  Description: {description}")
        
        # Top donors
        if 'donors_iso2' in cluster_data.columns:
            top_donors = cluster_data['donors_iso2'].value_counts().head(3)
            print(f"\nTop Donors:")
            for donor, count in top_donors.items():
                print(f"  - {donor}: {count} projects")
        
        # Top sectors
        if 'ad_sector_names' in cluster_data.columns:
            top_sectors = cluster_data['ad_sector_names'].value_counts().head(3)
            print(f"\nTop Sectors:")
            for sector, count in top_sectors.items():
                sector_name = str(sector)[:50] + "..." if len(str(sector)) > 50 else str(sector)
                print(f"  - {sector_name}: {count} projects")
        
        # Status distribution
        if 'status' in cluster_data.columns:
            status_dist = cluster_data['status'].value_counts()
            print(f"\nStatus Distribution:")
            for status, count in status_dist.items():
                print(f"  - {status}: {count} ({count/len(cluster_data)*100:.1f}%)")
    
    return cluster_descriptions


def scale_features(X: pd.DataFrame) -> tuple:
    """
    Scale features using StandardScaler.
    
    Args:
        X: Feature matrix
        
    Returns:
        Tuple of (scaled features, scaler object)
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler

