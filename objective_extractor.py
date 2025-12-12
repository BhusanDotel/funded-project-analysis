"""
Objective Extractor Module
==========================

This module addresses the two main research objectives:

OBJECTIVE 1: Cluster projects, donor agencies, and sectors based on 
             funding patterns, contributions, duration, and disbursement efficiency.

OBJECTIVE 2: Predict key project outcomes:
             - Funding level (High/Medium/Low)
             - Project status (Completed/Ongoing/Cancelled)
             - Disbursement efficiency (High/Low)
"""

import os
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
import matplotlib.pyplot as plt
import seaborn as sns

# Output directory
ASSETS_DIR = 'assets'
os.makedirs(ASSETS_DIR, exist_ok=True)


def load_and_preprocess_data(filepath: str = 'funded_project.csv') -> pd.DataFrame:
    """Load and preprocess the dataset."""
    df = pd.read_csv(filepath)
    
    # Convert financial columns to numeric
    df['total_commitments'] = pd.to_numeric(df['total_commitments'], errors='coerce')
    df['total_disbursements'] = pd.to_numeric(df['total_disbursements'], errors='coerce')
    df['transactions_start_year'] = pd.to_numeric(df['transactions_start_year'], errors='coerce')
    df['transactions_end_year'] = pd.to_numeric(df['transactions_end_year'], errors='coerce')
    
    # Drop rows with missing critical values
    df_clean = df.dropna(subset=['total_commitments', 'total_disbursements'])
    
    # Feature engineering
    df_clean = df_clean.copy()
    df_clean['project_duration'] = (df_clean['transactions_end_year'] - 
                                     df_clean['transactions_start_year']).clip(lower=0).fillna(0)
    df_clean['disbursement_rate'] = df_clean['total_disbursements'] / (df_clean['total_commitments'] + 1)
    df_clean['disbursement_rate'] = df_clean['disbursement_rate'].clip(upper=2)  # Cap at 200%
    
    # Fill missing categorical values
    df_clean['donors_iso2'] = df_clean['donors_iso2'].fillna('UNKNOWN')
    df_clean['ad_sector_names'] = df_clean['ad_sector_names'].fillna('UNKNOWN')
    df_clean['status'] = df_clean['status'].fillna('UNKNOWN')
    
    return df_clean


# =============================================================================
# OBJECTIVE 1: CLUSTERING ANALYSIS
# =============================================================================

def cluster_projects(df: pd.DataFrame, n_clusters: int = 4) -> tuple:
    """
    Cluster projects based on funding patterns, duration, and disbursement efficiency.
    """
    features = ['total_commitments', 'total_disbursements', 'project_duration', 'disbursement_rate']
    
    X = df[features].copy()
    X = X.replace([np.inf, -np.inf], np.nan).fillna(X.median())
    
    # Log transform financial features
    X['commitment_log'] = np.log1p(X['total_commitments'])
    X['disbursement_log'] = np.log1p(X['total_disbursements'])
    
    feature_cols = ['commitment_log', 'disbursement_log', 'project_duration', 'disbursement_rate']
    X_cluster = X[feature_cols]
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_cluster)
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)
    
    return clusters, kmeans


def cluster_donors(df: pd.DataFrame, n_clusters: int = 5) -> pd.DataFrame:
    """
    Cluster donor agencies based on their funding patterns and contributions.
    """
    # Aggregate by donor
    donor_stats = df.groupby('donors_iso2').agg({
        'total_commitments': ['sum', 'mean', 'count'],
        'total_disbursements': ['sum', 'mean'],
        'disbursement_rate': 'mean',
        'project_duration': 'mean'
    }).reset_index()
    
    donor_stats.columns = ['donor', 'total_commitment', 'avg_commitment', 'project_count',
                           'total_disbursement', 'avg_disbursement', 'avg_disb_rate', 'avg_duration']
    
    # Filter donors with at least 2 projects
    donor_stats = donor_stats[donor_stats['project_count'] >= 2]
    
    if len(donor_stats) < n_clusters:
        n_clusters = max(2, len(donor_stats) // 2)
    
    features = ['total_commitment', 'avg_commitment', 'project_count', 
                'total_disbursement', 'avg_disb_rate', 'avg_duration']
    
    X = donor_stats[features].copy()
    X = X.replace([np.inf, -np.inf], np.nan).fillna(X.median())
    
    # Log transform
    X['log_total_commit'] = np.log1p(X['total_commitment'])
    X['log_avg_commit'] = np.log1p(X['avg_commitment'])
    
    feature_cols = ['log_total_commit', 'log_avg_commit', 'project_count', 'avg_disb_rate', 'avg_duration']
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X[feature_cols])
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    donor_stats['cluster'] = kmeans.fit_predict(X_scaled)
    
    return donor_stats


def cluster_sectors(df: pd.DataFrame, n_clusters: int = 4) -> pd.DataFrame:
    """
    Cluster sectors based on funding patterns.
    """
    # Aggregate by sector
    sector_stats = df.groupby('ad_sector_names').agg({
        'total_commitments': ['sum', 'mean', 'count'],
        'total_disbursements': ['sum', 'mean'],
        'disbursement_rate': 'mean',
        'project_duration': 'mean'
    }).reset_index()
    
    sector_stats.columns = ['sector', 'total_commitment', 'avg_commitment', 'project_count',
                            'total_disbursement', 'avg_disbursement', 'avg_disb_rate', 'avg_duration']
    
    # Filter sectors with at least 3 projects
    sector_stats = sector_stats[sector_stats['project_count'] >= 3]
    
    if len(sector_stats) < n_clusters:
        n_clusters = max(2, len(sector_stats) // 2)
    
    features = ['total_commitment', 'avg_commitment', 'project_count', 'avg_disb_rate', 'avg_duration']
    
    X = sector_stats[features].copy()
    X = X.replace([np.inf, -np.inf], np.nan).fillna(X.median())
    X['log_total_commit'] = np.log1p(X['total_commitment'])
    
    feature_cols = ['log_total_commit', 'project_count', 'avg_disb_rate', 'avg_duration']
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X[feature_cols])
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    sector_stats['cluster'] = kmeans.fit_predict(X_scaled)
    
    return sector_stats


def print_objective1_results(df: pd.DataFrame):
    """
    Print comprehensive results for Objective 1: Clustering Analysis.
    """
    print("\n" + "="*90)
    print("█" * 90)
    print("  OBJECTIVE 1: CLUSTERING ANALYSIS")
    print("  Cluster projects, donor agencies, and sectors based on funding patterns,")
    print("  contributions, duration, and disbursement efficiency.")
    print("█" * 90)
    print("="*90)
    
    # ----- PROJECT CLUSTERING -----
    print("\n" + "-"*90)
    print("  1.1 PROJECT CLUSTERING")
    print("-"*90)
    
    project_clusters, kmeans_projects = cluster_projects(df, n_clusters=4)
    df_clustered = df.copy()
    df_clustered['project_cluster'] = project_clusters
    
    print(f"\n  ✓ Projects clustered into {len(np.unique(project_clusters))} groups")
    print(f"\n  Cluster Distribution:")
    cluster_counts = pd.Series(project_clusters).value_counts().sort_index()
    for cluster_id, count in cluster_counts.items():
        print(f"    • Cluster {cluster_id}: {count} projects ({count/len(project_clusters)*100:.1f}%)")
    
    print("\n  Cluster Characteristics:")
    for cluster_id in sorted(df_clustered['project_cluster'].unique()):
        cluster_data = df_clustered[df_clustered['project_cluster'] == cluster_id]
        avg_commit = cluster_data['total_commitments'].mean()
        avg_disb = cluster_data['total_disbursements'].mean()
        avg_rate = cluster_data['disbursement_rate'].mean()
        avg_duration = cluster_data['project_duration'].mean()
        
        # Determine cluster type
        if avg_commit > df_clustered['total_commitments'].median():
            size = "High-Value"
        else:
            size = "Low-Value"
        
        if avg_rate > 0.8:
            efficiency = "High Efficiency"
        elif avg_rate > 0.5:
            efficiency = "Medium Efficiency"
        else:
            efficiency = "Low Efficiency"
        
        print(f"\n    CLUSTER {cluster_id}: {size} / {efficiency}")
        print(f"      • Avg Commitment:   ${avg_commit:,.0f}")
        print(f"      • Avg Disbursement: ${avg_disb:,.0f}")
        print(f"      • Avg Disb. Rate:   {avg_rate:.1%}")
        print(f"      • Avg Duration:     {avg_duration:.1f} years")
    
    # ----- DONOR CLUSTERING -----
    print("\n" + "-"*90)
    print("  1.2 DONOR AGENCY CLUSTERING")
    print("-"*90)
    
    donor_clusters = cluster_donors(df, n_clusters=5)
    
    print(f"\n  ✓ {len(donor_clusters)} donor agencies clustered into {donor_clusters['cluster'].nunique()} groups")
    
    print("\n  Donor Cluster Summary:")
    for cluster_id in sorted(donor_clusters['cluster'].unique()):
        cluster_data = donor_clusters[donor_clusters['cluster'] == cluster_id]
        print(f"\n    CLUSTER {cluster_id}: ({len(cluster_data)} donors)")
        print(f"      • Total Funding:     ${cluster_data['total_commitment'].sum():,.0f}")
        print(f"      • Avg Projects/Donor: {cluster_data['project_count'].mean():.1f}")
        print(f"      • Avg Disb. Rate:     {cluster_data['avg_disb_rate'].mean():.1%}")
        
        top_donors = cluster_data.nlargest(3, 'total_commitment')['donor'].tolist()
        print(f"      • Top Donors:        {', '.join(top_donors[:3])}")
    
    # ----- SECTOR CLUSTERING -----
    print("\n" + "-"*90)
    print("  1.3 SECTOR CLUSTERING")
    print("-"*90)
    
    sector_clusters = cluster_sectors(df, n_clusters=4)
    
    print(f"\n  ✓ {len(sector_clusters)} sectors clustered into {sector_clusters['cluster'].nunique()} groups")
    
    print("\n  Sector Cluster Summary:")
    for cluster_id in sorted(sector_clusters['cluster'].unique()):
        cluster_data = sector_clusters[sector_clusters['cluster'] == cluster_id]
        print(f"\n    CLUSTER {cluster_id}: ({len(cluster_data)} sectors)")
        print(f"      • Total Funding:     ${cluster_data['total_commitment'].sum():,.0f}")
        print(f"      • Total Projects:    {cluster_data['project_count'].sum():.0f}")
        print(f"      • Avg Disb. Rate:    {cluster_data['avg_disb_rate'].mean():.1%}")
        
        top_sectors = cluster_data.nlargest(3, 'total_commitment')['sector'].tolist()
        for sector in top_sectors[:3]:
            sector_short = sector[:50] + "..." if len(sector) > 50 else sector
            print(f"      • {sector_short}")
    
    return df_clustered, donor_clusters, sector_clusters


# =============================================================================
# OBJECTIVE 2: PREDICTION ANALYSIS
# =============================================================================

def create_target_variables(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create target variables for prediction.
    """
    df_pred = df.copy()
    
    # 1. Funding Level (High/Medium/Low)
    commitment_33 = df_pred['total_commitments'].quantile(0.33)
    commitment_66 = df_pred['total_commitments'].quantile(0.66)
    
    def classify_funding(x):
        if x <= commitment_33:
            return 'Low'
        elif x <= commitment_66:
            return 'Medium'
        else:
            return 'High'
    
    df_pred['funding_level'] = df_pred['total_commitments'].apply(classify_funding)
    
    # 2. Project Status (filter to main statuses)
    valid_statuses = ['Completion', 'Implementation', 'Pipeline/identification', 'Suspended']
    df_pred['status_clean'] = df_pred['status'].apply(
        lambda x: x if x in valid_statuses else 'Other'
    )
    
    # 3. Disbursement Efficiency (High/Low)
    disb_median = df_pred['disbursement_rate'].median()
    df_pred['disbursement_efficiency'] = df_pred['disbursement_rate'].apply(
        lambda x: 'High' if x >= disb_median else 'Low'
    )
    
    return df_pred


def prepare_features_for_prediction(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare features for prediction models."""
    features = df[['total_commitments', 'total_disbursements', 
                   'project_duration', 'disbursement_rate']].copy()
    
    # Log transforms
    features['commitment_log'] = np.log1p(features['total_commitments'])
    features['disbursement_log'] = np.log1p(features['total_disbursements'])
    
    # Count features
    features['num_donors'] = df['donors_iso2'].apply(lambda x: len(str(x).split(';')))
    features['num_sectors'] = df['ad_sector_names'].apply(lambda x: len(str(x).split(';')))
    
    # Clean up
    features = features.replace([np.inf, -np.inf], np.nan)
    features = features.fillna(features.median())
    
    return features


def train_prediction_model(X: pd.DataFrame, y: pd.Series, model_name: str) -> dict:
    """Train and evaluate a prediction model."""
    # Encode target
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train_scaled, y_train)
    y_pred = rf.predict(X_test_scaled)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    # Class distribution
    class_names = le.classes_
    
    return {
        'model_name': model_name,
        'accuracy': accuracy,
        'f1_score': f1,
        'classes': class_names,
        'y_test': y_test,
        'y_pred': y_pred,
        'label_encoder': le,
        'model': rf,
        'feature_importance': dict(zip(X.columns, rf.feature_importances_))
    }


def print_objective2_results(df: pd.DataFrame):
    """
    Print comprehensive results for Objective 2: Prediction Analysis.
    """
    print("\n\n" + "="*90)
    print("█" * 90)
    print("  OBJECTIVE 2: PREDICTION ANALYSIS")
    print("  Predict key project outcomes:")
    print("    • Funding Level (High/Medium/Low)")
    print("    • Project Status (Completed/Ongoing/Cancelled)")
    print("    • Disbursement Efficiency (High/Low)")
    print("█" * 90)
    print("="*90)
    
    # Create target variables
    df_pred = create_target_variables(df)
    X = prepare_features_for_prediction(df_pred)
    
    results = {}
    
    # ----- FUNDING LEVEL PREDICTION -----
    print("\n" + "-"*90)
    print("  2.1 FUNDING LEVEL PREDICTION (High/Medium/Low)")
    print("-"*90)
    
    funding_result = train_prediction_model(X, df_pred['funding_level'], 'Funding Level')
    results['funding'] = funding_result
    
    print(f"\n  ✓ Model trained to predict funding levels")
    print(f"\n  Target Distribution:")
    funding_dist = df_pred['funding_level'].value_counts()
    for level, count in funding_dist.items():
        print(f"    • {level}: {count} projects ({count/len(df_pred)*100:.1f}%)")
    
    print(f"\n  Model Performance:")
    print(f"    • Accuracy:  {funding_result['accuracy']:.2%}")
    print(f"    • F1 Score:  {funding_result['f1_score']:.2%}")
    
    print(f"\n  Top Predictive Features:")
    sorted_features = sorted(funding_result['feature_importance'].items(), 
                            key=lambda x: x[1], reverse=True)[:5]
    for feat, imp in sorted_features:
        print(f"    • {feat}: {imp:.3f}")
    
    # ----- PROJECT STATUS PREDICTION -----
    print("\n" + "-"*90)
    print("  2.2 PROJECT STATUS PREDICTION")
    print("-"*90)
    
    # Filter for valid statuses
    valid_mask = df_pred['status_clean'].isin(['Completion', 'Implementation', 'Pipeline/identification'])
    df_status = df_pred[valid_mask].copy()
    X_status = X[valid_mask].copy()
    
    status_result = train_prediction_model(X_status, df_status['status_clean'], 'Project Status')
    results['status'] = status_result
    
    print(f"\n  ✓ Model trained to predict project status")
    print(f"\n  Target Distribution:")
    status_dist = df_status['status_clean'].value_counts()
    for status, count in status_dist.items():
        print(f"    • {status}: {count} projects ({count/len(df_status)*100:.1f}%)")
    
    print(f"\n  Model Performance:")
    print(f"    • Accuracy:  {status_result['accuracy']:.2%}")
    print(f"    • F1 Score:  {status_result['f1_score']:.2%}")
    
    print(f"\n  Top Predictive Features:")
    sorted_features = sorted(status_result['feature_importance'].items(), 
                            key=lambda x: x[1], reverse=True)[:5]
    for feat, imp in sorted_features:
        print(f"    • {feat}: {imp:.3f}")
    
    # ----- DISBURSEMENT EFFICIENCY PREDICTION -----
    print("\n" + "-"*90)
    print("  2.3 DISBURSEMENT EFFICIENCY PREDICTION (High/Low)")
    print("-"*90)
    
    # Use features without disbursement_rate for this prediction
    X_disb = X.drop(columns=['disbursement_rate', 'disbursement_log'], errors='ignore')
    
    disb_result = train_prediction_model(X_disb, df_pred['disbursement_efficiency'], 
                                         'Disbursement Efficiency')
    results['disbursement'] = disb_result
    
    print(f"\n  ✓ Model trained to predict disbursement efficiency")
    print(f"\n  Target Distribution:")
    disb_dist = df_pred['disbursement_efficiency'].value_counts()
    for level, count in disb_dist.items():
        print(f"    • {level}: {count} projects ({count/len(df_pred)*100:.1f}%)")
    
    print(f"\n  Model Performance:")
    print(f"    • Accuracy:  {disb_result['accuracy']:.2%}")
    print(f"    • F1 Score:  {disb_result['f1_score']:.2%}")
    
    print(f"\n  Top Predictive Features:")
    sorted_features = sorted(disb_result['feature_importance'].items(), 
                            key=lambda x: x[1], reverse=True)[:5]
    for feat, imp in sorted_features:
        print(f"    • {feat}: {imp:.3f}")
    
    return results


# =============================================================================
# SUMMARY REPORT
# =============================================================================

def print_summary_table(objective1_results, objective2_results):
    """Print final summary table."""
    print("\n\n" + "="*90)
    print("█" * 90)
    print("  SUMMARY: RESEARCH OBJECTIVES RESULTS")
    print("█" * 90)
    print("="*90)
    
    df_clustered, donor_clusters, sector_clusters = objective1_results
    
    print("""
    ┌─────────────────────────────────────────────────────────────────────────────────┐
    │                        OBJECTIVE 1: CLUSTERING RESULTS                          │
    ├─────────────────────────────────────────────────────────────────────────────────┤
    │  Entity              │  Clusters  │  Items Clustered                            │
    ├─────────────────────────────────────────────────────────────────────────────────┤""")
    
    n_proj_clusters = df_clustered['project_cluster'].nunique()
    n_projects = len(df_clustered)
    n_donor_clusters = donor_clusters['cluster'].nunique()
    n_donors = len(donor_clusters)
    n_sector_clusters = sector_clusters['cluster'].nunique()
    n_sectors = len(sector_clusters)
    
    print(f"    │  Projects            │     {n_proj_clusters}      │  {n_projects} projects                               │")
    print(f"    │  Donor Agencies      │     {n_donor_clusters}      │  {n_donors} agencies                                │")
    print(f"    │  Sectors             │     {n_sector_clusters}      │  {n_sectors} sectors                                 │")
    print("    └─────────────────────────────────────────────────────────────────────────────────┘")
    
    print("""
    ┌─────────────────────────────────────────────────────────────────────────────────┐
    │                        OBJECTIVE 2: PREDICTION RESULTS                          │
    ├─────────────────────────────────────────────────────────────────────────────────┤
    │  Prediction Target        │  Accuracy  │  F1 Score  │  Classes                  │
    ├─────────────────────────────────────────────────────────────────────────────────┤""")
    
    for key, result in objective2_results.items():
        name = result['model_name']
        acc = result['accuracy']
        f1 = result['f1_score']
        classes = '/'.join(result['classes'][:3])
        print(f"    │  {name:<22} │   {acc:.2%}   │   {f1:.2%}   │  {classes:<24} │")
    
    print("    └─────────────────────────────────────────────────────────────────────────────────┘")
    
    print("\n  ✓ All research objectives have been addressed successfully!")
    print("="*90 + "\n")


def save_results_to_file(objective1_results, objective2_results):
    """Save results to a text file."""
    df_clustered, donor_clusters, sector_clusters = objective1_results
    
    filepath = os.path.join(ASSETS_DIR, 'objective_results.txt')
    
    with open(filepath, 'w') as f:
        f.write("RESEARCH OBJECTIVES - ANALYSIS RESULTS\n")
        f.write("="*80 + "\n\n")
        
        f.write("OBJECTIVE 1: CLUSTERING ANALYSIS\n")
        f.write("-"*40 + "\n")
        f.write(f"Projects Clustered: {len(df_clustered)} into {df_clustered['project_cluster'].nunique()} clusters\n")
        f.write(f"Donors Clustered: {len(donor_clusters)} into {donor_clusters['cluster'].nunique()} clusters\n")
        f.write(f"Sectors Clustered: {len(sector_clusters)} into {sector_clusters['cluster'].nunique()} clusters\n\n")
        
        f.write("OBJECTIVE 2: PREDICTION ANALYSIS\n")
        f.write("-"*40 + "\n")
        for key, result in objective2_results.items():
            f.write(f"\n{result['model_name']}:\n")
            f.write(f"  Accuracy: {result['accuracy']:.2%}\n")
            f.write(f"  F1 Score: {result['f1_score']:.2%}\n")
            f.write(f"  Classes: {', '.join(result['classes'])}\n")
    
    print(f"\n  ✓ Results saved to: {filepath}")


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def run_objective_analysis(data_path: str = 'funded_project.csv'):
    """
    Run complete objective analysis.
    """
    print("\n" + "█"*90)
    print("  IATI DEVELOPMENT PROJECTS - RESEARCH OBJECTIVES ANALYSIS")
    print("█"*90)
    
    # Load data
    print("\n  Loading and preprocessing data...")
    df = load_and_preprocess_data(data_path)
    print(f"  ✓ Loaded {len(df)} projects for analysis")
    
    # Objective 1: Clustering
    objective1_results = print_objective1_results(df)
    
    # Objective 2: Prediction
    objective2_results = print_objective2_results(df)
    
    # Summary
    print_summary_table(objective1_results, objective2_results)
    
    # Save results
    save_results_to_file(objective1_results, objective2_results)
    
    return objective1_results, objective2_results


if __name__ == "__main__":
    run_objective_analysis('funded_project.csv')

