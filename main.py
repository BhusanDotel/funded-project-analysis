"""
IATI Development Projects - Clustering & Classification Analysis
Main Entry Point

This script orchestrates the complete ML pipeline:
1. Data Loading
2. Preprocessing & Feature Engineering
3. K-Means Clustering with Elbow Method
4. Classification (Logistic Regression, Random Forest)
5. Visualization & Metrics
6. Results Export
"""

import os
import warnings
warnings.filterwarnings('ignore')

# Create assets folder if it doesn't exist
ASSETS_DIR = 'assets'
os.makedirs(ASSETS_DIR, exist_ok=True)

# Import custom modules
from data_loader import load_csv_local, display_data_overview
from preprocessing import (
    preprocess_data, 
    get_clustering_features, 
    prepare_feature_matrix,
    encode_categorical_features
)
from clustering import (
    find_optimal_k, 
    perform_kmeans_clustering, 
    analyze_clusters,
    scale_features
)
from classification import (
    prepare_classification_data,
    train_and_evaluate_models,
    get_feature_importance
)
from visualization import (
    setup_plot_style,
    plot_missing_values_heatmap,
    plot_status_distribution,
    plot_top_donors_sectors,
    plot_numerical_distributions,
    plot_elbow_curve,
    plot_cluster_visualization,
    plot_confusion_matrices,
    plot_feature_importance
)
from metrics import compute_all_advanced_metrics
from utils import generate_summary_report, save_summary, export_results


def main(data_path: str = 'funded_project.csv'):
    """
    Main function to run the complete analysis pipeline.
    
    Args:
        data_path: Path to the CSV data file
    """
    # Setup
    setup_plot_style()
    
    # =========================================================================
    # STEP 1: LOAD DATA
    # =========================================================================
    print("\n" + "="*80)
    print("LOADING DATA")
    print("="*80)
    
    df = load_csv_local(data_path)
    display_data_overview(df)
    
    # =========================================================================
    # STEP 2: EXPLORATORY DATA ANALYSIS
    # =========================================================================
    print("\n" + "="*80)
    print("EXPLORATORY DATA ANALYSIS")
    print("="*80)
    
    # Visualize missing data
    plot_missing_values_heatmap(df)
    
    # Distribution of project status
    if 'status' in df.columns:
        plot_status_distribution(df)
    
    # Top donors and sectors
    if 'donors_iso2' in df.columns and 'ad_sector_names' in df.columns:
        plot_top_donors_sectors(df)
    
    # Numerical distributions
    num_cols = ['total_commitments', 'total_disbursements']
    num_cols = [c for c in num_cols if c in df.columns]
    if num_cols:
        plot_numerical_distributions(df, num_cols)
    
    # =========================================================================
    # STEP 3: DATA PREPROCESSING
    # =========================================================================
    df_processed = preprocess_data(df)
    
    # =========================================================================
    # STEP 4: PREPARE FEATURES FOR CLUSTERING
    # =========================================================================
    print("\n" + "="*80)
    print("PREPARING FEATURES FOR CLUSTERING")
    print("="*80)
    
    clustering_features = get_clustering_features(df_processed)
    print(f"\nFeatures selected for clustering: {clustering_features}")
    
    X_cluster = prepare_feature_matrix(df_processed, clustering_features)
    print(f"\nClustering feature matrix shape: {X_cluster.shape}")
    
    # Scale features
    X_cluster_scaled, scaler = scale_features(X_cluster)
    
    # =========================================================================
    # STEP 5: DETERMINE OPTIMAL K USING ELBOW METHOD
    # =========================================================================
    k_range = range(2, 11)
    inertias, elbow_k = find_optimal_k(X_cluster_scaled, k_range)
    
    # Plot elbow curve
    plot_elbow_curve(k_range, inertias, f'{ASSETS_DIR}/elbow_method.png')
    
    # =========================================================================
    # STEP 6: PERFORM K-MEANS CLUSTERING
    # =========================================================================
    optimal_k = elbow_k
    cluster_labels = perform_kmeans_clustering(X_cluster_scaled, optimal_k)
    df_processed['cluster'] = cluster_labels
    
    print(f"\nCluster distribution:")
    print(df_processed['cluster'].value_counts().sort_index())
    
    # =========================================================================
    # STEP 7: ANALYZE AND DESCRIBE CLUSTERS
    # =========================================================================
    cluster_descriptions = analyze_clusters(df_processed, optimal_k)
    
    # =========================================================================
    # STEP 8: VISUALIZE CLUSTERS
    # =========================================================================
    plot_cluster_visualization(df_processed, f'{ASSETS_DIR}/cluster_visualization.png')
    
    # =========================================================================
    # STEP 9: PREPARE DATA FOR CLASSIFICATION
    # =========================================================================
    print("\n" + "="*80)
    print("PREPARING DATA FOR CLASSIFICATION")
    print("="*80)
    
    # Use clusters as target variable
    y = df_processed['cluster']
    
    # Prepare feature matrix for classification
    classification_features = clustering_features.copy()
    
    # Encode categorical variables
    df_processed, classification_features, le_dict = encode_categorical_features(
        df_processed, classification_features
    )
    
    X = prepare_feature_matrix(df_processed, classification_features)
    
    print(f"\nFeatures for classification: {classification_features}")
    print(f"Feature matrix shape: {X.shape}")
    print(f"Target variable shape: {y.shape}")
    print(f"Target distribution:\n{y.value_counts().sort_index()}")
    
    # Prepare train/test split
    (X_train, X_test, y_train, y_test, 
     X_train_scaled, X_test_scaled, scaler_clf) = prepare_classification_data(X, y)
    
    # =========================================================================
    # STEP 10: TRAIN AND EVALUATE MODELS
    # =========================================================================
    results_df, models, predictions = train_and_evaluate_models(
        X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled
    )
    
    # =========================================================================
    # STEP 11: CONFUSION MATRICES
    # =========================================================================
    plot_confusion_matrices(y_test, predictions, optimal_k, f'{ASSETS_DIR}/confusion_matrices.png')
    
    # =========================================================================
    # STEP 12: FEATURE IMPORTANCE
    # =========================================================================
    feature_importance = get_feature_importance(
        models['random_forest'], classification_features
    )
    plot_feature_importance(feature_importance, f'{ASSETS_DIR}/feature_importance.png')
    
    # =========================================================================
    # STEP 13: ADVANCED METRICS
    # =========================================================================
    advanced_metrics = compute_all_advanced_metrics(
        models, y_test, predictions,
        X_train, X_train_scaled, y_train,
        X_test, X_test_scaled
    )
    
    # =========================================================================
    # STEP 14: GENERATE FINAL SUMMARY
    # =========================================================================
    print("\n" + "="*80)
    print("FINAL SUMMARY REPORT")
    print("="*80)
    
    paths = {
        'elbow': f'{ASSETS_DIR}/elbow_method.png',
        'confusion': f'{ASSETS_DIR}/confusion_matrices.png',
        'feature_importance': f'{ASSETS_DIR}/feature_importance.png',
        'cluster_viz': f'{ASSETS_DIR}/cluster_visualization.png'
    }
    
    summary = generate_summary_report(optimal_k, cluster_descriptions, results_df, paths)
    print(summary)
    save_summary(summary, f'{ASSETS_DIR}/analysis_summary.txt')
    
    # =========================================================================
    # STEP 15: EXPORT RESULTS
    # =========================================================================
    export_results(
        df_processed, clustering_features,
        results_df, feature_importance, advanced_metrics,
        output_dir=ASSETS_DIR
    )
    
    return df_processed, results_df, models, cluster_descriptions


if __name__ == "__main__":
    # Run the analysis
    df_result, results, models, clusters = main('funded_project.csv')
