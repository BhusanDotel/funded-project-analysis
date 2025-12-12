"""
Utility Module
Handles file exports and summary generation
"""

import os
import pandas as pd


def generate_summary_report(optimal_k: int, cluster_descriptions: dict,
                           results_df: pd.DataFrame, paths: dict) -> str:
    """
    Generate final summary report.
    
    Args:
        optimal_k: Number of clusters used
        cluster_descriptions: Dictionary of cluster descriptions
        results_df: DataFrame with model results
        paths: Dictionary of file paths
        
    Returns:
        Summary string
    """
    lr_metrics = results_df[results_df['Model'] == 'Logistic Regression'].iloc[0]
    rf_metrics = results_df[results_df['Model'] == 'Random Forest'].iloc[0]
    
    summary = f"""
IATI PROJECT ANALYSIS - SUMMARY REPORT
{'='*80}

CLUSTERING ANALYSIS:
  • K-Means Clustering Used: YES
  • Optimal K: {optimal_k}
  • Elbow Figure Path: {paths.get('elbow', 'elbow_method.png')}

CLUSTER DESCRIPTIONS:
"""
    
    for cluster_id, desc in cluster_descriptions.items():
        summary += f"  {cluster_id + 1}. Cluster {cluster_id}: {desc}\n"
    
    summary += f"""
MODEL PERFORMANCE:

  | Model                | Accuracy | Precision | Recall | F1 Score |
  |----------------------|----------|-----------|--------|----------|
  | Logistic Regression  | {lr_metrics['Accuracy']:.4f}   | {lr_metrics['Precision']:.4f}    | {lr_metrics['Recall']:.4f} | {lr_metrics['F1 Score']:.4f}   |
  | Random Forest        | {rf_metrics['Accuracy']:.4f}   | {rf_metrics['Precision']:.4f}    | {rf_metrics['Recall']:.4f} | {rf_metrics['F1 Score']:.4f}   |

VISUALIZATION PATHS:
  • Confusion Matrix Image: {paths.get('confusion', 'confusion_matrices.png')}
  • Feature Importance Image: {paths.get('feature_importance', 'feature_importance.png')}
  • Cluster Visualization: {paths.get('cluster_viz', 'cluster_visualization.png')}

{'='*80}
"""
    
    return summary


def save_summary(summary: str, filepath: str = 'analysis_summary.txt') -> None:
    """
    Save summary to text file.
    
    Args:
        summary: Summary string
        filepath: Path to save file
    """
    with open(filepath, 'w') as f:
        f.write(summary)
    print(f"\n✓ Full summary saved as: {filepath}")


def export_results(df_processed: pd.DataFrame, clustering_features: list,
                   results_df: pd.DataFrame, feature_importance: pd.DataFrame,
                   advanced_metrics: pd.DataFrame = None,
                   output_dir: str = 'assets') -> None:
    """
    Export all results to CSV files.
    
    Args:
        df_processed: Processed DataFrame with clusters
        clustering_features: List of clustering features
        results_df: Model performance DataFrame
        feature_importance: Feature importance DataFrame
        advanced_metrics: Advanced metrics DataFrame (optional)
        output_dir: Directory to save output files (default: 'assets')
    """
    print("\n" + "="*80)
    print("EXPORTING RESULTS")
    print("="*80)
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Save clustered data
    columns_to_save = ['project_title', 'cluster'] + clustering_features
    columns_to_save = [c for c in columns_to_save if c in df_processed.columns]
    clustered_path = os.path.join(output_dir, 'clustered_projects.csv')
    df_processed[columns_to_save].to_csv(clustered_path, index=False)
    print(f"✓ Clustered data saved as: {clustered_path}")
    
    # Save model performance
    performance_path = os.path.join(output_dir, 'model_performance.csv')
    results_df.to_csv(performance_path, index=False)
    print(f"✓ Model performance saved as: {performance_path}")
    
    # Save feature importance
    importance_path = os.path.join(output_dir, 'feature_importance.csv')
    feature_importance.to_csv(importance_path, index=False)
    print(f"✓ Feature importance saved as: {importance_path}")
    
    # Save advanced metrics if provided
    if advanced_metrics is not None:
        metrics_path = os.path.join(output_dir, 'advanced_metrics_table.csv')
        advanced_metrics.to_csv(metrics_path, index=False)
        print(f"✓ Advanced metrics saved as: {metrics_path}")
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE! 🎉")
    print("="*80)
    print(f"\nAll results have been saved to '{output_dir}/' folder.")

