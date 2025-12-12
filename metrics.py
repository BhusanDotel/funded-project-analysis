"""
Metrics Module
Handles advanced metrics computation for model evaluation
"""

import numpy as np
import pandas as pd
import time
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, matthews_corrcoef, roc_auc_score
)
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


def compute_advanced_metrics(model_name: str, y_true, y_pred, 
                            prob_values=None, cv_model=None, 
                            X=None, y=None) -> dict:
    """
    Compute comprehensive metrics for a classification model.
    
    Args:
        model_name: Name of the model
        y_true: True labels
        y_pred: Predicted labels
        prob_values: Probability predictions (optional)
        cv_model: Model for cross-validation (optional)
        X: Features for cross-validation (optional)
        y: Labels for cross-validation (optional)
        
    Returns:
        Dictionary of metrics
    """
    cm = confusion_matrix(y_true, y_pred)
    
    # For multi-class we compute micro-averaged TP, TN, FP, FN
    TP = np.diag(cm).sum()
    FN = cm.sum(axis=1).sum() - TP
    FP = cm.sum(axis=0).sum() - TP
    TN = cm.sum().sum() - TP - FP - FN
    
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted')
    recall = recall_score(y_true, y_pred, average='weighted')
    specificity = TN / (TN + FP + 1e-9)
    f1 = f1_score(y_true, y_pred, average='weighted')
    g_measure = np.sqrt(recall * specificity)
    mcc = matthews_corrcoef(y_true, y_pred)
    
    # ROC AUC (only for models that output probability)
    auc = None
    if prob_values is not None:
        try:
            auc = roc_auc_score(y_true, prob_values, multi_class='ovr')
        except:
            auc = None
    
    # Cross-Validation Accuracy
    cv_acc = None
    cv_var = None
    if cv_model is not None and X is not None and y is not None:
        cv_scores = cross_val_score(cv_model, X, y, cv=10)
        cv_acc = cv_scores.mean()
        cv_var = cv_scores.std()
    
    return {
        "Model": model_name,
        "True Positive": TP,
        "True Negative": TN,
        "False Positive": FP,
        "False Negative": FN,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "Specificity": specificity,
        "F1 Score": f1,
        "G Measure": g_measure,
        "MCC": mcc,
        "AUC": auc,
        "CV Accuracy (10-Fold)": cv_acc,
        "Variation": cv_var
    }


def get_kmeans_metrics() -> dict:
    """
    Get placeholder metrics for K-Means (unsupervised).
    
    Returns:
        Dictionary with N/A values for classification metrics
    """
    return {
        "Model": "K-Means Clustering",
        "True Positive": "N/A",
        "True Negative": "N/A",
        "False Positive": "N/A",
        "False Negative": "N/A",
        "Accuracy": "N/A",
        "Precision": "N/A",
        "Recall": "N/A",
        "Specificity": "N/A",
        "F1 Score": "N/A",
        "G Measure": "N/A",
        "MCC": "N/A",
        "AUC": "N/A",
        "CV Accuracy (10-Fold)": "N/A",
        "Variation": "N/A"
    }


def compute_all_advanced_metrics(models: dict, y_test, predictions: dict,
                                 X_train, X_train_scaled, y_train,
                                 X_test, X_test_scaled) -> pd.DataFrame:
    """
    Compute advanced metrics for all models.
    
    Args:
        models: Dictionary of trained models
        y_test: Test labels
        predictions: Dictionary of predictions
        X_train, X_train_scaled: Training features
        y_train: Training labels
        X_test, X_test_scaled: Test features
        
    Returns:
        DataFrame with all metrics
    """
    metrics_list = []
    
    # K-Means metrics (placeholder)
    metrics_list.append(get_kmeans_metrics())
    
    # Logistic Regression metrics
    lr_model = models['logistic_regression']
    start = time.time()
    lr_prob = lr_model.predict_proba(X_test_scaled)
    lr_time = time.time() - start
    
    lr_metrics = compute_advanced_metrics(
        "Logistic Regression",
        y_test, predictions['logistic_regression'],
        prob_values=lr_prob,
        cv_model=LogisticRegression(max_iter=1000),
        X=X_train_scaled,
        y=y_train
    )
    lr_metrics["Time (sec)"] = lr_time
    metrics_list.append(lr_metrics)
    
    # Random Forest metrics
    rf_model = models['random_forest']
    start = time.time()
    rf_prob = rf_model.predict_proba(X_test)
    rf_time = time.time() - start
    
    rf_metrics = compute_advanced_metrics(
        "Random Forest",
        y_test, predictions['random_forest'],
        prob_values=rf_prob,
        cv_model=RandomForestClassifier(),
        X=X_train,
        y=y_train
    )
    rf_metrics["Time (sec)"] = rf_time
    metrics_list.append(rf_metrics)
    
    final_table = pd.DataFrame(metrics_list)
    
    print("\n\n" + "="*90)
    print("FINAL METRICS TABLE ")
    print("="*90)
    print(final_table.to_string(index=False))
    
    return final_table


def print_classification_report(y_true, y_pred, model_name: str) -> None:
    """
    Print detailed classification report.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        model_name: Name of the model
    """
    print(f"\n{model_name} - Classification Report:")
    print(classification_report(y_true, y_pred))

