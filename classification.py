"""
Classification Module
Handles training and evaluation of classification models
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def prepare_classification_data(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2) -> tuple:
    """
    Prepare data for classification.
    
    Args:
        X: Feature matrix
        y: Target variable
        test_size: Proportion of data for testing
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test, scaler)
    """
    # Handle any remaining issues
    X_clean = X.replace([np.inf, -np.inf], np.nan)
    X_clean = X_clean.fillna(X_clean.median())
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_clean, y, test_size=test_size, random_state=42, stratify=y
    )
    
    print(f"\nTraining set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, scaler


def train_logistic_regression(X_train_scaled: np.ndarray, y_train: pd.Series) -> tuple:
    """
    Train Logistic Regression model.
    
    Args:
        X_train_scaled: Scaled training features
        y_train: Training labels
        
    Returns:
        Tuple of (trained model, predictions)
    """
    print("\n[1/2] Training Logistic Regression...")
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_scaled, y_train)
    return model


def train_random_forest(X_train: pd.DataFrame, y_train: pd.Series) -> RandomForestClassifier:
    """
    Train Random Forest model.
    
    Args:
        X_train: Training features (unscaled - RF doesn't require scaling)
        y_train: Training labels
        
    Returns:
        Trained model
    """
    print("\n[2/2] Training Random Forest...")
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test: np.ndarray, y_test: pd.Series, model_name: str) -> dict:
    """
    Evaluate a classification model.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: True labels
        model_name: Name of the model
        
    Returns:
        Dictionary of evaluation metrics
    """
    y_pred = model.predict(X_test)
    
    metrics = {
        'Model': model_name,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred, average='weighted'),
        'Recall': recall_score(y_test, y_pred, average='weighted'),
        'F1 Score': f1_score(y_test, y_pred, average='weighted')
    }
    
    print(f"✓ {model_name} - Accuracy: {metrics['Accuracy']:.4f}")
    
    return metrics, y_pred


def train_and_evaluate_models(X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled) -> tuple:
    """
    Train and evaluate all models.
    
    Args:
        Training and test data (both scaled and unscaled)
        
    Returns:
        Tuple of (results DataFrame, models dict, predictions dict)
    """
    print("\n" + "="*80)
    print("MODEL TRAINING AND EVALUATION")
    print("="*80)
    
    results = []
    models = {}
    predictions = {}
    
    # Logistic Regression
    lr_model = train_logistic_regression(X_train_scaled, y_train)
    lr_metrics, lr_pred = evaluate_model(lr_model, X_test_scaled, y_test, "Logistic Regression")
    results.append(lr_metrics)
    models['logistic_regression'] = lr_model
    predictions['logistic_regression'] = lr_pred
    
    # Random Forest
    rf_model = train_random_forest(X_train, y_train)
    rf_metrics, rf_pred = evaluate_model(rf_model, X_test, y_test, "Random Forest")
    results.append(rf_metrics)
    models['random_forest'] = rf_model
    predictions['random_forest'] = rf_pred
    
    results_df = pd.DataFrame(results)
    
    print("\n" + "="*80)
    print("MODEL PERFORMANCE SUMMARY")
    print("="*80)
    print("\n", results_df.to_string(index=False))
    
    return results_df, models, predictions


def get_feature_importance(model: RandomForestClassifier, feature_names: list) -> pd.DataFrame:
    """
    Get feature importance from Random Forest model.
    
    Args:
        model: Trained Random Forest model
        feature_names: List of feature names
        
    Returns:
        DataFrame with feature importance
    """
    feature_importance = pd.DataFrame({
        'Feature': feature_names,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    return feature_importance

