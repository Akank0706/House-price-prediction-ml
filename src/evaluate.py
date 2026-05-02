"""
Evaluation metrics and comparisons module.
"""
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error
from typing import Dict, Any

from src.features import add_features

def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
    """
    Evaluates a model and returns performance metrics and predictions.
    
    Args:
        model: Fitted pipeline model.
        X_test (pd.DataFrame): Test features.
        y_test (pd.Series): Test target (actual SalePrice).
        
    Returns:
        Dict[str, Any]: Dictionary containing rmse, mae, r2, mape, residuals, y_pred.
    """
    X_test_eng = add_features(X_test)
    y_pred_log = model.predict(X_test_eng)
    y_pred = np.expm1(y_pred_log)
    
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    mape = mean_absolute_percentage_error(y_test, y_pred)
    residuals = y_test - y_pred
    
    return {
        'rmse': float(rmse),
        'mae': float(mae),
        'r2': float(r2),
        'mape': float(mape),
        'residuals': residuals,
        'y_pred': y_pred
    }

def compare_all_models(models_dict: Dict[str, Any], X_test: pd.DataFrame, y_test: pd.Series) -> pd.DataFrame:
    """
    Compares multiple models on the test set.
    
    Args:
        models_dict (Dict[str, Any]): Dictionary mapping model names to fitted pipelines.
        X_test (pd.DataFrame): Test features.
        y_test (pd.Series): Test target.
        
    Returns:
        pd.DataFrame: DataFrame containing comparison metrics.
    """
    results = []
    for name, model in models_dict.items():
        metrics = evaluate_model(model, X_test, y_test)
        results.append({
            'Model': name,
            'RMSE': metrics['rmse'],
            'MAE': metrics['mae'],
            'R2': metrics['r2'],
            'MAPE': metrics['mape']
        })
    return pd.DataFrame(results)
