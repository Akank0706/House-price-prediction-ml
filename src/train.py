"""
Model training module for House Price Prediction.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import logging
from typing import Dict, Any

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import root_mean_squared_error

from src.features import add_features
from src.pipeline import create_preprocessor

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def train_models(X: pd.DataFrame, y: pd.Series) -> Dict[str, Pipeline]:
    """
    Trains multiple regression models using 5-fold cross validation.
    
    Args:
        X (pd.DataFrame): Training features.
        y (pd.Series): Training target (raw SalePrice).
        
    Returns:
        Dict[str, Pipeline]: Dictionary mapping model names to fitted pipelines.
    """
    logger.info("Applying feature engineering...")
    X_engineered = add_features(X)
    
    # Target transformation
    y_log = np.log1p(y)
    
    preprocessor = create_preprocessor()
    
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(random_state=42),
        "Lasso": Lasso(random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "XGBoost": XGBRegressor(n_estimators=100, random_state=42, objective='reg:squarederror')
    }
    
    fitted_models = {}
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    # Create models directory
    models_dir = Path(__file__).parent.parent / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    
    for name, model in models.items():
        logger.info(f"Training {name}...")
        pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('regressor', model)
        ])
        
        # CV scores - use neg_mean_squared_error then take sqrt to avoid version issues
        from sklearn.metrics import make_scorer, mean_squared_error
        rmse_scorer = make_scorer(lambda y, y_pred: np.sqrt(mean_squared_error(y, y_pred)), greater_is_better=False)
        cv_scores = cross_val_score(pipeline, X_engineered, y_log, cv=kf, scoring=rmse_scorer)
        cv_rmse = -cv_scores.mean()
        logger.info(f"{name} CV RMSE (log scale): {cv_rmse:.4f}")
        
        # Fit on full data
        pipeline.fit(X_engineered, y_log)
        fitted_models[name] = pipeline
        
        # Save model
        save_path = models_dir / f"{name.replace(' ', '_').lower()}.joblib"
        joblib.dump(pipeline, save_path)
        logger.info(f"Saved {name} to {save_path}")
        
    return fitted_models

if __name__ == "__main__":
    data_path = Path(__file__).parent.parent / "data" / "houses.parquet"
    if not data_path.exists():
        logger.error(f"Data not found at {data_path}. Run generate_data.py first.")
    else:
        df = pd.read_parquet(data_path)
        X = df.drop(columns=['SalePrice'])
        y = df['SalePrice']
        train_models(X, y)
