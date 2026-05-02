"""
Model comparison script.
"""
import pandas as pd
from pathlib import Path
import logging
import matplotlib.pyplot as plt
import seaborn as sns

import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.train import train_models
from src.evaluate import compare_all_models
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def compare_models():
    data_dir = Path(__file__).parent.parent / "data"
    out_dir = Path(__file__).parent.parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    parquet_path = data_dir / "houses.parquet"
    if not parquet_path.exists():
        logger.error(f"File not found: {parquet_path}")
        return
        
    df = pd.read_parquet(parquet_path)
    X = df.drop(columns=['SalePrice'])
    y = df['SalePrice']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    logger.info("Training models...")
    models_dict = train_models(X_train, y_train)
    
    logger.info("Evaluating models...")
    results_df = compare_all_models(models_dict, X_test, y_test)
    
    logger.info("\nModel Comparison Table:")
    print(results_df.to_string(index=False))
    
    # Save comparison chart
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Model', y='RMSE', data=results_df)
    plt.title("Model Comparison - RMSE")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(out_dir / "07_model_comparison_rmse.png")
    plt.close()
    
    logger.info(f"Comparison chart saved to {out_dir / '07_model_comparison_rmse.png'}")

if __name__ == "__main__":
    compare_models()
