"""
CLI entrypoint for House Price Prediction project.
"""
import argparse
import json
import subprocess
from pathlib import Path
import sys
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description="House Price Prediction CLI")
    parser.add_argument('--mode', type=str, required=True, 
                        choices=['train', 'evaluate', 'predict', 'dashboard', 'api'],
                        help="Execution mode")
    parser.add_argument('--input', type=str, help="JSON string of house features for prediction")
    
    args = parser.parse_args()
    
    if args.mode == 'train':
        from src.train import train_models
        data_path = Path('data/houses.parquet')
        if not data_path.exists():
            logger.error("Data not found. Run 'python data/generate_data.py' first.")
            sys.exit(1)
            
        df = pd.read_parquet(data_path)
        X = df.drop(columns=['SalePrice'])
        y = df['SalePrice']
        train_models(X, y)
        logger.info("Training complete.")
        
    elif args.mode == 'evaluate':
        from src.evaluate import compare_all_models
        from dashboard import load_models
        from sklearn.model_selection import train_test_split
        
        data_path = Path('data/houses.parquet')
        if not data_path.exists():
            logger.error("Data not found.")
            sys.exit(1)
            
        df = pd.read_parquet(data_path)
        X = df.drop(columns=['SalePrice'])
        y = df['SalePrice']
        _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        models_dict = load_models()
        if not models_dict:
            logger.error("No models found. Run '--mode train' first.")
            sys.exit(1)
            
        results = compare_all_models(models_dict, X_test, y_test)
        print("\n=== Model Comparison ===")
        print(results.to_string(index=False))
        
    elif args.mode == 'predict':
        from src.predict import predict_price
        from dashboard import load_models
        
        if not args.input:
            logger.error("--input JSON string required for predict mode")
            sys.exit(1)
            
        try:
            input_dict = json.loads(args.input)
        except json.JSONDecodeError:
            logger.error("Invalid JSON input")
            sys.exit(1)
            
        models_dict = load_models()
        if not models_dict:
            logger.error("No models found. Run '--mode train' first.")
            sys.exit(1)
            
        best_model_name = list(models_dict.keys())[-1] # Usually XGBoost if trained last
        if "Xgboost" in models_dict:
            best_model_name = "Xgboost"
            
        model = models_dict[best_model_name]
        price = predict_price(model, input_dict)
        print(f"\nPredicted Price ({best_model_name}): ${price:,.2f}")
        
    elif args.mode == 'dashboard':
        logger.info("Starting Streamlit Dashboard...")
        subprocess.run(["streamlit", "run", "dashboard.py"])
        
    elif args.mode == 'api':
        logger.info("Starting FastAPI server...")
        subprocess.run(["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8000", "--reload"])

if __name__ == "__main__":
    main()
