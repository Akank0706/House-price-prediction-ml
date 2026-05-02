"""
Data ingestion and schema enforcement script.
"""
import pandas as pd
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

SCHEMA = {
    'OverallQual': 'int64',
    'GrLivArea': 'float64',
    'YearBuilt': 'int64',
    'YearRemodAdd': 'float64',
    'GarageCars': 'float64',
    'GarageArea': 'float64',
    'TotalBsmtSF': 'float64',
    'FullBath': 'float64',
    'HalfBath': 'float64',
    'TotRmsAbvGrd': 'float64',
    'Neighborhood': 'object',
    'KitchenQual': 'object',
    'SalePrice': 'float64'
}

def ingest_data():
    data_dir = Path(__file__).parent.parent / "data"
    csv_path = data_dir / "houses.csv"
    parquet_path = data_dir / "houses.parquet"
    
    if not csv_path.exists():
        logger.error(f"File not found: {csv_path}")
        return
        
    logger.info(f"Loading data from {csv_path}")
    df = pd.read_csv(csv_path)
    
    # Enforce schema
    for col, dtype in SCHEMA.items():
        if col in df.columns:
            df[col] = df[col].astype(dtype)
            
    logger.info("Schema enforced.")
    
    # Save as parquet
    df.to_parquet(parquet_path, index=False)
    logger.info(f"Data saved to {parquet_path}")
    
    logger.info(f"Dataset shape: {df.shape}")
    print(df.describe())

if __name__ == "__main__":
    ingest_data()
