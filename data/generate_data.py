"""
Module to generate synthetic housing data for the House Price Prediction project.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def generate_synthetic_data(n_samples: int = 2000) -> pd.DataFrame:
    """
    Generate synthetic housing data with realistic correlations and missing values.

    Args:
        n_samples (int): Number of rows to generate.

    Returns:
        pd.DataFrame: Generated synthetic dataset.
    """
    np.random.seed(42)
    
    # 1. Base features
    overall_qual = np.random.randint(1, 11, size=n_samples)
    gr_liv_area = np.random.normal(1500, 500, size=n_samples).clip(min=400, max=5000)
    year_built = np.random.randint(1880, 2024, size=n_samples)
    year_remod_add = np.where(np.random.rand(n_samples) > 0.5, year_built, np.random.randint(year_built, 2024))
    
    garage_cars = np.random.choice([0, 1, 2, 3, 4], size=n_samples, p=[0.05, 0.2, 0.5, 0.2, 0.05])
    garage_area = garage_cars * np.random.normal(250, 50, size=n_samples).clip(min=100)
    garage_area = np.where(garage_cars == 0, 0, garage_area)
    
    total_bsmt_sf = np.random.normal(1000, 300, size=n_samples).clip(min=0)
    full_bath = np.random.choice([1, 2, 3, 4], size=n_samples, p=[0.2, 0.5, 0.25, 0.05])
    half_bath = np.random.choice([0, 1, 2], size=n_samples, p=[0.5, 0.45, 0.05])
    tot_rms_abv_grd = np.round(gr_liv_area / 250).clip(min=3, max=14)
    
    neighborhoods = ['NorthAmes', 'CollegeCr', 'OldTown', 'Edwards', 'Somerset', 'Gilbert', 'StoneBr']
    neighborhood_effects = {'NorthAmes': 1.0, 'CollegeCr': 1.2, 'OldTown': 0.8, 'Edwards': 0.9, 'Somerset': 1.5, 'Gilbert': 1.1, 'StoneBr': 1.8}
    neighborhood = np.random.choice(neighborhoods, size=n_samples)
    
    kitchen_quals = ['Ex', 'Gd', 'TA', 'Fa']
    kitchen_qual_effects = {'Ex': 1.5, 'Gd': 1.2, 'TA': 1.0, 'Fa': 0.8}
    kitchen_qual = np.random.choice(kitchen_quals, size=n_samples, p=[0.1, 0.4, 0.45, 0.05])
    
    # 2. Target Generation (SalePrice)
    base_price = 50000
    price_qual = overall_qual * 15000
    price_area = gr_liv_area * 70
    price_age = (2025 - year_built) * -200
    price_bsmt = total_bsmt_sf * 30
    price_garage = garage_cars * 10000
    
    base_calc = base_price + price_qual + price_area + price_age + price_bsmt + price_garage
    
    # Apply multipliers
    neigh_mult = np.array([neighborhood_effects[n] for n in neighborhood])
    kitchen_mult = np.array([kitchen_qual_effects[k] for k in kitchen_qual])
    
    sale_price = base_calc * neigh_mult * kitchen_mult
    
    # Add noise
    noise = np.random.normal(1, 0.1, size=n_samples)
    sale_price = sale_price * noise
    sale_price = sale_price.clip(min=30000)
    
    # 3. Create DataFrame
    df = pd.DataFrame({
        'OverallQual': overall_qual,
        'GrLivArea': gr_liv_area,
        'YearBuilt': year_built,
        'YearRemodAdd': year_remod_add,
        'GarageCars': garage_cars,
        'GarageArea': garage_area,
        'TotalBsmtSF': total_bsmt_sf,
        'FullBath': full_bath,
        'HalfBath': half_bath,
        'TotRmsAbvGrd': tot_rms_abv_grd,
        'Neighborhood': neighborhood,
        'KitchenQual': kitchen_qual,
        'SalePrice': sale_price
    })
    
    # 4. Add 5% missing values randomly to specific columns
    cols_with_missing = ['TotalBsmtSF', 'GarageArea', 'KitchenQual', 'YearRemodAdd']
    for col in cols_with_missing:
        mask = np.random.rand(n_samples) < 0.05
        df.loc[mask, col] = np.nan
        
    return df

if __name__ == "__main__":
    logger.info("Generating synthetic data...")
    df = generate_synthetic_data(2000)
    
    # Ensure data directory exists
    data_dir = Path(__file__).parent
    data_dir.mkdir(parents=True, exist_ok=True)
    
    csv_path = data_dir / "houses.csv"
    parquet_path = data_dir / "houses.parquet"
    
    df.to_csv(csv_path, index=False)
    df.to_parquet(parquet_path, index=False)
    
    logger.info(f"Generated {df.shape[0]} rows and {df.shape[1]} columns.")
    logger.info(f"Saved to {csv_path} and {parquet_path}.")
    logger.info("\nSummary Statistics:\n" + str(df.describe()))
