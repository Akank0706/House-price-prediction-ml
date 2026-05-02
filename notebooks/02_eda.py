"""
Exploratory Data Analysis script.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def run_eda():
    data_dir = Path(__file__).parent.parent / "data"
    out_dir = Path(__file__).parent.parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    parquet_path = data_dir / "houses.parquet"
    if not parquet_path.exists():
        logger.error(f"File not found: {parquet_path}")
        return
        
    df = pd.read_parquet(parquet_path)
    
    sns.set_theme(style="whitegrid", palette="deep")
    
    # Plot 1: Target distribution
    plt.figure(figsize=(10, 6))
    sns.histplot(df['SalePrice'], kde=True, bins=50)
    plt.title("SalePrice Distribution")
    plt.savefig(out_dir / "01_saleprice_dist.png")
    plt.close()
    
    # Plot 2: Log Target distribution
    plt.figure(figsize=(10, 6))
    sns.histplot(np.log1p(df['SalePrice']), kde=True, bins=50)
    plt.title("Log(SalePrice) Distribution")
    plt.savefig(out_dir / "02_log_saleprice_dist.png")
    plt.close()
    
    # Plot 3: Missing Values Heatmap
    plt.figure(figsize=(12, 6))
    sns.heatmap(df.isnull(), yticklabels=False, cbar=False, cmap='viridis')
    plt.title("Missing Values Heatmap")
    plt.savefig(out_dir / "03_missing_values.png")
    plt.close()
    
    # Plot 4: GrLivArea vs SalePrice
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x='GrLivArea', y='SalePrice', hue='OverallQual', data=df, palette='viridis')
    plt.title("GrLivArea vs SalePrice")
    plt.savefig(out_dir / "04_area_vs_price.png")
    plt.close()
    
    # Plot 5: Correlation Heatmap
    plt.figure(figsize=(12, 10))
    corr = df.select_dtypes(include=[np.number]).corr()
    sns.heatmap(corr, annot=False, cmap='coolwarm', fmt='.2f')
    plt.title("Correlation Heatmap")
    plt.savefig(out_dir / "05_correlation_heatmap.png")
    plt.close()
    
    # Plot 6: Neighborhood vs SalePrice
    plt.figure(figsize=(12, 6))
    order = df.groupby('Neighborhood')['SalePrice'].mean().sort_values(ascending=False).index
    sns.barplot(x='SalePrice', y='Neighborhood', data=df, order=order, orient='h', errorbar=None)
    plt.title("Mean SalePrice by Neighborhood")
    plt.savefig(out_dir / "06_neighborhood_price.png")
    plt.close()
    
    logger.info("EDA plots saved to outputs/")
    
    # Top 10 correlation pairs
    c = corr.abs().unstack().sort_values(ascending=False)
    # Remove self correlations
    c = c[c < 1.0]
    # Drop duplicates
    c = c.drop_duplicates()
    logger.info("\nTop 10 absolute correlations:\n" + str(c.head(10)))

if __name__ == "__main__":
    run_eda()
