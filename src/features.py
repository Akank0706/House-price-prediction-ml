"""
Feature engineering module for the House Price Prediction project.
"""
import pandas as pd
import numpy as np

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds custom engineered features to the housing dataset.
    
    Args:
        df (pd.DataFrame): The input dataframe containing raw housing features.
        
    Returns:
        pd.DataFrame: A new dataframe with engineered features added.
    """
    df_out = df.copy()
    
    # Safe feature engineering handling potential missing values
    if 'YearBuilt' in df_out.columns:
        df_out['Age'] = 2025 - df_out['YearBuilt']
    else:
        df_out['Age'] = np.nan
        
    if 'YearRemodAdd' in df_out.columns:
        df_out['RemodAge'] = 2025 - df_out['YearRemodAdd']
    else:
        df_out['RemodAge'] = np.nan
        
    if 'FullBath' in df_out.columns and 'HalfBath' in df_out.columns:
        df_out['BathsTotal'] = df_out['FullBath'].fillna(0) + 0.5 * df_out['HalfBath'].fillna(0)
    else:
        df_out['BathsTotal'] = np.nan
        
    if 'TotRmsAbvGrd' in df_out.columns and 'GrLivArea' in df_out.columns:
        # Avoid division by zero
        safe_area = df_out['GrLivArea'].replace(0, np.nan)
        df_out['RoomsPerArea'] = df_out['TotRmsAbvGrd'] / safe_area
    else:
        df_out['RoomsPerArea'] = np.nan
        
    if 'GarageCars' in df_out.columns and 'GarageArea' in df_out.columns:
        df_out['GarageScore'] = (df_out['GarageCars'].fillna(0) * df_out['GarageArea'].fillna(0)) / 200
    else:
        df_out['GarageScore'] = np.nan
        
    if 'OverallQual' in df_out.columns and 'GrLivArea' in df_out.columns:
        df_out['QualArea'] = df_out['OverallQual'].fillna(0) * df_out['GrLivArea'].fillna(0)
    else:
        df_out['QualArea'] = np.nan
        
    return df_out
