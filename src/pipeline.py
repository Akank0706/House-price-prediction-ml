"""
Pipeline and preprocessing module for House Price Prediction.
"""
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, PowerTransformer, OneHotEncoder

# Define features
NUM_FEATURES = [
    'GrLivArea', 'OverallQual', 'YearBuilt', 'YearRemodAdd', 
    'GarageCars', 'GarageArea', 'TotalBsmtSF', 'FullBath', 
    'HalfBath', 'TotRmsAbvGrd', 'Age', 'RemodAge', 
    'BathsTotal', 'RoomsPerArea', 'GarageScore', 'QualArea'
]

CAT_FEATURES = [
    'Neighborhood', 'KitchenQual'
]

def create_preprocessor() -> ColumnTransformer:
    """
    Creates the scikit-learn ColumnTransformer for preprocessing.
    
    Returns:
        ColumnTransformer: The configured preprocessor.
    """
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        # PowerTransformer applies Yeo-Johnson by default
        ('power_transform', PowerTransformer(method='yeo-johnson', standardize=True))
    ])

    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_pipeline, NUM_FEATURES),
            ('cat', cat_pipeline, CAT_FEATURES)
        ],
        remainder='drop'
    )
    
    return preprocessor
