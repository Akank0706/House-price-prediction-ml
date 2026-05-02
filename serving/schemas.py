"""
Pydantic schemas for the FastAPI backend.
"""
from pydantic import BaseModel, Field
from typing import List

class House(BaseModel):
    OverallQual: int = Field(..., ge=1, le=10, description="Overall material and finish quality")
    GrLivArea: float = Field(..., ge=100, description="Above grade (ground) living area square feet")
    YearBuilt: int = Field(..., ge=1800, le=2025, description="Original construction date")
    YearRemodAdd: float = Field(..., ge=1800, le=2025, description="Remodel date")
    GarageCars: float = Field(..., ge=0, description="Size of garage in car capacity")
    GarageArea: float = Field(..., ge=0, description="Size of garage in square feet")
    TotalBsmtSF: float = Field(..., ge=0, description="Total square feet of basement area")
    FullBath: float = Field(..., ge=0, description="Full bathrooms above grade")
    HalfBath: float = Field(..., ge=0, description="Half baths above grade")
    TotRmsAbvGrd: float = Field(..., ge=1, description="Total rooms above grade (does not include bathrooms)")
    Neighborhood: str = Field(..., description="Physical locations within Ames city limits")
    KitchenQual: str = Field(..., description="Kitchen quality")

class PredictResponse(BaseModel):
    pred_price: float
    log_pred: float

class ExplainResponse(BaseModel):
    pred_price: float
    shap_values: List[float]
    feature_names: List[str]

class HealthResponse(BaseModel):
    status: str
    model: str
    trained_at: str
