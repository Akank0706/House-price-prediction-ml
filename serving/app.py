"""
FastAPI application for serving House Price Prediction models.
"""
import time
import logging
from pathlib import Path
from contextlib import asynccontextmanager
import joblib
import os
from datetime import datetime

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from serving.schemas import House, PredictResponse, ExplainResponse, HealthResponse

import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.predict import predict_price, predict_with_shap
import numpy as np
from src.features import add_features
import pandas as pd

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Global model store
models_cache = {}
best_model_name = None
trained_time = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global best_model_name, trained_time
    
    models_dir = Path(__file__).parent.parent / "models"
    if models_dir.exists():
        for model_file in models_dir.glob("*.joblib"):
            try:
                name = model_file.stem
                models_cache[name] = joblib.load(model_file)
                logger.info(f"Loaded model: {name}")
                
                # Assume xgboost is best for now, or just the first loaded
                if best_model_name is None or name == 'xgboost':
                    best_model_name = name
            except Exception as e:
                logger.error(f"Failed to load {model_file}: {e}")
                
        if best_model_name:
            # Get modified time of the best model file
            best_model_path = models_dir / f"{best_model_name}.joblib"
            mod_time = os.path.getmtime(best_model_path)
            trained_time = datetime.fromtimestamp(mod_time).isoformat()
            logger.info(f"Set best model to {best_model_name}")
    else:
        logger.warning(f"Models directory not found at {models_dir}")
        
    yield
    # Cleanup
    models_cache.clear()

app = FastAPI(title="House Price Prediction API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = (time.time() - start_time) * 1000
    formatted_process_time = '{0:.2f}'.format(process_time)
    logger.info(f"Path={request.url.path} Method={request.method} Status={response.status_code} Time={formatted_process_time}ms")
    return response

@app.get("/health", response_model=HealthResponse)
async def health_check():
    if not best_model_name:
        return JSONResponse(status_code=503, content={"detail": "No models loaded"})
    
    return HealthResponse(
        status="ok",
        model=best_model_name,
        trained_at=trained_time or "unknown"
    )

@app.get("/models")
async def list_models():
    return {"available_models": list(models_cache.keys()), "best_model": best_model_name}

@app.post("/predict", response_model=PredictResponse)
async def predict(house: House):
    if not best_model_name:
        return JSONResponse(status_code=503, content={"detail": "Model not available"})
        
    try:
        model = models_cache[best_model_name]
        input_dict = house.model_dump()
        
        # Calculate prediction
        pred_price = predict_price(model, input_dict)
        log_pred = float(np.log1p(pred_price))
        
        return PredictResponse(pred_price=pred_price, log_pred=log_pred)
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return JSONResponse(status_code=500, content={"detail": str(e)})

@app.post("/explain", response_model=ExplainResponse)
async def explain(house: House):
    if not best_model_name:
        return JSONResponse(status_code=503, content={"detail": "Model not available"})
        
    try:
        model = models_cache[best_model_name]
        input_dict = house.model_dump()
        
        pred_price, shap_values, feature_names = predict_with_shap(model, input_dict)
        
        # Get top 10 features by absolute SHAP value
        shap_abs = np.abs(shap_values)
        top_indices = np.argsort(shap_abs)[::-1][:10]
        
        top_shap_values = [float(shap_values[i]) for i in top_indices]
        top_feature_names = [feature_names[i] for i in top_indices]
        
        return ExplainResponse(
            pred_price=pred_price,
            shap_values=top_shap_values,
            feature_names=top_feature_names
        )
    except Exception as e:
        logger.error(f"Explanation error: {e}")
        return JSONResponse(status_code=500, content={"detail": str(e)})

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("serving.app:app", host="0.0.0.0", port=8000, reload=True)
