import os
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List
from prometheus_fastapi_instrumentator import Instrumentator

app = FastAPI(
    title="Breast Cancer MLOps Classifier Service",
    description="FastAPI application instrumented with Prometheus to serve prediction requests.",
    version="1.0.0"
)

# Paths to models relative to file location
current_dir = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(current_dir, "..", "Membangun_model", "model.joblib")
SCALER_PATH = os.path.join(current_dir, "..", "Membangun_model", "scaler.joblib")

model = None
scaler = None

def init_resources():
    """Loads the trained model and scaler."""
    global model, scaler
    paths_to_try_model = [MODEL_PATH, "model.joblib", "../Membangun_model/model.joblib", "Membangun_model/model.joblib"]
    paths_to_try_scaler = [SCALER_PATH, "scaler.joblib", "../Membangun_model/scaler.joblib", "Membangun_model/scaler.joblib"]
    
    for p in paths_to_try_model:
        if os.path.exists(p):
            try:
                model = joblib.load(p)
                print(f"Successfully loaded model from: {p}")
                break
            except Exception as e:
                print(f"Error loading model from {p}: {e}")
            
    for p in paths_to_try_scaler:
        if os.path.exists(p):
            try:
                scaler = joblib.load(p)
                print(f"Successfully loaded scaler from: {p}")
                break
            except Exception as e:
                print(f"Error loading scaler from {p}: {e}")

    if model is None:
        raise FileNotFoundError("Model file (model.joblib) not found.")
    if scaler is None:
        raise FileNotFoundError("Scaler file (scaler.joblib) not found.")

@app.on_event("startup")
def startup_event():
    init_resources()
    # Menambahkan instrumentation prometheus secara otomatis untuk metric riil API
    Instrumentator().instrument(app).expose(app)

# Pydantic schema representing the 30 features of the Breast Cancer dataset
class BreastCancerInput(BaseModel):
    features: List[float] = Field(
        ..., 
        example=[
            17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871,
            1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373, 0.01587, 0.03003, 0.006193,
            25.38, 17.33, 184.6, 2019.0, 0.1622, 0.6656, 0.7119, 0.2654, 0.4601, 0.1189
        ]
    )

@app.post("/predict")
def predict(payload: BreastCancerInput):
    if len(payload.features) != 30:
        raise HTTPException(status_code=400, detail="Input must contain exactly 30 features.")
        
    try:
        # Preprocess features
        features_np = np.array(payload.features).reshape(1, -1)
        feature_names = list(scaler.feature_names_in_) if hasattr(scaler, "feature_names_in_") else None
        features_df = pd.DataFrame(features_np, columns=feature_names)
        scaled_features = scaler.transform(features_df)
        scaled_features_df = pd.DataFrame(scaled_features, columns=feature_names)
        
        # Run prediction
        prediction = int(model.predict(scaled_features_df)[0])
        probability = float(model.predict_proba(scaled_features_df)[0][prediction])
        
        return {
            "prediction": prediction,
            "class_name": "benign" if prediction == 1 else "malignant",
            "probability": probability
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def root():
    return {
        "status": "online",
        "message": "Breast Cancer Classifier API. Live metrics are at /metrics, docs are at /docs"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("3. prometheus-exporter:app", host="0.0.0.0", port=8000, reload=True)
