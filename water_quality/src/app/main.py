# src/app/main.py
from typing import Dict
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
import os

# -----------------------------
# Config
# -----------------------------
MODEL_PATH = os.environ.get("MODEL_PATH", "models/model.pkl")
features = [
    "ph", "Hardness", "Solids", "Chloramines",
    "Sulfate", "Conductivity", "Organic_carbon",
    "Trihalomethanes", "Turbidity"
]

# -----------------------------
# Input/Output Schemas
# -----------------------------
class SampleInput(BaseModel):
    ph: float | None = None
    Hardness: float | None = None
    Solids: float | None = None
    Chloramines: float | None = None
    Sulfate: float | None = None
    Conductivity: float | None = None
    Organic_carbon: float | None = None
    Trihalomethanes: float | None = None
    Turbidity: float | None = None

class PredictionResponse(BaseModel):
    predicted_class: int
    probabilities: Dict[str, float]

# -----------------------------
# App
# -----------------------------
app = FastAPI(
    title="Waterborne Disease Risk Predictor",
    version="0.1.0",
    description="Predict risk class from water quality features."
)

# Load pipeline
try:
    pipeline = joblib.load(MODEL_PATH)
except Exception as e:
    raise RuntimeError(f"Failed to load model: {e}")

# -----------------------------
# Routes
# -----------------------------
@app.get("/")
def read_root():
    return {"message": "POST /predict with JSON containing water quality features."}

@app.post("/predict", response_model=PredictionResponse)
def predict(sample: SampleInput):
    try:
        # Convert input to dict
        sample_dict = sample.dict()
        
        # Fill missing values with default or zero (you can replace with realistic means)
        for f in features:
            if sample_dict[f] is None:
                sample_dict[f] = 0.0  # you can also use trained feature means

        # Create dataframe for model
        input_df = pd.DataFrame([sample_dict])[features].astype(float)

        # Predict
        proba = pipeline.predict_proba(input_df)[0]
        classes = pipeline.classes_.tolist()
        top_idx = int(np.argmax(proba))

        return {
            "predicted_class": int(classes[top_idx]),
            "probabilities": {str(c): float(p) for c, p in zip(classes, proba)}
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")
