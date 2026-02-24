"""
Media Mix Modeling - FastAPI Prediction Service

Endpoints:
  POST /predict - Predict sales given media spend inputs
  GET  /health  - Health check
  GET  /model-info - Model metadata
  GET  /channels - Available media channels
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Dict, Optional
import pandas as pd
import numpy as np
import json
import joblib
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.processing import (
    build_features, MEDIA_CHANNELS, DEFAULT_ADSTOCK_DECAY, DEFAULT_HILL_PARAMS
)

app = FastAPI(
    title="MMM Prediction API",
    description="Media Mix Modeling prediction service",
    version="1.0.0"
)

# Load model on startup
model = joblib.load(PROJECT_ROOT / 'models/best_model.joblib')
scaler = joblib.load(PROJECT_ROOT / 'models/scaler.joblib')
with open(PROJECT_ROOT / 'models/model_metadata.json') as f:
    metadata = json.load(f)
feature_names = metadata['feature_names']


class PredictRequest(BaseModel):
    date: str = Field(..., description="Week start date (YYYY-MM-DD)")
    Facebook: float = Field(0.0, ge=0, description="Facebook spend")
    Instagram: float = Field(0.0, ge=0, description="Instagram spend")
    TikTok: float = Field(0.0, ge=0, description="TikTok spend")
    Twitter: float = Field(0.0, ge=0, description="Twitter spend")
    Youtube: float = Field(0.0, ge=0, description="Youtube spend")
    TV: float = Field(0.0, ge=0, description="TV spend")
    Radio: float = Field(0.0, ge=0, description="Radio spend")
    OOH: float = Field(0.0, ge=0, description="OOH spend")
    event_1: int = Field(0, ge=0, le=1)
    event_2: int = Field(0, ge=0, le=1)
    event_3: int = Field(0, ge=0, le=1)


class PredictResponse(BaseModel):
    predicted_sales: float
    confidence_note: str
    input_summary: Dict


@app.get("/health")
def health():
    return {"status": "healthy", "model": metadata['best_model']}


@app.get("/model-info")
def model_info():
    return {
        "model": metadata['best_model'],
        "features": feature_names,
        "test_metrics": metadata['final_test_metrics'],
        "training_samples": metadata['train_size'] + metadata['val_size'],
    }


@app.get("/channels")
def channels():
    return {"channels": MEDIA_CHANNELS}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    """Predict weekly sales given media spend inputs.

    Note: This creates a single-row DataFrame and applies the full
    feature pipeline. For accurate adstock calculations, historical
    context would be needed. This endpoint provides a point estimate.
    """
    # Build a single-row dataframe
    row = {
        'date': req.date, 'y': 0,
        'Facebook': req.Facebook, 'Instagram': req.Instagram,
        'TikTok': req.TikTok, 'Twitter': req.Twitter,
        'Youtube': req.Youtube, 'TV': req.TV,
        'Radio': req.Radio, 'OOH': req.OOH,
        'event_1': req.event_1, 'event_2': req.event_2, 'event_3': req.event_3,
        "New_Year's_Day": 0, 'Independence_Day': 0, 'Labor_Day': 0,
        'Veterans_Day': 0, 'Thanksgiving': 0, 'Christmas_Day': 0,
    }
    df = pd.DataFrame([row])
    df_feat, feats = build_features(df)

    # Ensure all features exist
    for f in feature_names:
        if f not in df_feat.columns:
            df_feat[f] = 0.0

    X = pd.DataFrame(
        scaler.transform(df_feat[feature_names]),
        columns=feature_names
    )
    prediction = float(model.predict(X)[0])

    return PredictResponse(
        predicted_sales=round(prediction, 4),
        confidence_note="Point estimate. Adstock requires historical context for full accuracy.",
        input_summary={ch: getattr(req, ch) for ch in MEDIA_CHANNELS}
    )


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='0.0.0.0', port=8000)
