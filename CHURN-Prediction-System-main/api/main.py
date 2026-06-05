import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict

# Path to trained model
MODEL_PATH = os.path.join("models", "best_model.pkl")

# Initialize FastAPI
app = FastAPI(
    title="Customer Churn Prediction API",
    version="1.0"
)

# Load model
model = None
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)

# Request schema
class PredictRequest(BaseModel):
    features: Dict[str, float]


# Health check endpoint
@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None
    }


# Prediction endpoint
@app.post("/predict")
def predict(req: PredictRequest):

    if model is None:
        raise HTTPException(
            status_code=500,
            detail="Model not found. Train the model first to create models/best_model.pkl"
        )

    try:

        # Convert input features into DataFrame
        X = pd.DataFrame([req.features])

        # Detect expected columns from model
        expected_cols = None

        if hasattr(model, "named_steps") and "preprocess" in model.named_steps:
            preprocess = model.named_steps["preprocess"]
            expected_cols = getattr(preprocess, "feature_names_in_", None)

        if expected_cols is None:
            expected_cols = getattr(model, "feature_names_in_", None)

        # Align input with training columns
        if expected_cols is not None:
            X = X.reindex(columns=list(expected_cols), fill_value=0)

        # Predict churn probability
        prob = float(model.predict_proba(X)[0][1])

        # Convert probability to prediction
        prediction = "Yes" if prob >= 0.5 else "No"

        return {
            "churn_probability": round(prob, 3),
            "prediction": prediction
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )