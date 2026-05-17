"""
FastAPI Diabetes Prediction Application
MLOps SP26 Assignment 1
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, field_validator
import pandas as pd
import joblib
import numpy as np

# ── App setup ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Diabetes Prediction API",
    description="Predicts diabetes class (N=No Diabetes, P=Pre-Diabetes, Y=Diabetic) "
                "from patient clinical data.",
    version="1.0.0",
)

# ── Load model and training columns at startup ────────────────────────────────
try:
    model = joblib.load("diabetes_model.pkl")
    training_columns = joblib.load("training_columns.pkl")
    print("✅ Model and training columns loaded successfully.")
except FileNotFoundError as e:
    print(f"⚠️  Warning: {e}. Run the notebook first to generate model files.")
    model = None
    training_columns = None


# ── Pydantic input schema ─────────────────────────────────────────────────────
class PatientData(BaseModel):
    age: float
    urea: float
    cr: float
    hba1c: float
    chol: float
    tg: float
    hdl: float
    ldl: float
    vldl: float
    bmi: float
    gender: str

    @field_validator("gender")
    @classmethod
    def validate_gender(cls, v: str) -> str:
        normalized = v.strip().upper()
        if normalized not in ("M", "F"):
            raise ValueError(
                f"Invalid gender '{v}'. Must be 'M' (Male) or 'F' (Female)."
            )
        return normalized


# ── Class label mapping ───────────────────────────────────────────────────────
CLASS_LABELS = {0: "N - No Diabetes", 1: "P - Pre-Diabetes", 2: "Y - Diabetic"}


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/", summary="Health Check")
def health_check():
    """Returns API status."""
    return {"status": "API is running"}


@app.post("/predict", summary="Predict Diabetes Class")
def predict(patient: PatientData):
    """
    Accepts patient clinical data and returns a diabetes prediction.

    - **N** → No Diabetes
    - **P** → Pre-Diabetes
    - **Y** → Diabetic
    """
    if model is None or training_columns is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please run the training notebook first.",
        )

    # Build raw input dict (column names match training data)
    input_dict = {
        "AGE":   patient.age,
        "Urea":  patient.urea,
        "Cr":    patient.cr,
        "HbA1c": patient.hba1c,
        "Chol":  patient.chol,
        "TG":    patient.tg,
        "HDL":   patient.hdl,
        "LDL":   patient.ldl,
        "VLDL":  patient.vldl,
        "BMI":   patient.bmi,
        "Gender": patient.gender,
    }

    input_df = pd.DataFrame([input_dict])

    # One-hot encode Gender (same as training)
    input_df = pd.get_dummies(input_df, columns=["Gender"], drop_first=False)

    # Align columns with training set (add missing dummies as 0, drop extras)
    for col in training_columns:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[training_columns]

    # Predict
    prediction_code = int(model.predict(input_df)[0])
    prediction_label = CLASS_LABELS.get(prediction_code, str(prediction_code))

    # Probability scores (if model supports it)
    probabilities = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(input_df)[0]
        probabilities = {
            CLASS_LABELS[i]: round(float(p), 4)
            for i, p in enumerate(proba)
        }

    return {
        "prediction_code":  prediction_code,
        "prediction_label": prediction_label,
        "probabilities":    probabilities,
        "input_received":   patient.model_dump(),
    }
