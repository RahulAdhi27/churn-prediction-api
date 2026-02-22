from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).resolve().parent / "src" / "model.pkl"

try:
    import joblib
    _pipeline = joblib.load(MODEL_PATH)
except FileNotFoundError:
    _pipeline = None

app = FastAPI(
    title="Telco Customer Churn API",
    description="Predict whether a telecom customer will churn based on their service and demographic features.",
    version="1.0.0",
)

class CustomerFeatures(BaseModel):
    gender: str = Field(..., description="Customer gender: Female or Male")
    SeniorCitizen: int = Field(
        ..., ge=0, le=1, description="1 if senior citizen, 0 otherwise"
    )
    Partner: str = Field(..., description="Has partner: Yes or No")
    Dependents: str = Field(..., description="Has dependents: Yes or No")
    tenure: int = Field(..., ge=0, description="Months with the company")
    PhoneService: str = Field(..., description="Has phone service: Yes or No")
    MultipleLines: str = Field(
        ...,
        description="Multiple lines: Yes, No, or No phone service",
    )
    InternetService: str = Field(
        ...,
        description="Internet service type: DSL, Fiber optic, or No",
    )
    OnlineSecurity: str = Field(
        ...,
        description="Online security: Yes, No, or No internet service",
    )
    OnlineBackup: str = Field(
        ...,
        description="Online backup: Yes, No, or No internet service",
    )
    DeviceProtection: str = Field(
        ...,
        description="Device protection: Yes, No, or No internet service",
    )
    TechSupport: str = Field(
        ...,
        description="Tech support: Yes, No, or No internet service",
    )
    StreamingTV: str = Field(
        ...,
        description="Streaming TV: Yes, No, or No internet service",
    )
    StreamingMovies: str = Field(
        ...,
        description="Streaming movies: Yes, No, or No internet service",
    )
    Contract: str = Field(
        ...,
        description="Contract type: Month-to-month, One year, or Two year",
    )
    PaperlessBilling: str = Field(
        ..., description="Paperless billing: Yes or No"
    )
    PaymentMethod: str = Field(
        ...,
        description="Payment method: Electronic check, Mailed check, Bank transfer (automatic), or Credit card (automatic)",
    )
    MonthlyCharges: float = Field(
        ..., ge=0, description="Monthly charges in dollars"
    )
    TotalCharges: str | float = Field(
        ...,
        description="Total charges in dollars (numeric or empty string for new customers)",
    )

    model_config = {"extra": "forbid"}

class PredictionResponse(BaseModel):
    prediction: str = Field(
        ..., description="Predicted outcome: 'churn' or 'no_churn'"
    )
    probability: float = Field(
        ..., ge=0, le=1, description="Probability of churn (0-1)"
    )

@app.get("/")
async def root():
    return {
        "message": "Telco Customer Churn Prediction API",
        "docs": "/docs",
        "predict": "POST /predict",
    }

@app.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Predict customer churn",
    description="Submit customer features as JSON to receive a churn prediction and probability score.",
)
async def predict(features: CustomerFeatures) -> PredictionResponse:
    if _pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run training first: python -m src.train",
        )

    try:
        data = features.model_dump()

        total_charges = data["TotalCharges"]
        if total_charges == "" or total_charges is None:
            data["TotalCharges"] = 0.0
        else:
            data["TotalCharges"] = float(total_charges)

        df = pd.DataFrame([data])

        from src.preprocess import FEATURE_COLUMNS

        df = df[FEATURE_COLUMNS]

        proba = _pipeline.predict_proba(df)[0]
        churn_probability = float(proba[1])
        prediction = 1 if churn_probability >= 0.5 else 0

        return PredictionResponse(
            prediction="churn" if prediction == 1 else "no_churn",
            probability=round(churn_probability, 4),
        )

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Prediction failed: {str(e)}",
        )
