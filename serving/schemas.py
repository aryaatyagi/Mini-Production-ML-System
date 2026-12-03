"""Pydantic request/response schemas for the churn API.

Validation policy (what is rejected vs. tolerated):
  * REJECT (HTTP 422): wrong types, negative charges/tenure, NaN/inf, absurd
    magnitudes, unknown extra fields, empty batches, oversize batches.
  * REQUIRED: tenure, MonthlyCharges, Contract (always known from billing).
  * TOLERATE + WARN: missing (null/omitted) optional values -> imputed by the
    fitted pipeline; categories never seen in training -> one-hot encoder
    ignores them; numbers outside the training range -> scored but flagged.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

Cat = Optional[str]
CAT_FIELD = dict(default=None, max_length=60)


class CustomerFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)

    customerID: Optional[str] = Field(default=None, max_length=64, description="Record ID echoed back")
    # Core billing fields are REQUIRED: a score with none of them is meaningless.
    tenure: float = Field(ge=0, le=1200, description="Months as customer (required)")
    MonthlyCharges: float = Field(ge=0, le=100_000, description="Current monthly bill (required)")
    TotalCharges: Optional[float] = Field(default=None, ge=0, le=10_000_000)
    SeniorCitizen: Optional[Literal[0, 1]] = None
    gender: Cat = Field(**CAT_FIELD)
    Partner: Cat = Field(**CAT_FIELD)
    Dependents: Cat = Field(**CAT_FIELD)
    PhoneService: Cat = Field(**CAT_FIELD)
    MultipleLines: Cat = Field(**CAT_FIELD)
    InternetService: Cat = Field(**CAT_FIELD)
    OnlineSecurity: Cat = Field(**CAT_FIELD)
    OnlineBackup: Cat = Field(**CAT_FIELD)
    DeviceProtection: Cat = Field(**CAT_FIELD)
    TechSupport: Cat = Field(**CAT_FIELD)
    StreamingTV: Cat = Field(**CAT_FIELD)
    StreamingMovies: Cat = Field(**CAT_FIELD)
    Contract: str = Field(min_length=1, max_length=60, description="Contract type (required)")
    PaperlessBilling: Cat = Field(**CAT_FIELD)
    PaymentMethod: Cat = Field(**CAT_FIELD)

    model_config["json_schema_extra"] = {"example": {
        "customerID": "7590-VHVEG", "tenure": 1, "MonthlyCharges": 29.85, "TotalCharges": 29.85,
        "SeniorCitizen": 0, "gender": "Female", "Partner": "Yes", "Dependents": "No",
        "PhoneService": "No", "MultipleLines": "No phone service", "InternetService": "DSL",
        "OnlineSecurity": "No", "OnlineBackup": "Yes", "DeviceProtection": "No",
        "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
        "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check"}}


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    records: list[CustomerFeatures] = Field(min_length=1, max_length=1000)


class Prediction(BaseModel):
    customerID: Optional[str]
    churn_probability: float
    churn_prediction: bool
    threshold: float
    model_used: Literal["model", "heuristic_fallback"]
    model_version: str
    warnings: list[str] = []


class BatchResponse(BaseModel):
    predictions: list[Prediction]
    n_records: int


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_name: Optional[str]
    model_version: Optional[str]
    fallback_forced: bool
