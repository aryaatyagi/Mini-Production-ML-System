"""Shared feature definitions used by training, the API and batch scoring.

The same `ChurnFeatureBuilder` object is pickled inside the model pipeline,
so serving cannot drift away from training logic (no training-serving skew
from re-implemented feature code).

The builder is *stateless*: it learns nothing from data, so it cannot leak
information from validation/test rows into training. Anything that learns
statistics (imputers, scalers, encoders) lives in the fitted ColumnTransformer.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import RAW_FEATURE_COLS

ADDON_COLS = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]
TENURE_BINS = [-np.inf, 12, 24, 48, np.inf]
TENURE_LABELS = ["0-12m", "13-24m", "25-48m", "49m+"]


class ChurnFeatureBuilder(BaseEstimator, TransformerMixin):
    """Adds engineered columns to the raw Telco feature frame."""

    def fit(self, X: pd.DataFrame, y=None):  # noqa: D401 - sklearn API
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        missing = [c for c in RAW_FEATURE_COLS if c not in df.columns]
        for col in missing:  # tolerate absent optional columns
            df[col] = np.nan

        tenure = pd.to_numeric(df["tenure"], errors="coerce")
        monthly = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
        total = pd.to_numeric(df["TotalCharges"], errors="coerce")

        # Average spend per month actually billed (tenure 0 -> treat as 1 month)
        df["avg_monthly_spend"] = total / tenure.clip(lower=1)
        # Positive gap = current bill above historical average (recent price rise)
        df["charge_gap"] = monthly - df["avg_monthly_spend"]
        # Number of add-on services subscribed (missing counts as not subscribed)
        df["num_addon_services"] = (
            df[ADDON_COLS].astype("object").eq("Yes").sum(axis=1).astype(float)
        )
        bucket = pd.cut(tenure, bins=TENURE_BINS, labels=TENURE_LABELS)
        df["tenure_bucket"] = bucket.astype("object").where(bucket.notna(), np.nan)
        return df
