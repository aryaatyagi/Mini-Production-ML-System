"""Interpretable rule-based churn score.

Used twice:
  1. as a heuristic *baseline* in evaluation, and
  2. as the *fallback* scorer when the ML model cannot be loaded or fails.

Rule (from domain knowledge, not fitted to the data): month-to-month
contracts, short tenure, fibre internet and electronic-check payment are the
classic churn risk signals in telecom. Each signal adds to a 0-1 score.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WEIGHTS = {
    "month_to_month": 0.40,
    "short_tenure": 0.25,     # tenure <= 12 months
    "fiber": 0.20,
    "electronic_check": 0.15,
}
HEURISTIC_THRESHOLD = 0.5


def heuristic_scores(X: pd.DataFrame) -> np.ndarray:
    tenure = pd.to_numeric(X.get("tenure"), errors="coerce")
    score = (
        WEIGHTS["month_to_month"] * X.get("Contract").eq("Month-to-month").to_numpy()
        + WEIGHTS["short_tenure"] * (tenure.fillna(0) <= 12).to_numpy()
        + WEIGHTS["fiber"] * X.get("InternetService").eq("Fiber optic").to_numpy()
        + WEIGHTS["electronic_check"] * X.get("PaymentMethod").eq("Electronic check").to_numpy()
    )
    return score.astype(float)
