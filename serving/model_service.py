"""Model loading, scoring, input-quality warnings and graceful fallback.

Shared by the FastAPI app and the batch CLI so both paths score identically.
Degradation ladder:
  1. Serialized pipeline (normal path).
  2. If the model file is missing/corrupt at start-up, or scoring raises, use
     the rule-based heuristic (src/heuristic.py) and label the response
     `model_used = "heuristic_fallback"`.
  3. If even the heuristic fails, the API returns a clear 503 error.
Set env CHURN_FORCE_FALLBACK=1 to exercise the fallback path on purpose.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd

from src.config import CATEGORICAL_COLS, METADATA_PATH, MODEL_PATH, NUMERIC_COLS, RAW_FEATURE_COLS
from src.heuristic import HEURISTIC_THRESHOLD, heuristic_scores

log = logging.getLogger("churn.model_service")
LOW_CONFIDENCE_MISSING_SHARE = 0.5


@dataclass
class ModelService:
    model_path: str = str(MODEL_PATH)
    metadata_path: str = str(METADATA_PATH)
    model: object = None
    metadata: dict = field(default_factory=dict)
    load_error: str | None = None

    def load(self) -> "ModelService":
        try:
            self.model = joblib.load(self.model_path)
            self.metadata = json.loads(open(self.metadata_path).read())
            log.info("Loaded model %s version %s", self.metadata.get("model_name"),
                     self.metadata.get("model_version"))
        except Exception as exc:  # corrupt/missing artifact -> degrade, don't crash
            self.model, self.load_error = None, repr(exc)
            log.error("Model load failed, serving heuristic fallback: %s", exc)
        return self

    # ------------------------------------------------------------ properties
    @property
    def fallback_forced(self) -> bool:
        return os.getenv("CHURN_FORCE_FALLBACK", "0") == "1"

    @property
    def ready(self) -> bool:
        return self.model is not None and not self.fallback_forced

    @property
    def threshold(self) -> float:
        return float(self.metadata.get("decision_threshold", 0.5))

    @property
    def version(self) -> str:
        return str(self.metadata.get("model_version", "unavailable"))

    # ------------------------------------------------------------ helpers
    def input_warnings(self, df: pd.DataFrame) -> list[list[str]]:
        """Vectorised data-quality warnings per row (column masks, no row loop)."""
        known = self.metadata.get("known_categories", {})
        ranges = self.metadata.get("numeric_training_ranges", {})
        df = df.reindex(columns=RAW_FEATURE_COLS)
        out: list[list[str]] = [[] for _ in range(len(df))]

        def add(mask, make_msg, col):
            for i in np.flatnonzero(np.asarray(mask)):
                out[i].append(make_msg(df[col].iloc[i]))

        for col in RAW_FEATURE_COLS:
            add(df[col].isna(), lambda v, c=col: f"{c}: missing -> imputed", col)
        for col in CATEGORICAL_COLS:
            if known.get(col):
                mask = df[col].notna() & ~df[col].astype(str).isin(known[col])
                add(mask, lambda v, c=col: f"{c}: unseen category '{v}' -> ignored by encoder", col)
        for col in NUMERIC_COLS:
            if col in ranges:
                lo, hi = ranges[col]
                v = pd.to_numeric(df[col], errors="coerce")
                add((v < lo) | (v > hi),
                    lambda x, c=col, a=lo, b=hi: f"{c}: {x} outside training range [{a}, {b}] -> extrapolation",
                    col)
        missing_share = df.isna().mean(axis=1).to_numpy()
        for i in np.flatnonzero(missing_share > LOW_CONFIDENCE_MISSING_SHARE):
            out[i].insert(0, f"LOW_CONFIDENCE: {missing_share[i]:.0%} of features imputed")
        return out

    def score_frame(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, str, float]:
        """Vectorised scoring. Returns (probabilities, labels, model_used, threshold)."""
        X = df.reindex(columns=RAW_FEATURE_COLS)
        for col in NUMERIC_COLS + ["SeniorCitizen"]:
            X[col] = pd.to_numeric(X[col], errors="coerce")
        if self.ready:
            try:
                proba = self.model.predict_proba(X)[:, 1]
                return proba, proba >= self.threshold, "model", self.threshold
            except Exception as exc:
                log.exception("Model scoring failed, falling back to heuristic: %s", exc)
        proba = heuristic_scores(X)
        return proba, proba >= HEURISTIC_THRESHOLD, "heuristic_fallback", HEURISTIC_THRESHOLD
