"""FastAPI online inference service for churn prediction.

Run:   uvicorn serving.app:app --host 0.0.0.0 --port 8000
Docs:  http://localhost:8000/docs
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from serving.model_service import ModelService
from serving.schemas import BatchRequest, BatchResponse, CustomerFeatures, HealthResponse, Prediction

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("churn.api")
service = ModelService()

# Lightweight in-process operational metrics (a real deployment would export
# these to Prometheus; the logic is the same).
STATS = {"requests": 0, "predictions": 0, "validation_errors": 0, "server_errors": 0, "fallbacks": 0}
LATENCIES_MS: deque[float] = deque(maxlen=5000)


@asynccontextmanager
async def lifespan(_: FastAPI):
    service.load()
    yield


app = FastAPI(title="Churn Prediction Service", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def timing_and_logging(request: Request, call_next):
    request_id = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    STATS["requests"] += 1
    if request.url.path.startswith("/predict"):
        LATENCIES_MS.append(elapsed_ms)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-ms"] = f"{elapsed_ms:.2f}"
    log.info(json.dumps({"request_id": request_id, "path": request.url.path,
                         "status": response.status_code, "latency_ms": round(elapsed_ms, 2)}))
    return response


@app.exception_handler(RequestValidationError)
async def validation_handler(_: Request, exc: RequestValidationError):
    STATS["validation_errors"] += 1
    details = [{"field": ".".join(str(p) for p in e["loc"] if p != "body"), "error": e["msg"]}
               for e in exc.errors()]
    return JSONResponse(status_code=422, content={"error": "invalid_payload", "details": details})


def _predict_records(records: list[CustomerFeatures]) -> list[Prediction]:
    df = pd.DataFrame([r.model_dump() for r in records])
    try:
        proba, labels, used, threshold = service.score_frame(df)
        warnings = service.input_warnings(df)
    except Exception as exc:  # last rung of the degradation ladder
        STATS["server_errors"] += 1
        log.exception("Scoring failed completely")
        raise HTTPException(status_code=503, detail=f"scoring unavailable: {type(exc).__name__}")
    STATS["predictions"] += len(records)
    if used != "model":
        STATS["fallbacks"] += len(records)
    return [Prediction(customerID=df["customerID"].iloc[i], churn_probability=round(float(proba[i]), 6),
                       churn_prediction=bool(labels[i]), threshold=round(threshold, 6), model_used=used,
                       model_version=service.version, warnings=warnings[i])
            for i in range(len(df))]


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok" if service.ready else "degraded", model_loaded=service.model is not None,
                          model_name=service.metadata.get("model_name"), model_version=service.metadata.get("model_version"),
                          fallback_forced=service.fallback_forced)


@app.post("/predict", response_model=Prediction)
def predict(record: CustomerFeatures):
    return _predict_records([record])[0]


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(batch: BatchRequest):
    preds = _predict_records(batch.records)
    return BatchResponse(predictions=preds, n_records=len(preds))


@app.get("/metrics")
def metrics():
    lat = np.array(LATENCIES_MS) if LATENCIES_MS else np.array([np.nan])
    return {**STATS, "latency_ms": {"p50": float(np.nanpercentile(lat, 50)), "p95": float(np.nanpercentile(lat, 95)),
                                     "p99": float(np.nanpercentile(lat, 99)), "window": len(LATENCIES_MS)}}


@app.get("/model-info")
def model_info():
    keep = ["model_name", "model_version", "trained_at_utc", "decision_threshold", "feature_columns", "versions"]
    return {k: service.metadata.get(k) for k in keep} | {"load_error": service.load_error}
