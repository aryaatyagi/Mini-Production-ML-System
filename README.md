# Mini Production ML System — Telco Customer Churn

End-to-end churn prediction system built for the Machine Learning Model Engineering course assignment:
leak-free preprocessing → class-weighted LightGBM → FastAPI online service +
batch CLI → latency/throughput profiling → drift monitoring with graceful fallback.

| | |
|---|---|
| Problem | Predict whether a subscriber will cancel (binary, ~26.5% positives) |
| Data | IBM Telco Customer Churn (7,043 customers, 19 features) — `data/telco_churn.csv` |
| Final model | LightGBM, `scale_pos_weight` ≈ 2.77, threshold tuned on validation |
| Serving | FastAPI (`/health`, `/predict`, `/predict/batch`, `/metrics`, `/model-info`) + `predict_batch.py` |
| Monitoring | PSI + KS / chi-square vs. training reference profile, data-quality vs. drift triage |

## Quickstart

Requires **Python 3.12+**. On macOS LightGBM also needs OpenMP: `brew install libomp`.

```bash
git clone https://github.com/aryaatyagi/Mini-Production-ML-System.git && cd Mini-Production-ML-System
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

bash run_all.sh          # reproduces every number in the report (~2 min)
```

Or step by step:

```bash
python -m src.data_pipeline          # clean + stratified 70/15/15 split -> data/processed/
python -m src.train                  # baselines, tuning, threshold, artifacts/ + reports/
python -m pytest -q                  # 29 tests: schemas, leakage, inference, API, drift
```

## Online API

```bash
uvicorn serving.app:app --port 8000          # docs at http://localhost:8000/docs

curl -s localhost:8000/health
curl -s -X POST localhost:8000/predict -H 'content-type: application/json' -d '{
  "customerID": "7590-VHVEG", "tenure": 1, "MonthlyCharges": 29.85, "TotalCharges": 29.85,
  "Contract": "Month-to-month", "InternetService": "DSL", "PaymentMethod": "Electronic check"}'
```

`tenure`, `MonthlyCharges` and `Contract` are required; other fields are optional
(missing values are imputed and reported in `warnings`). Malformed payloads return
HTTP 422 with a field-level error list.

Fallback drill: `CHURN_FORCE_FALLBACK=1 uvicorn serving.app:app --port 8001` — `/health`
reports `degraded` and predictions come from the rule-based heuristic.

## Batch scoring

```bash
python -m serving.predict_batch --input data/processed/test.csv --output outputs/test_scores.csv
```

Writes `customerID, churn_probability, churn_prediction, threshold, model_used, model_version`;
invalid rows go to `outputs/test_scores.rejected.csv` with the reason.

## Profiling, robustness, drift

```bash
python -m serving.benchmark --n 1000 --concurrency 8      # API running on :8000
python -m serving.robustness                               # 17 edge-case scenarios
python -m monitoring.drift --current data/processed/test.csv              # expect NO_ACTION
python -m monitoring.drift --current data/processed/test.csv --simulate   # synthetic drift
```

Latency numbers depend on hardware; the report's figures were measured on a 2-vCPU Linux machine.

## Repository layout

```
data/            raw CSV (auto-downloaded if missing); processed splits are generated
artifacts/       churn_model.joblib (full sklearn pipeline), baseline, metadata, drift reference
src/             config, data_pipeline, features (shared feature logic), heuristic, train, evaluate
serving/         app (FastAPI), schemas (Pydantic), model_service, predict_batch, benchmark, robustness
monitoring/      drift.py (PSI, KS, chi-square, decision rules, drift simulation)
reports/         metrics, plots, benchmark/robustness/drift outputs used in the PDF report
tests/           pytest suite
```

## Dataset

IBM Telco Customer Churn sample dataset, from
[IBM/telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d) (also on Kaggle as `blastchar/telco-customer-churn`).
