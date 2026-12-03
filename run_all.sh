#!/usr/bin/env bash
# Reproduce every number in the report, end to end.
# Usage: bash run_all.sh        (from the repo root, inside the virtualenv)
set -euo pipefail

echo "== 1. Ingest, clean, leak-free split";  python -m src.data_pipeline
echo "== 2. Train baselines + LightGBM";        python -m src.train
echo "== 3. Batch scoring CLI";                  python -m serving.predict_batch --input data/processed/test.csv --output outputs/test_scores.csv

mkdir -p outputs
echo "== 4. Start API (normal on :8000, forced fallback on :8001)"
uvicorn serving.app:app --port 8000 --log-level warning > outputs/api.log 2>&1 &
API=$!
CHURN_FORCE_FALLBACK=1 uvicorn serving.app:app --port 8001 --log-level warning > outputs/api_fallback.log 2>&1 &
FB=$!
trap 'kill $API $FB 2>/dev/null || true' EXIT
for port in 8000 8001; do
  for _ in $(seq 1 30); do curl -sf "http://127.0.0.1:$port/health" >/dev/null && break; sleep 1; done
done

echo "== 5. Robustness / edge cases";  python -m serving.robustness; python -m serving.robustness --url http://127.0.0.1:8001 --label fallback
echo "== 6. Latency & throughput";     python -m serving.benchmark --n 1000 --concurrency 8
python -m serving.benchmark --url http://127.0.0.1:8001 --n 1000 --label fallback --skip-offline > /dev/null
echo "== 7. Drift monitoring";         python -m monitoring.drift --current data/processed/test.csv
python -m monitoring.drift --current data/processed/test.csv --simulate
echo "== 8. Tests";                    python -m pytest -q
echo "Done. Results in reports/ and outputs/"
