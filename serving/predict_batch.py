"""Production-style batch scoring CLI.

Example:
    python -m serving.predict_batch --input data/processed/test.csv \
        --output outputs/test_scores.csv

* Validates each row against the same Pydantic schema as the API; invalid
  rows are written to <output>.rejected.csv with the reason instead of
  crashing the whole job.
* Scores valid rows in one vectorised call (same ModelService as the API).
* Logs status and throughput; writes record IDs with every prediction.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from serving.model_service import ModelService
from serving.schemas import CustomerFeatures
from src.config import ID_COL, RAW_FEATURE_COLS

log = logging.getLogger("churn.batch")


def validate_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    fields = [ID_COL] + RAW_FEATURE_COLS
    records = df.reindex(columns=fields).astype(object).where(df.reindex(columns=fields).notna(), None)
    good, bad = [], []
    for i, rec in enumerate(records.to_dict(orient="records")):
        if isinstance(rec.get("TotalCharges"), str) and not rec["TotalCharges"].strip():
            rec["TotalCharges"] = None
        try:
            good.append(CustomerFeatures(**rec).model_dump())
        except ValidationError as exc:
            reason = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
            bad.append({"row_number": i, ID_COL: rec.get(ID_COL), "reason": reason})
    return pd.DataFrame(good, columns=fields), pd.DataFrame(bad, columns=["row_number", ID_COL, "reason"])


def run(input_path: Path, output_path: Path, service: ModelService | None = None) -> dict:
    t_load0 = time.perf_counter()
    service = service or ModelService().load()
    load_seconds = time.perf_counter() - t_load0
    t0 = time.perf_counter()
    raw = pd.read_csv(input_path)
    if ID_COL not in raw.columns:
        raw[ID_COL] = [f"row-{i}" for i in range(len(raw))]
    t_read = time.perf_counter()
    valid, rejected = validate_rows(raw)
    t_valid = time.perf_counter()
    proba, labels, used, threshold = service.score_frame(valid)
    t_score = time.perf_counter()

    out = pd.DataFrame({ID_COL: valid[ID_COL], "churn_probability": proba.round(6),
                        "churn_prediction": labels.astype(int), "threshold": threshold,
                        "model_used": used, "model_version": service.version})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)
    if len(rejected):
        rejected.to_csv(output_path.with_suffix(".rejected.csv"), index=False)
    total = time.perf_counter() - t0
    summary = {
        "input_rows": len(raw), "scored_rows": len(out), "rejected_rows": len(rejected),
        "model_used": used, "model_version": service.version,
        "seconds": {"model_load": round(load_seconds, 4), "read": round(t_read - t0, 4), "validate": round(t_valid - t_read, 4),
                    "score": round(t_score - t_valid, 4), "total": round(total, 4)},
        "throughput_rows_per_sec_end_to_end": round(len(raw) / total, 1),
        "throughput_rows_per_sec_scoring_only": round(len(out) / max(t_score - t_valid, 1e-9), 1),
        "predicted_churn_rate": round(float(labels.mean()), 4) if len(out) else None,
    }
    log.info(json.dumps(summary))
    return summary


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    p = argparse.ArgumentParser(description="Batch churn scoring")
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args(argv)
    if not args.input.exists():
        log.error("Input file not found: %s", args.input)
        return 2
    try:
        run(args.input, args.output)
    except Exception:
        log.exception("Batch job failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
