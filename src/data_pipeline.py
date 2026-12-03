"""Ingestion, cleaning and leak-free stratified splitting.

Run:  python -m src.data_pipeline
Outputs data/processed/{train,val,test}.csv and a split summary.
"""
from __future__ import annotations

import json
import logging
import urllib.request

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    DATA_DIR, DATA_URL, ID_COL, RANDOM_STATE, RAW_DATA_PATH, RAW_FEATURE_COLS,
    TARGET_COL, TEST_SIZE, VAL_SIZE,
)

log = logging.getLogger("data_pipeline")
PROCESSED_DIR = DATA_DIR / "processed"


def ingest(path=RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV, downloading it once if it is not present."""
    if not path.exists():
        log.info("Raw data not found, downloading from %s", DATA_URL)
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, path)
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic, row-level cleaning only (nothing learned from data).

    Imputation/scaling/encoding are *not* done here; they are fitted on the
    training split inside the model pipeline to avoid leakage.
    """
    df = df.copy()
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()
    # TotalCharges is stored as text; blanks occur for brand-new customers.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].replace("", np.nan),
                                       errors="coerce")
    df = df.drop_duplicates(subset=ID_COL)
    df = df[df[TARGET_COL].isin(["Yes", "No"])]
    df[TARGET_COL] = (df[TARGET_COL] == "Yes").astype(int)
    return df[[ID_COL] + RAW_FEATURE_COLS + [TARGET_COL]].reset_index(drop=True)


def split(df: pd.DataFrame):
    """Stratified 70/15/15 split.

    The Telco snapshot has no event timestamps (it is one cross-sectional
    extract), so a time-cutoff split is not possible; stratification keeps the
    ~26.5% churn rate identical across partitions, as the brief requires for
    cross-sectional imbalanced data.
    """
    train_val, test = train_test_split(
        df, test_size=TEST_SIZE, stratify=df[TARGET_COL], random_state=RANDOM_STATE)
    val_frac = VAL_SIZE / (1 - TEST_SIZE)
    train, val = train_test_split(
        train_val, test_size=val_frac, stratify=train_val[TARGET_COL],
        random_state=RANDOM_STATE)
    # Leakage audit: no customer appears in more than one partition
    ids = [set(p[ID_COL]) for p in (train, val, test)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]), "ID overlap!"
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def load_splits():
    return tuple(pd.read_csv(PROCESSED_DIR / f"{name}.csv") for name in ("train", "val", "test"))


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    raw = ingest()
    df = clean(raw)
    train, val, test = split(df)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, part in (("train", train), ("val", val), ("test", test)):
        part.to_csv(PROCESSED_DIR / f"{name}.csv", index=False)
        summary[name] = {"rows": len(part), "churn_rate": round(part[TARGET_COL].mean(), 4),
                         "missing_TotalCharges": int(part["TotalCharges"].isna().sum())}
    summary["raw_rows"], summary["clean_rows"] = len(raw), len(df)
    (PROCESSED_DIR / "split_summary.json").write_text(json.dumps(summary, indent=2))
    log.info("Split summary: %s", json.dumps(summary))


if __name__ == "__main__":
    main()
