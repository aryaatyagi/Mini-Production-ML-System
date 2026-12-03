import json

import numpy as np
import pandas as pd
import pytest

from serving.model_service import ModelService
from serving.predict_batch import run
from src.config import ID_COL, METADATA_PATH, MODEL_PATH, RAW_FEATURE_COLS, TARGET_COL
from src.data_pipeline import PROCESSED_DIR, load_splits
from src.features import ChurnFeatureBuilder

pytestmark = pytest.mark.skipif(not MODEL_PATH.exists(), reason="run `python -m src.train` first")


@pytest.fixture(scope="module")
def service():
    return ModelService().load()


@pytest.fixture(scope="module")
def test_df():
    return pd.read_csv(PROCESSED_DIR / "test.csv")


def test_splits_are_disjoint_and_stratified():
    train, val, test = load_splits()
    ids = [set(p[ID_COL]) for p in (train, val, test)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    rates = [p[TARGET_COL].mean() for p in (train, val, test)]
    assert max(rates) - min(rates) < 0.01


def test_preprocessing_fitted_on_train_only():
    leak = json.loads(METADATA_PATH.read_text())["leakage_check"]
    assert leak["fitted_on_train_only"] is True


def test_feature_builder_is_stateless(test_df):
    fb = ChurnFeatureBuilder()
    a = fb.fit(test_df.head(5)).transform(test_df.head(20))
    b = fb.fit(test_df.tail(500)).transform(test_df.head(20))
    pd.testing.assert_frame_equal(a, b)


def test_probabilities_valid_and_deterministic(service, test_df):
    p1, labels, used, thr = service.score_frame(test_df[RAW_FEATURE_COLS])
    p2, *_ = service.score_frame(test_df[RAW_FEATURE_COLS])
    assert used == "model" and np.all((p1 >= 0) & (p1 <= 1))
    np.testing.assert_array_equal(p1, p2)
    np.testing.assert_array_equal(labels, p1 >= thr)


def test_single_row_matches_batch(service, test_df):
    batch, *_ = service.score_frame(test_df[RAW_FEATURE_COLS].head(50))
    singles = [service.score_frame(test_df[RAW_FEATURE_COLS].iloc[[i]])[0][0] for i in range(50)]
    np.testing.assert_allclose(batch, singles, rtol=1e-9)


def test_fallback_when_forced(service, test_df, monkeypatch):
    monkeypatch.setenv("CHURN_FORCE_FALLBACK", "1")
    proba, _, used, _ = service.score_frame(test_df[RAW_FEATURE_COLS].head(10))
    assert used == "heuristic_fallback" and np.all((proba >= 0) & (proba <= 1))


def test_fallback_when_model_file_missing(tmp_path, test_df):
    broken = ModelService(model_path=str(tmp_path / "missing.joblib")).load()
    assert broken.model is None and broken.load_error
    _, _, used, _ = broken.score_frame(test_df[RAW_FEATURE_COLS].head(3))
    assert used == "heuristic_fallback"


def test_batch_cli_writes_ids_and_rejects_bad_rows(tmp_path, test_df):
    df = test_df.head(20).copy()
    df.loc[3, "tenure"] = -10          # invalid -> rejected, job continues
    df.loc[5, "Contract"] = "Weekly"   # unseen -> still scored
    src, out = tmp_path / "in.csv", tmp_path / "out.csv"
    df.to_csv(src, index=False)
    summary = run(src, out)
    scored = pd.read_csv(out)
    assert summary["scored_rows"] == 19 and summary["rejected_rows"] == 1
    assert set(scored[ID_COL]) == set(df[ID_COL]) - {df.loc[3, ID_COL]}
    assert out.with_suffix(".rejected.csv").exists()
