import json

import pandas as pd
import pytest

from monitoring.drift import decide, drift_report, psi, simulate_drift
from src.config import REFERENCE_PROFILE_PATH
from src.data_pipeline import PROCESSED_DIR

pytestmark = pytest.mark.skipif(not REFERENCE_PROFILE_PATH.exists(), reason="run `python -m src.train` first")


def test_psi_identical_is_zero_and_shift_is_positive():
    assert psi([0.25, 0.25, 0.5], [0.25, 0.25, 0.5]) == pytest.approx(0.0, abs=1e-9)
    assert psi([0.4, 0.35, 0.25], [0.25, 0.35, 0.4]) > 0.1


def test_no_drift_on_held_out_test():
    profile = json.loads(REFERENCE_PROFILE_PATH.read_text())
    test = pd.read_csv(PROCESSED_DIR / "test.csv")
    decision = decide(drift_report(profile, test), profile)
    assert decision["actions"] == ["NO_ACTION"]


def test_simulated_drift_separates_data_bugs_from_drift():
    profile = json.loads(REFERENCE_PROFILE_PATH.read_text())
    drifted = simulate_drift(pd.read_csv(PROCESSED_DIR / "test.csv"))
    decision = decide(drift_report(profile, drifted), profile)
    dq = " ".join(decision["data_quality_issues"])
    assert "TotalCharges" in dq and "PaymentMethod" in dq
    assert "MonthlyCharges" in decision["drift_alert_features"]
    assert decision["actions"][0].startswith("DATA_QUALITY_INCIDENT")
