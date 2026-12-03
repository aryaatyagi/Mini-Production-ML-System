"""Central configuration: paths, column lists, split ratios and seeds.

Keeping these in one module means training, serving, batch scoring and
monitoring all read the same definitions (one source of truth).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"

RAW_DATA_PATH = DATA_DIR / "telco_churn.csv"
DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

MODEL_PATH = ARTIFACT_DIR / "churn_model.joblib"
BASELINE_PATH = ARTIFACT_DIR / "baseline_logreg.joblib"
METADATA_PATH = ARTIFACT_DIR / "model_metadata.json"
REFERENCE_PROFILE_PATH = ARTIFACT_DIR / "reference_profile.json"

ID_COL = "customerID"
TARGET_COL = "Churn"

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY_NUMERIC_COLS = ["SeniorCitizen"]
CATEGORICAL_COLS = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
RAW_FEATURE_COLS = NUMERIC_COLS + BINARY_NUMERIC_COLS + CATEGORICAL_COLS

# Engineered features (created by src.features.ChurnFeatureBuilder)
ENGINEERED_NUMERIC_COLS = ["avg_monthly_spend", "charge_gap", "num_addon_services"]
ENGINEERED_CATEGORICAL_COLS = ["tenure_bucket"]

RANDOM_STATE = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15  # fraction of the full dataset
