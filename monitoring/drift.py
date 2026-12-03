"""Feature and prediction drift monitoring (PSI, KS, chi-square).

The reference profile is built from the TRAINING partition at train time and
saved to artifacts/reference_profile.json. In production, a scheduled job
would compare each day's scored requests against it.

Run a demo:
    python -m monitoring.drift --current data/processed/test.csv
    python -m monitoring.drift --current data/processed/test.csv --simulate
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.config import (
    BINARY_NUMERIC_COLS, CATEGORICAL_COLS, NUMERIC_COLS, RANDOM_STATE,
    REFERENCE_PROFILE_PATH, REPORT_DIR,
)

EPS = 1e-4
PSI_WARN, PSI_ALERT = 0.10, 0.25          # stable < 0.10 <= moderate < 0.25 <= major
KS_P_VALUE, KS_MIN_STAT = 0.01, 0.10      # need significance AND effect size
CHI2_P_VALUE = 0.01
MISSING_RATE_JUMP = 0.02    # +2 percentage points of nulls vs. reference
UNSEEN_RATE_MAX = 0.01      # >1% of rows with categories never seen in training
MISSING, UNSEEN = "__missing__", "__unseen__"
DRIFT_NUMERIC = NUMERIC_COLS
DRIFT_CATEGORICAL = CATEGORICAL_COLS + BINARY_NUMERIC_COLS
KS_SAMPLE = 2000


# ---------------------------------------------------------------- profiling
def _numeric_edges(values: pd.Series, n_bins: int = 10) -> list[float]:
    qs = np.unique(np.nanquantile(values.dropna(), np.linspace(0, 1, n_bins + 1))[1:-1])
    return [-np.inf, *qs.tolist(), np.inf]


def _numeric_props(values: pd.Series, edges: list[float]) -> list[float]:
    v = pd.to_numeric(values, errors="coerce")
    counts = np.histogram(v.dropna(), bins=edges)[0].tolist() + [int(v.isna().sum())]
    total = max(len(v), 1)
    return [c / total for c in counts]  # last bucket = missing share


def _categorical_props(values: pd.Series, categories: list[str]) -> list[float]:
    v = values.astype("object").where(values.notna(), MISSING).astype(str)
    total = max(len(v), 1)
    known = [float((v == c).sum()) / total for c in categories]
    unseen = float((~v.isin(categories)).sum()) / total
    return known + [unseen]


def build_reference_profile(train_X: pd.DataFrame, train_scores: np.ndarray) -> dict:
    rng = np.random.default_rng(RANDOM_STATE)
    profile = {"numeric": {}, "categorical": {}, "n_reference_rows": len(train_X)}
    for col in DRIFT_NUMERIC:
        v = pd.to_numeric(train_X[col], errors="coerce")
        edges = _numeric_edges(v)
        sample = v.dropna().to_numpy()
        sample = rng.choice(sample, size=min(KS_SAMPLE, len(sample)), replace=False)
        profile["numeric"][col] = {
            "edges": edges, "props": _numeric_props(v, edges),
            "min": float(v.min()), "max": float(v.max()),
            "ks_sample": np.round(sample, 3).tolist(),
        }
    for col in DRIFT_CATEGORICAL:
        v = train_X[col].astype("object").where(train_X[col].notna(), MISSING).astype(str)
        cats = sorted(v.unique().tolist())
        profile["categorical"][col] = {"categories": cats, "props": _categorical_props(train_X[col], cats)}
    score_edges = np.unique(np.quantile(train_scores, np.linspace(0, 1, 11))[1:-1]).tolist()
    profile["prediction"] = {"edges": [-np.inf, *score_edges, np.inf],
                             "props": (np.histogram(train_scores, [-np.inf, *score_edges, np.inf])[0]
                                       / len(train_scores)).tolist()}
    return profile


# ---------------------------------------------------------------- metrics
def psi(expected: list[float], actual: list[float]) -> float:
    e = np.clip(np.asarray(expected, float), EPS, None)
    a = np.clip(np.asarray(actual, float), EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_level(value: float) -> str:
    return "ALERT" if value >= PSI_ALERT else "WARN" if value >= PSI_WARN else "OK"


def drift_report(profile: dict, current: pd.DataFrame, current_scores: np.ndarray | None = None) -> pd.DataFrame:
    rows = []
    for col, ref in profile["numeric"].items():
        cur = pd.to_numeric(current[col], errors="coerce")
        value = psi(ref["props"], _numeric_props(cur, ref["edges"]))
        ks = stats.ks_2samp(np.asarray(ref["ks_sample"]), cur.dropna().to_numpy())
        ks_flag = ks.pvalue < KS_P_VALUE and ks.statistic >= KS_MIN_STAT
        rows.append({"feature": col, "type": "numeric", "psi": value, "psi_level": psi_level(value),
                     "test": "KS", "statistic": ks.statistic, "p_value": ks.pvalue,
                     "test_flag": ks_flag, "missing_rate": float(cur.isna().mean())})
    for col, ref in profile["categorical"].items():
        cur_props = _categorical_props(current[col], ref["categories"])
        value = psi(ref["props"], cur_props)
        n = len(current)
        observed = np.asarray(cur_props) * n
        expected = np.clip(np.asarray(ref["props"]), EPS, None)
        expected = expected / expected.sum() * n
        chi = stats.chisquare(observed, expected)
        rows.append({"feature": col, "type": "categorical", "psi": value, "psi_level": psi_level(value),
                     "test": "Chi2", "statistic": chi.statistic, "p_value": chi.pvalue,
                     "test_flag": bool(chi.pvalue < CHI2_P_VALUE), "unseen_rate": cur_props[-1]})
    if current_scores is not None:
        pr = profile["prediction"]
        cur = (np.histogram(current_scores, pr["edges"])[0] / len(current_scores)).tolist()
        value = psi(pr["props"], cur)
        rows.append({"feature": "prediction_score", "type": "prediction", "psi": value,
                     "psi_level": psi_level(value), "test": "-", "statistic": np.nan,
                     "p_value": np.nan, "test_flag": value >= PSI_ALERT})
    return pd.DataFrame(rows)


def decide(report: pd.DataFrame, profile: dict) -> dict:
    """Turn a drift report into an operational decision.

    Data-quality breaks (null spikes, unseen categories) are separated from
    genuine distribution drift: retraining on a broken feed would bake the bug
    into the model, so a data incident is fixed first.
    """
    feats = report[report["type"] != "prediction"].copy()
    dq = []
    for _, r in feats.iterrows():
        if r["type"] == "numeric":
            ref_missing = profile["numeric"][r["feature"]]["props"][-1]
            if r["missing_rate"] - ref_missing > MISSING_RATE_JUMP:
                dq.append(f"{r['feature']}: missing rate {r['missing_rate']:.1%} (ref {ref_missing:.1%})")
        elif r.get("unseen_rate", 0) > UNSEEN_RATE_MAX:
            dq.append(f"{r['feature']}: {r['unseen_rate']:.1%} unseen categories")
    dq_features = {d.split(":")[0] for d in dq}
    drift = feats[~feats["feature"].isin(dq_features)]
    alerts = drift[drift["psi_level"] == "ALERT"]["feature"].tolist()
    warns = drift[drift["psi_level"] == "WARN"]["feature"].tolist()
    pred = report[report["type"] == "prediction"]
    pred_psi = float(pred["psi"].iloc[0]) if len(pred) else 0.0

    actions = []
    if dq:
        actions.append("DATA_QUALITY_INCIDENT: page data on-call, fix/quarantine upstream feed; "
                       "do NOT retrain on this data")
    if len(alerts) >= 2 or pred_psi >= PSI_ALERT:
        actions.append("TRIGGER_RETRAIN_PIPELINE (challenger must beat champion on fresh labels)")
    elif alerts or warns:
        actions.append("INVESTIGATE_DRIFT: confirm business cause (pricing, promo), watch 3-5 windows, "
                       "check recall when labels arrive")
    if not actions:
        actions.append("NO_ACTION")
    return {"data_quality_issues": dq, "drift_alert_features": alerts, "drift_warn_features": warns,
            "prediction_psi": round(pred_psi, 4), "actions": actions}


def simulate_drift(df: pd.DataFrame, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Synthetic 'next quarter' batch: price rise, contract mix shift, upstream nulls."""
    rng = np.random.default_rng(seed)
    d = df.copy()
    d["MonthlyCharges"] = d["MonthlyCharges"] * 1.25                     # 25% price increase
    flip = (d["Contract"] != "Month-to-month") & (rng.random(len(d)) < 0.35)
    d.loc[flip, "Contract"] = "Month-to-month"                           # promo ended
    null = rng.random(len(d)) < 0.08
    d.loc[null, "TotalCharges"] = np.nan                                  # upstream null bug
    new_pay = rng.random(len(d)) < 0.10
    d.loc[new_pay, "PaymentMethod"] = "UPI"                              # unseen category
    return d


def main():
    import joblib
    from src.config import MODEL_PATH, RAW_FEATURE_COLS

    p = argparse.ArgumentParser(description="Drift report against the training reference profile")
    p.add_argument("--current", required=True, type=Path)
    p.add_argument("--simulate", action="store_true", help="apply synthetic drift to --current")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    profile = json.loads(REFERENCE_PROFILE_PATH.read_text())
    current = pd.read_csv(args.current)
    if args.simulate:
        current = simulate_drift(current)
    model = joblib.load(MODEL_PATH)
    scores = model.predict_proba(current[RAW_FEATURE_COLS])[:, 1]
    report = drift_report(profile, current, scores)
    decision = decide(report, profile)
    pd.set_option("display.width", 160)
    print(report[["feature", "type", "psi", "psi_level", "test", "statistic", "p_value", "test_flag"]]
          .round(4).to_string(index=False))
    print(json.dumps(decision, indent=2))
    out = args.out or REPORT_DIR / ("drift_simulated.csv" if args.simulate else "drift_test.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(out, index=False)
    out.with_suffix(".json").write_text(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
