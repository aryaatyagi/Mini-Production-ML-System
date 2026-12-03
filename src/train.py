"""Train baselines + LightGBM, tune the decision threshold, export artifacts.

Run:  python -m src.train
Leakage rules enforced here:
  * every learned transform (imputer, scaler, one-hot encoder) sits inside one
    sklearn Pipeline that is fitted on the TRAIN split only;
  * hyperparameters are tuned with stratified 5-fold CV inside TRAIN only;
  * the decision threshold is chosen on VALIDATION only;
  * TEST is scored exactly once, at the end, for the final report.
"""
from __future__ import annotations

import json
import logging
import platform
import time
from datetime import datetime, timezone

import joblib
import lightgbm
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from lightgbm import LGBMClassifier  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402

from monitoring.drift import build_reference_profile  # noqa: E402
from src.config import (  # noqa: E402
    ARTIFACT_DIR, BASELINE_PATH, BINARY_NUMERIC_COLS, CATEGORICAL_COLS,
    ENGINEERED_CATEGORICAL_COLS, ENGINEERED_NUMERIC_COLS, METADATA_PATH, MODEL_PATH,
    NUMERIC_COLS, RANDOM_STATE, RAW_FEATURE_COLS, REFERENCE_PROFILE_PATH, REPORT_DIR,
    TARGET_COL,
)
from src.data_pipeline import load_splits  # noqa: E402
from src.evaluate import (  # noqa: E402
    best_f1_threshold, compute_metrics, plot_confusion, plot_pr_curves,
)
from src.features import ChurnFeatureBuilder  # noqa: E402
from src.heuristic import HEURISTIC_THRESHOLD, heuristic_scores  # noqa: E402

log = logging.getLogger("train")
NUM_FEATURES = NUMERIC_COLS + BINARY_NUMERIC_COLS + ENGINEERED_NUMERIC_COLS
CAT_FEATURES = CATEGORICAL_COLS + ENGINEERED_CATEGORICAL_COLS
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
PRIMARY_MODEL = "LightGBM (class-weighted)"


def paired_bootstrap_ci(y, s_a, s_b, n_boot: int = 2000) -> tuple[float, float]:
    """95% CI of PR-AUC(a) - PR-AUC(b) on the same resampled rows."""
    from sklearn.metrics import average_precision_score
    rng = np.random.default_rng(RANDOM_STATE)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        diffs.append(average_precision_score(y[idx], s_a[idx]) - average_precision_score(y[idx], s_b[idx]))
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", numeric, NUM_FEATURES), ("cat", categorical, CAT_FEATURES)],
                             verbose_feature_names_out=False)


def make_pipeline(model) -> Pipeline:
    return Pipeline([("features", ChurnFeatureBuilder()),
                     ("preprocess", build_preprocessor()),
                     ("model", model)])


def tune_logreg(X, y) -> Pipeline:
    search = GridSearchCV(
        make_pipeline(LogisticRegression(class_weight="balanced", max_iter=2000)),
        {"model__C": [0.01, 0.1, 1.0, 10.0]}, scoring="average_precision", cv=CV, n_jobs=-1)
    search.fit(X, y)
    log.info("LogReg best C=%s CV PR-AUC=%.4f", search.best_params_["model__C"], search.best_score_)
    return search.best_estimator_


def tune_lgbm(X, y, weighted: bool) -> tuple[Pipeline, dict]:
    pos_weight = float((y == 0).sum() / (y == 1).sum()) if weighted else 1.0
    base = LGBMClassifier(objective="binary", scale_pos_weight=pos_weight, subsample_freq=1,
                          random_state=RANDOM_STATE, n_jobs=1, verbose=-1)
    grid = {
        "model__n_estimators": [100, 200, 400, 600],
        "model__learning_rate": [0.02, 0.05, 0.1],
        "model__num_leaves": [7, 15, 31],
        "model__max_depth": [-1, 3, 5],
        "model__min_child_samples": [10, 20, 40, 80],
        "model__subsample": [0.7, 0.85, 1.0],
        "model__colsample_bytree": [0.6, 0.8, 1.0],
        "model__reg_lambda": [0.0, 1.0, 5.0],
    }
    search = RandomizedSearchCV(make_pipeline(base), grid, n_iter=40, scoring="average_precision",
                                cv=CV, random_state=RANDOM_STATE, n_jobs=-1)
    search.fit(X, y)
    log.info("LGBM(weighted=%s) CV PR-AUC=%.4f params=%s", weighted, search.best_score_, search.best_params_)
    info = {"cv_pr_auc": float(search.best_score_), "scale_pos_weight": pos_weight,
            "best_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()}}
    return search.best_estimator_, info


def feature_importance_plot(pipe: Pipeline, path) -> list[dict]:
    names = pipe.named_steps["preprocess"].get_feature_names_out()
    model = pipe.named_steps["model"]
    if hasattr(model, "booster_"):
        imp = model.booster_.feature_importance(importance_type="gain")
        label = "LightGBM gain"
    else:
        imp = np.abs(model.coef_.ravel())
        label = "|coefficient|"
    order = np.argsort(imp)[::-1][:12]
    top = [{"feature": str(names[i]), "importance": float(imp[i])} for i in order]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh([t["feature"] for t in top][::-1], [t["importance"] for t in top][::-1], color="#3b6ea5")
    ax.set_xlabel(label)
    ax.set_title("Top 12 features (final model)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return top


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ARTIFACT_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    train, val, test = load_splits()
    Xtr, ytr = train[RAW_FEATURE_COLS], train[TARGET_COL].to_numpy()
    Xva, yva = val[RAW_FEATURE_COLS], val[TARGET_COL].to_numpy()
    Xte, yte = test[RAW_FEATURE_COLS], test[TARGET_COL].to_numpy()

    t0 = time.perf_counter()
    candidates: dict[str, dict] = {}

    dummy = make_pipeline(DummyClassifier(strategy="prior")).fit(Xtr, ytr)
    candidates["Dummy (prior)"] = {"pipe": dummy, "threshold": 0.5}
    candidates["Heuristic rule"] = {"pipe": None, "threshold": HEURISTIC_THRESHOLD}
    candidates["LogReg (balanced)"] = {"pipe": tune_logreg(Xtr, ytr)}
    lgb_plain, info_plain = tune_lgbm(Xtr, ytr, weighted=False)
    candidates["LightGBM (unweighted)"] = {"pipe": lgb_plain, "info": info_plain}
    lgb_w, info_w = tune_lgbm(Xtr, ytr, weighted=True)
    candidates["LightGBM (class-weighted)"] = {"pipe": lgb_w, "info": info_w}
    train_seconds = time.perf_counter() - t0

    def scores(name, X):
        c = candidates[name]
        return heuristic_scores(X) if c["pipe"] is None else c["pipe"].predict_proba(X)[:, 1]

    results = {}
    for name, c in candidates.items():
        s_val = scores(name, Xva)
        if "threshold" not in c:                      # learned models: tune on validation
            c["threshold"] = best_f1_threshold(yva, s_val)
        results[name] = {"val": compute_metrics(yva, s_val, c["threshold"])}
        if name == "LightGBM (unweighted)":           # ablation: what a naive 0.5 cut-off gives
            results[name]["val_at_0.5"] = compute_metrics(yva, s_val, 0.5)

    learned = ["LogReg (balanced)", "LightGBM (unweighted)", "LightGBM (class-weighted)"]
    best_val = max(learned, key=lambda n: results[n]["val"]["pr_auc"])
    # Pre-specified primary model; only replaced if another model is
    # *significantly* better on validation (paired bootstrap of PR-AUC diff).
    selection = {"primary": PRIMARY_MODEL, "best_on_val": best_val}
    if best_val == PRIMARY_MODEL:
        final_name = PRIMARY_MODEL
    else:
        lo, hi = paired_bootstrap_ci(yva, scores(best_val, Xva), scores(PRIMARY_MODEL, Xva))
        selection["val_pr_auc_diff_ci95"] = [lo, hi]
        final_name = best_val if lo > 0 else PRIMARY_MODEL
    selection["final"] = final_name
    log.info("Model selection: %s", selection)

    for name in candidates:                           # TEST touched once, at the end
        results[name]["test"] = compute_metrics(yte, scores(name, Xte), candidates[name]["threshold"])

    final = candidates[final_name]["pipe"]
    joblib.dump(final, MODEL_PATH)
    joblib.dump(candidates["LogReg (balanced)"]["pipe"], BASELINE_PATH)

    # Leakage self-check: fitted imputer median must equal the TRAIN median
    num_imputer = final.named_steps["preprocess"].named_transformers_["num"].named_steps["impute"]
    tc_idx = NUM_FEATURES.index("TotalCharges")
    leak_check = {
        "imputer_median_TotalCharges": float(num_imputer.statistics_[tc_idx]),
        "train_median_TotalCharges": float(Xtr["TotalCharges"].median()),
        "full_data_median_TotalCharges": float(pd.concat([Xtr, Xva, Xte])["TotalCharges"].median()),
    }
    leak_check["fitted_on_train_only"] = bool(np.isclose(
        leak_check["imputer_median_TotalCharges"], leak_check["train_median_TotalCharges"]))

    # Plots
    plot_pr_curves({n: (yte, scores(n, Xte)) for n in ["Heuristic rule", "LogReg (balanced)",
                                                         "LightGBM (unweighted)", "LightGBM (class-weighted)"]},
                   REPORT_DIR / "pr_curves_test.png", "Precision-Recall curves (test set)")
    plot_confusion(results[final_name]["test"]["confusion"], REPORT_DIR / "confusion_test.png",
                   f"{final_name}\nthreshold={candidates[final_name]['threshold']:.3f} (test)")
    top_features = feature_importance_plot(final, REPORT_DIR / "feature_importance.png")

    # Reference profile for drift monitoring (built from TRAIN only)
    profile = build_reference_profile(Xtr, final.predict_proba(Xtr)[:, 1])
    REFERENCE_PROFILE_PATH.write_text(json.dumps(profile))

    known_categories = {c: sorted(Xtr[c].dropna().astype(str).unique().tolist()) for c in CATEGORICAL_COLS}
    numeric_ranges = {c: [float(Xtr[c].min()), float(Xtr[c].max())] for c in NUMERIC_COLS}
    metadata = {
        "model_name": final_name,
        "model_version": datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "decision_threshold": candidates[final_name]["threshold"],
        "train_rows": len(train), "val_rows": len(val), "test_rows": len(test),
        "train_seconds_all_candidates": round(train_seconds, 1),
        "feature_columns": RAW_FEATURE_COLS,
        "known_categories": known_categories,
        "numeric_training_ranges": numeric_ranges,
        "tuning": {n: candidates[n].get("info") for n in learned if candidates[n].get("info")},
        "model_selection": selection,
        "logreg_C": float(candidates["LogReg (balanced)"]["pipe"].named_steps["model"].C),
        "leakage_check": leak_check,
        "top_features": top_features,
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "lightgbm": lightgbm.__version__, "pandas": pd.__version__, "numpy": np.__version__},
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2))
    (REPORT_DIR / "metrics.json").write_text(json.dumps(
        {"final_model": final_name, "selection": selection, "results": results}, indent=2))

    rows = []
    for name, r in results.items():
        for split in ("val", "test"):
            m = r[split]
            rows.append([name, split, m["pr_auc"], m["roc_auc"], m["recall_at_p60"], m["f1_macro"],
                         m["precision"], m["recall"], m["accuracy"], m["threshold"]])
    table = pd.DataFrame(rows, columns=["model", "split", "PR-AUC", "ROC-AUC", "Rec@P60", "F1-macro",
                                        "Prec", "Recall", "Acc", "thr"])
    print(table.round(3).to_string(index=False))
    print("Leakage check:", leak_check)
    print("Final model:", final_name, "threshold:", round(candidates[final_name]["threshold"], 4))


if __name__ == "__main__":
    main()
