"""Metric calculations, threshold selection and evaluation plots.

Why these metrics (churn, ~26.5% positives):
  * PR-AUC (average precision) - threshold-free and focused on the positive
    (churner) class; unlike ROC-AUC it is not flattered by the many easy
    negatives.
  * Recall @ Precision >= 0.60 - the business question: "if we accept that at
    most 4 in 10 retention offers go to customers who would have stayed, what
    share of real churners do we reach?"
  * F1-macro - balances performance on churners and stayers at the chosen
    operating threshold.
  * ROC-AUC and Brier score are reported for completeness (ranking quality and
    probability quality). Plain accuracy is reported only to show why it is
    misleading: predicting "no churn" for everyone already scores ~73.5%.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
    f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score,
)

TARGET_PRECISION = 0.60


def recall_at_precision(y_true, scores, min_precision=TARGET_PRECISION) -> float:
    precision, recall, _ = precision_recall_curve(y_true, scores)
    ok = precision >= min_precision
    return float(recall[ok].max()) if ok.any() else 0.0


def best_f1_threshold(y_true, scores) -> float:
    """Pick the probability cut-off that maximises churn-class F1 (on validation)."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])


def compute_metrics(y_true, scores, threshold: float) -> dict:
    y_pred = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "pr_auc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "recall_at_p60": recall_at_precision(y_true, scores),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "f1_churn": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "brier": float(brier_score_loss(y_true, np.clip(scores, 0, 1))),
        "threshold": float(threshold),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def plot_pr_curves(curves: dict, path, title: str):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for name, (y, s) in curves.items():
        p, r, _ = precision_recall_curve(y, s)
        ax.plot(r, p, label=f"{name} (AP={average_precision_score(y, s):.3f})", lw=1.6)
    base = np.mean(next(iter(curves.values()))[0])
    ax.axhline(base, ls="--", c="grey", lw=1, label=f"Chance (prevalence={base:.3f})")
    ax.set_xlabel("Recall (share of churners caught)")
    ax.set_ylabel("Precision (share of flags that churn)")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="upper right")
    ax.set_xlim(0, 1), ax.set_ylim(0, 1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_confusion(conf: dict, path, title: str):
    m = np.array([[conf["tn"], conf["fp"]], [conf["fn"], conf["tp"]]])
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(m, cmap="Blues")
    for (i, j), v in np.ndenumerate(m):
        ax.text(j, i, str(v), ha="center", va="center",
                color="white" if v > m.max() / 2 else "black", fontsize=12)
    ax.set_xticks([0, 1], ["Pred stay", "Pred churn"])
    ax.set_yticks([0, 1], ["Actual stay", "Actual churn"])
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
