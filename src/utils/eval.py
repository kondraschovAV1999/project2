from collections.abc import Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

DEFAULT_THRESHOLD = 0.5


def log_loss_score(y_true, y_prob) -> float:
    return log_loss(y_true, y_prob, labels=[0, 1])


def binarize(y_prob, threshold: float = DEFAULT_THRESHOLD) -> np.ndarray:
    return (np.asarray(y_prob) >= threshold).astype(int)


def binary_metrics(y_true, y_bin) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_bin)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_bin)),
        "precision": float(precision_score(y_true, y_bin, zero_division=0)),
        "recall": float(recall_score(y_true, y_bin, zero_division=0)),
        "f1": float(f1_score(y_true, y_bin, zero_division=0)),
    }


def score_model(y_true, y_prob, threshold: float = DEFAULT_THRESHOLD) -> dict:
    metrics = {
        "log_loss": log_loss_score(y_true, y_prob),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
    }
    metrics.update(binary_metrics(y_true, binarize(y_prob, threshold)))
    return metrics


def compare_table(scores: Mapping[str, Mapping[str, float]]) -> pd.DataFrame:
    rows = [{"model": name, **metrics} for name, metrics in scores.items()]
    return pd.DataFrame(rows).sort_values("log_loss").reset_index(drop=True)
