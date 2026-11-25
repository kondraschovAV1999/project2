from collections.abc import Mapping

import pandas as pd
from sklearn.metrics import log_loss


def log_loss_score(y_true, y_pred) -> float:
    return log_loss(y_true, y_pred, labels=[0, 1])


def compare_table(scores: Mapping[str, float]) -> pd.DataFrame:
    rows = [{"model": name, "log_loss": value} for name, value in scores.items()]
    return pd.DataFrame(rows).sort_values("log_loss").reset_index(drop=True)
