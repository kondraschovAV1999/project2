"""Train and evaluate classical ML models on the whole labeled dataset.

Uses a stratified train/test split (default 80/20) over all of train.csv.
JEV is excluded: too expensive on ~1M users.

Run:

    python -m src.full_ml
    python -m src.full_ml --test-size 0.2 --seed 42
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split

from src.models.classical import classical_models, dummy_models
from src.utils.data import TRAIN_PATH, load
from src.utils.eval import score_model
from src.utils.features import aggregate, engineer_features

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data" / "output" / "full_ml"

load_dotenv(ROOT / ".env")


def _load_labels() -> pd.DataFrame:
    """All (msno, is_churn) labels from train.csv."""
    with duckdb.connect() as con:
        return con.execute(
            f"SELECT msno, is_churn FROM read_csv_auto('{TRAIN_PATH}')"
        ).df()


def _fit_predict(model, X_train, y_train, X_test):
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    y_prob = model.predict_proba(X_test)
    test_time = time.perf_counter() - t0

    return np.asarray(y_prob, dtype=float), train_time, test_time


def run_full_ml(
    test_size: float = 0.2,
    seed: int = 42,
    cutoff_date: str = "2017-01-31",
    output_dir: Path = OUTPUT_DIR,
    verbose: bool = True,
) -> pd.DataFrame:
    """Train/evaluate ML models on the full dataset with a stratified split."""
    labels = _load_labels()
    msnos = labels["msno"].tolist()
    y = labels["is_churn"].to_numpy()

    train_idx, test_idx = train_test_split(
        np.arange(len(msnos)),
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )
    train_msnos = [msnos[i] for i in train_idx]
    test_msnos = [msnos[i] for i in test_idx]

    if verbose:
        print(
            f"Full dataset: {len(msnos):,} users; "
            f"train {len(train_msnos):,} / test {len(test_msnos):,}"
        )

    X_train = aggregate(engineer_features(load(train_msnos, cutoff_date), cutoff_date))
    X_test = aggregate(engineer_features(load(test_msnos, cutoff_date), cutoff_date))

    y_train = labels.set_index("msno")["is_churn"].reindex(X_train.index)
    y_test = labels.set_index("msno")["is_churn"].reindex(X_test.index)

    models = (
        classical_models(random_state=seed, tune_threshold=True, cv=5)
        + dummy_models(random_state=seed)
    )

    rows: list[dict] = []
    for model in models:
        y_prob, train_time, test_time = _fit_predict(model, X_train, y_train, X_test)
        scores = score_model(y_test.values, y_prob, threshold=model.threshold_)
        rows.append(
            {
                "model": model.name,
                "threshold": model.threshold_,
                "train_time_s": train_time,
                "test_time_s": test_time,
                **scores,
            }
        )
        if verbose:
            print(
                f"{model.name:<22} f1={scores['f1']:.3f} "
                f"pr_auc={scores['pr_auc']:.3f} roc_auc={scores['roc_auc']:.3f}"
            )

    table = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_dir / "metrics.csv", index=False)

    return table


def main() -> None:
    parser = argparse.ArgumentParser(description="Full-dataset ML baseline.")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cutoff", default="2017-01-31")
    args = parser.parse_args()

    table = run_full_ml(
        test_size=args.test_size,
        seed=args.seed,
        cutoff_date=args.cutoff,
    )
    print("\n" + table.sort_values("log_loss").to_string(index=False))
    print(f"\nSaved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
