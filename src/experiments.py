"""Experiment suite for the churn-prediction study.

Runs the matrix defined in ``src/experiments.md`` and writes everything needed
for later analysis to ``data/output/experiments/``:

  - ``metrics.csv``         one row per (experiment, seed, model)
  - ``summary.csv``         mean ± std across seeds, per (experiment, model)
  - ``config.json``         run metadata (cutoff, churn ratio, experiment list)
  - ``predictions/*.csv``   one file per (experiment, seed): per-user
                            probabilities, labels, predictions, thresholds

JEV raw predictions are shared across experiments via a single cache, so each
distinct payload is only ever sent to the API once per (seed, users).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from src.models.classical import classical_models, dummy_models
from src.models.jev import JevModel
from src.utils.data import DEFAULT_CHURN_RATIO, load, sample_splits
from src.utils.eval import score_model
from src.utils.features import aggregate, engineer_features

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data" / "output" / "experiments" / "v2"

load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class JevSpec:
    """JEV configuration for one experiment."""

    calibrate: bool = True
    include_aggregated: bool = True
    include_transactions: bool = False
    include_choice: bool = False
    tune_threshold: bool = True


@dataclass(frozen=True)
class Experiment:
    id: str
    train_size: int
    test_size: int
    jev: JevSpec
    seeds: tuple[int, ...]
    include_classical: bool = False
    description: str = ""


SMALL_SEEDS = (0, 1, 2, 3, 4)
LARGE_SEEDS = (42,)

# Default JEV config for size experiments: "fair" (plain) comparison.
# Aggregation + threshold tuning only; no calibration, no transactions.
SIZE_JEV_FAIR = JevSpec(calibrate=False, tune_threshold=True)


def parse_size_jev(spec: str) -> JevSpec:
    """Parse a comma-separated component list into a JevSpec.

    Example: ``"calibration,transactions,threshold"`` enables those three and
    disables aggregation. Used to configure the JEV variant for size
    experiments (e.g. the best option found by the ablation study).
    """
    enabled = {p.strip().lower() for p in spec.split(",") if p.strip()}
    return JevSpec(
        calibrate="calibration" in enabled,
        tune_threshold="threshold" in enabled,
        include_aggregated="aggregation" in enabled,
        include_transactions="transactions" in enabled,
    )


def _exp(exp_id, train, test, jev, seeds, include_classical=False, desc=""):
    return Experiment(exp_id, train, test, jev, seeds, include_classical, desc)


def build_experiments(size_jev: JevSpec | None = None) -> list[Experiment]:
    """Build the experiment matrix; ``size_jev`` sets JEV for size experiments."""
    size_jev = size_jev if size_jev is not None else SIZE_JEV_FAIR

    return [
        # --- JEV ablation: disable one component at a time ---
        # Baseline = everything on: calibration + threshold tuning + aggregation + transactions.
        _exp("1", 100, 200, JevSpec(calibrate=True, tune_threshold=True, include_aggregated=True, include_transactions=True), SMALL_SEEDS, desc="full system"),
        _exp("2", 100, 200, JevSpec(calibrate=False, tune_threshold=True, include_aggregated=True, include_transactions=True), SMALL_SEEDS, desc="calibration off"),
        _exp("3", 100, 200, JevSpec(calibrate=True, tune_threshold=False, include_aggregated=True, include_transactions=True), SMALL_SEEDS, desc="threshold tuning off"),
        _exp("4", 100, 200, JevSpec(calibrate=True, tune_threshold=True, include_aggregated=False, include_transactions=True), SMALL_SEEDS, desc="aggregation off"),
        _exp("5", 100, 200, JevSpec(calibrate=True, tune_threshold=True, include_aggregated=True, include_transactions=False), SMALL_SEEDS, desc="transactions off"),
        # --- Size / ML-comparison (JEV vs classical vs dummy) ---
        _exp("6", 50, 200, size_jev, SMALL_SEEDS, include_classical=True, desc="size 50"),
        _exp("7", 100, 400, size_jev, SMALL_SEEDS, include_classical=True, desc="size 100"),
        _exp("8", 200, 400, size_jev, SMALL_SEEDS, include_classical=True, desc="size 200"),
        _exp("9", 500, 1000, size_jev, LARGE_SEEDS, include_classical=True, desc="size 500"),
        _exp("10", 1000, 2000, size_jev, LARGE_SEEDS, include_classical=True, desc="size 1000"),
        # --- Component isolation: only one component active (separate from ablation) ---
        _exp("11", 100, 200, JevSpec(calibrate=True, tune_threshold=False, include_aggregated=False, include_transactions=False), SMALL_SEEDS, desc="only calibration"),
        _exp("12", 100, 200, JevSpec(calibrate=False, tune_threshold=True, include_aggregated=False, include_transactions=False), SMALL_SEEDS, desc="only threshold tuning"),
        _exp("13", 100, 200, JevSpec(calibrate=False, tune_threshold=False, include_aggregated=True, include_transactions=False), SMALL_SEEDS, desc="only aggregation"),
        _exp("14", 100, 200, JevSpec(calibrate=False, tune_threshold=False, include_aggregated=False, include_transactions=True), SMALL_SEEDS, desc="only transactions"),
    ]


EXPERIMENTS = build_experiments()


def _load_partition(train_size, test_size, seed, cutoff_date, churn_ratio):
    train_df, test_df = sample_splits(train_size, test_size, seed, churn_ratio)

    feat_train = engineer_features(
        load(train_df["msno"].tolist(), cutoff_date), cutoff_date
    )
    feat_test = engineer_features(
        load(test_df["msno"].tolist(), cutoff_date), cutoff_date
    )

    X_train = aggregate(feat_train)
    X_test = aggregate(feat_test)

    y_train = train_df.set_index("msno")["is_churn"].reindex(X_train.index)
    y_test = test_df.set_index("msno")["is_churn"].reindex(X_test.index)

    return X_train, y_train, X_test, y_test, feat_train, feat_test


def _fit_predict(model, X_train, y_train, X_test):
    """Fit and predict, returning (probs, train_time_s, test_time_s)."""
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    y_prob = model.predict_proba(X_test)
    test_time = time.perf_counter() - t0

    return np.asarray(y_prob, dtype=float), train_time, test_time


def _make_jev(jev: JevSpec, pred_cache: dict, choice_cache: dict) -> JevModel:
    return JevModel(
        calibrate=jev.calibrate,
        tune_threshold=jev.tune_threshold,
        include_aggregated=jev.include_aggregated,
        include_transactions=jev.include_transactions,
        include_choice=jev.include_choice,
        prediction_cache=pred_cache,
        choice_cache=choice_cache,
    )


def _row(
    exp: Experiment,
    seed: int,
    model_name: str,
    model_threshold: float,
    train_time: float,
    test_time: float,
    y_train,
    y_test,
    scores: dict,
) -> dict:
    n_train = len(y_train)
    n_test = len(y_test)

    return {
        "experiment": exp.id,
        "seed": seed,
        "model": model_name,
        "description": exp.description,
        "train_size": exp.train_size,
        "test_size": exp.test_size,
        "n_train": n_train,
        "n_test": n_test,
        "n_train_churn": int(y_train.sum()),
        "n_test_churn": int(y_test.sum()),
        "calibrate": exp.jev.calibrate if model_name == "jev" else None,
        "include_aggregated": exp.jev.include_aggregated if model_name == "jev" else None,
        "include_transactions": exp.jev.include_transactions if model_name == "jev" else None,
        "tune_threshold": exp.jev.tune_threshold if model_name == "jev" else None,
        "threshold": model_threshold,
        "train_time_s": train_time,
        "test_time_s": test_time,
        "train_time_per_point_s": train_time / max(1, n_train),
        "test_time_per_point_s": test_time / max(1, n_test),
        **scores,
    }


def _save_predictions(
    output_dir: Path,
    exp_id: str,
    seed: int,
    pred_rows: list[dict],
) -> None:
    """Write one per-user prediction file for a single (experiment, seed)."""
    pred_dir = output_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(pred_rows)
    df.to_csv(pred_dir / f"{exp_id}_{seed}.csv", index=False)


def _write_config(
    output_dir: Path,
    experiments: list[Experiment],
    cutoff_date: str,
    churn_ratio: float,
) -> None:
    config = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cutoff_date": cutoff_date,
        "churn_ratio": churn_ratio,
        "experiments": [
            {
                "id": e.id,
                "train_size": e.train_size,
                "test_size": e.test_size,
                "calibrate": e.jev.calibrate,
                "include_aggregated": e.jev.include_aggregated,
                "include_transactions": e.jev.include_transactions,
                "tune_threshold": e.jev.tune_threshold,
                "include_classical": e.include_classical,
                "seeds": list(e.seeds),
                "description": e.description,
            }
            for e in experiments
        ],
    }
    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )


def run_experiment(
    exp: Experiment,
    seed: int,
    cutoff_date: str,
    churn_ratio: float,
    pred_cache: dict,
    choice_cache: dict,
    output_dir: Path | None = None,
) -> list[dict]:
    """Run one experiment at one seed; return one metrics row per model.

    Also writes per-user predictions to ``output_dir/predictions/`` when
    ``output_dir`` is provided.
    """
    X_train, y_train, X_test, y_test, feat_train, feat_test = _load_partition(
        exp.train_size, exp.test_size, seed, cutoff_date, churn_ratio
    )

    msnos = list(X_test.index)
    y_true = y_test.values

    rows: list[dict] = []
    pred_rows: list[dict] = []

    def _record(model_name, prob, threshold, train_time, test_time, raw_prob=None):
        scores = score_model(y_true, prob, threshold=threshold)
        rows.append(
            _row(exp, seed, model_name, threshold, train_time, test_time, y_train, y_test, scores)
        )
        for i, msno in enumerate(msnos):
            pred_rows.append(
                {
                    "msno": msno,
                    "y_true": int(y_true[i]),
                    "model": model_name,
                    "prob": float(prob[i]),
                    "pred": int(prob[i] >= threshold),
                    "threshold": float(threshold),
                    "raw_prob": float(raw_prob[i]) if raw_prob is not None else None,
                }
            )

    # --- JEV ---
    jev = _make_jev(exp.jev, pred_cache, choice_cache)
    if exp.jev.include_transactions:
        jev.attach_transactions(pd.concat([feat_train, feat_test]))

    y_prob, train_time, test_time = _fit_predict(jev, X_train, y_train, X_test)
    _record("jev", y_prob, jev.threshold_, train_time, test_time, raw_prob=jev.last_raw_probs_)

    # --- Classical + dummy baselines ---
    if exp.include_classical:
        for model in classical_models(random_state=seed, tune_threshold=True, cv=5):
            y_prob, train_time, test_time = _fit_predict(model, X_train, y_train, X_test)
            _record(model.name, y_prob, model.threshold_, train_time, test_time)

        for model in dummy_models(random_state=seed):
            y_prob, train_time, test_time = _fit_predict(model, X_train, y_train, X_test)
            _record(model.name, y_prob, model.threshold_, train_time, test_time)

    if output_dir is not None:
        _save_predictions(output_dir, exp.id, seed, pred_rows)

    return rows


def _summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    """Mean and std across seeds, per (experiment, model)."""
    value_cols = [
        "threshold",
        "log_loss",
        "roc_auc",
        "pr_auc",
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "train_time_per_point_s",
        "test_time_per_point_s",
    ]
    group_cols = ["experiment", "model", "train_size", "test_size", "description"]

    grouped = metrics.groupby(group_cols, dropna=False)
    mean = grouped[value_cols].mean().add_suffix("_mean")
    std = grouped[value_cols].std().add_suffix("_std")

    return pd.concat([mean, std], axis=1).reset_index()


def run_all(
    cutoff_date: str = "2017-01-31",
    churn_ratio: float = DEFAULT_CHURN_RATIO,
    experiments: list[Experiment] | None = None,
    output_dir: Path = OUTPUT_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    experiments = experiments if experiments is not None else EXPERIMENTS

    # Shared caches so raw JEV predictions are computed once per payload/user.
    pred_cache: dict = {}
    choice_cache: dict = {}

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_config(output_dir, experiments, cutoff_date, churn_ratio)

    rows: list[dict] = []
    for exp in experiments:
        for seed in exp.seeds:
            print(f"[{exp.id}] seed={seed} (train={exp.train_size}, test={exp.test_size})")
            rows.extend(
                run_experiment(
                    exp,
                    seed,
                    cutoff_date,
                    churn_ratio,
                    pred_cache,
                    choice_cache,
                    output_dir,
                )
            )

        # Incremental write so completed experiments survive a crash.
        pd.DataFrame(rows).to_csv(output_dir / "metrics.csv", index=False)

    metrics = pd.DataFrame(rows)
    summary = _summarize(metrics)

    summary.to_csv(output_dir / "summary.csv", index=False)

    return metrics, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the churn experiment suite.")
    parser.add_argument("--ids", default=None, help="Comma-separated experiment ids to run (e.g. 1,2).")
    parser.add_argument("--list", action="store_true", help="List experiments and exit.")
    parser.add_argument("--cutoff", default="2017-01-31")
    parser.add_argument("--churn-ratio", type=float, default=DEFAULT_CHURN_RATIO)
    parser.add_argument(
        "--size-jev",
        default="aggregation,threshold",
        help="JEV components enabled in size experiments (comma-separated: "
             "calibration,threshold,aggregation,transactions). Default is the "
             "fair config 'aggregation,threshold'.",
    )
    args = parser.parse_args()

    experiments = build_experiments(parse_size_jev(args.size_jev))

    if args.list:
        for exp in experiments:
            print(f"{exp.id:>4}  train={exp.train_size:<4} test={exp.test_size:<4} "
                  f"cal={int(exp.jev.calibrate)} agg={int(exp.jev.include_aggregated)} "
                  f"tx={int(exp.jev.include_transactions)} tune={int(exp.jev.tune_threshold)} "
                  f"classical={int(exp.include_classical)} seeds={exp.seeds}  {exp.description}")
        return

    if args.ids:
        wanted = {s.strip() for s in args.ids.split(",")}
        experiments = [e for e in experiments if e.id in wanted]
        if not experiments:
            raise SystemExit(f"No experiments matched: {args.ids}")

    metrics, _summary = run_all(
        cutoff_date=args.cutoff,
        churn_ratio=args.churn_ratio,
        experiments=experiments,
    )
    print(metrics.to_string(index=False))
    print(f"\nSaved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
