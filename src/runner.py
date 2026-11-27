import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from src.models.classical import classical_models
from src.models.jev import JevModel
from src.utils.data import DEFAULT_CHURN_RATIO, load, sample_splits
from src.utils.eval import DEFAULT_THRESHOLD, binarize, compare_table, score_model
from src.utils.features import FEATURES, aggregate, engineer_features
from src.utils.validate import validate_pipeline

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "data" / "output"

load_dotenv(ROOT / ".env")


def _now_local() -> datetime:
    return datetime.now(tz=timezone.utc).astimezone()


def _make_run_dir(output_dir) -> Path:
    base = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
    run_dir = base / _now_local().strftime("%Y%m%d_%H%M")
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _build_predictions(
        probas,
        msnos,
        y_true,
        thresholds: dict[str, float],
        choices: pd.DataFrame | None = None,
) -> pd.DataFrame:
    df = pd.DataFrame({"msno": msnos, "y_true": y_true.values})
    for name, probs in probas.items():
        if name == "jev":
            df["jev_noul"] = probs
            df["jev_pred"] = binarize(probs, thresholds[name])
            if choices is not None:
                df["jev_choice"] = choices["choice"].reindex(msnos).tolist()
                df["jev_choice_prob"] = choices["churn_prob"].reindex(msnos).tolist()
        else:
            df[f"{name}_prob"] = probs
            df[f"{name}_pred"] = binarize(probs, thresholds[name])
    return df


def _build_config(
        *,
        train_size: int,
        test_size: int,
        seed: int,
        cutoff_date: str,
        churn_ratio: float,
        threshold: float,
        y_train,
        y_test,
        model_names: list[str],
) -> dict:
    return {
        "timestamp": _now_local().isoformat(timespec="seconds"),
        "seed": seed,
        "cutoff_date": cutoff_date,
        "threshold": threshold,
        "train_size": train_size,
        "test_size": test_size,
        "churn_ratio": churn_ratio,
        "n_train": len(y_train),
        "n_train_churn": int(y_train.sum()),
        "n_train_non": int((y_train == 0).sum()),
        "n_test": len(y_test),
        "n_test_churn": int(y_test.sum()),
        "n_test_non": int((y_test == 0).sum()),
        "models": model_names,
        "features": list(FEATURES),
    }


def run(
        train_size: int = 50,
        test_size: int = 50,
        seed: int = 42,
        cutoff_date: str = "2017-01-31",
        churn_ratio: float = DEFAULT_CHURN_RATIO,
        threshold: float = DEFAULT_THRESHOLD,
        with_jev: bool = True,
        with_classical: bool = True,
        save: bool = True,
        output_dir=None,
        verbose: bool = True,
):
    train_df, test_df = sample_splits(train_size, test_size, seed, churn_ratio)

    feat_train = engineer_features(load(train_df["msno"].tolist(), cutoff_date), cutoff_date)
    feat_test = engineer_features(load(test_df["msno"].tolist(), cutoff_date), cutoff_date)

    if verbose:
        validate_pipeline(feat_train, train_df, cutoff_date=cutoff_date)

    X_train = aggregate(feat_train)
    X_test = aggregate(feat_test)

    y_train = train_df.set_index("msno")["is_churn"].reindex(X_train.index)
    y_test = test_df.set_index("msno")["is_churn"].reindex(X_test.index)

    models = []
    if with_classical:
        models.extend(classical_models(random_state=seed))
    if with_jev:
        models.append(JevModel(include_transactions=False, calibrate=False, include_choice=False))

    scores = {}
    probas = {}
    thresholds = {}
    choices = None
    for model in models:
        if model.name == "jev":
            model.fit(X_train, y_train)
            y_prob = model.predict_proba(X_test, users=list(X_test.index))
            probas[model.name] = np.asarray(y_prob, dtype=float)
            scores[model.name] = score_model(y_test.values, y_prob, threshold=model.threshold_)
            thresholds[model.name] = model.threshold_
            if model.include_choice:
                choices = model.predict_choice(
                    X_test, users=list(X_test.index)
                ).set_index("msno")
        else:
            model.fit(X_train, y_train)
            y_prob = model.predict_proba(X_test)
            probas[model.name] = np.asarray(y_prob, dtype=float)
            scores[model.name] = score_model(y_test.values, y_prob, threshold=model.threshold_)
            thresholds[model.name] = model.threshold_
        if verbose:
            print(f"{model.name}: {scores[model.name]}")

    table = compare_table(scores)
    print(table.to_string(index=False))

    if save:
        run_dir = _make_run_dir(output_dir)
        pred_df = _build_predictions(probas, list(X_test.index), y_test, thresholds, choices=choices)
        config = _build_config(
            train_size=train_size,
            test_size=test_size,
            seed=seed,
            cutoff_date=cutoff_date,
            churn_ratio=churn_ratio,
            threshold=threshold,
            y_train=y_train,
            y_test=y_test,
            model_names=[m.name for m in models],
        )
        pred_df.to_csv(run_dir / "predictions.csv", index=False)
        table.to_csv(run_dir / "metrics.csv", index=False)
        (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        print(f"Saved to {run_dir}")

    return table


def main() -> None:
    parser = argparse.ArgumentParser(description="Run churn-prediction pipeline.")
    parser.add_argument("--train-size", type=int, default=50)
    parser.add_argument("--test-size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cutoff", default="2017-01-31")
    parser.add_argument("--churn-ratio", type=float, default=DEFAULT_CHURN_RATIO)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--no-jev", action="store_true")
    parser.add_argument("--no-classical", action="store_true")
    args = parser.parse_args()

    run(
        train_size=args.train_size,
        test_size=args.test_size,
        seed=args.seed,
        cutoff_date=args.cutoff,
        churn_ratio=args.churn_ratio,
        threshold=args.threshold,
        with_jev=not args.no_jev,
        with_classical=not args.no_classical,
        save=not args.no_save,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
