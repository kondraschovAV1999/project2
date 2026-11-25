import argparse
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from src.models.classical import classical_models
from src.models.jev import JevModel
from src.utils.data import load
from src.utils.eval import compare_table, log_loss_score
from src.utils.features import aggregate, engineer_features
from src.utils.validate import validate_pipeline

load_dotenv(Path(__file__).resolve().parents[1] / ".env")


def split_users(msnos, test_size: float = 0.2, seed: int = 42) -> tuple[list, list]:
    msnos = list(msnos)
    rng = np.random.default_rng(seed)
    n = len(msnos)
    n_holdout = max(1, min(round(n * test_size), n - 1))
    holdout = set(rng.choice(msnos, size=n_holdout, replace=False))
    train = [m for m in msnos if m not in holdout]
    return train, sorted(holdout)


def run(
    size: int = 50,
    seed: int = 42,
    cutoff_date: str = "2017-01-31",
    test_size: float = 0.2,
    with_jev: bool = True,
    with_classical: bool = True,
    verbose: bool = True,
):
    df, df_train = load(size=size, seed=seed, cutoff_date=cutoff_date)
    df = engineer_features(df, cutoff_date=cutoff_date)
    if verbose:
        validate_pipeline(df, df_train, cutoff_date=cutoff_date)

    X = aggregate(df)
    labels = df_train.set_index("msno")["is_churn"]

    train_users, holdout_users = split_users(list(X.index), test_size=test_size, seed=seed)
    X_holdout = X.loc[holdout_users]
    y_holdout = labels.loc[holdout_users]

    models = []
    if with_classical:
        models.extend(classical_models(random_state=seed))
    if with_jev:
        models.append(JevModel())

    scores = {}
    for model in models:
        if model.name == "jev":
            y_pred = model.predict_proba(X, users=holdout_users)
        else:
            model.fit(X.loc[train_users], labels.loc[train_users])
            y_pred = model.predict_proba(X_holdout)

        scores[model.name] = log_loss_score(y_holdout.values, y_pred)
        if verbose:
            print(f"{model.name}: {scores[model.name]:.5f}")

    table = compare_table(scores)
    print(table.to_string(index=False))
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description="Run churn-prediction pipeline.")
    parser.add_argument("--size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cutoff", default="2017-01-31")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--no-jev", action="store_true")
    parser.add_argument("--no-classical", action="store_true")
    args = parser.parse_args()

    run(
        size=args.size,
        seed=args.seed,
        cutoff_date=args.cutoff,
        test_size=args.test_size,
        with_jev=not args.no_jev,
        with_classical=not args.no_classical,
    )


if __name__ == "__main__":
    main()
