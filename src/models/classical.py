import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier


def _build_estimators(random_state: int = 42) -> list[tuple[str, object]]:
    return [
        ("logistic_regression", LogisticRegression(max_iter=1000, random_state=random_state)),
        (
            "random_forest",
            RandomForestClassifier(n_estimators=100, random_state=random_state, n_jobs=-1),
        ),
        ("gradient_boosting", GradientBoostingClassifier(random_state=random_state)),
        ("xgboost", XGBClassifier(random_state=random_state)),
        ("lightgbm", LGBMClassifier(random_state=random_state, verbose=-1)),
    ]


class ClassicalModel:
    def __init__(self, estimator, name: str):
        self.estimator = estimator
        self.name = name

    def fit(self, X, y, users=None):
        self.estimator.fit(X, y)
        self._pos_class_idx = list(self.estimator.classes_).index(1)
        return self

    def predict_proba(self, X, users=None) -> np.ndarray:
        return self.estimator.predict_proba(X)[:, self._pos_class_idx]


def classical_models(random_state: int = 42) -> list[ClassicalModel]:
    return [ClassicalModel(est, name) for name, est in _build_estimators(random_state)]
