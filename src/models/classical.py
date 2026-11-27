import numpy as np
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src.utils.threshold import tune_threshold_cv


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
    """A classical ML estimator with unified threshold tuning.

    Threshold tuning (when enabled) uses ``TunedThresholdClassifierCV`` with
    the same F1 scorer, CV policy, and seed as the JEV model, so comparisons
    across models are fair.
    """

    def __init__(
        self,
        estimator,
        name: str,
        tune_threshold: bool = True,
        cv: int = 5,
        seed: int = 42,
        threshold: float = 0.5,
    ):
        self.estimator = estimator
        self.name = name
        self.tune_threshold = tune_threshold
        self.cv = cv
        self.seed = seed
        self.threshold = threshold

        self.tuned_ = None
        self.threshold_ = threshold
        self._pos_class_idx = 1

    def fit(self, X, y, users=None):
        y = np.asarray(y)

        if self.tune_threshold:
            tuned = tune_threshold_cv(self.estimator, X, y, self.cv, self.seed)
            if tuned is not None:
                self.tuned_ = tuned
                self.threshold_ = float(tuned.best_threshold_)
            else:
                # CV impossible or constant predictions: plain fit, fixed threshold.
                self.estimator.fit(X, y)
                self.tuned_ = None
                self.threshold_ = self.threshold
        else:
            self.estimator.fit(X, y)
            self.tuned_ = None
            self.threshold_ = self.threshold

        classes = self.tuned_.classes_ if self.tuned_ is not None else self.estimator.classes_
        self._pos_class_idx = list(classes).index(1)

        return self

    def predict_proba(self, X, users=None) -> np.ndarray:
        if self.tuned_ is not None:
            return self.tuned_.predict_proba(X)[:, self._pos_class_idx]
        return self.estimator.predict_proba(X)[:, self._pos_class_idx]

    def predict(self, X, users=None) -> np.ndarray:
        return (self.predict_proba(X) >= self.threshold_).astype(int)


def classical_models(
    random_state: int = 42,
    tune_threshold: bool = True,
    cv: int = 5,
) -> list[ClassicalModel]:
    return [
        ClassicalModel(
            est,
            name,
            tune_threshold=tune_threshold,
            cv=cv,
            seed=random_state,
        )
        for name, est in _build_estimators(random_state)
    ]


def dummy_models(random_state: int = 42) -> list[ClassicalModel]:
    """Trivial baselines: prevalence and uniform random guessers.

    Threshold tuning is disabled (meaningless for constant predictions).
    """
    return [
        ClassicalModel(
            DummyClassifier(strategy="prior"),
            "dummy_prior",
            tune_threshold=False,
            seed=random_state,
        ),
        ClassicalModel(
            DummyClassifier(strategy="uniform"),
            "dummy_uniform",
            tune_threshold=False,
            seed=random_state,
        ),
    ]
