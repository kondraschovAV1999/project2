"""Shared decision-threshold tuning helpers.

Used by both JEV and classical models so that threshold tuning is applied
identically across all models: same scorer, same CV policy, same seed.
"""

from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import TunedThresholdClassifierCV


def make_f1_scorer(pos_label: int = 1):
    """F1 scorer for the positive (churn) class.

    ``zero_division=0.0`` avoids warnings/errors on degenerate folds that
    contain no predicted positives.
    """
    return make_scorer(f1_score, pos_label=pos_label, zero_division=0.0)


def effective_cv(n_pos: int, n_neg: int, cv: int) -> int | None:
    """Largest usable number of stratified CV folds, or None if CV is impossible.

    Stratified K-fold needs at least ``n_splits`` samples of each class. With a
    6% churn rate and tiny training sets there may be too few positives, in
    which case CV-based threshold tuning is skipped (caller falls back to the
    fixed threshold).
    """
    if n_pos < 2 or n_neg < 2:
        return None
    return max(2, min(cv, n_pos, n_neg))


def tune_threshold_cv(estimator, X, y, cv: int, seed: int, pos_label: int = 1):
    """Fit ``estimator`` and tune its threshold via cross-validation.

    Returns the fitted ``TunedThresholdClassifierCV``, or ``None`` when CV is
    not possible (too few samples of a class) or the estimator makes constant
    predictions (in which case a threshold cannot be optimized).
    """
    cv_folds = effective_cv(
        int((y == 1).sum()),
        int((y == 0).sum()),
        cv,
    )
    if cv_folds is None:
        return None

    tuned = TunedThresholdClassifierCV(
        estimator,
        scoring=make_f1_scorer(pos_label),
        response_method="predict_proba",
        cv=cv_folds,
        random_state=seed,
    )

    try:
        tuned.fit(X, y)
    except ValueError as exc:
        if "constant predictions" not in str(exc):
            raise
        return None

    return tuned
