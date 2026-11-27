import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_recall_curve
from sklearn.model_selection import TunedThresholdClassifierCV
from tqdm import tqdm
from typesafe_sdk import Choice, Noul, TypeSafeClient

from src.utils.features import FEATURES

TASK_PROMPT = """
Your job is to forecast if a user WILL NOT make a new service subscription transaction
within 30 days after the current membership expiration date (i.e., whether the user will churn).
""".strip()


CONTEXT_PROMPT = """
You will be given a JSON object of aggregated features describing a user's subscription
history and listening activity up to a cutoff date:

- registration_duration: days between registration and membership expiration (-1 if unknown).
- total_transactions: number of subscription transactions the user has made.
- cancel_count: number of those transactions that were canceled.
- cancel_rate: fraction of transactions canceled (cancellation does NOT imply churn).
- total_songs: total number of songs played across the user's transaction dates.
- days_since_last_tx: days between the most recent transaction and the cutoff date.
- days_until_expire: days between the cutoff date and membership expiration.
- avg_membership_duration: average membership length in days.
- total_amount_paid: total amount paid across transactions.
- avg_amount_paid: average amount paid per transaction.
- total_discount: total discount received.
- unique_plans: number of distinct payment plans used.
- avg_total_sec: average seconds of music played per transaction date.
- std_total_sec: standard deviation of seconds played per transaction date.
- active_tx_days_ratio: fraction of transaction dates with any listening activity.
- avg_unique_songs: average number of unique songs played per transaction date.
- song_completion_ratio: fraction of songs played to over 98.5% of their length.
- song_skip_ratio: fraction of songs played to under 25% of their length.
""".strip()


AGG_PROMPT = TASK_PROMPT + "\n\n" + CONTEXT_PROMPT


TX_PROMPT = """
You will additionally be given a chronological list of the user's transaction records,
where each record contains transaction details and the user's listening activity on that date:

- transaction_date: date of the transaction (YYYY-MM-DD).
- membership_expire_date: expiration date of the membership (YYYY-MM-DD).
- is_cancel: whether the user canceled the membership in this transaction (1 = canceled, 0 = not).
- actual_amount_paid: amount actually paid.
- discount: discount received on this transaction.
- membership_duration: membership length in days.
- num_25: songs played to less than 25% of their length.
- num_50: songs played between 25% and 50% of their length.
- num_75: songs played between 50% and 75% of their length.
- num_985: songs played between 75% and 98.5% of their length.
- num_100: songs played over 98.5% of their length.
- num_unq: number of unique songs played.
- total_secs: total seconds of music played (0.0 = no activity that date).
""".strip()


CHOICE_INSTRUCTION = "Classify whether the user will churn."

CHURN_CRITERIA = {
    "churn": "The user will not renew within 30 days.",
    "no_churn": "The user will renew within 30 days.",
}


TRANSACTION_FIELDS = (
    "transaction_date",
    "membership_expire_date",
    "is_cancel",
    "actual_amount_paid",
    "discount",
    "membership_duration",
    "num_25",
    "num_50",
    "num_75",
    "num_985",
    "num_100",
    "num_unq",
    "total_secs",
)


def _default_prompt(include_transactions: bool) -> str:
    if include_transactions:
        return AGG_PROMPT + "\n\n" + TX_PROMPT
    return AGG_PROMPT


def _default_choice_prompt(include_transactions: bool) -> str:
    """Choice instructions: parameter descriptions only (no output task).

    The churn/no-churn definitions live in ``CHURN_CRITERIA``, so the choice
    instructions drop the ``TASK_PROMPT`` sentence that tells the model what
    to produce.
    """
    prompt = CHOICE_INSTRUCTION + "\n\n" + CONTEXT_PROMPT
    if include_transactions:
        prompt += "\n\n" + TX_PROMPT
    return prompt


def _scalar(value: Any) -> Any:
    """Convert NumPy scalars into native Python values."""
    if hasattr(value, "item"):
        return value.item()
    return value


class JevModel:
    """JEV churn classifier with optional calibration and threshold tuning.

    Calibration (Platt scaling) and threshold optimization are independent:
      - ``calibrate``: apply Platt scaling to raw JEV probabilities.
      - ``tune_threshold``: search for the decision threshold via CV
        (or a manual strategy when calibration is disabled).
      - ``threshold``: used directly when ``tune_threshold`` is False.

    Typical usage:
        model = JevModel(calibrate=True, tune_threshold=True)
        model.fit(X_cal, y_cal)
        probabilities = model.predict_proba(X_test)
        predictions = model.predict(X_test)
    """

    name = "jev"

    def __init__(
        self,
        model: str = "jev-latest",
        prompt: str | None = None,
        calibrate: bool = True,
        tune_threshold: bool = True,
        threshold: float = 0.5,
        calibrator_c: float = 1.0,
        threshold_strategy: str = "f1",
        cv: int = 5,
        pos_label: int = 1,
        include_transactions: bool = False,
        include_choice: bool = False,
        output_dir: str | Path | None = None,
    ):
        self.model = model
        self.include_transactions = include_transactions
        self.include_choice = include_choice
        self.prompt = (
            prompt if prompt is not None else _default_prompt(include_transactions)
        )
        self.choice_prompt = _default_choice_prompt(include_transactions)
        self.calibrate = calibrate
        self.tune_threshold = tune_threshold
        self.threshold = threshold
        self.calibrator_c = calibrator_c
        self.threshold_strategy = threshold_strategy
        self.cv = cv
        self.pos_label = pos_label

        self.output_dir = Path(output_dir) if output_dir is not None else None

        # Fitted components.
        # ``model_`` is the sklearn estimator used to produce calibrated
        # probabilities: either a ``TunedThresholdClassifierCV`` (CV tuning),
        # a plain ``LogisticRegression`` (calibration only), or ``None``
        # (raw JEV probabilities used directly).
        self.model_: TunedThresholdClassifierCV | LogisticRegression | None = None
        self.threshold_: float = 0.5
        self.best_score_: float | None = None

        # Per-user transaction history, populated via attach_transactions().
        self._transactions: dict[str, list[dict]] = {}

        # Last inference results.
        self.last_raw_probs_: np.ndarray | None = None
        self.last_cal_probs_: np.ndarray | None = None

        # Cache raw JEV predictions to avoid repeated API calls.
        self._prediction_cache: dict[tuple, float] = {}

        # Cache Choice answers (label, confidence, probabilities) when enabled.
        self._choice_cache: dict[tuple, dict] = {}

    # ------------------------------------------------------------------
    # Transaction history
    # ------------------------------------------------------------------

    def attach_transactions(self, df: pd.DataFrame) -> "JevModel":
        """Attach per-user transaction history (an engineered per-transaction
        frame, e.g. the output of ``engineer_features`` before aggregation)."""
        self._transactions = {}

        for msno, group in df.groupby("msno", sort=False):
            records = []
            for _, row in group.iterrows():
                record = {name: _scalar(row[name]) for name in TRANSACTION_FIELDS}
                record["transaction_date"] = pd.Timestamp(
                    row["transaction_date"]
                ).strftime("%Y-%m-%d")
                record["membership_expire_date"] = pd.Timestamp(
                    row["membership_expire_date"]
                ).strftime("%Y-%m-%d")
                records.append(record)
            self._transactions[msno] = records

        return self

    # ------------------------------------------------------------------
    # Raw JEV inference
    # ------------------------------------------------------------------

    def predict_raw(
        self,
        X: pd.DataFrame,
        users=None,
    ) -> np.ndarray:
        """Query JEV and return uncalibrated churn probabilities."""

        if not X.index.is_unique:
            raise ValueError("X must have a unique customer index.")

        msnos = list(X.index if users is None else users)

        if len(set(msnos)) != len(msnos):
            raise ValueError("Customer IDs must be unique.")

        selected = X.loc[msnos]

        # Build full states first (no API calls) so cache keys capture the
        # exact payload, including any transaction history and prompt.
        states = [
            self._build_state(msno, selected.loc[msno]) for msno in msnos
        ]
        keys = [
            self._cache_key(msno, state)
            for msno, state in zip(msnos, states)
        ]

        missing = [
            i for i, key in enumerate(keys)
            if key not in self._prediction_cache
        ]

        if missing:
            with TypeSafeClient(model=self.model) as client:
                for i in tqdm(missing, desc=f"{self.name}-raw"):
                    response = client.system_one(
                        state=states[i],
                        questions=self._build_questions(),
                    )

                    probability = float(
                        _scalar(response.answers["is_churn"].noul)
                    )

                    self._validate_probabilities(np.array([probability]))
                    self._prediction_cache[keys[i]] = probability

                    if self.include_choice:
                        self._choice_cache[keys[i]] = self._parse_choice(
                            response.answers["churn_class"]
                        )

        return np.asarray(
            [self._prediction_cache[key] for key in keys],
            dtype=float,
        )

    def clear_prediction_cache(self):
        """Clear cached raw JEV predictions."""
        self._prediction_cache.clear()
        self._choice_cache.clear()

    def _build_questions(self) -> dict:
        """Build the question payload for the JEV System One call."""
        questions = {"is_churn": Noul(instructions=self.prompt)}

        if self.include_choice:
            questions["churn_class"] = Choice(
                instructions=self.choice_prompt,
                criteria=CHURN_CRITERIA,
            )

        return questions

    @staticmethod
    def _parse_choice(answer) -> dict:
        """Extract a Choice answer into a plain dict."""
        return {
            "choice": answer.choice,
            "confidence": float(answer.confidence),
            "probabilities": {
                label: float(prob)
                for label, prob in answer.probabilities.items()
            },
        }

    # ------------------------------------------------------------------
    # Fitting (calibration + threshold)
    # ------------------------------------------------------------------

    def fit(self, X, y, users=None, save_name="jev_calibration.csv"):
        msnos = list(X.index if users is None else users)
        raw_probs = self.predict_raw(X, users=msnos)
        y_arr = self._align_labels(y, X, msnos)
        self._validate_labels(y_arr)

        self.threshold_ = self.threshold
        self.best_score_ = None
        self.model_ = None

        if not self.calibrate:
            if self.tune_threshold:
                self.threshold_ = self._manual_threshold(y_arr, raw_probs)

            self._save_calibration(msnos, raw_probs, y_arr, save_name)
            return self

        base = LogisticRegression(
            C=self.calibrator_c,
            solver="lbfgs",
            max_iter=10000,
        )

        if not self.tune_threshold:
            self.model_ = base.fit(self._to_logit(raw_probs), y_arr)
        else:
            cv = self._effective_cv(y_arr)

            if cv is None:
                self.model_ = base.fit(self._to_logit(raw_probs), y_arr)
            else:
                tuned = TunedThresholdClassifierCV(
                    base,
                    scoring=make_scorer(
                        f1_score,
                        pos_label=self.pos_label,
                        zero_division=0.0,
                    ),
                    response_method="predict_proba",
                    cv=cv,
                )
                tuned.fit(self._to_logit(raw_probs), y_arr)

                self.model_ = tuned
                self.threshold_ = float(tuned.best_threshold_)
                self.best_score_ = float(tuned.best_score_)

        self._save_calibration(msnos, raw_probs, y_arr, save_name)
        return self

    def _effective_cv(self, y_arr: np.ndarray) -> int | None:
        """Return a usable number of stratified CV folds, or None if CV is
        impossible with the given class distribution."""
        n_pos = int(np.sum(y_arr == 1))
        n_neg = int(np.sum(y_arr == 0))

        if n_pos < 2 or n_neg < 2:
            return None

        return max(2, min(self.cv, n_pos, n_neg))

    def _manual_threshold(self, y_true: np.ndarray, probs: np.ndarray) -> float:
        """Find the decision threshold via a simple, non-CV strategy."""

        if self.threshold_strategy == "fixed":
            return self.threshold

        if self.threshold_strategy == "prevalence":
            return float(np.mean(y_true))

        if self.threshold_strategy == "f1":
            precision, recall, thresholds = precision_recall_curve(
                y_true, probs
            )

            if len(thresholds) == 0:
                return self.threshold

            f1 = (
                2 * precision[:-1] * recall[:-1]
                / np.maximum(precision[:-1] + recall[:-1], 1e-12)
            )

            return float(thresholds[np.argmax(f1)])

        raise ValueError(
            f"Unknown threshold_strategy: {self.threshold_strategy}"
        )

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def _calibrate(self, raw_probs: np.ndarray) -> np.ndarray:
        """Transform raw probabilities using the fitted model (if any)."""
        if not self.calibrate or self.model_ is None:
            return np.asarray(raw_probs, dtype=float)

        self._validate_probabilities(raw_probs)

        return self.model_.predict_proba(self._to_logit(raw_probs))[:, 1]

    def predict_proba(
        self,
        X: pd.DataFrame,
        users=None,
        save_name: str = "jev_test_predictions.csv",
    ) -> np.ndarray:
        """Return calibrated probabilities (or raw if calibration is off)."""

        msnos = list(X.index if users is None else users)

        raw_probs = self.predict_raw(X, users=msnos)
        self.last_raw_probs_ = raw_probs

        cal_probs = self._calibrate(raw_probs)
        self.last_cal_probs_ = cal_probs

        if self.output_dir is not None:
            self._save_results(
                filename=save_name,
                msnos=msnos,
                raw_probs=raw_probs,
                cal_probs=cal_probs,
            )

        return cal_probs

    def predict(
        self,
        X: pd.DataFrame,
        users=None,
        save_name: str = "jev_test_predictions.csv",
    ) -> np.ndarray:
        """Return binary churn predictions using the learned threshold."""

        probs = self.predict_proba(X, users=users, save_name=save_name)

        return (probs >= self.threshold_).astype(int)

    def predict_choice(self, X: pd.DataFrame, users=None) -> pd.DataFrame:
        """Return the Choice answers for comparison with the Noul output.

        Requires ``include_choice=True``. Returns a DataFrame with columns
        ``choice``, ``confidence``, ``churn_prob``, and ``no_churn_prob``.
        """

        if not self.include_choice:
            raise RuntimeError(
                "Choice output is disabled; "
                "construct JevModel with include_choice=True."
            )

        msnos = list(X.index if users is None else users)

        # Populate the choice cache (no-op for already-cached users).
        self.predict_raw(X, users=msnos)

        rows = []
        for msno in msnos:
            key = self._cache_key(msno, self._build_state(msno, X.loc[msno]))
            info = self._choice_cache[key]
            probabilities = info["probabilities"]

            rows.append(
                {
                    "msno": msno,
                    "choice": info["choice"],
                    "confidence": info["confidence"],
                    "churn_prob": probabilities.get("churn", 0.0),
                    "no_churn_prob": probabilities.get("no_churn", 0.0),
                }
            )

        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Data validation and alignment
    # ------------------------------------------------------------------

    @staticmethod
    def _to_logit(probs: np.ndarray) -> np.ndarray:
        """Transform probabilities into log-odds for Platt scaling."""
        probs = np.asarray(probs, dtype=float)
        probs = np.clip(probs, 1e-6, 1.0 - 1e-6)
        return np.log(probs / (1.0 - probs)).reshape(-1, 1)

    @staticmethod
    def _validate_probabilities(probs: np.ndarray):
        """Ensure probabilities are finite and within [0, 1]."""
        probs = np.asarray(probs, dtype=float)

        if not np.all(np.isfinite(probs)):
            raise ValueError("Probabilities contain NaN or infinity.")

        if np.any((probs < 0) | (probs > 1)):
            raise ValueError("Probabilities must be within [0, 1].")

    @staticmethod
    def _validate_labels(y: np.ndarray):
        """Ensure labels are binary and contain both classes."""
        if not np.all(np.isin(y, [0, 1])):
            raise ValueError("Labels must contain only 0 and 1.")

        if len(np.unique(y)) != 2:
            raise ValueError(
                "Both churn and non-churn examples are required."
            )

    @staticmethod
    def _align_labels(
        y,
        X: pd.DataFrame,
        msnos: list,
    ) -> np.ndarray:
        """Align labels with the selected customer IDs."""
        if isinstance(y, pd.Series):
            if not y.index.is_unique:
                raise ValueError("Label Series must have unique customer IDs.")

            y_arr = y.reindex(msnos)

            if y_arr.isna().any():
                raise ValueError(
                    "Some selected customers have missing labels."
                )

            return y_arr.to_numpy(dtype=int)

        y_arr = np.asarray(y, dtype=int)

        if len(y_arr) == len(msnos):
            return y_arr

        if len(y_arr) == len(X):
            positions = X.index.get_indexer(msnos)

            if np.any(positions < 0):
                raise ValueError(
                    "Some selected customers are missing from X."
                )

            return y_arr[positions]

        raise ValueError(
            "Labels must match either the full X index or "
            "the selected customer IDs."
        )

    # ------------------------------------------------------------------
    # State building and serialization
    # ------------------------------------------------------------------

    def _build_state(self, msno, row: pd.Series) -> dict:
        """Build the JSON payload sent to JEV for a single user."""
        state = {"aggregated": {name: _scalar(row[name]) for name in FEATURES}}

        if self.include_transactions:
            state["transactions"] = self._transactions.get(msno, [])

        return state

    def _cache_key(self, msno, state: dict) -> tuple:
        """Cache key that captures model, prompt, and the full payload."""
        state_json = json.dumps(state, sort_keys=True, default=str)
        return self.model, self.prompt, msno, state_json

    def _save_calibration(
        self,
        msnos: list,
        raw_probs: np.ndarray,
        y_arr: np.ndarray,
        save_name: str,
    ):
        """Save raw/calibrated probabilities for the calibration partition."""
        if self.output_dir is None:
            return

        cal_probs = self._calibrate(raw_probs)

        self._save_results(
            filename=save_name,
            msnos=msnos,
            raw_probs=raw_probs,
            cal_probs=cal_probs,
            y_true=y_arr,
        )

    def _save_results(
        self,
        filename: str,
        msnos: list,
        raw_probs: np.ndarray,
        cal_probs: np.ndarray,
        y_true: np.ndarray | None = None,
    ) -> Path:
        """Save raw and calibrated probabilities to CSV."""
        if self.output_dir is None:
            raise RuntimeError("output_dir is not configured.")

        self.output_dir.mkdir(parents=True, exist_ok=True)

        data = {
            "msno": msnos,
            "jev_raw_prob": raw_probs,
            "jev_cal_prob": cal_probs,
        }

        if y_true is not None:
            data["y_true"] = y_true

        out_path = self.output_dir / filename

        pd.DataFrame(data).to_csv(out_path, index=False)

        return out_path
