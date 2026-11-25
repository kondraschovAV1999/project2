import numpy as np
import pandas as pd
from tqdm import tqdm
from typesafe_sdk import Noul, TypeSafeClient

from src.utils.features import FEATURES

PROMPT = """
Your job is to forecast if a user WILL NOT make a new service subscription transaction
within 30 days after the current membership expiration date (i.e., whether the user will churn).

You will be given a JSON object of aggregated features describing a user's subscription
history and listening activity up to a cutoff date:

- city: user's city code.
- registered_via: channel through which the user registered.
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

Return a number between 0 and 1: the probability that the user will churn.
""".strip()


def _scalar(value):
    if hasattr(value, "item"):
        return value.item()
    return value


class JevModel:
    name = "jev"

    def __init__(self, model: str = "jev-latest", prompt: str = PROMPT):
        self.model = model
        self.prompt = prompt

    def fit(self, X, y, users=None):
        return self

    def predict_proba(self, X, users=None) -> np.ndarray:
        msnos = list(X.index if users is None else users)
        probs = []

        with TypeSafeClient(model=self.model) as client:
            for msno in tqdm(msnos, desc=self.name):
                state = self._to_json(X.loc[msno])
                response = client.system_one(
                    state=state,
                    questions={"is_churn": Noul(instructions=self.prompt)},
                )
                probs.append(response.answers["is_churn"].noul)

        return np.asarray(probs, dtype=float)

    @staticmethod
    def _to_json(row: pd.Series) -> dict:
        return {name: _scalar(row[name]) for name in FEATURES}
