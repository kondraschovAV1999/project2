import pandas as pd

USER_FEATURES = ("city", "registered_via", "registration_duration")

AGG_FEATURES = (
    "total_transactions",
    "cancel_count",
    "cancel_rate",
    "total_songs",
    "days_since_last_tx",
    "days_until_expire",
    "avg_membership_duration",
    "total_amount_paid",
    "avg_amount_paid",
    "total_discount",
    "unique_plans",
    "avg_total_sec",
    "std_total_sec",
    "active_tx_days_ratio",
    "avg_unique_songs",
    "song_completion_ratio",
    "song_skip_ratio",
)

FEATURES = USER_FEATURES + AGG_FEATURES


def engineer_features(df: pd.DataFrame, cutoff_date: str = "2017-01-31") -> pd.DataFrame:
    """Add derived per-transaction and temporal features to the joined frame."""
    df = df.copy()
    cutoff_ts = pd.Timestamp(cutoff_date)

    df["discount"] = df["plan_list_price"] - df["actual_amount_paid"]
    df["membership_duration"] = (
        df["membership_expire_date"] - df["transaction_date"]
    ).dt.days
    df["registration_duration"] = (
        (df["membership_expire_date"] - df["registration_init_time"]).dt.days.fillna(-1).astype(int)
    )
    df["days_since_tx"] = (cutoff_ts - df["transaction_date"]).dt.days
    df["days_to_expire"] = (df["membership_expire_date"] - cutoff_ts).dt.days

    return df


def _aggregate_group(group: pd.DataFrame) -> dict:
    total_songs = (
        group["num_25"].sum()
        + group["num_50"].sum()
        + group["num_75"].sum()
        + group["num_985"].sum()
        + group["num_100"].sum()
    )

    return {
        "total_transactions": len(group),
        "cancel_count": int(group["is_cancel"].sum()),
        "cancel_rate": float(group["is_cancel"].mean()),
        "total_songs": int(total_songs),
        "days_since_last_tx": int(group["days_since_tx"].iloc[-1]),
        "days_until_expire": int(group["days_to_expire"].iloc[-1]),
        "avg_membership_duration": float(group["membership_duration"].mean()),
        "total_amount_paid": float(group["actual_amount_paid"].sum()),
        "avg_amount_paid": float(group["actual_amount_paid"].mean()),
        "total_discount": float(group["discount"].sum()),
        "unique_plans": int(group["payment_plan_days"].nunique()),
        "avg_total_sec": float(group["total_secs"].mean()),
        "std_total_sec": float(group["total_secs"].std(ddof=0)),
        "active_tx_days_ratio": float((group["total_secs"] > 0).mean()),
        "avg_unique_songs": float(group["num_unq"].mean()),
        "song_completion_ratio": float(group["num_100"].sum() / total_songs) if total_songs > 0 else 0.0,
        "song_skip_ratio": float(group["num_25"].sum() / total_songs) if total_songs > 0 else 0.0,
    }


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse per-user transactions into one feature vector per user (msno-indexed)."""
    records = []
    index = []

    for msno, group in df.groupby("msno", sort=False):
        index.append(msno)
        row = {
            "city": int(group["city"].iloc[0]),
            "registered_via": int(group["registered_via"].iloc[0]),
            "registration_duration": int(group["registration_duration"].iloc[-1]),
        }
        row.update(_aggregate_group(group))
        records.append(row)

    X = pd.DataFrame(records, index=index).loc[:, FEATURES]
    X["std_total_sec"] = X["std_total_sec"].fillna(0.0)
    return X
