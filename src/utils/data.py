from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"

TRANSACTIONS_PATH = (RAW_DIR / "transactions.csv").as_posix()
TRAIN_PATH = (RAW_DIR / "train.csv").as_posix()
USER_LOGS_PATH = (RAW_DIR / "user_logs.csv").as_posix()
MEMBERS_PATH = (RAW_DIR / "members_v3.csv").as_posix()

DEFAULT_CHURN_RATIO = 0.06


def sample_splits(
        train_size: int = 50,
        test_size: int = 2000,
        seed: int = 42,
        churn_ratio: float = DEFAULT_CHURN_RATIO,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sample disjoint train and test user sets from train.csv.

    Both splits preserve ~`churn_ratio` (natural prevalence).
    Sampling `test_df` first with a fixed `test_seed` ensures the test set
    stays identical across all `train_size` and `seed` values.
    """
    with duckdb.connect() as con:
        all_users = con.execute(
            f"SELECT msno, is_churn FROM read_csv_auto('{TRAIN_PATH}')"
        ).df()

    churn = all_users[all_users["is_churn"] == 1]
    non_churn = all_users[all_users["is_churn"] == 0]

    # 1. Sample fixed test set FIRST at natural prevalence (6%)
    n_test_churn = min(max(1, round(test_size * churn_ratio)), len(churn))
    n_test_non = min(test_size - n_test_churn, len(non_churn))

    test_churn = churn.sample(n=n_test_churn, random_state=seed)
    test_non = non_churn.sample(n=n_test_non, random_state=seed)

    # 2. Sample train set from the remaining disjoint users at natural prevalence (6%)
    remaining_churn = churn.drop(index=test_churn.index)
    remaining_non = non_churn.drop(index=test_non.index)

    n_train_churn = min(max(1, round(train_size * churn_ratio)), len(remaining_churn))
    n_train_non = min(train_size - n_train_churn, len(remaining_non))

    train_churn = remaining_churn.sample(n=n_train_churn, random_state=seed)
    train_non = remaining_non.sample(n=n_train_non, random_state=seed)

    train_df = (
        pd.concat([train_churn, train_non])
        .sample(frac=1, random_state=seed)
        .reset_index(drop=True)
    )
    test_df = (
        pd.concat([test_churn, test_non])
        .sample(frac=1, random_state=seed)
        .reset_index(drop=True)
    )
    return train_df, test_df


def load(msnos, cutoff_date: str = "2017-01-31") -> pd.DataFrame:
    """Join transactions/logs/members for the given msnos up to the cutoff."""
    cutoff_int = int(pd.Timestamp(cutoff_date).strftime("%Y%m%d"))

    con = duckdb.connect()
    con.register("sampled_train", pd.DataFrame({"msno": list(msnos)}))

    df = con.execute(
        f"""
        WITH filtered_tx AS (
            SELECT
                t.msno, t.transaction_date, t.membership_expire_date,
                t.is_cancel, t.plan_list_price, t.actual_amount_paid, t.payment_plan_days
            FROM read_csv_auto('{TRANSACTIONS_PATH}') t
            SEMI JOIN sampled_train s ON t.msno = s.msno
            WHERE t.transaction_date <= {cutoff_int}
        ),
        filtered_logs AS (
            SELECT
                u.msno, u.date,
                u.num_25, u.num_50, u.num_75, u.num_985, u.num_100, u.num_unq, u.total_secs
            FROM read_csv_auto('{USER_LOGS_PATH}') u
            SEMI JOIN sampled_train s ON u.msno = s.msno
            WHERE u.date <= {cutoff_int}
        ),
        filtered_members AS (
            SELECT m.msno, m.city, m.registered_via, m.registration_init_time
            FROM read_csv_auto('{MEMBERS_PATH}') m
            SEMI JOIN sampled_train s ON m.msno = s.msno
        )
        SELECT
            t.msno,
            strptime(CAST(t.transaction_date AS VARCHAR), '%Y%m%d') AS transaction_date,
            strptime(CAST(t.membership_expire_date AS VARCHAR), '%Y%m%d') AS membership_expire_date,
            t.plan_list_price,
            t.actual_amount_paid,
            t.payment_plan_days,
            strptime(CAST(m.registration_init_time AS VARCHAR), '%Y%m%d') AS registration_init_time,
            COALESCE(m.city, -1) AS city,
            COALESCE(m.registered_via, -1) AS registered_via,
            t.is_cancel,
            COALESCE(u.num_25, 0) AS num_25,
            COALESCE(u.num_50, 0) AS num_50,
            COALESCE(u.num_75, 0) AS num_75,
            COALESCE(u.num_985, 0) AS num_985,
            COALESCE(u.num_100, 0) AS num_100,
            COALESCE(u.num_unq, 0) AS num_unq,
            COALESCE(u.total_secs, 0.0) AS total_secs
        FROM filtered_tx t
        LEFT JOIN filtered_logs u
            ON t.msno = u.msno AND t.transaction_date = u.date
        LEFT JOIN filtered_members m
            ON t.msno = m.msno
        ORDER BY t.msno, t.transaction_date
        """
    ).df()

    return df
