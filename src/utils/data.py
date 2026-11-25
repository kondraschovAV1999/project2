from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"

TRANSACTIONS_PATH = (RAW_DIR / "transactions.csv").as_posix()
TRAIN_PATH = (RAW_DIR / "train.csv").as_posix()
USER_LOGS_PATH = (RAW_DIR / "user_logs.csv").as_posix()
MEMBERS_PATH = (RAW_DIR / "members_v3.csv").as_posix()


def load(
    size: int = 50,
    seed: int = 42,
    cutoff_date: str = "2017-01-31",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sample `size` users and join their transactions/logs/members up to the cutoff.

    Returns:
        df: joined per-transaction rows for the sampled users, sorted by msno then date.
        df_train: the sampled rows of train.csv (with `msno` and `is_churn`).
    """
    cutoff_int = int(pd.Timestamp(cutoff_date).strftime("%Y%m%d"))

    con = duckdb.connect()

    con.execute(
        f"""
        CREATE TEMP TABLE sampled_train AS
        SELECT *
        FROM read_csv_auto('{TRAIN_PATH}')
        USING SAMPLE reservoir({size} ROWS) REPEATABLE ({seed});
        """
    )

    df_train = con.execute("SELECT * FROM sampled_train").df()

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

    return df, df_train
