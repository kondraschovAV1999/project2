import numpy as np
import pandas as pd


def validate_pipeline(
    df: pd.DataFrame,
    df_train: pd.DataFrame,
    cutoff_date: str = "2017-01-31",
) -> None:
    print("=== 1. Shape & User Coverage ===")
    sampled_users = df_train["msno"].nunique()
    matched_users = df["msno"].nunique()
    print(f"Total rows: {len(df):,}")
    print(f"Users with transactions <= {cutoff_date}: {matched_users} / {sampled_users}")
    if matched_users < sampled_users:
        print(f"  [!] {sampled_users - matched_users} sampled users have NO transactions before cutoff.")

    print("\n=== 2. Missing Values (NaN) & Infinities ===")
    nan_counts = df.isna().sum()
    nan_cols = nan_counts[nan_counts > 0]
    if nan_cols.empty:
        print("OK: No NaN values found.")
    else:
        print("Columns with NaNs:")
        print(nan_cols)

    num_cols = df.select_dtypes(include=[np.number]).columns
    inf_counts = np.isinf(df[num_cols]).sum()
    inf_cols = inf_counts[inf_counts > 0]
    if not inf_cols.empty:
        print("  [!] Infinite values found:")
        print(inf_cols)

    print("\n=== 3. Temporal & Leakage Checks ===")
    cutoff_ts = pd.Timestamp(cutoff_date)
    leaked_rows = (df["transaction_date"] > cutoff_ts).sum()
    print(f"Transaction date range : {df['transaction_date'].min().date()} -> {df['transaction_date'].max().date()}")
    print(
        f"Expire date range      : {df['membership_expire_date'].min().date()} -> {df['membership_expire_date'].max().date()}"
    )
    if df["registration_init_time"].notna().any():
        print(
            f"Registration date range: {df['registration_init_time'].min().date()} -> {df['registration_init_time'].max().date()}"
        )

    assert leaked_rows == 0, f"DATA LEAKAGE: {leaked_rows} rows have transaction_date > {cutoff_date}!"
    print(f"OK: Zero temporal leakage (all transaction_date <= {cutoff_date}).")

    neg_duration = (df["membership_duration"] < 0).sum()
    pre_reg_tx = (df["transaction_date"] < df["registration_init_time"]).fillna(False).sum()
    print(f"Rows with expire_date < transaction_date (cancellations/adjustments): {neg_duration}")
    print(f"Rows with transaction_date < registration_init_time: {pre_reg_tx}")

    is_sorted = df.groupby("msno")["transaction_date"].is_monotonic_increasing.all()
    assert is_sorted, "ERROR: Transactions are not sorted chronologically per msno!"
    print("OK: Transactions are strictly sorted per user.")
