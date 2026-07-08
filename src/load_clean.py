"""
load_clean.py — Loading, cleaning, validation, and joining of sentiment and trade data.

Functions:
    load_sentiment(path) -> DataFrame
    load_trades(path) -> DataFrame
    clean_trades(df) -> DataFrame
    join_data(trades_df, sentiment_df) -> DataFrame
"""

import pandas as pd
import numpy as np
from pathlib import Path


# ---------------------------------------------------------------------------
# Sentiment ordinal mapping (5-class)
# ---------------------------------------------------------------------------
SENTIMENT_ORDINAL = {
    "Extreme Fear": 0,
    "Fear": 1,
    "Neutral": 2,
    "Greed": 3,
    "Extreme Greed": 4,
}


def load_sentiment(path: str) -> pd.DataFrame:
    """Load the Fear & Greed Index CSV.

    Returns a DataFrame with columns:
        date              datetime64  (UTC, date-only precision)
        sentiment_label   str         original classification
        sentiment_score   int         0-100 index value
        sentiment_bucket  int         ordinal 0-4 (Extreme Fear → Extreme Greed)
    """
    df = pd.read_csv(path)

    # Rename to project-standard names
    df = df.rename(columns={
        "classification": "sentiment_label",
        "value": "sentiment_score",
    })

    # Parse date column
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d").dt.normalize()

    # Ordinal bucket
    df["sentiment_bucket"] = df["sentiment_label"].map(SENTIMENT_ORDINAL)

    # Keep only the columns we need
    df = df[["date", "sentiment_label", "sentiment_score", "sentiment_bucket"]]

    # Validation prints
    print(f"[sentiment] Loaded {len(df)} rows, date range: "
          f"{df['date'].min().date()} to {df['date'].max().date()}")
    print(f"[sentiment] Label distribution:\n{df['sentiment_label'].value_counts().to_string()}")

    assert df["sentiment_bucket"].notna().all(), "Unmapped sentiment labels found!"
    return df


def load_trades(path: str) -> pd.DataFrame:
    """Load the historical trader CSV.

    Converts the epoch-ms `Timestamp` column to a UTC datetime and
    extracts a date-only `trade_date` for joining with sentiment data.
    """
    df = pd.read_csv(path)

    # --- Timestamp conversion (epoch milliseconds -> UTC datetime) ----------
    df["datetime_utc"] = pd.to_datetime(df["Timestamp"], unit="ms", utc=True)
    df["trade_date"] = df["datetime_utc"].dt.normalize()  # midnight UTC

    # Quick sanity check: compare with the human-readable IST column
    sample = df.iloc[0]
    print(f"[trades] Timestamp sanity check -- "
          f"epoch->UTC: {sample['datetime_utc']}, "
          f"IST column: {sample['Timestamp IST']}")

    print(f"[trades] Loaded {len(df)} rows, date range: "
          f"{df['trade_date'].min().date()} to {df['trade_date'].max().date()}")
    return df


def clean_trades(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the trades DataFrame in-place (returns cleaned copy).

    Steps:
        1. Drop nulls in critical columns.
        2. Drop exact-duplicate rows.
        3. Standardize casing on Side and Coin.
        4. Flag PnL outliers via 3×IQR rule.
        5. Print counts at each step.
    """
    n_start = len(df)

    # 1. Drop nulls in critical columns
    critical_cols = ["Closed PnL", "Size USD", "Timestamp"]
    df = df.dropna(subset=critical_cols)
    n_after_nulls = len(df)
    print(f"[clean] Dropped {n_start - n_after_nulls} rows with nulls in {critical_cols}")

    # 2. Drop exact duplicates
    df = df.drop_duplicates()
    n_after_dupes = len(df)
    print(f"[clean] Dropped {n_after_nulls - n_after_dupes} exact-duplicate rows")

    # 3. Standardize casing
    df["Side"] = df["Side"].str.upper()
    df["Coin"] = df["Coin"].str.upper()

    # 4. Flag PnL outliers (3×IQR on non-zero PnL only)
    pnl = df["Closed PnL"]
    q1 = pnl.quantile(0.25)
    q3 = pnl.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 3 * iqr
    upper = q3 + 3 * iqr
    df["is_pnl_outlier"] = (pnl < lower) | (pnl > upper)
    n_outliers = df["is_pnl_outlier"].sum()
    print(f"[clean] Flagged {n_outliers} PnL outliers "
          f"(3xIQR bounds: [{lower:.2f}, {upper:.2f}])")

    print(f"[clean] Final row count: {len(df)} (started with {n_start})")
    return df.reset_index(drop=True)


def join_data(trades_df: pd.DataFrame, sentiment_df: pd.DataFrame) -> pd.DataFrame:
    """Left-join trades onto sentiment by date.

    trades_df must have `trade_date` (datetime64, UTC-normalized).
    sentiment_df must have `date` (datetime64, UTC-normalized).
    """
    # Ensure compatible dtypes for the join key
    trades_df["trade_date"] = pd.to_datetime(trades_df["trade_date"]).dt.tz_localize(None)
    sentiment_df["date"] = pd.to_datetime(sentiment_df["date"]).dt.tz_localize(None)

    merged = trades_df.merge(
        sentiment_df,
        left_on="trade_date",
        right_on="date",
        how="left",
    )

    n_unmatched = merged["sentiment_label"].isna().sum()
    pct_unmatched = 100 * n_unmatched / len(merged)
    print(f"[join] {n_unmatched}/{len(merged)} trade rows "
          f"({pct_unmatched:.1f}%) failed to match a sentiment date")

    if pct_unmatched > 5:
        print("[join] WARNING: >5% unmatched -- review date/timezone logic!")

    # Drop the redundant `date` column from sentiment
    merged = merged.drop(columns=["date"], errors="ignore")
    return merged


def run(raw_dir: str, processed_dir: str) -> pd.DataFrame:
    """Execute the full load → clean → join pipeline and save the result."""
    raw = Path(raw_dir)
    processed = Path(processed_dir)
    processed.mkdir(parents=True, exist_ok=True)

    # Load
    sentiment = load_sentiment(raw / "fear_greed_index.csv")
    trades = load_trades(raw / "historical_trader_data.csv")

    # Clean
    trades = clean_trades(trades)

    # Join
    joined = join_data(trades, sentiment)

    # Save
    out_path = processed / "joined.csv"
    joined.to_csv(out_path, index=False)
    print(f"[save] Joined table saved to {out_path} ({len(joined)} rows)")

    return joined
