"""
features.py — Feature engineering for sentiment-trader analysis.

All functions take a DataFrame in and return a DataFrame with new columns added.
"""

import pandas as pd
import numpy as np


def build_daily_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute daily features per (Account, trade_date).

    All metrics are at account-day granularity so they vary by sentiment day.

    Returns a DataFrame with columns:
        Account, trade_date, daily_pnl, daily_fee, daily_net_pnl,
        trade_count, win_rate, risk_reward_ratio,
        plus sentiment columns from the first row of each group.

    Notes:
        - win_rate denominator excludes trades with Closed PnL == 0
          (likely position-opening fills, not realised wins or losses).
        - risk_reward_ratio is NaN when there are no losing trades in
          the day (avoids division-by-zero).
    """

    def _daily_stats(group):
        pnl = group["Closed PnL"]
        fee = group["Fee"]

        # --- core PnL ---
        daily_pnl = pnl.sum()
        daily_fee = fee.sum()

        # --- win rate (exclude zero-PnL fills) ---
        non_zero = pnl[pnl != 0]
        if len(non_zero) > 0:
            win_rate = (non_zero > 0).sum() / len(non_zero)
        else:
            win_rate = np.nan

        # --- risk/reward ratio ---
        wins = pnl[pnl > 0]
        losses = pnl[pnl < 0]
        avg_win = wins.mean() if len(wins) > 0 else 0.0
        avg_loss = abs(losses.mean()) if len(losses) > 0 else 0.0
        rr_ratio = avg_win / avg_loss if avg_loss > 0 else np.nan

        return pd.Series({
            "daily_pnl": daily_pnl,
            "daily_fee": daily_fee,
            "daily_net_pnl": daily_pnl - daily_fee,
            "trade_count": len(group),
            "win_rate": win_rate,
            "risk_reward_ratio": rr_ratio,
            "sentiment_label": group["sentiment_label"].iloc[0],
            "sentiment_score": group["sentiment_score"].iloc[0],
            "sentiment_bucket": group["sentiment_bucket"].iloc[0],
        })

    agg = df.groupby(["Account", "trade_date"]).apply(
        _daily_stats, include_groups=False
    ).reset_index()

    print(f"[features] Built daily features: {len(agg)} account-day rows "
          f"from {df['Account'].nunique()} accounts")
    print(f"[features] Win rate (account-day) -- "
          f"mean: {agg['win_rate'].mean():.3f}, "
          f"median: {agg['win_rate'].median():.3f}")
    return agg


def add_position_size_bucket(df: pd.DataFrame) -> pd.DataFrame:
    """Add position size buckets (tertiles of Size USD) to trade-level data.

    This replaces the leverage_bucket from the blueprint since no leverage
    column exists — position size serves as the risk-appetite proxy.
    """
    df = df.copy()

    # Compute tertile cutoffs from the data
    try:
        df["position_size_bucket"], bins = pd.qcut(
            df["Size USD"], q=3, labels=["Small", "Medium", "Large"],
            retbins=True, duplicates="drop"
        )
        print(f"[features] Position size bucket cutoffs: "
              f"Small < ${bins[1]:.2f} | Medium < ${bins[2]:.2f} | Large")
    except ValueError:
        # Fallback if quantile binning fails (e.g., too many identical values)
        median_size = df["Size USD"].median()
        q75 = df["Size USD"].quantile(0.75)
        df["position_size_bucket"] = pd.cut(
            df["Size USD"],
            bins=[-np.inf, median_size, q75, np.inf],
            labels=["Small", "Medium", "Large"],
        )
        print(f"[features] Position size buckets (fallback): "
              f"Small < ${median_size:.2f} | Medium < ${q75:.2f} | Large")

    return df


def add_net_pnl(df: pd.DataFrame) -> pd.DataFrame:
    """Add net PnL (Closed PnL minus Fee) to trade-level data."""
    df = df.copy()
    df["net_pnl"] = df["Closed PnL"] - df["Fee"]
    return df


def run(joined_df: pd.DataFrame, processed_dir: str) -> tuple:
    """Execute all feature engineering and save results.

    Returns:
        (daily_features_df, trade_level_df)
    """
    from pathlib import Path
    processed = Path(processed_dir)

    # Trade-level features
    joined_df = add_net_pnl(joined_df)
    joined_df = add_position_size_bucket(joined_df)

    # Account-day aggregation (includes daily_pnl, win_rate, risk_reward_ratio)
    daily_features = build_daily_features(joined_df)

    # Save
    daily_features.to_csv(processed / "daily_features.csv", index=False)
    joined_df.to_csv(processed / "features.csv", index=False)

    print(f"[features] Saved daily_features.csv ({len(daily_features)} rows), "
          f"features.csv ({len(joined_df)} rows)")

    return daily_features, joined_df
