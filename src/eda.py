"""
eda.py — Exploratory Data Analysis charts for sentiment-trader analysis.

Generates 6 publication-quality charts, each answering a specific question.
All charts share a consistent style and sentiment color mapping.
"""

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for pipeline use

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path


# ---------------------------------------------------------------------------
# Shared style and color configuration
# ---------------------------------------------------------------------------
plt.style.use("seaborn-v0_8-whitegrid")

SENTIMENT_COLORS = {
    "Extreme Fear": "#d32f2f",
    "Fear": "#ff7043",
    "Neutral": "#ffd54f",
    "Greed": "#66bb6a",
    "Extreme Greed": "#2e7d32",
}

SENTIMENT_ORDER = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]

# Consistent figure params
FIG_DPI = 150
FIG_SIZE = (12, 6)
FIG_SIZE_WIDE = (14, 6)
FIG_SIZE_SQUARE = (10, 8)


def _ensure_dir(path: Path):
    """Create output directory if it doesn't exist."""
    path.mkdir(parents=True, exist_ok=True)


def _sentiment_palette(labels):
    """Return a list of colors matching the labels in order."""
    return [SENTIMENT_COLORS.get(l, "#999999") for l in labels]


# ---------------------------------------------------------------------------
# Chart 1: Time series — daily aggregate PnL overlaid with sentiment score
# ---------------------------------------------------------------------------
def chart_pnl_sentiment_timeseries(daily_df: pd.DataFrame, out_dir: Path):
    """Time series of daily aggregate PnL with sentiment score overlay.

    Question answered: What's the big-picture story of performance vs. sentiment?
    """
    _ensure_dir(out_dir)

    # Aggregate across all accounts per day
    daily_agg = daily_df.groupby("trade_date").agg(
        total_pnl=("daily_pnl", "sum"),
        mean_sentiment=("sentiment_score", "mean"),
    ).reset_index()
    daily_agg["trade_date"] = pd.to_datetime(daily_agg["trade_date"])
    daily_agg = daily_agg.sort_values("trade_date")

    fig, ax1 = plt.subplots(figsize=FIG_SIZE_WIDE)

    # PnL bars
    colors = ["#2e7d32" if v >= 0 else "#d32f2f" for v in daily_agg["total_pnl"]]
    ax1.bar(daily_agg["trade_date"], daily_agg["total_pnl"],
            color=colors, alpha=0.7, width=0.8, label="Daily Aggregate PnL")
    ax1.set_ylabel("Total Daily PnL (USD)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("")
    ax1.tick_params(axis="y")

    # Sentiment line on secondary axis
    ax2 = ax1.twinx()
    ax2.plot(daily_agg["trade_date"], daily_agg["mean_sentiment"],
             color="#1565c0", linewidth=2, alpha=0.9, label="Sentiment Score")
    ax2.set_ylabel("Fear & Greed Index (0–100)", fontsize=12, fontweight="bold",
                   color="#1565c0")
    ax2.tick_params(axis="y", labelcolor="#1565c0")
    ax2.set_ylim(0, 100)

    # Sentiment zone shading
    ax2.axhspan(0, 25, alpha=0.05, color="#d32f2f")
    ax2.axhspan(75, 100, alpha=0.05, color="#2e7d32")

    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax1.xaxis.set_major_locator(mdates.MonthLocator())
    fig.autofmt_xdate(rotation=45)

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left",
               framealpha=0.9)

    plt.title("Daily Aggregate PnL vs. Market Sentiment", fontsize=14,
              fontweight="bold", pad=15)
    plt.tight_layout()
    fig.savefig(out_dir / "pnl_sentiment_timeseries.png", dpi=FIG_DPI,
                bbox_inches="tight")
    plt.close(fig)
    print("[eda] Chart 1: pnl_sentiment_timeseries.png [OK]")


# ---------------------------------------------------------------------------
# Chart 2: Boxplot — daily PnL by sentiment classification
# ---------------------------------------------------------------------------
def chart_pnl_by_sentiment_box(daily_df: pd.DataFrame, out_dir: Path):
    """Boxplot of daily PnL across sentiment buckets.

    Question answered: Is performance statistically different across sentiment regimes?
    """
    _ensure_dir(out_dir)

    fig, ax = plt.subplots(figsize=FIG_SIZE)
    present = [s for s in SENTIMENT_ORDER if s in daily_df["sentiment_label"].values]

    sns.boxplot(
        data=daily_df, x="sentiment_label", y="daily_pnl",
        order=present,
        palette={s: SENTIMENT_COLORS[s] for s in present},
        showfliers=False, ax=ax,
    )

    # Overlay strip for density
    sns.stripplot(
        data=daily_df, x="sentiment_label", y="daily_pnl",
        order=present, color="black", alpha=0.15, size=2, jitter=True, ax=ax,
    )

    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--", alpha=0.6)
    ax.set_xlabel("Sentiment Classification", fontsize=12, fontweight="bold")
    ax.set_ylabel("Daily PnL (USD)", fontsize=12, fontweight="bold")
    ax.set_title("Daily PnL Distribution by Market Sentiment",
                 fontsize=14, fontweight="bold")

    # Add median annotations
    medians = daily_df.groupby("sentiment_label")["daily_pnl"].median()
    for i, label in enumerate(present):
        if label in medians.index:
            ax.text(i, medians[label], f"  ${medians[label]:.0f}",
                    va="center", fontsize=9, color="black", fontweight="bold")

    plt.tight_layout()
    fig.savefig(out_dir / "pnl_by_sentiment_box.png", dpi=FIG_DPI,
                bbox_inches="tight")
    plt.close(fig)
    print("[eda] Chart 2: pnl_by_sentiment_box.png [OK]")


# ---------------------------------------------------------------------------
# Chart 3: Bar chart — win rate by sentiment classification
# ---------------------------------------------------------------------------
def chart_winrate_by_sentiment(daily_df: pd.DataFrame, out_dir: Path):
    """Bar chart of mean win rate by sentiment bucket.

    Question answered: Does trade quality shift with sentiment regime?
    """
    _ensure_dir(out_dir)

    present = [s for s in SENTIMENT_ORDER if s in daily_df["sentiment_label"].values]
    wr_by_sent = daily_df.groupby("sentiment_label")["win_rate"].agg(
        ["mean", "std", "count"]
    ).reindex(present)

    fig, ax = plt.subplots(figsize=FIG_SIZE)
    bars = ax.bar(
        range(len(present)), wr_by_sent["mean"],
        yerr=wr_by_sent["std"] / np.sqrt(wr_by_sent["count"]),  # SE
        capsize=4, color=_sentiment_palette(present),
        edgecolor="white", linewidth=0.8,
    )

    # Value labels
    for bar, val in zip(bars, wr_by_sent["mean"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.1%}", ha="center", va="bottom", fontsize=10,
                fontweight="bold")

    ax.set_xticks(range(len(present)))
    ax.set_xticklabels(present, fontsize=11)
    ax.set_ylabel("Mean Win Rate", fontsize=12, fontweight="bold")
    ax.set_xlabel("Sentiment Classification", fontsize=12, fontweight="bold")
    ax.set_title("Win Rate by Market Sentiment (Account-Day Level)",
                 fontsize=14, fontweight="bold")
    ax.set_ylim(0, min(1.0, wr_by_sent["mean"].max() * 1.3))

    plt.tight_layout()
    fig.savefig(out_dir / "winrate_by_sentiment.png", dpi=FIG_DPI,
                bbox_inches="tight")
    plt.close(fig)
    print("[eda] Chart 3: winrate_by_sentiment.png [OK]")


# ---------------------------------------------------------------------------
# Chart 4: Scatter — position size vs. PnL, colored by sentiment
# ---------------------------------------------------------------------------
def chart_position_vs_pnl(trade_df: pd.DataFrame, out_dir: Path):
    """Scatter plot of position size vs PnL, colored by sentiment.

    Question answered: Does high position sizing pay off differently by regime?
    """
    _ensure_dir(out_dir)

    # Sample if dataset is very large to keep chart readable
    plot_df = trade_df.dropna(subset=["sentiment_label"]).copy()
    if len(plot_df) > 5000:
        plot_df = plot_df.sample(5000, random_state=42)

    fig, ax = plt.subplots(figsize=FIG_SIZE)
    present = [s for s in SENTIMENT_ORDER if s in plot_df["sentiment_label"].values]

    for label in present:
        subset = plot_df[plot_df["sentiment_label"] == label]
        ax.scatter(
            subset["Size USD"], subset["Closed PnL"],
            c=SENTIMENT_COLORS[label], label=label,
            alpha=0.4, s=15, edgecolors="none",
        )

    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--", alpha=0.6)
    ax.set_xlabel("Position Size (USD)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Closed PnL (USD)", fontsize=12, fontweight="bold")
    ax.set_title("Position Size vs. PnL by Market Sentiment",
                 fontsize=14, fontweight="bold")
    ax.legend(title="Sentiment", framealpha=0.9, fontsize=9)

    plt.tight_layout()
    fig.savefig(out_dir / "position_vs_pnl_scatter.png", dpi=FIG_DPI,
                bbox_inches="tight")
    plt.close(fig)
    print("[eda] Chart 4: position_vs_pnl_scatter.png [OK]")


# ---------------------------------------------------------------------------
# Chart 5: Correlation heatmap (numeric features)
# ---------------------------------------------------------------------------
def chart_correlation_heatmap(daily_df: pd.DataFrame, out_dir: Path):
    """Correlation heatmap of numeric features.

    Question answered: Which relationships merit statistical testing?
    """
    _ensure_dir(out_dir)

    numeric_cols = ["daily_pnl", "daily_net_pnl", "win_rate",
                    "risk_reward_ratio", "sentiment_score", "trade_count"]
    available = [c for c in numeric_cols if c in daily_df.columns]
    corr = daily_df[available].corr(method="spearman")

    fig, ax = plt.subplots(figsize=FIG_SIZE_SQUARE)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f",
        cmap="RdYlGn", center=0, vmin=-1, vmax=1,
        square=True, linewidths=0.5,
        cbar_kws={"shrink": 0.8, "label": "Spearman ρ"},
        ax=ax,
    )

    ax.set_title("Feature Correlation Matrix (Spearman)",
                 fontsize=14, fontweight="bold", pad=15)
    plt.tight_layout()
    fig.savefig(out_dir / "correlation_heatmap.png", dpi=FIG_DPI,
                bbox_inches="tight")
    plt.close(fig)
    print("[eda] Chart 5: correlation_heatmap.png [OK]")


# ---------------------------------------------------------------------------
# Chart 6: Histogram — PnL distribution split by sentiment
# ---------------------------------------------------------------------------
def chart_pnl_distribution_by_sentiment(daily_df: pd.DataFrame, out_dir: Path):
    """Overlaid histograms of daily PnL by sentiment classification.

    Question answered: What's the shape/skew of PnL across regimes?
    (This determines which statistical test is valid.)
    """
    _ensure_dir(out_dir)

    present = [s for s in SENTIMENT_ORDER if s in daily_df["sentiment_label"].values]

    fig, ax = plt.subplots(figsize=FIG_SIZE)
    for label in present:
        subset = daily_df[daily_df["sentiment_label"] == label]["daily_pnl"].dropna()
        ax.hist(
            subset, bins=50, alpha=0.45, label=label,
            color=SENTIMENT_COLORS[label], edgecolor="white", linewidth=0.3,
        )

    ax.axvline(0, color="gray", linewidth=1, linestyle="--", alpha=0.7)
    ax.set_xlabel("Daily PnL (USD)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Frequency", fontsize=12, fontweight="bold")
    ax.set_title("PnL Distribution by Sentiment Classification",
                 fontsize=14, fontweight="bold")
    ax.legend(title="Sentiment", framealpha=0.9)

    plt.tight_layout()
    fig.savefig(out_dir / "pnl_distribution_by_sentiment.png", dpi=FIG_DPI,
                bbox_inches="tight")
    plt.close(fig)
    print("[eda] Chart 6: pnl_distribution_by_sentiment.png [OK]")


# ---------------------------------------------------------------------------
# Runner — called by run_pipeline.py
# ---------------------------------------------------------------------------
def run(daily_features_df: pd.DataFrame, trade_features_df: pd.DataFrame,
        figures_dir: str):
    """Generate all 6 EDA charts."""
    out = Path(figures_dir)
    _ensure_dir(out)

    chart_pnl_sentiment_timeseries(daily_features_df, out)
    chart_pnl_by_sentiment_box(daily_features_df, out)
    chart_winrate_by_sentiment(daily_features_df, out)
    chart_position_vs_pnl(trade_features_df, out)
    chart_correlation_heatmap(daily_features_df, out)
    chart_pnl_distribution_by_sentiment(daily_features_df, out)

    print(f"\n[eda] All 6 charts saved to {out}/")
