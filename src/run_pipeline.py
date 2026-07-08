"""
run_pipeline.py — Orchestrates the full sentiment-trader analysis pipeline.

Usage:
    python src/run_pipeline.py

Stages (in order):
    1. Load & clean raw data, join on UTC date
    2. Feature engineering (account-day level)
    3. EDA chart generation (6 charts)
    4. Statistical analysis (4 tests)

All outputs are regenerated from scratch on every run.
"""

import sys
import time
from pathlib import Path

# Ensure src/ is importable regardless of working directory
SRC_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

import load_clean
import features
import eda
import stats_tests


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
RAW_DIR = str(PROJECT_DIR / "data" / "raw")
PROCESSED_DIR = str(PROJECT_DIR / "data" / "processed")
FIGURES_DIR = str(PROJECT_DIR / "outputs" / "figures")


def main():
    start = time.time()
    print("=" * 60)
    print("SENTIMENT vs. TRADER PERFORMANCE — ANALYSIS PIPELINE")
    print("=" * 60)

    # ------------------------------------------------------------------
    # Stage 1: Load, clean, join
    # ------------------------------------------------------------------
    print("\n>> STAGE 1: Loading, cleaning, and joining data...")
    joined_df = load_clean.run(RAW_DIR, PROCESSED_DIR)

    # ------------------------------------------------------------------
    # Stage 2: Feature engineering
    # ------------------------------------------------------------------
    print("\n>> STAGE 2: Feature engineering...")
    daily_features_df, trade_features_df = features.run(joined_df, PROCESSED_DIR)

    # ------------------------------------------------------------------
    # Stage 3: EDA charts
    # ------------------------------------------------------------------
    print("\n>> STAGE 3: Generating EDA charts...")
    eda.run(daily_features_df, trade_features_df, FIGURES_DIR)

    # ------------------------------------------------------------------
    # Stage 4: Statistical analysis
    # ------------------------------------------------------------------
    print("\n>> STAGE 4: Running statistical tests...")
    stats_summary = stats_tests.run(
        daily_features_df, trade_features_df, PROCESSED_DIR
    )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    elapsed = time.time() - start
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print(f"  Time: {elapsed:.1f}s")
    print(f"  Joined data:     data/processed/joined.csv")
    print(f"  Daily features:  data/processed/daily_features.csv")
    print(f"  Trade features:  data/processed/features.csv")
    print(f"  Charts:          outputs/figures/ (6 PNGs)")
    print(f"  Stats summary:   data/processed/stats_summary.csv")
    print("=" * 60)


if __name__ == "__main__":
    main()
