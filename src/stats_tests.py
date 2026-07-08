"""
stats_tests.py — Statistical analysis for sentiment-trader analysis.

Four tests, each returning a dict:
    {"test": name, "statistic": float, "p_value": float, "interpretation": str}

1. Shapiro-Wilk normality check on daily PnL
2. Kruskal-Wallis across sentiment groups
3. Spearman correlations (sentiment_score vs. key metrics)
4. Chi-square on position_size_bucket × sentiment_label
"""

import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path


ALPHA = 0.05  # significance level


# ---------------------------------------------------------------------------
# Test 1: Normality check
# ---------------------------------------------------------------------------
def test_normality(daily_df: pd.DataFrame) -> dict:
    """Shapiro-Wilk test on daily PnL.

    If N > 5000, subsample to 5000 (Shapiro-Wilk's practical limit).
    """
    pnl = daily_df["daily_pnl"].dropna()
    sample = pnl.sample(min(5000, len(pnl)), random_state=42)

    stat, p = stats.shapiro(sample)

    if p < ALPHA:
        interp = (f"Daily PnL is NOT normally distributed (p={p:.2e}). "
                  f"Non-parametric tests (Mann-Whitney, Kruskal-Wallis) are appropriate.")
    else:
        interp = (f"Daily PnL appears normally distributed (p={p:.4f}). "
                  f"Parametric tests could be used, but non-parametric tests remain valid.")

    return {"test": "Shapiro-Wilk (normality)", "statistic": stat,
            "p_value": p, "interpretation": interp}


# ---------------------------------------------------------------------------
# Test 2: Kruskal-Wallis across sentiment groups
# ---------------------------------------------------------------------------
def test_kruskal_wallis(daily_df: pd.DataFrame) -> dict:
    """Kruskal-Wallis H-test: is daily PnL different across sentiment groups?"""
    groups = []
    labels = []
    for label, group in daily_df.groupby("sentiment_label"):
        pnl = group["daily_pnl"].dropna()
        if len(pnl) >= 5:  # minimum sample size
            groups.append(pnl.values)
            labels.append(label)

    if len(groups) < 2:
        return {"test": "Kruskal-Wallis (PnL by sentiment)",
                "statistic": np.nan, "p_value": np.nan,
                "interpretation": "Insufficient groups with ≥5 observations."}

    stat, p = stats.kruskal(*groups)

    n_per_group = ", ".join(f"{l}: n={len(g)}" for l, g in zip(labels, groups))

    if p < ALPHA:
        interp = (f"Significant difference in daily PnL across sentiment groups "
                  f"(H={stat:.2f}, p={p:.2e}). Groups: {n_per_group}.")
    else:
        interp = (f"No significant difference in daily PnL across sentiment groups "
                  f"(H={stat:.2f}, p={p:.4f}). Groups: {n_per_group}.")

    return {"test": "Kruskal-Wallis (PnL by sentiment)", "statistic": stat,
            "p_value": p, "interpretation": interp}


# ---------------------------------------------------------------------------
# Test 3: Spearman correlations
# ---------------------------------------------------------------------------
def test_spearman_correlations(daily_df: pd.DataFrame) -> list[dict]:
    """Spearman ρ between sentiment_score and key metrics."""
    results = []
    targets = {
        "daily_pnl": "Daily PnL",
        "win_rate": "Win Rate",
    }

    for col, label in targets.items():
        if col not in daily_df.columns:
            continue
        valid = daily_df[["sentiment_score", col]].dropna()
        if len(valid) < 10:
            results.append({
                "test": f"Spearman (sentiment_score vs {label})",
                "statistic": np.nan, "p_value": np.nan,
                "interpretation": f"Insufficient data for {label} correlation.",
            })
            continue

        rho, p = stats.spearmanr(valid["sentiment_score"], valid[col])

        strength = "negligible"
        if abs(rho) >= 0.7:
            strength = "strong"
        elif abs(rho) >= 0.4:
            strength = "moderate"
        elif abs(rho) >= 0.2:
            strength = "weak"

        direction = "positive" if rho > 0 else "negative"
        sig = "significant" if p < ALPHA else "not significant"

        interp = (f"{strength.capitalize()} {direction} correlation "
                  f"(rho={rho:.4f}, p={p:.2e}, n={len(valid)}), {sig} at alpha={ALPHA}.")

        results.append({
            "test": f"Spearman (sentiment_score vs {label})",
            "statistic": rho, "p_value": p, "interpretation": interp,
        })

    return results


# ---------------------------------------------------------------------------
# Test 4: Chi-square — position_size_bucket × sentiment_label
# ---------------------------------------------------------------------------
def test_chi_square_position_sentiment(trade_df: pd.DataFrame) -> dict:
    """Chi-square test of independence: do traders change position sizing
    across sentiment regimes?
    """
    cols = ["position_size_bucket", "sentiment_label"]
    valid = trade_df[cols].dropna()

    if len(valid) < 20:
        return {"test": "Chi-square (position_size vs sentiment)",
                "statistic": np.nan, "p_value": np.nan,
                "interpretation": "Insufficient data for chi-square test."}

    contingency = pd.crosstab(valid["position_size_bucket"],
                              valid["sentiment_label"])

    chi2, p, dof, expected = stats.chi2_contingency(contingency)

    if p < ALPHA:
        interp = (f"Position size and sentiment are NOT independent "
                  f"(chi2={chi2:.2f}, dof={dof}, p={p:.2e}). "
                  f"Traders significantly change position sizing across sentiment regimes.")
    else:
        interp = (f"Position size and sentiment appear independent "
                  f"(chi2={chi2:.2f}, dof={dof}, p={p:.4f}). "
                  f"No evidence that traders change position sizing with sentiment.")

    return {"test": "Chi-square (position_size vs sentiment)",
            "statistic": chi2, "p_value": p, "interpretation": interp}


# ---------------------------------------------------------------------------
# Runner — called by run_pipeline.py
# ---------------------------------------------------------------------------
def run(daily_features_df: pd.DataFrame, trade_features_df: pd.DataFrame,
        output_dir: str) -> pd.DataFrame:
    """Execute all statistical tests and save results."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    results = []

    # Test 1: normality
    print("\n" + "=" * 60)
    print("STATISTICAL ANALYSIS")
    print("=" * 60)

    r = test_normality(daily_features_df)
    results.append(r)
    print(f"\n[stats] {r['test']}: {r['interpretation']}")

    # Test 2: Kruskal-Wallis
    r = test_kruskal_wallis(daily_features_df)
    results.append(r)
    print(f"\n[stats] {r['test']}: {r['interpretation']}")

    # Test 3: Spearman correlations (returns a list)
    spearman_results = test_spearman_correlations(daily_features_df)
    for r in spearman_results:
        results.append(r)
        print(f"\n[stats] {r['test']}: {r['interpretation']}")

    # Test 4: Chi-square
    r = test_chi_square_position_sentiment(trade_features_df)
    results.append(r)
    print(f"\n[stats] {r['test']}: {r['interpretation']}")

    print("\n" + "=" * 60)

    # Save summary
    summary_df = pd.DataFrame(results)
    summary_path = out / "stats_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"\n[stats] Results saved to {summary_path}")

    return summary_df
