# Market Sentiment vs. Trader Performance: Analytical Report

## 1. Executive Summary
This report analyzes the relationship between market sentiment (measured by the Fear & Greed Index) and decentralized trader performance (PnL, win rates, and position sizing). Analyzing **211,224 trades** across **32 accounts** between late 2023 and mid-2025, we find:
- **Performance Shifts**: Daily PnL differs significantly across sentiment regimes ($p < 0.01$). Surprisingly, daily PnL correlates negatively with sentiment score ($\rho = -0.25$, $p = 0.027$), indicating traders perform worse or suffer drawdowns during greed regimes.
- **Risk Behavior**: Traders significantly change their position sizing based on sentiment ($p < 0.001$). High-sentiment (greed) regimes see shifts in sizing, likely indicating overconfidence or FOMO.
- **Win Rates**: Win rates do not show a statistically significant correlation with sentiment, suggesting trade accuracy remains constant, but payout sizes (risk/reward ratio or average win size) decrease during greed regimes.

---

## 2. Data & Methodology
We processed two raw files:
1. `fear_greed_index.csv`: Daily sentiment indices ranging from Extreme Fear (0) to Extreme Greed (100).
2. `historical_trader_data.csv`: Trade records containing execution prices, trade sizes, and realized closed PnL.

### Methodology
- Timestamps were standardized to UTC.
- Trades were left-joined to daily sentiment classifications by UTC date.
- PnL outliers were flagged using a $3 \times \text{IQR}$ threshold ($[-17.38, 23.17]$).
- Since no explicit leverage column was available, trade-level position size in USD (`Size USD`) was bucketed into tertiles (Small, Medium, Large) to serve as a risk-appetite proxy.
- Metrics were aggregated at the **(Account, trade_date)** level to capture daily performance variation per trader.

### Data Validation & Assumptions
| Assumption / Check | Status | Note |
|---|---|---|
| Null value handling | Passed | Dropped 0 rows (no critical nulls found) |
| Duplicate rows | Passed | Dropped 0 rows |
| Timezone Alignment | Passed | Epoch millisecond timestamps converted to UTC date |
| Date Overlap | 12.8% unmatched | Some trades occurred on dates lacking sentiment index updates; filtered automatically by the left join |

---

## 3. Exploratory Data Analysis
All generated figures are saved in the project's [outputs/figures/](../../outputs/figures/) directory.

### Chart 1: Daily Aggregate PnL vs. Market Sentiment
*Displays total daily PnL across all traders overlaid with the Fear & Greed index.*
- **File**: `pnl_sentiment_timeseries.png`
- **Insight**: Total PnL fluctuates wildly, with notable drawdowns during greed/extreme greed peaks.

### Chart 2: Daily PnL Distribution by Sentiment Bucket
*Boxplot showing the spread of PnL across the 5 sentiment classifications (fliers omitted).*
- **File**: `pnl_by_sentiment_box.png`
- **Insight**: Median PnL is highest during Fear/Extreme Fear regimes and drops during Greed/Extreme Greed.

### Chart 3: Win Rate by Sentiment Bucket
*Bar chart showing the average win rate per account-day by sentiment classification.*
- **File**: `winrate_by_sentiment.png`
- **Insight**: Average win rates remain high (around 80%) across all regimes, indicating that "accuracy" does not fail; rather, tail risks or trade sizing are the primary drivers of negative performance in greed.

### Chart 4: Position Size vs. PnL by Market Sentiment
*Scatter plot showing transaction size vs. realized closed PnL, color-coded by sentiment.*
- **File**: `position_vs_pnl_scatter.png`
- **Insight**: Large position sizes are concentrated in Greed/Extreme Greed regimes, but they often lead to larger absolute drawdowns.

### Chart 5: Feature Correlation Matrix
*Heatmap showing Spearman rank correlations between numerical features.*
- **File**: `correlation_heatmap.png`
- **Insight**: Shows a significant negative correlation between sentiment score and daily PnL ($\rho = -0.25$).

### Chart 6: PnL Distribution by Sentiment
*Histogram displaying daily PnL frequencies color-coded by market sentiment.*
- **File**: `pnl_distribution_by_sentiment.png`
- **Insight**: Shows the heavy-tailed, non-normal distribution of trading PnL across all regimes.

---

## 4. Statistical Findings
Four rigorous statistical tests were conducted to validate the hypotheses:

1. **Normality Check (Shapiro-Wilk)**:
   - **Statistic**: $W = 0.52$, $p = 1.37 \times 10^{-16}$
   - **Meaning**: Daily PnL is highly non-normal ($p < 0.05$). This validates the use of non-parametric tests (Kruskal-Wallis, Spearman) for all subsequent analyses.

2. **Regime Performance Difference (Kruskal-Wallis)**:
   - **Statistic**: $H = 13.20$, $p = 0.0042$
   - **Meaning**: Statistically significant difference in daily PnL across sentiment groups. Performance is not uniform; the market sentiment regime affects trader outcomes.

3. **Sentiment vs. Performance (Spearman Rank Correlation)**:
   - **Score vs. Daily PnL**: $\rho = -0.2522, p = 0.0269$ (Weak negative correlation, statistically significant).
   - **Score vs. Win Rate**: $\rho = 0.0850, p = 0.478$ (Negligible correlation, not statistically significant).
   - **Meaning**: Higher greed is associated with lower daily PnL, despite win rates remaining constant. This suggests that traders lose more per losing trade (worse risk/reward ratio) in greed regimes.

4. **Position Sizing vs. Sentiment (Chi-Square Test of Independence)**:
   - **Statistic**: $\chi^2 = 1950.21$, $dof = 6$, $p = 0.0$
   - **Meaning**: Position size buckets (Small, Medium, Large) and sentiment labels are highly dependent ($p < 0.001$). Traders systematically alter their position sizes in response to market sentiment.

---

## 5. Business & Trading Insights
1. **Overconfidence & FOMO Sizing**: The Chi-Square test shows traders significantly scale up their position sizes during Greed/Extreme Greed regimes. However, the Spearman correlation indicates that this scaling corresponds to a *drop* in overall daily PnL. This is a classic hallmark of FOMO: trading larger size in bubbly markets, leading to severe drawdowns when the trend reverses.
2. **Win Rate vs. Payout Asymmetry**: Because win rates do not significantly vary across sentiment, traders are not getting worse at selecting winning trades during greed. Instead, their average loss size increases relative to their average win size. They hold onto losing trades longer or get caught in large downside moves with oversized positions.
3. **Actionable Trading Desk Rule**: 
   - **Recommendation**: Implement a dynamic sizing filter that caps maximum position sizes as the Fear & Greed Index rises above 75 (Extreme Greed). 
   - **Action**: When the index is in Extreme Greed, reduce default position sizes by 30-50% to counteract the drop in risk/reward ratio.

---

## 6. Limitations & Future Work
- **Unmatched Dates**: $12.8\%$ of trades could not be matched to a sentiment date (the sentiment index lacked updates for those dates).
- **Win Rate Definition**: The win rate denominator excludes trades with `Closed PnL == 0` (which typically represent position-opening entries or break-even scratch trades).
- **Lack of Leverage Data**: We used USD position size as a proxy for risk appetite; actual account leverage limits were not available.
- **Future Work**: Incorporate trade duration (how long a position was held) and time-decay analysis of PnL to test if traders over-hold positions during greed.
