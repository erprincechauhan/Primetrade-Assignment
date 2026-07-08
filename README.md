# Market Sentiment vs. Trader Performance Analysis

This project analyzes the relationship between market sentiment (using the Fear & Greed Index) and trader performance (using transaction-level historical trader logs).

## Requirements
To run this project, you need Python 3.8+ installed with the dependencies listed in `requirements.txt`.
Install them via:
```bash
pip install -r requirements.txt
```

Alternatively, install manually:
```bash
pip install pandas numpy matplotlib seaborn scipy
```

## Running the Analysis Pipeline
Execute the full analysis pipeline from load/clean to stats output and figure generation with one command:
```bash
python src/run_pipeline.py
```
*Note: Make sure to execute the command from the root `sentiment-trader-analysis/` directory.*

## Folder Structure
```
sentiment-trader-analysis/
│
├── data/
│   ├── raw/                  # Contains raw CSVs (fear_greed_index.csv, historical_trader_data.csv)
│   └── processed/            # Contains processed data (joined.csv, daily_features.csv, features.csv, stats_summary.csv)
│
├── src/
│   ├── load_clean.py         # Pipeline Stage 1: Load, Clean, and UTC Join
│   ├── features.py           # Pipeline Stage 2: Feature Engineering (Account-Day Level)
│   ├── eda.py                # Pipeline Stage 3: Generates 6 EDA Charts
│   ├── stats_tests.py        # Pipeline Stage 4: Runs Shapiro-Wilk, Kruskal-Wallis, Spearman, Chi-square
│   └── run_pipeline.py       # Pipeline Orchestration Script
│
├── outputs/
│   └── figures/              # Generated EDA Chart PNGs
│
├── reports/
│   └── final_report.md       # Final analytical and statistical findings summary report
│
├── README.md                 # Running instructions and overview
└── requirements.txt          # Python project dependencies
```

## Key Findings
- **Trader Performance & Sentiment Regime**: Trader Daily PnL differs significantly across sentiment regimes ($p < 0.01$). Specifically, we find a weak negative correlation between sentiment index values and daily PnL ($\rho = -0.25$, $p = 0.027$). As greed increases, daily PnL decreases.
- **Position Sizing and Overconfidence**: Traders do not maintain independent position sizing behaviors across regimes ($p < 0.001$, Chi-square). Instead, they significantly increase their position size in Greed/Extreme Greed regimes.
- **Win Rates vs. Payout Asymmetry**: Win rates remain high (around 80%) across all regimes and do not show a statistically significant correlation with sentiment. This indicates that greed regimes do not impact accuracy, but rather cause larger average drawdowns due to increased trade size.

For detailed analysis, figures, and methodology, see [reports/final_report.md](reports/final_report.md).
