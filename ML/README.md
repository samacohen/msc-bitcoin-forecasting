# Machine Learning Component: Greedy Lasso for Bitcoin Price Forecasting

This folder contains the machine learning component of my MSc thesis on Bitcoin price forecasting. It uses only financial, macroeconomic and blockchain data (no news data) to forecast the Bitcoin closing price 1, 3 and 7 days ahead with a Lasso regression whose feature set is chosen by multi-horizon greedy forward selection.

## Approach

- **Data.** A daily dataset combining Bitcoin price, other cryptocurrencies, equities, indices, commodities, FX, US macroeconomic series (FRED) and on-chain metrics. The cleaned dataset is `data/combined_data_cleaned.csv`; `src/downloader.py` rebuilds it from the sources listed in `data/Factors.xlsx`.
- **Feature engineering** (`src/feature_pipeline.py`). Lags, moving averages, ratios, technical indicators and pairwise interactions, giving a pool of 238 candidate features. All transformations are fitted on the training window only.
- **Feature selection.** A target-aware correlation pruning step (threshold 0.95), followed by greedy forward selection using Lasso with adjusted R-squared as the criterion. Selection is run for each horizon and includes a condition-number check and a multi-horizon robustness constraint, so that a feature that hurts another horizon is rejected.
- **Target types.** Raw price, log price and percentage change were each evaluated (`pct_BTC` is derived in the script).
- **Validation.** A chronological train/test split with a 30-day embargo between them, to prevent leakage from lagged and rolling features. Training: 10 April 2020 to 17 July 2024; embargo: 18 July to 15 August 2024; test: 16 August 2024 to 28 May 2025. Full walk-forward retraining was computationally infeasible with greedy selection, so the model is fitted once on the training window (see the thesis methodology chapter for the discussion of this trade-off).
- **Evaluation.** R-squared, adjusted R-squared, MAE, MAPE, directional accuracy, train/test overfitting gap, and residual diagnostics (Durbin-Watson, Shapiro-Wilk, bootstrap confidence intervals on MAE).

## Layout

```
ML/
  run_greedy_lasso_only.py   Main entry point: runs the Greedy Lasso analysis for all targets and horizons
  requirements.txt
  src/
    feature_pipeline.py      Feature engineering, correlation pruning, greedy selection (also used by the Ensemble component)
    btc_predictor.py         Train/predict wrapper around the feature pipeline and Lasso/Ridge models
    downloader.py            Downloads Yahoo Finance, FRED and blockchain data and builds the combined dataset
    config.py                Date range, paths, FRED API key (read from environment)
  data/
    combined_data_cleaned.csv   Cleaned input dataset used by the models
    Factors.xlsx                Factor/ticker list driving the downloader
    downloads/                  Raw per-series CSVs produced by the downloader
  results/                   Final figures and Excel report from the thesis run
```

## Running

```bash
pip install -r requirements.txt
python run_greedy_lasso_only.py
```

Figures and an Excel report (`enhanced_greedy_lasso_analysis_<timestamp>.xlsx`) are written to `results/`. The greedy selection is slow; expect several hours per horizon. The committed `results/greedy_lasso_results.xlsx` is the report from the run reported in the thesis.

To rebuild the dataset from source (optional), obtain a free FRED API key and run:

```bash
export FRED_API_KEY=your_key_here
python src/downloader.py
```

## Headline results (test set, raw price target)

| Horizon | R-squared | Adj. R-squared | MAE (USD) | MAPE | Directional accuracy |
|---------|-----------|----------------|-----------|------|----------------------|
| 1-day   | 0.983     | 0.982          | 1,634.15  | 1.89% | 85.61% |
| 3-day   | 0.862     | 0.854          | 4,831.59  | 5.50% | 47.16% |
| 7-day   | 0.584     | 0.558          | 8,566.65  | 9.59% | 54.68% |

The model selected 16 features, with the 7-day moving average of the Bitcoin price chosen first. Log-transformed targets (R-squared of -0.852, -1.348 and -2.188 at 1, 3 and 7 days) and percentage-change targets failed to beat a mean forecast, so raw price was used as the primary target. Accuracy degrades with horizon and the train/test gap grows from 0.015 to 0.375, so longer-horizon performance should be read with caution. Within the full ensemble comparison in the thesis (where the Greedy Lasso is re-run on the unified feature pool), the ML model reaches R-squared of 0.988 at 1 day, with the stacked ARIMAX+ML model performing best at 3 and 7 days.

## Notes

- The Ensemble component imports `src/feature_pipeline.py` from this folder.
- Results depend on the data snapshot in `data/`; re-downloading will give different values.
