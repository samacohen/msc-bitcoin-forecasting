# Bitcoin Price Forecasting: Time-Series Models

This component contains the time-series forecasting experiments from my MSc thesis on Bitcoin price prediction. It compares three families of models at 1-, 3- and 7-day horizons using financial, macroeconomic and blockchain data:

- **ARIMA(1,0,2)** on Bitcoin log returns, used as the statistical baseline.
- **LSTM** networks (two LSTM layers of 50 units followed by a 25-unit dense layer) in two configurations: a simple version using Bitcoin history only, and a version whose inputs are chosen by greedy feature selection.
- **ARIMAX with feature engineering**, the headline model. Candidate exogenous features (238 in total) are built from technical indicators (moving-average ratios, volatility, momentum), 7- and 30-day lags of other assets, pairwise interaction terms and derived ratios. A greedy forward selection then adds features one at a time, maximising adjusted R-squared subject to a condition-number cap (kappa < 30) to control multicollinearity.

## Validation design

All models forecast cumulative log returns over the horizon and are scored on the price level. The test window is the final ~285 days of the sample (August 2024 to May 2025). A 30-day embargo between the end of the training data and the start of the test window prevents leakage from lagged and rolling features. Parameters are fitted once on the training window and held fixed while predictions are generated across the test window. A fully refitted daily walk-forward evaluation with greedy selection was computationally infeasible (roughly 500,000 model fits per horizon), so this single-split design is what produced every reported result. Performance is reported with MAE, RMSE, MAPE, R-squared, directional accuracy, permutation tests, bootstrap confidence intervals, Durbin-Watson and Shapiro-Wilk diagnostics.

## Layout

```
data/       combined_data_cleaned.csv (BTC plus financial, macro and on-chain series), btc_data.csv (BTC close)
src/        modelling and analysis scripts
results/
  predictions/   one CSV of actual vs predicted prices per model and horizon (used by the ensemble and comparison plots)
  metrics/       one Excel workbook per model and horizon (predictions, metrics, selected features)
figures/    performance plots per model, cross-model comparison figures
```

Scripts in `src/`:

| Script | Purpose |
| --- | --- |
| `btc_simple_forecast.py`, `_3day.py`, `_7day.py` | ARIMA baseline at 1, 3 and 7 days (the 1-day script also produces the exploratory analysis plots in `figures/eda/`) |
| `btc_lstm.py`, `btc_lstm_3day.py`, `btc_lstm_7day.py` | Simple and greedy-feature LSTMs at each horizon |
| `btc_arimax_with_feature_engineering.py`, `_3day.py`, `_7day.py` | ARIMAX with engineered features and greedy selection |
| `create_comparison_plots.py` | Cross-model comparison figures and ARIMAX error-trajectory analysis (reads `results/predictions/`) |

## Running

```
pip install -r requirements.txt
python src/btc_simple_forecast.py
python src/btc_lstm.py
python src/btc_arimax_with_feature_engineering.py
# repeat the _3day and _7day variants, then:
python src/create_comparison_plots.py
```

Paths are resolved relative to each script, so they can be run from any directory. The greedy ARIMAX search is expensive (hours per horizon). The committed files in `results/` and `figures/` are the outputs from the thesis runs. LSTM results will vary slightly between runs because of random initialisation.

## Headline results

Test-set price-level results (from the thesis results chapter):

| Model | Horizon | MAE ($) | RMSE ($) | R-squared | Directional accuracy (%) |
| --- | --- | --- | --- | --- | --- |
| ARIMA | 1-day | 1,612.10 | 2,269.64 | 0.971 | 48.6 |
| ARIMA | 3-day | 1,661.73 | 2,301.11 | 0.970 | 48.2 |
| ARIMA | 7-day | 1,788.15 | 2,389.58 | 0.967 | 48.1 |
| Simple LSTM | 1-day | 1,562.38 | 2,188.31 | 0.971 | 47.0 |
| Greedy LSTM | 1-day | 1,572.51 | 2,200.51 | 0.971 | 47.0 |
| Simple LSTM | 3-day | 2,727.17 | 3,679.18 | 0.788 | 54.9 |
| Greedy LSTM | 3-day | 2,690.03 | 3,589.61 | 0.798 | 52.7 |
| Simple LSTM | 7-day | 4,158.04 | 5,283.23 | 0.572 | 52.2 |
| Greedy LSTM | 7-day | 4,514.34 | 5,661.34 | 0.508 | 50.6 |
| ARIMAX (feature engineering) | 1-day | 582.60 | 921.06 | 0.997 | 91.2 |
| ARIMAX (feature engineering) | 3-day | 1,578.85 | 2,193.41 | 0.981 | 49.3 |
| ARIMAX (feature engineering) | 7-day | 1,597.64 | 2,230.69 | 0.980 | 46.8 |

- ARIMAX with engineered features cut 1-day MAE by 63.0% relative to ARIMA (582.60 vs 1,612.10 dollars), with 91.2% directional accuracy. The gains at 3 and 7 days were 5.0% and 10.7%.
- ARIMAX error plateaus between the 3- and 7-day horizons (difference of 18.79 dollars), whereas ARIMA and LSTM errors keep growing. Its directional accuracy falls to chance level at those horizons, a magnitude-versus-direction trade-off that follows from optimising adjusted R-squared.
- At 1 day, ARIMA and both LSTMs are within about 50 dollars of MAE of each other; at 3 and 7 days the LSTMs are markedly worse than the ARIMA baseline.
- All models have permutation-test p-values below 0.001 at every horizon, and residuals are non-normal (Shapiro-Wilk), so confidence intervals are bootstrapped.
- Over the test window ARIMAX 1-day MAE fell from 1,760.86 dollars in the first 30 test days to 542.59 dollars in the last 30, so the frozen parameters did not visibly go stale.

The ARIMAX and LSTM predictions in `results/predictions/` are also consumed by the ensemble component.
