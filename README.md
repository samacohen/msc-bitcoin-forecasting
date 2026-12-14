# Predicting Bitcoin Price Movements Using Machine Learning, Traditional Forecasting, and Large Language Models

MSc dissertation, University of the Witwatersrand. Sam Cohen.

**[Read the dissertation (PDF)](Sam_Cohen_MSc_Dissertation.pdf)**

## Overview

Bitcoin is highly volatile and has no fundamental valuation framework, which makes its price hard to forecast. Most existing approaches use either numerical financial data or news sentiment on its own. In this research I tested whether the two can be combined in one framework, and whether sentiment features derived from cryptocurrency news by large language models add predictive value beyond financial and blockchain indicators.

I built four components:

| Folder | Approach |
|---|---|
| [`ML/`](ML) | Lasso regression with greedy forward feature selection over a large engineered feature set |
| [`Forecasting/`](Forecasting) | ARIMA, ARIMAX with feature engineering, and LSTM baselines, validated walk-forward |
| [`News/`](News) | News collection, sentiment scoring with locally deployed LLMs, and sentiment-based classification of price direction |
| [`Ensemble/`](Ensemble) | Weighted and stacked ensembles that combine the ML and ARIMAX forecasts |

All components forecast at 1-, 3- and 7-day horizons. Temporal validation uses 30-day embargo periods so that lagged features cannot leak future information into the test sets.

## Key findings

- **ARIMAX was the most accurate model**, reaching R² = 0.997 and a mean absolute error of $583 at the 1-day horizon.
- **The most predictive features were technical indicators built from Bitcoin's own price**, chiefly the 7-day moving average and the 7- and 14-day moving-average ratios.
- **Raw price-level targets worked, while log-transformed and percentage-change targets failed.** This runs against the usual econometric emphasis on stationarity.
- **News sentiment had limited predictive power on its own** (about 60% classification accuracy at 7 days), and sentiment features were rarely selected when they competed with financial features. The most useful one was the 3-day moving average of sentiment direction, which suggests that markets absorb news gradually rather than reacting immediately.
- **Feature engineering mattered more than model complexity.** The simple models consistently beat the deep learning alternatives.

## Data

The dataset covers 89 base variables: Bitcoin and other crypto prices, equities, indices, commodities, FX rates, US macroeconomic series (FRED), on-chain blockchain metrics and news articles. The data-collection scripts need your own API keys, which they read from environment variables (see each component's README).

## Repository layout

```
ML/             Lasso + greedy feature selection pipeline
Forecasting/    ARIMA / ARIMAX / LSTM time-series models
News/           News collection, LLM sentiment scoring, sentiment classifiers
Ensemble/       Weighted and stacked ensembles of ML + ARIMAX
Sam_Cohen_MSc_Dissertation.pdf
```
