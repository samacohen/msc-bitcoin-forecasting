# Ensemble

This component combines the two best forecasters from the rest of the project, the Greedy Lasso machine-learning model (`../ML`) and the ARIMAX time-series model (`../Forecasting`), into weighted and stacked ensembles. It tests whether combining them improves Bitcoin price forecasts at 1-, 3- and 7-day horizons. Both models see the same unified dataset of financial, blockchain and news-sentiment features, so greedy selection decides which features matter.

## Approaches

**Weighted ensemble.** The ML and ARIMAX models are trained independently on the same data, and their test-set forecasts are blended as `w * ML + (1 - w) * ARIMAX`. The weight `w` is chosen by grid search in 5% steps, scored on adjusted R-squared, and the full search is written to `results/weight_optimization_results*.csv`.

**Stacked ensemble.** The Greedy Lasso model generates walk-forward predictions (train on 200 days, predict 100, repeat), so no prediction is made by a model that has seen its own target period. These predictions are added to the ARIMAX candidate feature pool, and ARIMAX greedy forward selection decides whether to use them. The metrics file records whether ML predictions were selected (`ML_Pred_Selected`).

**Leakage prevention.** All models use a chronological train/test split with a 30-day embargo gap between them, matching the longest feature lag. ARIMAX is evaluated by walk-forward forecasting, and the stacked ensemble uses out-of-window ML predictions only.

## Layout

```
Ensemble/
├── data_merger.py            # builds unified_data.xlsx from ML/data and News/processed
├── unified_data.xlsx         # merged financial + news daily feature table (1,875 rows)
├── ml_standalone.py          # Greedy Lasso predictor (uses ../ML/src/feature_pipeline.py)
├── arimax_standalone.py      # ARIMAX with greedy forward selection and walk-forward evaluation
├── run_weighted_ensemble.py        # weighted ensemble, 1-day
├── run_weighted_ensemble_3day.py   # weighted ensemble, 3-day
├── run_weighted_ensemble_7day.py   # weighted ensemble, 7-day
├── run_stacked_ensemble.py         # stacked ensemble, 1-day
├── run_stacked_ensemble_3day.py    # stacked ensemble, 3-day
├── run_stacked_ensemble_7day.py    # stacked ensemble, 7-day
├── results/                  # predictions, metrics, selected features, plots
└── requirements.txt
```

## How to run

```bash
pip install -r requirements.txt
cd Ensemble
python run_weighted_ensemble.py        # also: _3day, _7day
python run_stacked_ensemble.py         # also: _3day, _7day
```

Each script runs both component models, evaluates the ensemble, and writes predictions, metrics and plots to `results/`. The ARIMAX greedy search is computationally heavy, so a run can take a while. The scripts import the feature pipeline from `../ML/src`, so the repository layout must be kept intact.

To regenerate the dataset, run `python data_merger.py`. It reads `../ML/data/combined_data_cleaned.csv` and `../News/processed/crypto_news_api_fixed_attention.xlsx` and writes `unified_data.xlsx`.

## Headline results

Test period 17 August 2024 to 28 May 2025. MAE in US dollars; values are from the dissertation.

| Horizon | Model | R-squared | MAE | Features |
|---|---|---|---|---|
| 1-day | ML (Greedy Lasso) | 0.988 | 1,288 | 20 |
| 1-day | ARIMAX | 0.966 | 2,161 | 9 |
| 1-day | Weighted (95% ML) | 0.988 | 1,302 | 29 |
| 1-day | Stacked | 0.982 | 1,533 | 9 |
| 3-day | ML (Greedy Lasso) | 0.922 | 3,313 | 20 |
| 3-day | ARIMAX | 0.933 | 3,057 | 5 |
| 3-day | Weighted (30% ML) | 0.937 | 2,932 | 25 |
| 3-day | Stacked | 0.981 | 1,579 | 5 |
| 7-day | ML (Greedy Lasso) | 0.771 | 5,845 | 20 |
| 7-day | ARIMAX | 0.873 | 4,248 | 2 |
| 7-day | Weighted (10% ML) | 0.873 | 4,224 | 22 |
| 7-day | Stacked | 0.980 | 1,597 | 2 |

- Standalone ML is best at 1 day; ensembling does not help.
- The optimal ML weight falls from 95% to 30% to 10% as the horizon grows, and the weighted ensemble cuts MAE against standalone ML by 11.5% at 3 days and 27.7% at 7 days.
- The stacked ensemble keeps R-squared above 0.98 at every horizon, but its directional accuracy is near 50% beyond 1 day.
- ML predictions were never selected as stacked features at any horizon, so the stacked gains are better read as ARIMAX with a wider feature pool and more recent training data than as prediction-level fusion.
