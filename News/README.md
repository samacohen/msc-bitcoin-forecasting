# News Sentiment Component

This folder contains the news-sentiment part of my MSc dissertation on Bitcoin price forecasting. It covers collecting Bitcoin-related news, turning each day's articles into structured sentiment features with a locally hosted LLM, analysing those features against BTC prices, and training directional classifiers on them. The daily feature table it produces (`processed/crypto_news_api_fixed_attention.xlsx`) is also consumed by the Ensemble component.

## Pipeline

1. **News collection** (`crypto_news_downloader.py`): downloads articles from the Crypto News API (cryptonews-api.com), filtered to Bitcoin-related content, with progress tracking and resumable paging. The dissertation uses December 2020 to May 2025.
2. **Cleaning** (`crypto_news_data_cleaner.py`): parses dates, deduplicates and sorts the raw articles.
3. **LLM sentiment scoring** (`crypto_news_daily_llm_analysis.py`): articles are grouped by UTC day. Each article gets a quality score and relevance scores, and the top articles per day (default 40) are kept. A two-stage prompt is then sent to `gemma3:4b` served locally through Ollama. Stage 1 judges whether the day's news matters, to whom and how urgently. Stage 2 produces directional sentiment (-10 to +10), strength, event flags (adoption, regulatory, technical, breaking news and so on) and a daily attention weight. Output is JSON validated against a fixed schema, then written to a daily table.
4. **Feature analysis** (`news_analysis_comprehensive.py`): correlation, relevance and distribution analysis of sentiment fields against BTC price under three target formulations (raw price, log price, percentage change), engineered rolling/momentum/composite features, and data-quality diagnostics.
5. **Classification models** (`ml_prediction_pipeline.py`): Random Forest, Gradient Boosting, Logistic Regression and a linear-probability model (OLS with a 0.5 threshold) predict whether BTC is higher after 1, 3 and 7 days. Features are chosen by greedy forward selection; validation is a single time-ordered train/test split with a 30-day embargo, purged time-series cross-validation, permutation tests (1,000 shuffles) and bootstrap 95% confidence intervals (1,000 resamples).
6. `generate_comparison_plot.py` redraws the model-comparison figure (accuracy by horizon) from the reported results.

## Folder layout

```
News/
  crypto_news_downloader.py          news collection
  crypto_news_data_cleaner.py        cleaning / deduplication
  crypto_news_daily_llm_analysis.py  daily LLM sentiment scoring (Ollama)
  news_analysis_comprehensive.py     feature analysis, plots, data-quality report
  ml_prediction_pipeline.py          classifiers, statistical tests, result export
  generate_comparison_plot.py        model-comparison figure
  processed/
    crypto_news_api_fixed_attention.xlsx   final daily sentiment feature table (1,706 days)
    combined_data_cleaned.csv              daily market/blockchain data used for price alignment
  Results/                           summary workbooks, daily sentiment CSV, key figures
  plots/{normal,log,pct}/            relevance-analysis figures per target type
```

The raw article dataset and the raw LLM JSON output are not included because of size and the news provider's terms. Only the aggregated daily features are provided, so steps 5 and 4 can be run directly from `processed/`.

## Running

```bash
pip install -r requirements.txt

# Steps 4-5 run from the included daily feature table
python news_analysis_comprehensive.py
python ml_prediction_pipeline.py

# Steps 1-3 need credentials and a running Ollama server
export CRYPTONEWS_API_KEY=...                 # cryptonews-api.com token
python crypto_news_downloader.py 2020-12-01   # optional end date as second argument
python crypto_news_data_cleaner.py <raw_news.xlsx>
ollama pull gemma3:4b
export OLLAMA_URL=http://localhost:11434/api/chat   # default; change for a remote server
python crypto_news_daily_llm_analysis.py <cleaned_news.xlsx> --max-articles 40
```

All paths are resolved relative to the scripts. Outputs go to `Results/`, `Results/figures/`, `plots/` and `ml_results/` (trained models, git-ignored). LLM inference on a small local model is not guaranteed to be bit-identical across hardware, so re-scoring may differ slightly from the supplied feature table.

## Headline results (from the dissertation)

Test set of 318 days; a 50% accuracy baseline applies.

- Best model: Gradient Boosting at the 7-day horizon, 60.06% directional accuracy (95% bootstrap CI 54.40% to 65.41%, permutation p < 0.001), F1 0.6382, AUC 0.5800, using 5 features. Mean cross-validation accuracy was 57.63% (SD 8.00%).
- Upward moves were predicted correctly 66.27% of the time and downward moves 53.02%.
- Logistic and linear-probability models were strongest at 1 day (about 56%); Random Forest stayed near 50% across horizons. The 3-day horizon was the weakest for all models (51% to 55%).
- Temporally aggregated attention features dominated the selected feature sets.
- Conclusion: LLM-derived news sentiment carries a modest but statistically significant directional signal.
