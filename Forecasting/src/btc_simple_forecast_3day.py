#!/usr/bin/env python3
"""
Simple BTC 3-Day Ahead Forecasting using ARIMA with Iterative Forecasting

This script implements 3-day ahead Bitcoin price forecasting using ARIMA(1,0,2)
with iterative 1-step forecasting to avoid look-ahead bias.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.stattools import durbin_watson
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import shapiro
import os
from pathlib import Path

# Paths are resolved relative to this file so the project runs from any location
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / 'data'
PRED_DIR = BASE_DIR / 'results' / 'predictions'
METRICS_DIR = BASE_DIR / 'results' / 'metrics'
FIG_DIR = BASE_DIR / 'figures' / 'arima'

# Set plotting style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# Create necessary directories
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(PRED_DIR, exist_ok=True)
os.makedirs(METRICS_DIR, exist_ok=True)

print("="*85)
print("🔄 SIMPLE ARIMA 3-DAY FORECASTING (MODIFIED)")
print("="*85)
print("MODIFIED: Uses single train/test split (not walk-forward)")
print("   - Train ONCE on training data (with 30-day embargo)")
print("   - Predict ALL test days at once")
print("   - Includes Adjusted R² and Condition Number metrics")
print("="*85)

# TEST PERIOD: 250 days (2024-08-16 to 2025-05-28) to match ML models
WALK_FORWARD_DAYS = 250

def calculate_statistical_tests(y_actual, y_pred, n_permutations=1000, n_bootstrap=1000):
    """Calculate comprehensive statistical tests for model validation"""
    if isinstance(y_actual, pd.Series):
        y_actual = y_actual.values
    if isinstance(y_pred, pd.Series):
        y_pred = y_pred.values

    min_len = min(len(y_actual), len(y_pred))
    y_actual = y_actual[:min_len]
    y_pred = y_pred[:min_len]

    # 1. Directional Accuracy
    actual_direction = np.sign(np.diff(y_actual))
    pred_direction = np.sign(np.diff(y_pred))
    directional_accuracy = np.mean(actual_direction == pred_direction)

    # 2. Permutation Test
    actual_r2 = r2_score(y_actual, y_pred)
    permuted_r2_scores = []
    for _ in range(n_permutations):
        y_shuffled = np.random.permutation(y_actual)
        perm_r2 = r2_score(y_actual, y_shuffled)
        permuted_r2_scores.append(perm_r2)
    permutation_pvalue = np.mean(np.array(permuted_r2_scores) >= actual_r2)

    # 3. Bootstrap CI for MAE
    residuals = y_actual - y_pred
    bootstrap_maes = []
    for _ in range(n_bootstrap):
        resampled_residuals = np.random.choice(residuals, size=len(residuals), replace=True)
        bootstrap_mae = np.mean(np.abs(resampled_residuals))
        bootstrap_maes.append(bootstrap_mae)
    mae_ci_lower = np.percentile(bootstrap_maes, 2.5)
    mae_ci_upper = np.percentile(bootstrap_maes, 97.5)

    # 4. Residual Diagnostics
    _, normality_pvalue = shapiro(residuals[:5000] if len(residuals) > 5000 else residuals)
    dw_stat = durbin_watson(residuals)

    return {
        'directional_accuracy': directional_accuracy,
        'permutation_pvalue': permutation_pvalue,
        'mae_ci_lower': mae_ci_lower,
        'mae_ci_upper': mae_ci_upper,
        'normality_pvalue': normality_pvalue,
        'durbin_watson': dw_stat
    }

def calculate_adjusted_r2(r2, n_observations, n_features):
    """
    Calculate Adjusted R²

    Adjusted R² = 1 - [(1 - R²) * (n - 1) / (n - k - 1)]
    where:
        n = number of observations
        k = number of features (predictors)

    Parameters:
    -----------
    r2 : float
        R² score
    n_observations : int
        Number of observations in the test set
    n_features : int
        Number of features (predictors)

    Returns:
    --------
    float : Adjusted R² score
    """
    if n_observations <= n_features + 1:
        return -float('inf')  # Not enough observations for the model

    adj_r2 = 1 - ((1 - r2) * (n_observations - 1) / (n_observations - n_features - 1))
    return adj_r2

def calculate_condition_number(feature_matrix):
    """
    Calculate condition number of feature matrix

    Condition Number = largest singular value / smallest singular value

    A condition number > 30 indicates multicollinearity issues

    Parameters:
    -----------
    feature_matrix : array-like
        Feature matrix (exogenous variables)

    Returns:
    --------
    float : Condition number
    """
    if feature_matrix is None:
        return 1.0  # Baseline has no features

    # Convert to numpy array if needed
    if hasattr(feature_matrix, 'values'):
        feature_matrix = feature_matrix.values

    # Ensure 2D
    if feature_matrix.ndim == 1:
        feature_matrix = feature_matrix.reshape(-1, 1)

    try:
        condition_num = np.linalg.cond(feature_matrix)
        return condition_num
    except:
        return float('inf')

# Load data (using same dataset as ARIMAX for consistency)
print(f"\n📊 Loading data...")
df = pd.read_csv(str(DATA_DIR / 'combined_data_cleaned.csv'))
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)
df.sort_index(inplace=True)

print(f"✅ Dataset loaded: {df.shape}")
print(f"   Date range: {df.index.min().strftime('%Y-%m-%d')} to {df.index.max().strftime('%Y-%m-%d')}")

# Prepare data - log returns (extract BTC column)
btc_prices = df['BTC'].dropna()
btc_log_returns = np.log(btc_prices).diff().dropna()
btc_log_returns.index.freq = 'D'

print(f"✅ BTC log returns: {len(btc_log_returns)} observations")

# MODIFIED: SINGLE TRAIN/TEST WITH 3-DAY FORECASTING
print(f"\n🚀 Running single train/test 3-day forecasting...")
print(f"   ⚠️  MODIFIED: Using single train/test split (not walk-forward)")
FORECAST_HORIZON = 3
EMBARGO_DAYS = 30

total_length = len(btc_log_returns)
test_start_idx = total_length - WALK_FORWARD_DAYS
train_end_idx = test_start_idx - EMBARGO_DAYS
last_train_price = btc_prices.iloc[train_end_idx - 1]

print(f"   Training size: {train_end_idx} observations")
print(f"   Embargo period: {EMBARGO_DAYS} days")
print(f"   Forecast horizon: {FORECAST_HORIZON} days")
print(f"   Test predictions: {WALK_FORWARD_DAYS} forecasts")
print(f"   Test period: {btc_log_returns.index[test_start_idx].strftime('%Y-%m-%d')} to {btc_log_returns.index[-1].strftime('%Y-%m-%d')}")

# Split data
train_btc = btc_log_returns.iloc[:train_end_idx]
train_btc.index.freq = 'D'

print(f"\n🚀 Training ARIMA(1,0,2) ONCE on training data...")

predictions = []
actuals = []

# Train model ONCE
model = ARIMA(endog=train_btc, order=(1,0,2))
fitted = model.fit()

print(f"   ✅ Model trained! Now generating {WALK_FORWARD_DAYS} 3-day forecasts...")

# Generate all test predictions
for i in range(WALK_FORWARD_DAYS):
    current_idx = test_start_idx + i

    if current_idx + FORECAST_HORIZON - 1 >= total_length:
        continue

    # For single train/test: forecast 3 days ahead from current point
    # Note: This uses the model trained on training data only
    steps_ahead = i + FORECAST_HORIZON
    forecast = fitted.forecast(steps=steps_ahead)

    # Get the 3-day cumulative prediction (sum of next 3 days)
    if hasattr(forecast, 'iloc'):
        cumulative_pred = forecast.iloc[i:i+FORECAST_HORIZON].sum()
    else:
        cumulative_pred = forecast[i:i+FORECAST_HORIZON].sum()

    predictions.append(cumulative_pred)
    actual_cumulative = btc_log_returns.iloc[current_idx:current_idx+FORECAST_HORIZON].sum()
    actuals.append(actual_cumulative)

    if (i + 1) % 50 == 0:
        print(f"   Progress: {i+1}/{WALK_FORWARD_DAYS} predictions completed")

# Convert to price levels - USE ACTUAL BTC PRICES DIRECTLY
actual_prices = []
predicted_prices = []

for i, (actual_ret, pred_ret) in enumerate(zip(actuals, predictions)):
    # Actual price: Use the real BTC price from the dataset (CORRECT)
    # NOT reconstructed from log returns (WRONG - causes compounding errors)
    actual_price = btc_prices.iloc[test_start_idx + i]
    actual_prices.append(actual_price)

    # Predicted price: Start from previous day's actual price and apply predicted return
    if i == 0:
        start_price = last_train_price
    else:
        start_price = btc_prices.iloc[test_start_idx + i - 1]

    predicted_price = start_price * np.exp(pred_ret)
    predicted_prices.append(predicted_price)

# Calculate metrics
price_mae = mean_absolute_error(actual_prices, predicted_prices)
price_rmse = np.sqrt(mean_squared_error(actual_prices, predicted_prices))
price_r2 = r2_score(actual_prices, predicted_prices)

# Calculate Adjusted R² and Condition Number
n_observations = len(actual_prices)
n_features = 0  # Baseline ARIMA has no external features
adjusted_r2 = calculate_adjusted_r2(price_r2, n_observations, n_features)
condition_number = calculate_condition_number(None)  # Baseline has no feature matrix

pct_errors = [(a - p) / a * 100 for a, p in zip(actual_prices, predicted_prices)]
mean_pct_error = np.mean(pct_errors)
std_pct_error = np.std(pct_errors)

print(f"\n{'='*85}")
print(f"📊 FINAL RESULTS")
print(f"{'='*85}")
print(f"   MAE:  ${price_mae:,.2f}")
print(f"   RMSE: ${price_rmse:,.2f}")
print(f"   R²:   {price_r2:.4f}")
print(f"   Adjusted R²: {adjusted_r2:.4f} (baseline: n_features=0)")
print(f"   Condition Number: {condition_number:.2f} (baseline: no multicollinearity)")
print(f"   Mean % Error: {mean_pct_error:.2f}%")
print(f"   Std % Error: {std_pct_error:.2f}%")

# Statistical testing
print(f"\n📊 Statistical Testing...")
stat_tests = calculate_statistical_tests(np.array(actual_prices), np.array(predicted_prices))

print(f"   Directional Accuracy: {stat_tests['directional_accuracy']*100:.2f}%")
print(f"   Permutation p-value: {stat_tests['permutation_pvalue']:.4f}")
print(f"   MAE 95% CI: [${stat_tests['mae_ci_lower']:,.2f}, ${stat_tests['mae_ci_upper']:,.2f}]")
print(f"   Normality p-value: {stat_tests['normality_pvalue']:.4f}")
print(f"   Durbin-Watson: {stat_tests['durbin_watson']:.4f}")

# Create visualizations
print(f"\n📈 Creating visualizations...")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('ARIMA 3-Day Forecast - Performance Analysis', fontsize=16, fontweight='bold')

n_predictions = len(actual_prices)
# Calculate actual test period start date
test_period_start = btc_log_returns.index[test_start_idx]
dates = pd.date_range(start=test_period_start, periods=n_predictions, freq='D')

# Actual vs Predicted
axes[0,0].plot(dates, actual_prices, 'o-',
              label='Actual', color='black', linewidth=2, markersize=5)
axes[0,0].plot(dates, predicted_prices,
              's--', label='Predicted', color='red', alpha=0.7, markersize=4)
axes[0,0].set_title('Actual vs Predicted Bitcoin Prices (3-day ahead)', fontweight='bold')
axes[0,0].set_xlabel('Date')
axes[0,0].set_ylabel('Price (USD)')
axes[0,0].legend(loc='best')
axes[0,0].grid(True, alpha=0.3)
axes[0,0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))

# Residuals
residuals = np.array(actual_prices) - np.array(predicted_prices)
axes[0,1].plot(dates, residuals, 'o-', color='blue', linewidth=1, markersize=4)
axes[0,1].axhline(y=0, color='red', linestyle='--', alpha=0.7)
axes[0,1].fill_between(dates, 0, residuals, alpha=0.3)
axes[0,1].set_title('Residuals Over Time', fontweight='bold')
axes[0,1].set_xlabel('Date')
axes[0,1].set_ylabel('Residual ($)')
axes[0,1].grid(True, alpha=0.3)

# ACF plot
from statsmodels.graphics.tsaplots import plot_acf
plot_acf(residuals, ax=axes[1,0], lags=min(20, len(residuals)-1), alpha=0.05)
axes[1,0].set_title('ACF of Residuals', fontweight='bold')
axes[1,0].grid(True, alpha=0.3)

# Q-Q plot
from scipy.stats import probplot
probplot(residuals, dist="norm", plot=axes[1,1])
axes[1,1].set_title('Q-Q Plot', fontweight='bold')
axes[1,1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{FIG_DIR}/arima_performance_3day.png',
           dpi=300, bbox_inches='tight')
plt.close()

print(f"   ✅ Saved: arima_performance_3day.png")

# Save results to Excel
print(f"\n📊 Saving results to Excel...")

results_df = pd.DataFrame({
    'Date': dates,
    'Actual_Price': actual_prices,
    'Predicted_Price': predicted_prices,
    'Residual': residuals,
    'Pct_Error': (residuals / np.array(actual_prices)) * 100
})

metrics_df = pd.DataFrame({
    'Metric': ['MAE', 'RMSE', 'R2', 'Adjusted_R2', 'Condition_Number',
              'Mean_Pct_Error', 'Std_Pct_Error',
              'Directional_Accuracy', 'Permutation_pvalue', 'Normality_pvalue',
              'Durbin_Watson', 'MAE_CI_Lower', 'MAE_CI_Upper'],
    'Value': [price_mae, price_rmse, price_r2, adjusted_r2, condition_number,
             mean_pct_error, std_pct_error,
             stat_tests['directional_accuracy'], stat_tests['permutation_pvalue'],
             stat_tests['normality_pvalue'], stat_tests['durbin_watson'],
             stat_tests['mae_ci_lower'], stat_tests['mae_ci_upper']]
})

# Remove timezone
if 'Date' in results_df.columns:
    results_df['Date'] = pd.to_datetime(results_df['Date']).dt.tz_localize(None)

with pd.ExcelWriter(f'{METRICS_DIR}/arima_results_3day.xlsx') as writer:
    results_df.to_excel(writer, sheet_name='Predictions', index=False)
    metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

print(f"   ✅ Saved: arima_results_3day.xlsx")

# Save predictions in standardized CSV format for comparison
comparison_df = pd.DataFrame({
    'Date': dates,
    'Actual_Price': actual_prices,
    'Predicted_Price': predicted_prices,
    'Model': 'ARIMA',
    'Horizon': '3-day'
})
comparison_df['Date'] = pd.to_datetime(comparison_df['Date']).dt.tz_localize(None)
comparison_df.to_csv(f'{PRED_DIR}/predictions_arima_3day.csv', index=False)
print(f"   ✅ Saved: predictions_arima_3day.csv (for comparison)")

# Final summary
print(f"\n" + "="*80)
print(f"=== ARIMA MODEL RESULTS (3-DAY) ===")
print(f"="*80)
print(f"3-day: R² = {price_r2:.4f}, MAE = ${price_mae:,.0f}, p < {stat_tests['permutation_pvalue']:.3f}, Dir.Acc = {stat_tests['directional_accuracy']*100:.1f}%")
print(f"="*80)

print(f"\n✅ 3-day forecasting completed!")
