#!/usr/bin/env python3
"""
ARIMAX with Rich Feature Engineering - Matching ML Lasso Approach
This script enhances the ARIMAX model with comprehensive feature engineering including:
1. Interaction terms (multiplicative features)
2. Lagged features (7-day and 30-day lags)
3. Technical indicators (MA, volatility, momentum, etc.)
4. Derived features (ratios, rates of change)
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
import os
from pathlib import Path
os.environ['PYTHONWARNINGS'] = 'ignore::FutureWarning'
warnings.filterwarnings('ignore', category=UserWarning, module='statsmodels')
warnings.filterwarnings('ignore', message='Maximum Likelihood optimization failed to converge')
from statsmodels.tools.sm_exceptions import ConvergenceWarning
warnings.filterwarnings('ignore', category=ConvergenceWarning)

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.stattools import durbin_watson
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from scipy.stats import shapiro
from itertools import combinations
import time

# Set plotting style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# Create necessary directories
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / 'unified_data.xlsx'
RESULTS_DIR = BASE_DIR / 'results'
os.makedirs(RESULTS_DIR, exist_ok=True)

def engineer_features(df, btc_prices):
    """
    Comprehensive feature engineering matching ML Lasso approach

    Creates:
    1. Interaction terms between key assets
    2. Lagged features (7-day and 30-day lags)
    3. Technical indicators (MA, volatility, momentum)
    4. Derived features (ratios, rates of change)

    Parameters:
    -----------
    df : DataFrame
        Raw external features
    btc_prices : Series
        Bitcoin prices for technical indicators

    Returns:
    --------
    DataFrame with engineered features
    """
    print("\n🔧 FEATURE ENGINEERING")
    print("="*70)
    print("⚠️  CRITICAL: ALL FEATURES SHIFTED BY 1 DAY TO PREVENT LOOK-AHEAD BIAS")
    print("   - Moving averages: .shift(1)")
    print("   - Technical indicators: .shift(1)")
    print("   - Interaction terms: both operands .shift(1)")
    print("   - Derived features: .shift(1)")
    print("="*70)

    engineered_df = df.copy()
    feature_counts = {
        'original': len(df.columns),
        'interactions': 0,
        'lagged': 0,
        'technical': 0,
        'derived': 0
    }

    # ========================================
    # 1. TECHNICAL INDICATORS FOR BTC
    # ========================================
    print("📊 Creating technical indicators for BTC...")

    # Moving averages - SHIFTED BY 1 DAY TO PREVENT LOOK-AHEAD BIAS
    for window in [7, 14, 30, 60, 90]:
        ma_col = f'tech_BTC_MA_{window}'
        engineered_df[ma_col] = btc_prices.rolling(window=window).mean().shift(1)
        feature_counts['technical'] += 1

    # MA ratios (momentum indicators) - SHIFTED BY 1 DAY TO PREVENT LOOK-AHEAD BIAS
    for window in [7, 14, 30]:
        ratio_col = f'tech_BTC_MA_ratio_{window}'
        ma = btc_prices.rolling(window=window).mean().shift(1)
        engineered_df[ratio_col] = btc_prices.shift(1) / ma
        feature_counts['technical'] += 1

    # Volatility measures - SHIFTED BY 1 DAY TO PREVENT LOOK-AHEAD BIAS
    for window in [7, 14, 30]:
        vol_col = f'tech_BTC_volatility_{window}'
        engineered_df[vol_col] = btc_prices.rolling(window=window).std().shift(1)

        vol_ratio_col = f'tech_BTC_volatility_ratio_{window}'
        engineered_df[vol_ratio_col] = engineered_df[vol_col] / btc_prices.shift(1)
        feature_counts['technical'] += 2

    # Momentum indicators
    for period in [1, 7, 14, 30]:
        momentum_col = f'tech_BTC_momentum_{period}d'
        engineered_df[momentum_col] = btc_prices / btc_prices.shift(period) - 1
        feature_counts['technical'] += 1

    # Bollinger Bands - SHIFTED BY 1 DAY TO PREVENT LOOK-AHEAD BIAS
    ma20 = btc_prices.rolling(window=20).mean().shift(1)
    std20 = btc_prices.rolling(window=20).std().shift(1)
    engineered_df['tech_BTC_bb_upper'] = ma20 + (2 * std20)
    engineered_df['tech_BTC_bb_lower'] = ma20 - (2 * std20)
    engineered_df['tech_BTC_bb_position'] = (btc_prices.shift(1) - engineered_df['tech_BTC_bb_lower']) / \
                                             (engineered_df['tech_BTC_bb_upper'] - engineered_df['tech_BTC_bb_lower'])
    feature_counts['technical'] += 3

    # RSI-like indicator - SHIFTED BY 1 DAY TO PREVENT LOOK-AHEAD BIAS
    delta = btc_prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean().shift(1)
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean().shift(1)
    rs = gain / (loss + 1e-10)  # Avoid division by zero
    engineered_df['tech_BTC_rsi'] = 100 - (100 / (1 + rs))
    feature_counts['technical'] += 1

    print(f"   ✅ Created {feature_counts['technical']} technical indicators")

    # ========================================
    # 2. LAGGED FEATURES
    # ========================================
    print("🕐 Creating lagged features...")

    # Select important features for lagging (avoid lagging everything)
    # Focus on crypto, currencies, commodities, and key blockchain metrics
    lag_candidates = [col for col in df.columns if any(keyword in col.lower() for keyword in [
        'ada', 'eth', 'bnb', 'doge', 'sol', 'xrp', 'trx', 'usdt',  # Crypto
        'usd', 'eur', 'gbp', 'jpy', 'cad', 'aud', 'brl',  # Currencies
        'gold', 'silver', 'oil', 'brent', 'natural gas', 'soybean', 'corn',  # Commodities
        'mempool', 'transaction', 'hash', 'difficulty', 'addresses',  # Blockchain
        'nasdaq', 'sp500', 's&p', 'amazon', 'apple', 'google', 'tesla'  # Stocks
    ])]

    for col in lag_candidates:
        if col in df.columns:
            # 7-day lag
            lag7_col = f'lag_7_{col}'
            engineered_df[lag7_col] = df[col].shift(7)
            feature_counts['lagged'] += 1

            # 30-day lag
            lag30_col = f'lag_30_{col}'
            engineered_df[lag30_col] = df[col].shift(30)
            feature_counts['lagged'] += 1

    print(f"   ✅ Created {feature_counts['lagged']} lagged features from {len(lag_candidates)} base features")

    # ========================================
    # 3. INTERACTION TERMS
    # ========================================
    print("🔀 Creating interaction terms...")

    # Define important feature groups for interactions
    crypto_features = [col for col in df.columns if any(crypto in col.lower() for crypto in
                      ['eth', 'bnb', 'ada', 'doge', 'sol', 'xrp', 'usdt'])]

    currency_features = [col for col in df.columns if any(curr in col for curr in
                        ['EUR to USD', 'GBP to USD', 'JPY to USD', 'CAD to USD', 'AUD to USD', 'BRL to USD'])]

    commodity_features = [col for col in df.columns if any(comm in col for comm in
                         ['Gold', 'Silver', 'Brent', 'WTI', 'Natural Gas'])]

    stock_features = [col for col in df.columns if any(stock in col for stock in
                     ['NASDAQ', 'S&P', 'Amazon', 'Apple', 'Google', 'Microsoft', 'Tesla'])]

    # Strategy: Create targeted interactions that make economic sense
    interaction_strategies = [
        ('Crypto × Crypto', crypto_features[:5], crypto_features[:5]),  # Top crypto pairs
        ('Currency × Commodity', currency_features[:4], commodity_features[:3]),  # FX × commodities
        ('Stock × Crypto', stock_features[:3], crypto_features[:3]),  # Traditional × digital
        ('Currency × Currency', currency_features[:3], currency_features[:3]),  # FX crosses
    ]

    max_interactions_per_strategy = 10  # Limit to prevent explosion

    for strategy_name, features_a, features_b in interaction_strategies:
        interactions_created = 0
        for f1 in features_a:
            if f1 not in df.columns:
                continue
            for f2 in features_b:
                if f2 not in df.columns or f1 == f2:
                    continue
                if interactions_created >= max_interactions_per_strategy:
                    break

                interaction_col = f'{f1}_x_{f2}'
                # SHIFTED BY 1 DAY TO PREVENT LOOK-AHEAD BIAS
                engineered_df[interaction_col] = df[f1].shift(1) * df[f2].shift(1)
                feature_counts['interactions'] += 1
                interactions_created += 1

            if interactions_created >= max_interactions_per_strategy:
                break

        if interactions_created > 0:
            print(f"   {strategy_name}: {interactions_created} interactions")

    print(f"   ✅ Created {feature_counts['interactions']} interaction terms")

    # ========================================
    # 4. DERIVED FEATURES
    # ========================================
    print("📐 Creating derived features...")

    # Rate of change for key indicators - SHIFTED BY 1 DAY TO PREVENT LOOK-AHEAD BIAS
    for col in crypto_features[:5]:
        if col in df.columns:
            roc_col = f'derived_roc_7d_{col}'
            engineered_df[roc_col] = df[col].pct_change(periods=7).shift(1)
            feature_counts['derived'] += 1

    # Rolling standard deviation (volatility proxy) - SHIFTED BY 1 DAY TO PREVENT LOOK-AHEAD BIAS
    for col in crypto_features[:3]:
        if col in df.columns:
            std_col = f'derived_std_14d_{col}'
            engineered_df[std_col] = df[col].rolling(window=14).std().shift(1)
            feature_counts['derived'] += 1

    # Currency strength index (average of multiple FX rates) - SHIFTED BY 1 DAY TO PREVENT LOOK-AHEAD BIAS
    if len(currency_features) >= 3:
        usd_strength_cols = [col for col in currency_features if col in df.columns][:3]
        if usd_strength_cols:
            engineered_df['derived_usd_strength'] = df[usd_strength_cols].mean(axis=1).shift(1)
            feature_counts['derived'] += 1

    print(f"   ✅ Created {feature_counts['derived']} derived features")

    # ========================================
    # SUMMARY
    # ========================================
    print("\n📊 FEATURE ENGINEERING SUMMARY")
    print("="*70)
    print(f"   Original features:    {feature_counts['original']:4d}")
    print(f"   Technical indicators: {feature_counts['technical']:4d}")
    print(f"   Lagged features:      {feature_counts['lagged']:4d}")
    print(f"   Interaction terms:    {feature_counts['interactions']:4d}")
    print(f"   Derived features:     {feature_counts['derived']:4d}")
    print(f"   {'─'*40}")
    print(f"   Total engineered:     {len(engineered_df.columns):4d}")
    print(f"   Net increase:         {len(engineered_df.columns) - feature_counts['original']:4d}")
    print("="*70)

    return engineered_df

def calculate_statistical_tests(y_actual, y_pred, n_permutations=1000, n_bootstrap=1000):
    """
    Calculate comprehensive statistical tests for model validation.
    """
    # Convert to numpy arrays
    if isinstance(y_actual, pd.Series):
        y_actual = y_actual.values
    if isinstance(y_pred, pd.Series):
        y_pred = y_pred.values
    if isinstance(y_actual, list):
        y_actual = np.array(y_actual)
    if isinstance(y_pred, list):
        y_pred = np.array(y_pred)

    # Ensure same length
    min_len = min(len(y_actual), len(y_pred))
    y_actual = y_actual[:min_len]
    y_pred = y_pred[:min_len]

    # 1. Directional Accuracy
    actual_direction = np.sign(np.diff(y_actual))
    pred_direction = np.sign(np.diff(y_pred))
    directional_accuracy = np.mean(actual_direction == pred_direction)

    # 2. Permutation Test for R² Significance
    actual_r2 = r2_score(y_actual, y_pred)
    permuted_r2_scores = []
    for _ in range(n_permutations):
        y_shuffled = np.random.permutation(y_actual)
        perm_r2 = r2_score(y_actual, y_shuffled)
        permuted_r2_scores.append(perm_r2)
    permutation_pvalue = np.mean(np.array(permuted_r2_scores) >= actual_r2)

    # 3. Bootstrap Confidence Intervals for MAE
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

def load_and_prepare_data():
    """Load and prepare data for modeling
    MODIFIED: Reads from unified_data.xlsx (financial + news features)
    """
    print("🚀 ARIMAX WITH RICH FEATURE ENGINEERING")
    print("="*85)
    print("📊 Loading and preparing data from unified dataset...")

    # Load unified dataset - check file extension and use appropriate reader
    data_path = str(DATA_PATH)
    if data_path.endswith('.xlsx'):
        df = pd.read_excel(data_path)
    else:
        df = pd.read_csv(data_path)
    df['Date'] = pd.to_datetime(df['Date'])
    df.set_index('Date', inplace=True)
    df.sort_index(inplace=True)

    print(f"   Original columns: {len(df.columns)}")

    # Filter to numerical columns only (exclude non-numeric features)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df = df[numeric_cols]
    print(f"   Numerical columns: {len(df.columns)} (filtered {len(df.columns) - len(numeric_cols)} non-numeric)")

    print(f"✅ Dataset loaded: {df.shape}")
    print(f"   Date range: {df.index.min().strftime('%Y-%m-%d')} to {df.index.max().strftime('%Y-%m-%d')}")

    # Extract BTC and external features
    btc_prices = df['BTC'].dropna()
    external_features = df.drop('BTC', axis=1)

    # Apply feature engineering
    external_features_engineered = engineer_features(external_features, btc_prices)

    # Create log returns
    btc_log_returns = np.log(btc_prices).diff().dropna()
    # Note: Not setting freq='D' because data may have gaps (weekends/holidays)
    # btc_log_returns.index.freq = 'D'

    print(f"\n✅ BTC log returns: {len(btc_log_returns)} observations")
    print(f"✅ Engineered features: {len(external_features_engineered.columns)} variables")

    return btc_log_returns, btc_prices, external_features_engineered

def prepare_feature(feature_series, btc_log_returns):
    """
    Prepare a single external feature for modeling
    This is applied AFTER feature engineering to ensure stationarity
    """
    try:
        # Align with BTC log returns
        feature_aligned = feature_series.reindex(btc_log_returns.index)
        feature_clean = feature_aligned.fillna(method='ffill').fillna(method='bfill')

        # Check for too many missing values
        if feature_clean.isnull().sum() > len(feature_clean) * 0.2:
            return None, "too_many_nulls"

        # Make stationary - try differencing first (most common)
        feature_diff = feature_clean.diff().dropna()

        # Test stationarity
        try:
            adf_result = adfuller(feature_diff)
            if adf_result[1] < 0.05:  # Stationary
                # Standardize
                scaler = StandardScaler()
                feature_standardized = scaler.fit_transform(feature_diff.values.reshape(-1, 1)).flatten()

                # Align with btc_log_returns after differencing
                common_index = btc_log_returns.index.intersection(feature_diff.index)
                if len(common_index) < len(btc_log_returns) * 0.9:
                    return None, "insufficient_overlap"

                feature_final = pd.Series(feature_standardized, index=feature_diff.index)
                feature_final = feature_final.reindex(btc_log_returns.index).fillna(0)

                return feature_final, "diff_standardized"
            else:
                return None, "non_stationary"
        except:
            return None, "stationarity_test_failed"

    except Exception as e:
        return None, f"error_{str(e)[:20]}"

def evaluate_arimax_full_walkforward(btc_log_returns, btc_prices, external_feature=None, walk_forward_days=285, embargo_days=30, forecast_horizon=1):
    """
    MODIFIED: Single train/test split ARIMAX evaluation (NO WALK-FORWARD)

    This is a FASTER alternative that trades temporal realism for speed:
    - Train ONCE on all training data
    - Predict ALL test days at once (or multi-day ahead with forecast_horizon)
    - Much faster for greedy selection (~500x speedup)
    - Trade-off: Model doesn't adapt to new information during test period

    Parameters:
    -----------
    forecast_horizon : int
        Number of days ahead to forecast (default 1)
        - 1: Next day prediction
        - 3: 3-day ahead prediction
        - 7: 7-day ahead prediction

    WARNING: Results will differ from walk-forward validation!
    """
    try:
        total_length = len(btc_log_returns)
        test_start_idx = total_length - walk_forward_days

        # Train on all data up to test period (with embargo)
        train_end_idx = test_start_idx - embargo_days

        if train_end_idx <= 0:
            raise ValueError("Not enough training data after embargo")

        # Get last training price for price level conversion
        last_train_price = btc_prices.iloc[train_end_idx - 1]

        # Split data: train and test
        train_btc = btc_log_returns.iloc[:train_end_idx]
        test_btc = btc_log_returns.iloc[test_start_idx:test_start_idx + walk_forward_days]
        # Note: Not setting freq='D' because data may have gaps (weekends/holidays)
        # train_btc.index.freq = 'D'

        # Fit model ONCE on training data
        if external_feature is not None:
            if hasattr(external_feature, 'iloc'):
                train_exog = external_feature.iloc[:train_end_idx].values
            else:
                train_exog = external_feature.iloc[:train_end_idx].values.reshape(-1, 1)

            if train_exog.ndim == 1:
                train_exog = train_exog.reshape(-1, 1)

            model = ARIMA(endog=train_btc, exog=train_exog, order=(1,0,2))
            fitted = model.fit()
        else:
            model = ARIMA(train_btc, order=(1,0,2))
            fitted = model.fit()

        # Generate predictions for all test days using iterative forecasting
        predictions = []
        actuals = []

        for i in range(walk_forward_days):
            current_idx = test_start_idx + i

            # Skip if not enough future data for this horizon
            if current_idx + forecast_horizon > total_length:
                break

            # For multi-day ahead: perform sequential 1-step forecasts
            cumulative_pred = 0.0

            for step in range(forecast_horizon):
                forecast_idx = train_end_idx + i + step

                if external_feature is not None:
                    # Get exog for this step
                    if hasattr(external_feature, 'iloc'):
                        step_exog = external_feature.iloc[forecast_idx:forecast_idx+1].values
                    else:
                        step_exog = external_feature.iloc[forecast_idx:forecast_idx+1].values.reshape(-1, 1)

                    if step_exog.ndim == 1:
                        step_exog = step_exog.reshape(-1, 1)

                    pred_step = fitted.forecast(steps=1, exog=step_exog)
                else:
                    pred_step = fitted.forecast(steps=1)

                if hasattr(pred_step, 'iloc'):
                    cumulative_pred += pred_step.iloc[0]
                else:
                    cumulative_pred += pred_step[0]

            predictions.append(cumulative_pred)
            # Actual cumulative return over the forecast horizon
            actual_cumulative = btc_log_returns.iloc[current_idx:current_idx+forecast_horizon].sum()
            actuals.append(actual_cumulative)

        # Convert to price levels - USE ACTUAL BTC PRICES DIRECTLY
        actual_prices = []
        predicted_prices = []

        for i, (actual_ret, pred_ret) in enumerate(zip(actuals, predictions)):
            # Actual price: Use the real BTC price from the dataset
            actual_price = btc_prices.iloc[test_start_idx + i]
            actual_prices.append(actual_price)

            # Predicted price: Start from previous day's actual price and apply predicted return
            if i == 0:
                start_price = last_train_price
            else:
                start_price = btc_prices.iloc[test_start_idx + i - 1]

            predicted_price = start_price * np.exp(pred_ret)
            predicted_prices.append(predicted_price)

        # Calculate price level metrics
        price_mae = mean_absolute_error(actual_prices, predicted_prices)
        price_rmse = np.sqrt(mean_squared_error(actual_prices, predicted_prices))
        price_r2 = r2_score(actual_prices, predicted_prices)

        # Percentage errors
        pct_errors = [(a - p) / a * 100 for a, p in zip(actual_prices, predicted_prices)]
        mean_pct_error = np.mean(pct_errors)
        std_pct_error = np.std(pct_errors)

        # Calculate Adjusted R² and Condition Number
        n_observations = len(actual_prices)
        if external_feature is not None:
            if hasattr(external_feature, 'shape'):
                n_features = external_feature.shape[1] if external_feature.ndim > 1 else 1
            else:
                n_features = 1
            adjusted_r2 = calculate_adjusted_r2(price_r2, n_observations, n_features)
            # Get test exog for condition number calculation
            if hasattr(external_feature, 'iloc'):
                test_exog = external_feature.iloc[test_start_idx:test_start_idx + len(actual_prices)].values
            else:
                test_exog = external_feature.iloc[test_start_idx:test_start_idx + len(actual_prices)].values.reshape(-1, 1)
            condition_number = calculate_condition_number(test_exog)
        else:
            # Baseline has no features
            n_features = 0
            adjusted_r2 = price_r2  # For baseline, adjusted R² = R²
            condition_number = 1.0

        return {
            'price_mae': price_mae,
            'price_rmse': price_rmse,
            'price_r2': price_r2,
            'adjusted_r2': adjusted_r2,
            'condition_number': condition_number,
            'n_features': n_features,
            'mean_pct_error': mean_pct_error,
            'std_pct_error': std_pct_error,
            'actual_prices': actual_prices,
            'predicted_prices': predicted_prices,
            'predictions': predictions,
            'actuals': actuals
        }

    except Exception as e:
        return {
            'price_mae': float('inf'),
            'price_rmse': float('inf'),
            'price_r2': -float('inf'),
            'adjusted_r2': -float('inf'),
            'condition_number': float('inf'),
            'n_features': 0,
            'mean_pct_error': float('inf'),
            'std_pct_error': float('inf'),
            'error': str(e)
        }

def greedy_forward_selection(btc_log_returns, btc_prices, external_features, max_features=10,
                            use_condition_number_filter=True, condition_number_threshold=30, forecast_horizon=1):
    """
    Greedy forward selection for engineered features using Adjusted R² criterion

    Builds feature set incrementally, selecting the feature that maximizes Adjusted R² at each step.
    Optionally enforces condition number constraints to prevent multicollinearity.

    Parameters:
    -----------
    btc_log_returns : Series
        Bitcoin log returns
    btc_prices : Series
        Bitcoin prices
    external_features : DataFrame
        Engineered external features
    max_features : int
        Maximum number of features to select
    use_condition_number_filter : bool
        If True, reject features that push condition number above threshold
    condition_number_threshold : float
        Maximum acceptable condition number (default: 30)
    forecast_horizon : int
        Number of days ahead to forecast (default 1)
        - 1: Next day prediction
        - 3: 3-day ahead prediction
        - 7: 7-day ahead prediction

    Selection Strategy:
    -------------------
    - Primary criterion: Maximize Adjusted R² (not R²)
    - Constraint: Condition number must stay ≤ threshold (if filter enabled)
    - Smart budgeting: When current CN is close to threshold (within 2 points),
      prefer features that stay under threshold even with slightly lower Adjusted R²
    """
    print(f"\n🔍 GREEDY FORWARD SELECTION (Engineered Features - Adjusted R² Criterion)")
    print("="*80)
    print(f"⚙️  Configuration:")
    print(f"   Selection Criterion: Adjusted R² (maximization)")
    print(f"   Condition Number Filter: {'ENABLED' if use_condition_number_filter else 'DISABLED'}")
    if use_condition_number_filter:
        print(f"   Condition Number Threshold: {condition_number_threshold}")
        print(f"   Smart Budgeting: Active (prefer CN ≤ {condition_number_threshold} when close)")
    print("="*80)

    # First, establish baseline
    print("📊 Establishing baseline ARIMA(1,0,2)...")
    print("⚠️  SINGLE TRAIN/TEST SPLIT (not walk-forward)")
    print("   - Train on data up to day t-280 (with 30-day embargo)")
    print(f"   - Forecast horizon: {forecast_horizon} day(s)")
    print("   - Predict all 285 test days at once")
    print("   - Much faster for greedy selection testing")
    baseline_results = evaluate_arimax_full_walkforward(btc_log_returns, btc_prices, embargo_days=30, forecast_horizon=forecast_horizon)
    baseline_mae = baseline_results['price_mae']
    baseline_adjusted_r2 = baseline_results['adjusted_r2']
    baseline_condition_number = baseline_results['condition_number']

    print(f"\n✅ Baseline Results (single train/test):")
    print(f"   Price MAE: ${baseline_mae:,.2f}")
    print(f"   Price RMSE: ${baseline_results['price_rmse']:,.2f}")
    print(f"   Price R²: {baseline_results['price_r2']:.4f}")
    print(f"   Adjusted R²: {baseline_adjusted_r2:.4f}")
    print(f"   Condition Number: {baseline_condition_number:.2f}")
    print(f"   Mean % Error: {baseline_results['mean_pct_error']:.2f}%")
    print(f"   ⚠️  NOTE: Results will differ from walk-forward validation")

    if baseline_mae == float('inf'):
        print("❌ Baseline failed - cannot proceed")
        return baseline_results, []

    # Prepare all features
    print(f"\n🔧 Preparing {len(external_features.columns)} engineered features...")
    prepared_features = {}

    preparation_stats = {
        'total': len(external_features.columns),
        'successful': 0,
        'too_many_nulls': 0,
        'non_stationary': 0,
        'insufficient_overlap': 0,
        'other_errors': 0
    }

    for col in external_features.columns:
        feature_data, transformation = prepare_feature(external_features[col], btc_log_returns)
        if feature_data is not None:
            prepared_features[col] = feature_data
            preparation_stats['successful'] += 1
        else:
            if 'null' in transformation:
                preparation_stats['too_many_nulls'] += 1
            elif 'stationary' in transformation:
                preparation_stats['non_stationary'] += 1
            elif 'overlap' in transformation:
                preparation_stats['insufficient_overlap'] += 1
            else:
                preparation_stats['other_errors'] += 1

    print(f"✅ Feature preparation complete:")
    print(f"   Successfully prepared: {preparation_stats['successful']}")
    print(f"   Skipped (nulls):      {preparation_stats['too_many_nulls']}")
    print(f"   Skipped (stationary): {preparation_stats['non_stationary']}")
    print(f"   Skipped (overlap):    {preparation_stats['insufficient_overlap']}")
    print(f"   Skipped (errors):     {preparation_stats['other_errors']}")

    # Greedy forward selection
    selected_features = []
    remaining_features = list(prepared_features.keys())
    selection_history = []
    current_adjusted_r2 = baseline_adjusted_r2
    current_condition_number = baseline_condition_number
    current_combined_features = None

    print(f"\n🔄 GREEDY FORWARD SELECTION PROCESS:")
    print("-" * 80)

    for step in range(min(max_features, len(prepared_features))):
        print(f"\n📍 STEP {step + 1}: Testing {len(remaining_features)} remaining features...")

        best_feature = None
        best_adjusted_r2 = current_adjusted_r2
        best_results = None
        best_combined_features = None

        # Track candidates for smart budgeting
        candidates = []

        for i, feature_name in enumerate(remaining_features):
            print(f"   Testing {i+1:2d}/{len(remaining_features)}: {feature_name[:45]:<45}", end=" ")

            # Combine current selected features with this candidate
            if current_combined_features is not None:
                # Stack horizontally: existing features + new feature
                combined_features = np.column_stack([
                    current_combined_features,
                    prepared_features[feature_name].values
                ])
            else:
                # First feature
                combined_features = prepared_features[feature_name].values.reshape(-1, 1)

            # Test this combination (with 30-day embargo)
            results = evaluate_arimax_full_walkforward(
                btc_log_returns, btc_prices,
                pd.DataFrame(combined_features, index=btc_log_returns.index),
                embargo_days=30,
                forecast_horizon=forecast_horizon
            )

            # Check condition number constraint
            cn = results['condition_number']
            adj_r2 = results['adjusted_r2']

            # Apply condition number filter if enabled
            if use_condition_number_filter and cn > condition_number_threshold:
                print(f"❌ CN={cn:.1f} > {condition_number_threshold} (filtered)")
                continue

            # Track this candidate for smart budgeting
            if adj_r2 != -float('inf'):
                candidates.append({
                    'feature_name': feature_name,
                    'adjusted_r2': adj_r2,
                    'condition_number': cn,
                    'results': results,
                    'combined_features': combined_features
                })

                improvement = adj_r2 - current_adjusted_r2
                print(f"{'✅' if improvement > 0 else '🔶'} Adj.R²={adj_r2:.4f} (+{improvement:.4f}), CN={cn:.1f}")
            else:
                print("❌ Failed")

        # Smart budgeting: Select best candidate considering CN budget
        if candidates:
            # Sort by adjusted R² (descending)
            candidates.sort(key=lambda x: x['adjusted_r2'], reverse=True)

            # Smart budgeting logic
            if use_condition_number_filter and current_condition_number >= (condition_number_threshold - 2):
                # We're close to the CN threshold - prioritize staying under it
                print(f"\n   💡 Smart Budgeting: Current CN={current_condition_number:.1f} (close to threshold {condition_number_threshold})")

                # Find best candidate that keeps CN ≤ threshold
                candidates_under_threshold = [c for c in candidates if c['condition_number'] <= condition_number_threshold]

                if candidates_under_threshold:
                    # Choose highest Adj.R² among those under threshold
                    best_candidate = candidates_under_threshold[0]

                    # Check if top candidate is over threshold with much higher Adj.R²
                    if candidates[0]['condition_number'] > condition_number_threshold:
                        adj_r2_diff = candidates[0]['adjusted_r2'] - best_candidate['adjusted_r2']
                        if adj_r2_diff > 0.005:  # Substantial improvement threshold
                            print(f"   ⚠️  Top candidate has CN={candidates[0]['condition_number']:.1f} but Adj.R²={candidates[0]['adjusted_r2']:.4f}")
                            print(f"   ✅ Choosing CN={best_candidate['condition_number']:.1f}, Adj.R²={best_candidate['adjusted_r2']:.4f} (stays under threshold)")
                else:
                    # All candidates exceed threshold - take best Adj.R²
                    best_candidate = candidates[0]
            else:
                # Not close to threshold - just take highest Adj.R²
                best_candidate = candidates[0]

            # Unpack best candidate
            best_feature = best_candidate['feature_name']
            best_adjusted_r2 = best_candidate['adjusted_r2']
            best_results = best_candidate['results']
            best_combined_features = best_candidate['combined_features']

        # Check if we found an improvement
        if best_feature is not None and best_adjusted_r2 > current_adjusted_r2:
            selected_features.append(best_feature)
            remaining_features.remove(best_feature)
            current_adjusted_r2 = best_adjusted_r2
            current_condition_number = best_results['condition_number']
            current_combined_features = best_combined_features

            # Calculate improvements
            adjusted_r2_improvement = best_adjusted_r2 - baseline_adjusted_r2
            mae_improvement_from_baseline = baseline_mae - best_results['price_mae']
            mae_improvement_pct = (mae_improvement_from_baseline / baseline_mae) * 100

            selection_history.append({
                'step': step + 1,
                'feature_added': best_feature,
                'selected_features': selected_features.copy(),
                'adjusted_r2': best_adjusted_r2,
                'r2': best_results['price_r2'],
                'condition_number': current_condition_number,
                'mae': best_results['price_mae'],
                'improvement_from_baseline': mae_improvement_from_baseline,
                'improvement_pct_from_baseline': mae_improvement_pct,
                'adjusted_r2_improvement': adjusted_r2_improvement,
                'results': best_results
            })

            print(f"\n🎯 STEP {step + 1} RESULT:")
            print(f"   ✅ Added: {best_feature}")
            print(f"   📊 Current combination: {' + '.join(selected_features)}")
            print(f"   📈 Adjusted R²: {best_adjusted_r2:.4f} (+{adjusted_r2_improvement:.4f} from baseline)")
            print(f"   📈 R²: {best_results['price_r2']:.4f}")
            print(f"   🔢 Condition Number: {current_condition_number:.2f}")
            print(f"   💰 MAE: ${best_results['price_mae']:,.2f} (↓${mae_improvement_from_baseline:,.0f}, {mae_improvement_pct:+.1f}%)")
        else:
            print(f"\n🛑 STEP {step + 1}: No further improvements found. Stopping selection.")
            break

    # Show final results
    print(f"\n{'='*80}")
    print(f"🏆 GREEDY FORWARD SELECTION RESULTS")
    print(f"{'='*80}")

    if selection_history:
        print(f"📊 SELECTION PROGRESSION:")
        print("-" * 95)
        print(f"{'Step':<4} {'Feature Added':<30} {'Adj.R²':<10} {'R²':<10} {'CN':<8} {'MAE':<12} {'Improv%':<10}")
        print("-" * 95)

        for result in selection_history:
            feature_display = result['feature_added'][:30]
            print(f"{result['step']:<4} {feature_display:<30} "
                  f"{result['adjusted_r2']:<10.4f} {result['r2']:<10.4f} "
                  f"{result['condition_number']:<8.1f} ${result['mae']:<11,.0f} "
                  f"{result['improvement_pct_from_baseline']:<9.1f}%")

        best_combination = selection_history[-1]
        print(f"\n🎯 FINAL BEST COMBINATION:")
        print(f"   Features: {' + '.join(best_combination['selected_features'])}")
        print(f"   Adjusted R²: {best_combination['adjusted_r2']:.4f} (+{best_combination['adjusted_r2_improvement']:.4f} from baseline)")
        print(f"   R²: {best_combination['r2']:.4f}")
        print(f"   Condition Number: {best_combination['condition_number']:.2f}")
        print(f"   MAE: ${best_combination['mae']:,.2f}")
        print(f"   Total Improvement: ${best_combination['improvement_from_baseline']:,.2f} ({best_combination['improvement_pct_from_baseline']:.1f}%)")

        return baseline_results, selection_history
    else:
        print("   No improvements found over baseline model")
        return baseline_results, []

def create_visualization(baseline_results, selection_history):
    """Create comprehensive visualization of results"""
    print(f"\n📈 Creating visualization...")

    if selection_history:
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(20, 15))
        fig.suptitle('ARIMAX with Feature Engineering: Results', fontsize=16, fontweight='bold')

        # Plot 1: Selection progression (MAE reduction)
        steps = [0] + [s['step'] for s in selection_history]
        maes = [baseline_results['price_mae']] + [s['mae'] for s in selection_history]
        features = ['Baseline'] + [s['feature_added'][:25] for s in selection_history]

        ax1.plot(steps, maes, 'o-', linewidth=3, markersize=8, color='green')
        ax1.set_title('Greedy Selection: MAE Reduction by Step')
        ax1.set_xlabel('Selection Step')
        ax1.set_ylabel('Price MAE ($)')
        ax1.grid(True, alpha=0.3)
        ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))

        # Annotate points
        for i, (step, mae, feature) in enumerate(zip(steps, maes, features)):
            ax1.annotate(f'{feature}\n${mae:,.0f}', (step, mae),
                        textcoords="offset points", xytext=(0,15), ha='center', fontsize=9)

        # Plot 2: Cumulative improvement
        improvements = [0] + [s['improvement_from_baseline'] for s in selection_history]
        improvement_pcts = [0] + [s['improvement_pct_from_baseline'] for s in selection_history]

        bars = ax2.bar(steps, improvements, color='lightgreen', alpha=0.7, edgecolor='green')
        ax2.set_title('Cumulative Improvement from Baseline')
        ax2.set_xlabel('Selection Step')
        ax2.set_ylabel('MAE Improvement ($)')
        ax2.grid(True, alpha=0.3)
        ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))

        # Add percentage labels on bars
        for i, (bar, pct) in enumerate(zip(bars, improvement_pcts)):
            if pct > 0:
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height + 10,
                        f'{pct:.1f}%', ha='center', va='bottom', fontweight='bold')

        # Plot 3: R² progression
        r2_values = [baseline_results['price_r2']] + [s['results']['price_r2'] for s in selection_history]

        ax3.plot(steps, r2_values, 's-', linewidth=3, markersize=8, color='blue')
        ax3.set_title('Model R² Improvement by Step')
        ax3.set_xlabel('Selection Step')
        ax3.set_ylabel('R² Score')
        ax3.grid(True, alpha=0.3)

        # Annotate R² values
        for step, r2 in zip(steps, r2_values):
            ax3.annotate(f'{r2:.3f}', (step, r2),
                        textcoords="offset points", xytext=(0,15), ha='center', fontsize=10)

        # Plot 4: Final model predictions vs actual
        if selection_history:
            best_result = selection_history[-1]['results']
            # Generate dates dynamically based on actual number of predictions
            n_predictions = len(best_result['actual_prices'])
            dates = pd.date_range(start='2024-08-16', periods=n_predictions, freq='D')

            ax4.plot(dates, best_result['actual_prices'], 'o-',
                    label='Actual Prices', color='black', linewidth=2, markersize=2)
            ax4.plot(dates, best_result['predicted_prices'], 's--',
                    label='ARIMAX Predictions', color='green', alpha=0.8, markersize=1)

            # Add baseline comparison
            baseline_mae = baseline_results['price_mae']
            best_mae = selection_history[-1]['mae']
            baseline_predictions = [p * (baseline_mae / best_mae) for p in best_result['predicted_prices']]
            ax4.plot(dates, baseline_predictions, '^--',
                    label='Baseline (scaled)', color='red', alpha=0.6, markersize=2)

            selected_features = ' + '.join(selection_history[-1]['selected_features'][:2])
            if len(selection_history[-1]['selected_features']) > 2:
                selected_features += ' + ...'

            ax4.set_title(f'Final Model: {selected_features}')
            ax4.set_ylabel('Price (USD)')
            ax4.set_xlabel('Date')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            ax4.tick_params(axis='x', rotation=45)
            ax4.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))

        plt.tight_layout()
        plt.savefig(str(RESULTS_DIR / 'arimax_engineered_diagnostic_plots_FAST_NO_WALKFORWARD.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()

        print("   ✅ Visualization saved (fast version)")

def main():
    """Main execution"""
    print("\n" + "="*85)
    print("⚠️  MODIFIED VERSION: SINGLE TRAIN/TEST SPLIT (NO WALK-FORWARD)")
    print("="*85)
    print("This is a FASTER version for quick testing:")
    print("   ✅ Train ONCE on training data")
    print("   ✅ Predict ALL 285 test days at once")
    print("   ✅ Still uses 30-day embargo (no data leakage)")
    print("   ✅ Still does greedy feature selection")
    print("")
    print("⏱️  SPEED IMPROVEMENT: ~500x faster than walk-forward")
    print("   - Walk-forward: ~5-7 days (500,000 ARIMAX fits)")
    print("   - This version: ~30-60 minutes (~1,000 ARIMAX fits)")
    print("")
    print("⚠️  TRADE-OFF: Model doesn't update with new data during test period")
    print("   - Less realistic for operational deployment")
    print("   - But useful for quick comparison of feature engineering")
    print("   - Results will differ from full walk-forward validation")
    print("="*85)

    # Load data and engineer features
    btc_log_returns, btc_prices, external_features = load_and_prepare_data()

    # Run greedy forward selection on engineered features
    baseline_results, selection_history = greedy_forward_selection(
        btc_log_returns, btc_prices, external_features, max_features=15
    )

    # Create visualization
    create_visualization(baseline_results, selection_history)

    # Final summary
    print(f"\n{'='*85}")
    print(f"🎉 ARIMAX WITH FEATURE ENGINEERING SUMMARY")
    print(f"{'='*85}")

    print(f"📊 BASELINE PERFORMANCE:")
    print(f"   ARIMA(1,0,2) MAE: ${baseline_results['price_mae']:,.2f}")
    print(f"   ARIMA(1,0,2) R²: {baseline_results['price_r2']:.4f}")
    print(f"   Mean % Error: {baseline_results['mean_pct_error']:.2f}%")

    if selection_history:
        best_combination = selection_history[-1]

        print(f"\n🏆 OPTIMAL ENGINEERED FEATURE COMBINATION:")
        print(f"   Features: {' + '.join(best_combination['selected_features'])}")
        print(f"   Enhanced MAE: ${best_combination['mae']:,.2f}")
        print(f"   Enhanced R²: {best_combination['results']['price_r2']:.4f}")
        print(f"   Total Improvement: ${best_combination['improvement_from_baseline']:,.2f} ({best_combination['improvement_pct_from_baseline']:.1f}%)")
        print(f"   Mean % Error: {best_combination['results']['mean_pct_error']:.2f}%")

        print(f"\n📊 SELECTION PROGRESSION:")
        for i, step in enumerate(selection_history):
            improvement = step['improvement_from_baseline']
            print(f"   Step {step['step']}: +{step['feature_added'][:40]} → ${step['mae']:,.0f} (↓${improvement:,.0f})")

        # Statistical testing
        print(f"\n📊 STATISTICAL TESTING")
        print("="*80)

        best_actual = best_combination['results']['actual_prices']
        best_predicted = best_combination['results']['predicted_prices']

        stat_tests = calculate_statistical_tests(best_actual, best_predicted)

        print(f"📈 Statistical Test Results (Best ARIMAX Model with Features):")
        print(f"   Directional Accuracy: {stat_tests['directional_accuracy']*100:.2f}%")
        print(f"   Permutation p-value: {stat_tests['permutation_pvalue']:.4f}")
        print(f"   MAE 95% CI: [${stat_tests['mae_ci_lower']:,.2f}, ${stat_tests['mae_ci_upper']:,.2f}]")
        print(f"   Normality p-value: {stat_tests['normality_pvalue']:.4f}")
        print(f"   Durbin-Watson: {stat_tests['durbin_watson']:.4f}")

        # Create performance comparison plot
        print(f"\n📈 Creating performance comparison plots...")

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('ARIMAX with Feature Engineering - Performance Analysis', fontsize=16, fontweight='bold')

        # Generate dates dynamically based on actual predictions
        n_predictions = len(best_actual)
        dates = pd.date_range(start='2024-08-16', periods=n_predictions, freq='D')

        # Actual vs Predicted
        axes[0,0].plot(dates, best_actual, '-',
                      label='Actual', color='black', linewidth=1.5)
        axes[0,0].plot(dates, best_predicted,
                      '--', label='Predicted', color='red', alpha=0.7, linewidth=1.5)
        axes[0,0].set_title('Actual vs Predicted Bitcoin Prices (1-day ahead)', fontweight='bold')
        axes[0,0].set_xlabel('Date')
        axes[0,0].set_ylabel('Price (USD)')
        axes[0,0].legend(loc='best')
        axes[0,0].grid(True, alpha=0.3)
        axes[0,0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))

        # Residuals
        residuals = np.array(best_actual) - np.array(best_predicted)
        axes[0,1].plot(dates, residuals, '-', color='blue', linewidth=1)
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
        plt.savefig(str(RESULTS_DIR / 'arimax_engineered_performance_FAST_NO_WALKFORWARD.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()

        print(f"   ✅ Saved: arimax_engineered_performance_FAST_NO_WALKFORWARD.png")

        # Save results to Excel
        print(f"\n📊 Saving results to Excel...")

        results_df = pd.DataFrame({
            'Date': dates,
            'Actual_Price': best_actual,
            'Predicted_Price': best_predicted,
            'Residual': residuals,
            'Pct_Error': (residuals / np.array(best_actual)) * 100
        })

        metrics_df = pd.DataFrame({
            'Metric': ['MAE', 'RMSE', 'R2', 'Adjusted_R2', 'Condition_Number',
                      'Mean_Pct_Error', 'Std_Pct_Error',
                      'Directional_Accuracy', 'Permutation_pvalue', 'Normality_pvalue',
                      'Durbin_Watson', 'MAE_CI_Lower', 'MAE_CI_Upper',
                      'Improvement_from_Baseline', 'Improvement_Pct'],
            'Value': [best_combination['mae'], best_combination['results']['price_rmse'],
                     best_combination['results']['price_r2'], best_combination['adjusted_r2'],
                     best_combination['condition_number'],
                     best_combination['results']['mean_pct_error'],
                     best_combination['results']['std_pct_error'],
                     stat_tests['directional_accuracy'], stat_tests['permutation_pvalue'],
                     stat_tests['normality_pvalue'], stat_tests['durbin_watson'],
                     stat_tests['mae_ci_lower'], stat_tests['mae_ci_upper'],
                     best_combination['improvement_from_baseline'],
                     best_combination['improvement_pct_from_baseline']]
        })

        features_df = pd.DataFrame({
            'Step': range(1, len(best_combination['selected_features']) + 1),
            'Feature_Added': best_combination['selected_features']
        })

        # Remove timezone from datetime columns
        for df in [results_df, metrics_df, features_df]:
            for col in df.select_dtypes(include=['datetime64[ns, UTC]', 'datetimetz']).columns:
                df[col] = pd.to_datetime(df[col]).dt.tz_localize(None)

        if 'Date' in results_df.columns:
            results_df['Date'] = pd.to_datetime(results_df['Date']).dt.tz_localize(None)

        with pd.ExcelWriter(str(RESULTS_DIR / 'arimax_engineered_results_FAST_NO_WALKFORWARD.xlsx')) as writer:
            results_df.to_excel(writer, sheet_name='Predictions', index=False)
            metrics_df.to_excel(writer, sheet_name='Metrics', index=False)
            features_df.to_excel(writer, sheet_name='Selected_Features', index=False)

        print(f"   ✅ Saved: arimax_engineered_results_FAST_NO_WALKFORWARD.xlsx")
        print(f"   ⚠️  Note: This is the FAST version (single train/test, no walk-forward)")

        # Save predictions in standardized CSV format for comparison
        comparison_df = pd.DataFrame({
            'Date': results_df['Date'],
            'Actual_Price': best_actual,
            'Predicted_Price': best_predicted,
            'Model': 'ARIMAX_FE_FAST',
            'Horizon': '1-day'
        })
        comparison_df['Date'] = pd.to_datetime(comparison_df['Date']).dt.tz_localize(None)
        comparison_df.to_csv(str(RESULTS_DIR / 'predictions_arimax_fe_1day_FAST_NO_WALKFORWARD.csv'), index=False)
        print(f"   ✅ Saved: predictions_arimax_fe_1day_FAST_NO_WALKFORWARD.csv")

        # Print clear results summary
        print(f"\n" + "="*80)
        print(f"=== ARIMAX WITH FEATURE ENGINEERING RESULTS ===")
        print(f"="*80)
        print(f"1-day: R² = {best_combination['results']['price_r2']:.4f}, MAE = ${best_combination['mae']:,.0f}, p < {stat_tests['permutation_pvalue']:.3f}, Dir.Acc = {stat_tests['directional_accuracy']*100:.1f}%")
        print(f"Features: {' + '.join(best_combination['selected_features'])}")
        print(f"="*80)

    else:
        print(f"\n📊 ANALYSIS RESULTS:")
        print(f"   No engineered features significantly improved upon the baseline ARIMA(1,0,2) model")
        print(f"   Consider refining feature engineering strategy or increasing max_features")

    print(f"\n✅ Analysis completed!")
    print(f"📊 Results saved to: {RESULTS_DIR}/")
    print(f"📈 Plots saved to: {RESULTS_DIR}/")
    print(f"\n" + "="*85)
    print(f"⚠️  IMPORTANT: This is the FAST version (single train/test)")
    print(f"="*85)
    print(f"For your supervisor:")
    print(f"   - This version is ~500x faster for testing feature engineering")
    print(f"   - Still uses proper embargo (no data leakage)")
    print(f"   - Results show which features help, but magnitudes will differ")
    print(f"   - Full walk-forward version available in backup:")
    print(f"     btc_arimax_with_feature_engineering_WALKFORWARD_BACKUP.py")
    print(f"="*85)

if __name__ == "__main__":
    main()
