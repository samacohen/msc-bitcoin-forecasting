#!/usr/bin/env python3
"""
LSTM 3-Day Ahead Forecasting with Greedy Feature Selection
Uses Adjusted R² criterion and condition number filtering
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense
    from tensorflow.keras.callbacks import EarlyStopping
    TENSORFLOW_AVAILABLE = True
    print("✅ TensorFlow loaded successfully")
except ImportError:
    TENSORFLOW_AVAILABLE = False
    print("❌ TensorFlow not available")
    exit(1)

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import shapiro
from statsmodels.stats.stattools import durbin_watson
import os
from pathlib import Path

# Paths are resolved relative to this file so the project runs from any location
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / 'data'
PRED_DIR = BASE_DIR / 'results' / 'predictions'
METRICS_DIR = BASE_DIR / 'results' / 'metrics'
FIG_DIR = BASE_DIR / 'figures' / 'lstm'
import time

plt.style.use('seaborn-v0_8-whitegrid')
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(PRED_DIR, exist_ok=True)
os.makedirs(METRICS_DIR, exist_ok=True)

print("="*85)
print("🔄 LSTM 3-DAY FORECASTING WITH GREEDY FEATURE SELECTION")
print("="*85)

SEQUENCE_LENGTH = 30
FORECAST_HORIZON = 3
TRAIN_SPLIT = 0.8
VALIDATION_SPLIT = 0.1
TEST_SPLIT = 0.1
EPOCHS = 100
PATIENCE = 15
BATCH_SIZE = 16

def calculate_statistical_tests(y_actual, y_pred, n_permutations=1000, n_bootstrap=1000):
    """Calculate statistical tests"""
    if isinstance(y_actual, pd.Series):
        y_actual = y_actual.values
    if isinstance(y_pred, pd.Series):
        y_pred = y_pred.values

    min_len = min(len(y_actual), len(y_pred))
    y_actual = y_actual[:min_len]
    y_pred = y_pred[:min_len]

    actual_direction = np.sign(np.diff(y_actual))
    pred_direction = np.sign(np.diff(y_pred))
    directional_accuracy = np.mean(actual_direction == pred_direction)

    actual_r2 = r2_score(y_actual, y_pred)
    permuted_r2_scores = []
    for _ in range(n_permutations):
        y_shuffled = np.random.permutation(y_actual)
        perm_r2 = r2_score(y_actual, y_shuffled)
        permuted_r2_scores.append(perm_r2)
    permutation_pvalue = np.mean(np.array(permuted_r2_scores) >= actual_r2)

    residuals = y_actual - y_pred
    bootstrap_maes = []
    for _ in range(n_bootstrap):
        resampled_residuals = np.random.choice(residuals, size=len(residuals), replace=True)
        bootstrap_mae = np.mean(np.abs(resampled_residuals))
        bootstrap_maes.append(bootstrap_mae)
    mae_ci_lower = np.percentile(bootstrap_maes, 2.5)
    mae_ci_upper = np.percentile(bootstrap_maes, 97.5)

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
    feature_matrix : array-like or DataFrame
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

def create_sequences(data, target_col='BTC', feature_cols=None):
    """Create sequences for LSTM training"""
    if feature_cols is None:
        # Use only BTC price
        raw_data = data[[target_col]].copy()
    else:
        # Use specified features + BTC
        available_cols = [col for col in feature_cols if col in data.columns]
        if target_col not in available_cols:
            available_cols = [target_col] + available_cols
        raw_data = data[available_cols].copy()

    # Convert BTC to log returns
    btc_prices = raw_data[target_col].copy()
    btc_log_returns = np.log(btc_prices).diff().fillna(0)
    raw_data[target_col] = btc_log_returns

    # Fill missing values
    features = raw_data.fillna(method='ffill').fillna(method='bfill').fillna(0).values

    # Scale features
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    # Create sequences
    X, y = [], []
    dates = []

    for i in range(SEQUENCE_LENGTH, len(features_scaled)):
        X.append(features_scaled[i-SEQUENCE_LENGTH:i])
        y.append(features_scaled[i, 0])  # BTC is first column
        dates.append(data.index[i])

    X = np.array(X)
    y = np.array(y)
    dates = pd.DatetimeIndex(dates)

    return X, y, dates, scaler, btc_prices

def split_data(X, y, dates):
    """Split data into train/validation/test sets"""
    n = len(X)
    train_end = int(n * TRAIN_SPLIT)
    val_end = int(n * (TRAIN_SPLIT + VALIDATION_SPLIT))

    X_train = X[:train_end]
    y_train = y[:train_end]
    dates_train = dates[:train_end]

    X_val = X[train_end:val_end]
    y_val = y[train_end:val_end]
    dates_val = dates[train_end:val_end]

    X_test = X[val_end:]
    y_test = y[val_end:]
    dates_test = dates[val_end:]

    return (X_train, y_train, dates_train), (X_val, y_val, dates_val), (X_test, y_test, dates_test)

def build_lstm_model(input_shape):
    """Build LSTM model"""
    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=input_shape),
        LSTM(50, return_sequences=False),
        Dense(25),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mae', metrics=['mae'])
    return model

def forecast_lstm_3day_simple():
    """Run Simple LSTM 3-day forecasting (BTC only)"""
    print("\n🎯 SIMPLE LSTM (BTC Only)")
    print("="*60)

    # Load data
    df = pd.read_csv(str(DATA_DIR / 'combined_data_cleaned.csv'))
    df['Date'] = pd.to_datetime(df['Date'])
    df.set_index('Date', inplace=True)
    df.sort_index(inplace=True)

    # Create sequences with BTC only
    X, y, dates, scaler, btc_prices = create_sequences(df, target_col='BTC', feature_cols=None)

    # Split data
    (X_train, y_train, dates_train), (X_val, y_val, dates_val), (X_test, y_test, dates_test) = split_data(X, y, dates)

    print(f"   Training samples: {len(X_train)}")
    print(f"   Test samples: {len(X_test)}")

    # Build and train model
    model = build_lstm_model(input_shape=(X.shape[1], X.shape[2]))

    early_stopping = EarlyStopping(monitor='val_loss', patience=PATIENCE, restore_best_weights=True)
    history = model.fit(X_train, y_train,
                       validation_data=(X_val, y_val),
                       epochs=EPOCHS, batch_size=BATCH_SIZE,
                       callbacks=[early_stopping], verbose=0)

    print(f"   ✅ Model trained in {len(history.history['loss'])} epochs")

    # Make test predictions (single train/test)
    y_test_pred_scaled = model.predict(X_test, verbose=0).flatten()

    # Convert to prices using iterative 3-day forecasting
    actual_prices = []
    predicted_prices = []
    test_dates = []

    for i in range(len(X_test)):
        test_idx = len(X) - len(X_test) + i

        # Get actual price (3 days ahead)
        if test_idx + SEQUENCE_LENGTH + FORECAST_HORIZON - 1 < len(btc_prices):
            actual_price = btc_prices.iloc[test_idx + SEQUENCE_LENGTH + FORECAST_HORIZON - 1]
            actual_prices.append(actual_price)
            test_dates.append(dates_test[i])

            # Predicted price: apply cumulative log return for 3 days
            # Start from actual price at beginning of forecast period
            start_price = btc_prices.iloc[test_idx + SEQUENCE_LENGTH - 1]

            # For 3-day forecast, we need to sum 3 consecutive predictions
            cumulative_log_return = 0.0
            for step in range(FORECAST_HORIZON):
                if i + step < len(y_test_pred_scaled):
                    pred_log_return_scaled = y_test_pred_scaled[i + step]
                    # Inverse transform
                    dummy_array = np.zeros(scaler.n_features_in_)
                    dummy_array[0] = pred_log_return_scaled
                    pred_log_return = scaler.inverse_transform(dummy_array.reshape(1, -1))[0, 0]
                    cumulative_log_return += pred_log_return

            predicted_price = start_price * np.exp(cumulative_log_return)
            predicted_prices.append(predicted_price)

    # Calculate metrics
    mae = mean_absolute_error(actual_prices, predicted_prices)
    rmse = np.sqrt(mean_squared_error(actual_prices, predicted_prices))
    r2 = r2_score(actual_prices, predicted_prices)
    mape = np.mean(np.abs((np.array(actual_prices) - np.array(predicted_prices)) / np.array(actual_prices))) * 100

    # Calculate Adjusted R² and Condition Number
    n_observations = len(actual_prices)
    n_features = 0  # Simple model has no external features
    adjusted_r2 = calculate_adjusted_r2(r2, n_observations, n_features)
    condition_number = 1.0  # No features, so CN = 1

    print(f"\n📊 RESULTS (Simple LSTM):")
    print(f"   MAE: ${mae:,.2f}")
    print(f"   RMSE: ${rmse:,.2f}")
    print(f"   R²: {r2:.4f}")
    print(f"   Adjusted R²: {adjusted_r2:.4f}")
    print(f"   Condition Number: {condition_number:.2f}")
    print(f"   MAPE: {mape:.2f}%")

    # Statistical tests
    stat_tests = calculate_statistical_tests(np.array(actual_prices), np.array(predicted_prices))
    print(f"   Directional Accuracy: {stat_tests['directional_accuracy']*100:.2f}%")
    print(f"   Permutation p-value: {stat_tests['permutation_pvalue']:.4f}")

    # Save results
    results_df = pd.DataFrame({
        'Date': test_dates,
        'Actual_Price': actual_prices,
        'Predicted_Price': predicted_prices,
        'Residual': np.array(actual_prices) - np.array(predicted_prices),
        'Pct_Error': ((np.array(actual_prices) - np.array(predicted_prices)) / np.array(actual_prices)) * 100
    })

    metrics_df = pd.DataFrame({
        'Metric': ['MAE', 'RMSE', 'R2', 'Adjusted_R2', 'Condition_Number', 'N_Features', 'MAPE',
                  'Directional_Accuracy', 'Permutation_pvalue', 'Normality_pvalue',
                  'Durbin_Watson', 'MAE_CI_Lower', 'MAE_CI_Upper'],
        'Value': [mae, rmse, r2, adjusted_r2, condition_number, n_features, mape,
                 stat_tests['directional_accuracy'], stat_tests['permutation_pvalue'],
                 stat_tests['normality_pvalue'], stat_tests['durbin_watson'],
                 stat_tests['mae_ci_lower'], stat_tests['mae_ci_upper']]
    })

    results_df['Date'] = pd.to_datetime(results_df['Date']).dt.tz_localize(None)

    with pd.ExcelWriter(f'{METRICS_DIR}/lstm_simple_results_3day.xlsx') as writer:
        results_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"   ✅ Saved: lstm_simple_results_3day.xlsx")

    # Save predictions in standardized CSV format
    comparison_df = pd.DataFrame({
        'Date': test_dates,
        'Actual_Price': actual_prices,
        'Predicted_Price': predicted_prices,
        'Model': 'LSTM_Simple',
        'Horizon': '3-day'
    })
    comparison_df['Date'] = pd.to_datetime(comparison_df['Date']).dt.tz_localize(None)
    comparison_df.to_csv(f'{PRED_DIR}/predictions_lstm_simple_3day.csv', index=False)
    print(f"   ✅ Saved: predictions_lstm_simple_3day.csv")

    return {
        'mae': mae,
        'r2': r2,
        'adjusted_r2': adjusted_r2,
        'condition_number': condition_number,
        'n_features': n_features,
        'stat_tests': stat_tests
    }

def forecast_lstm_3day_greedy(max_features=8, use_condition_number_filter=True, condition_number_threshold=30):
    """Run Greedy LSTM 3-day forecasting with Adjusted R² criterion"""
    print("\n🎯 GREEDY LSTM (Adjusted R² Criterion with CN Filtering)")
    print("="*60)
    print(f"📊 Max features: {max_features}")
    print(f"⚙️  Selection Criterion: Adjusted R² (maximization)")
    print(f"⚙️  Condition Number Filter: {'ENABLED' if use_condition_number_filter else 'DISABLED'}")
    if use_condition_number_filter:
        print(f"⚙️  CN Threshold: {condition_number_threshold}")

    # Load data
    df = pd.read_csv(str(DATA_DIR / 'combined_data_cleaned.csv'))
    df['Date'] = pd.to_datetime(df['Date'])
    df.set_index('Date', inplace=True)
    df.sort_index(inplace=True)

    available_features = [col for col in df.columns if col != 'BTC']
    print(f"📊 Available features: {len(available_features)}")

    # STAGE 1: Individual Feature Screening (Adjusted R²)
    print(f"\n🔍 STAGE 1: INDIVIDUAL FEATURE SCREENING (Adjusted R²)")
    print("="*60)

    individual_results = {}

    for i, feature in enumerate(available_features[:25]):
        print(f"   Testing {i+1:2d}/25: {feature:.<30}", end=" ")

        try:
            X, y, dates, scaler, btc_prices = create_sequences(df, target_col='BTC', feature_cols=[feature])

            n_total = len(X)
            n_train = int(n_total * 0.8)

            X_train_quick = X[:n_train]
            y_train_quick = y[:n_train]
            X_test_quick = X[n_train:]
            y_test_quick = y[n_train:]

            model = build_lstm_model(input_shape=(X.shape[1], X.shape[2]))
            model.fit(X_train_quick, y_train_quick, epochs=15, batch_size=BATCH_SIZE, verbose=0)

            y_pred = model.predict(X_test_quick, verbose=0)
            r2 = r2_score(y_test_quick, y_pred.flatten())

            n_observations = len(y_test_quick)
            n_features_count = 1
            adjusted_r2 = calculate_adjusted_r2(r2, n_observations, n_features_count)

            individual_results[feature] = adjusted_r2
            print(f"Adj.R²: {adjusted_r2:.6f}")

        except Exception as e:
            individual_results[feature] = -float('inf')
            print(f"❌ Failed")

    # Sort by Adjusted R² (descending)
    sorted_features = sorted(individual_results.items(), key=lambda x: x[1], reverse=True)
    best_features = [f[0] for f in sorted_features if f[1] != -float('inf')]

    print(f"\n📊 TOP 10 FEATURES:")
    for i, (feature, adj_r2) in enumerate(sorted_features[:10]):
        if adj_r2 != -float('inf'):
            print(f"   {i+1:2d}. {feature:.<30} Adj.R²: {adj_r2:.6f}")

    if not best_features:
        print("❌ No valid features found!")
        return None

    # STAGE 2: Greedy Forward Selection (Adjusted R²)
    print(f"\n🔍 STAGE 2: GREEDY FORWARD SELECTION (Adjusted R²)")
    print("="*60)

    selected_features = [best_features[0]]
    baseline_adjusted_r2 = individual_results[best_features[0]]
    current_condition_number = 1.0

    print(f"\n🚀 Starting with: {selected_features[0]}")
    print(f"   Baseline Adj.R²: {baseline_adjusted_r2:.6f}")

    for step in range(min(max_features - 1, len(best_features) - 1, 7)):
        print(f"\n🔄 Step {step + 2}: Testing feature additions...")

        best_candidate = None
        best_candidate_adjusted_r2 = baseline_adjusted_r2
        candidates = []

        candidates_tested = 0
        for candidate in best_features[1:]:
            if candidate in selected_features or candidates_tested >= 10:
                continue

            candidates_tested += 1
            test_features = selected_features + [candidate]
            print(f"      Testing: {candidate}")

            try:
                X, y, dates, scaler, btc_prices = create_sequences(df, target_col='BTC', feature_cols=test_features)

                (X_train, y_train, dates_train), (X_val, y_val, dates_val), (X_test, y_test, dates_test) = split_data(X, y, dates)

                model = build_lstm_model(input_shape=(X.shape[1], X.shape[2]))

                early_stopping = EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)
                model.fit(X_train, y_train,
                         validation_data=(X_val, y_val),
                         epochs=30, batch_size=BATCH_SIZE,
                         callbacks=[early_stopping], verbose=0)

                y_val_pred = model.predict(X_val, verbose=0)
                val_r2 = r2_score(y_val, y_val_pred.flatten())

                n_observations = len(y_val)
                n_features_count = len(test_features)
                val_adjusted_r2 = calculate_adjusted_r2(val_r2, n_observations, n_features_count)

                # Calculate condition number
                if X_val.shape[2] > 1:
                    feature_matrix = X_val[:, :, 1:]
                    feature_matrix_2d = feature_matrix.reshape(-1, feature_matrix.shape[-1])
                    condition_num = calculate_condition_number(feature_matrix_2d)
                else:
                    condition_num = 1.0

                # Check condition number filter
                if use_condition_number_filter and condition_num > condition_number_threshold:
                    print(f"         ❌ CN={condition_num:.1f} > {condition_number_threshold}")
                    continue

                if val_adjusted_r2 != -float('inf'):
                    candidates.append({
                        'feature': candidate,
                        'adjusted_r2': val_adjusted_r2,
                        'condition_number': condition_num
                    })

                    improvement = val_adjusted_r2 - baseline_adjusted_r2
                    print(f"         {'✅' if improvement > 0 else '🔶'} Adj.R²={val_adjusted_r2:.4f} (+{improvement:.4f}), CN={condition_num:.1f}")

            except Exception as e:
                print(f"         ❌ Failed")

        # Smart budgeting: Select best candidate
        if candidates:
            candidates.sort(key=lambda x: x['adjusted_r2'], reverse=True)

            # Smart budgeting logic
            if use_condition_number_filter and current_condition_number >= (condition_number_threshold - 2):
                print(f"\n      💡 Smart Budgeting: CN={current_condition_number:.1f}")

                candidates_under_threshold = [c for c in candidates if c['condition_number'] <= condition_number_threshold]

                if candidates_under_threshold:
                    best_cand_dict = candidates_under_threshold[0]
                else:
                    best_cand_dict = candidates[0]
            else:
                best_cand_dict = candidates[0]

            best_candidate = best_cand_dict['feature']
            best_candidate_adjusted_r2 = best_cand_dict['adjusted_r2']
            current_condition_number = best_cand_dict['condition_number']

        # Check improvement
        improvement_threshold = 1.001
        if best_candidate and best_candidate_adjusted_r2 > baseline_adjusted_r2 * improvement_threshold:
            selected_features.append(best_candidate)
            improvement = best_candidate_adjusted_r2 - baseline_adjusted_r2
            baseline_adjusted_r2 = best_candidate_adjusted_r2
            print(f"   ✅ Added: {best_candidate}")
            print(f"      New Adj.R²: {best_candidate_adjusted_r2:.6f} (+{improvement:.6f})")
            print(f"      CN: {current_condition_number:.2f}")
        else:
            print(f"   🛑 No significant improvement. Stopping.")
            break

    print(f"\n🏆 FINAL SELECTED FEATURES ({len(selected_features)}):")
    for i, feature in enumerate(selected_features):
        print(f"   {i+1}. {feature}")

    # STAGE 3: Final Model Training with Selected Features
    print(f"\n🔍 STAGE 3: FINAL MODEL TRAINING")
    print("="*60)

    X, y, dates, scaler, btc_prices = create_sequences(df, target_col='BTC', feature_cols=selected_features)
    (X_train, y_train, dates_train), (X_val, y_val, dates_val), (X_test, y_test, dates_test) = split_data(X, y, dates)

    print(f"   Training samples: {len(X_train)}")
    print(f"   Test samples: {len(X_test)}")

    final_model = build_lstm_model(input_shape=(X.shape[1], X.shape[2]))

    early_stopping = EarlyStopping(monitor='val_loss', patience=PATIENCE, restore_best_weights=True)
    history = final_model.fit(X_train, y_train,
                             validation_data=(X_val, y_val),
                             epochs=EPOCHS, batch_size=BATCH_SIZE,
                             callbacks=[early_stopping], verbose=0)

    print(f"   ✅ Training completed in {len(history.history['loss'])} epochs")

    # STAGE 4: Single Train/Test Evaluation
    print(f"\n🔍 STAGE 4: SINGLE TRAIN/TEST EVALUATION")
    print("="*60)

    y_test_pred_scaled = final_model.predict(X_test, verbose=0).flatten()

    # Convert to prices using iterative 3-day forecasting
    actual_prices = []
    predicted_prices = []
    test_dates = []

    for i in range(len(X_test)):
        test_idx = len(X) - len(X_test) + i

        # Get actual price (3 days ahead)
        if test_idx + SEQUENCE_LENGTH + FORECAST_HORIZON - 1 < len(btc_prices):
            actual_price = btc_prices.iloc[test_idx + SEQUENCE_LENGTH + FORECAST_HORIZON - 1]
            actual_prices.append(actual_price)
            test_dates.append(dates_test[i])

            # Predicted price
            start_price = btc_prices.iloc[test_idx + SEQUENCE_LENGTH - 1]

            cumulative_log_return = 0.0
            for step in range(FORECAST_HORIZON):
                if i + step < len(y_test_pred_scaled):
                    pred_log_return_scaled = y_test_pred_scaled[i + step]
                    dummy_array = np.zeros(scaler.n_features_in_)
                    dummy_array[0] = pred_log_return_scaled
                    pred_log_return = scaler.inverse_transform(dummy_array.reshape(1, -1))[0, 0]
                    cumulative_log_return += pred_log_return

            predicted_price = start_price * np.exp(cumulative_log_return)
            predicted_prices.append(predicted_price)

    # Calculate metrics
    mae = mean_absolute_error(actual_prices, predicted_prices)
    rmse = np.sqrt(mean_squared_error(actual_prices, predicted_prices))
    r2 = r2_score(actual_prices, predicted_prices)
    mape = np.mean(np.abs((np.array(actual_prices) - np.array(predicted_prices)) / np.array(actual_prices))) * 100

    # Calculate Adjusted R² and Condition Number
    n_observations = len(actual_prices)
    n_features = len(selected_features)
    adjusted_r2 = calculate_adjusted_r2(r2, n_observations, n_features)

    if X_test.shape[2] > 1:
        feature_matrix = X_test[:, :, 1:]
        feature_matrix_2d = feature_matrix.reshape(-1, feature_matrix.shape[-1])
        condition_number = calculate_condition_number(feature_matrix_2d)
    else:
        condition_number = 1.0

    print(f"\n📊 RESULTS (Greedy LSTM):")
    print(f"   MAE: ${mae:,.2f}")
    print(f"   RMSE: ${rmse:,.2f}")
    print(f"   R²: {r2:.4f}")
    print(f"   Adjusted R²: {adjusted_r2:.4f}")
    print(f"   Condition Number: {condition_number:.2f}")
    print(f"   MAPE: {mape:.2f}%")
    print(f"   N_Features: {n_features}")

    # Statistical tests
    stat_tests = calculate_statistical_tests(np.array(actual_prices), np.array(predicted_prices))
    print(f"   Directional Accuracy: {stat_tests['directional_accuracy']*100:.2f}%")
    print(f"   Permutation p-value: {stat_tests['permutation_pvalue']:.4f}")

    # Save results
    results_df = pd.DataFrame({
        'Date': test_dates,
        'Actual_Price': actual_prices,
        'Predicted_Price': predicted_prices,
        'Residual': np.array(actual_prices) - np.array(predicted_prices),
        'Pct_Error': ((np.array(actual_prices) - np.array(predicted_prices)) / np.array(actual_prices)) * 100
    })

    metrics_df = pd.DataFrame({
        'Metric': ['MAE', 'RMSE', 'R2', 'Adjusted_R2', 'Condition_Number', 'N_Features', 'MAPE',
                  'Directional_Accuracy', 'Permutation_pvalue', 'Normality_pvalue',
                  'Durbin_Watson', 'MAE_CI_Lower', 'MAE_CI_Upper'],
        'Value': [mae, rmse, r2, adjusted_r2, condition_number, n_features, mape,
                 stat_tests['directional_accuracy'], stat_tests['permutation_pvalue'],
                 stat_tests['normality_pvalue'], stat_tests['durbin_watson'],
                 stat_tests['mae_ci_lower'], stat_tests['mae_ci_upper']]
    })

    results_df['Date'] = pd.to_datetime(results_df['Date']).dt.tz_localize(None)

    with pd.ExcelWriter(f'{METRICS_DIR}/lstm_greedy_results_3day.xlsx') as writer:
        results_df.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

    print(f"   ✅ Saved: lstm_greedy_results_3day.xlsx")

    # Save predictions in standardized CSV format
    comparison_df = pd.DataFrame({
        'Date': test_dates,
        'Actual_Price': actual_prices,
        'Predicted_Price': predicted_prices,
        'Model': 'LSTM_Greedy',
        'Horizon': '3-day'
    })
    comparison_df['Date'] = pd.to_datetime(comparison_df['Date']).dt.tz_localize(None)
    comparison_df.to_csv(f'{PRED_DIR}/predictions_lstm_greedy_3day.csv', index=False)
    print(f"   ✅ Saved: predictions_lstm_greedy_3day.csv")

    return {
        'mae': mae,
        'r2': r2,
        'adjusted_r2': adjusted_r2,
        'condition_number': condition_number,
        'n_features': n_features,
        'stat_tests': stat_tests,
        'selected_features': selected_features
    }

# Run Simple LSTM
simple_results = forecast_lstm_3day_simple()

# Run Greedy LSTM
greedy_results = forecast_lstm_3day_greedy(max_features=6)

# Final summary
print(f"\n" + "="*80)
print(f"=== LSTM MODEL RESULTS (3-DAY) ===")
print(f"="*80)
print(f"Simple: R² = {simple_results['r2']:.4f}, MAE = ${simple_results['mae']:,.0f}, Adj.R² = {simple_results['adjusted_r2']:.4f}, CN = {simple_results['condition_number']:.2f}")
if greedy_results:
    print(f"Greedy: R² = {greedy_results['r2']:.4f}, MAE = ${greedy_results['mae']:,.0f}, Adj.R² = {greedy_results['adjusted_r2']:.4f}, CN = {greedy_results['condition_number']:.2f}, Features = {greedy_results['n_features']}")
print(f"="*80)

# Generate comprehensive results file (matching 1-day format)
print(f"\n📊 Generating comprehensive results file...")

# Load individual result files to get detailed data
simple_file = pd.read_excel(f'{METRICS_DIR}/lstm_simple_results_3day.xlsx', sheet_name='Predictions')
simple_metrics = pd.read_excel(f'{METRICS_DIR}/lstm_simple_results_3day.xlsx', sheet_name='Metrics')

greedy_file = pd.read_excel(f'{METRICS_DIR}/lstm_greedy_results_3day.xlsx', sheet_name='Predictions')
greedy_metrics = pd.read_excel(f'{METRICS_DIR}/lstm_greedy_results_3day.xlsx', sheet_name='Metrics')

# Extract MAPE values
simple_mape = simple_metrics[simple_metrics['Metric'] == 'MAPE']['Value'].values[0]
greedy_mape = greedy_metrics[greedy_metrics['Metric'] == 'MAPE']['Value'].values[0]

# Create comprehensive Excel file
with pd.ExcelWriter(f'{METRICS_DIR}/lstm_results_comprehensive_3day.xlsx', engine='openpyxl') as writer:

    # Sheet 1: Summary Results
    summary_data = []

    # Simple LSTM
    summary_data.append({
        'Model': 'Simple',
        'Forecast_Horizon': '3-day',
        'Price_MAE_USD': simple_results['mae'],
        'Price_R2': simple_results['r2'],
        'Adjusted_R2': simple_results['adjusted_r2'],
        'Condition_Number': simple_results['condition_number'],
        'N_Features': simple_results['n_features'],
        'MAPE_Percent': simple_mape
    })

    # Greedy LSTM
    if greedy_results:
        summary_data.append({
            'Model': 'Greedy',
            'Forecast_Horizon': '3-day',
            'Price_MAE_USD': greedy_results['mae'],
            'Price_R2': greedy_results['r2'],
            'Adjusted_R2': greedy_results['adjusted_r2'],
            'Condition_Number': greedy_results['condition_number'],
            'N_Features': greedy_results['n_features'],
            'MAPE_Percent': greedy_mape
        })

    df_summary = pd.DataFrame(summary_data)
    df_summary.to_excel(writer, sheet_name='Summary_Results', index=False)

    # Sheet 2: Simple LSTM Predictions
    simple_file.to_excel(writer, sheet_name='simple_3day', index=False)

    # Sheet 3: Greedy LSTM Predictions
    if greedy_results:
        greedy_file.to_excel(writer, sheet_name='greedy_3day', index=False)

print(f"   ✅ Saved: lstm_results_comprehensive_3day.xlsx")
print(f"\n✅ 3-day LSTM forecasting completed!")
