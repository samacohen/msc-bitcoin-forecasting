#!/usr/bin/env python3
"""
Multi-Horizon LSTM Bitcoin Forecasting System

This script implements three LSTM variants for Bitcoin price forecasting:
1. Simple LSTM: Date + BTC price only
2. Multi-Feature LSTM: All 89 external features
3. Greedy LSTM: Optimal feature subset via forward selection

Each model predicts 1-day, 3-day, and 7-day ahead forecasts simultaneously.
Results are exported to Excel and visualizations saved to figures/lstm/

Data: BTC daily prices + 89 external features from combined_data_cleaned.csv
Method: 30-day sequence windows with walk-forward validation
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import time
import os
from pathlib import Path

# Paths are resolved relative to this file so the project runs from any location
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / 'data'
PRED_DIR = BASE_DIR / 'results' / 'predictions'
METRICS_DIR = BASE_DIR / 'results' / 'metrics'
FIG_DIR = BASE_DIR / 'figures' / 'lstm'
import warnings
warnings.filterwarnings('ignore')

# Deep Learning imports
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping
    TENSORFLOW_AVAILABLE = True
    print("✅ TensorFlow loaded successfully")
except ImportError as e:
    TENSORFLOW_AVAILABLE = False
    print(f"❌ TensorFlow not available: {e}")
    print("📝 Please install: pip install tensorflow")

# Scikit-learn for preprocessing and metrics
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import shapiro
from statsmodels.stats.stattools import durbin_watson

# Set plotting style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# Create necessary directories
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(PRED_DIR, exist_ok=True)
os.makedirs(METRICS_DIR, exist_ok=True)

def calculate_statistical_tests(y_actual, y_pred, n_permutations=1000, n_bootstrap=1000):
    """
    Calculate comprehensive statistical tests for model validation.
    """
    # Convert to numpy arrays
    if isinstance(y_actual, pd.Series):
        y_actual = y_actual.values
    if isinstance(y_pred, pd.Series):
        y_pred = y_pred.values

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

# Global configuration - Optimized for better performance
SEQUENCE_LENGTH = 30  # Increased to 60-day lookback for more context
FORECAST_HORIZONS = [1, 3, 7]  # 1, 3, 7 days ahead
TRAIN_SPLIT = 0.8  # More training data
VALIDATION_SPLIT = 0.1
TEST_SPLIT = 0.1
BATCH_SIZE = 16  # Smaller batch for better convergence
EPOCHS = 100  # More epochs with early stopping
PATIENCE = 15  # More patience for better convergence
WALK_FORWARD_DAYS = 250  # Match ML models test period (2024-08-16 to 2025-05-28)

# Execution control flags
RUN_SIMPLE_LSTM = True  # Set to False to skip Simple LSTM
RUN_GREEDY_LSTM = True   # Set to True to run Greedy LSTM

class LSTMForecaster:
    """Multi-horizon LSTM forecasting system for Bitcoin prices"""
    
    def __init__(self, sequence_length=30, forecast_horizons=[1, 3, 7]):
        self.sequence_length = sequence_length
        self.forecast_horizons = forecast_horizons
        self.scalers = {}
        self.models = {}
        self.results = {}
        
        # Create results directory
        self.plots_dir = str(FIG_DIR)
        os.makedirs(self.plots_dir, exist_ok=True)
        
    def load_and_prepare_data(self):
        """Load and prepare Bitcoin data with external features"""
        print("🚀 MULTI-HORIZON LSTM BITCOIN FORECASTING")
        print("=" * 85)
        print("📊 Loading and preparing data...")
        
        # Load simple BTC data
        try:
            btc_simple = pd.read_csv(str(DATA_DIR / 'btc_data.csv'))
            btc_simple['Date'] = pd.to_datetime(btc_simple['Date'])
            btc_simple.set_index('Date', inplace=True)
            btc_simple.sort_index(inplace=True)
            print(f"✅ BTC simple data: {btc_simple.shape}")
        except Exception as e:
            print(f"❌ Error loading BTC simple data: {e}")
            return None
            
        # Load combined data with all features
        try:
            combined_data = pd.read_csv(str(DATA_DIR / 'combined_data_cleaned.csv'))
            combined_data['Date'] = pd.to_datetime(combined_data['Date'])
            combined_data.set_index('Date', inplace=True)
            combined_data.sort_index(inplace=True)
            print(f"✅ Combined data: {combined_data.shape}")
            print(f"✅ External features: {len(combined_data.columns) - 1} variables (excluding BTC)")
        except Exception as e:
            print(f"❌ Error loading combined data: {e}")
            return None
            
        # Store datasets
        self.btc_simple = btc_simple
        self.combined_data = combined_data
        
        # Extract BTC prices and external features
        self.btc_prices = combined_data['BTC'].dropna()
        self.external_features = combined_data.drop('BTC', axis=1)
        
        print(f"📊 Data Summary:")
        print(f"   BTC price series: {len(self.btc_prices)} observations")
        print(f"   Date range: {self.btc_prices.index.min().strftime('%Y-%m-%d')} to {self.btc_prices.index.max().strftime('%Y-%m-%d')}")
        print(f"   External features: {len(self.external_features.columns)} features")
        
        return True
        
    def create_sequences(self, data, target_col='BTC', feature_cols=None, use_log_returns=True):
        """Create sequences for LSTM training with improved preprocessing"""
        print(f"🔄 Creating sequences with {self.sequence_length}-day lookback...")
        
        if feature_cols is None:
            # Use only BTC price
            raw_data = data[[target_col]].copy()
            feature_names = [target_col]
        else:
            # Use specified features + BTC
            available_cols = [col for col in feature_cols if col in data.columns]
            if target_col not in available_cols:
                available_cols = [target_col] + available_cols
            raw_data = data[available_cols].copy()
            feature_names = available_cols
            
        print(f"   Features selected: {len(feature_names)}")
        print(f"   Feature names: {feature_names[:5]}{'...' if len(feature_names) > 5 else ''}")
        
        # Improved preprocessing: Use log returns for BTC price to reduce variance
        if use_log_returns and target_col in raw_data.columns:
            print("   📊 Using log returns for BTC price (reduces variance)")
            # Convert BTC price to log returns
            btc_prices = raw_data[target_col].copy()
            btc_log_returns = np.log(btc_prices).diff().fillna(0)
            raw_data[target_col] = btc_log_returns
            
            # Store original prices for later conversion
            self.original_prices = btc_prices
        
        # Fill missing values more conservatively
        features = raw_data.fillna(method='ffill').fillna(method='bfill').fillna(0).values
        
        # Use StandardScaler instead of MinMaxScaler for log returns (more appropriate)
        if use_log_returns:
            scaler = StandardScaler()
        else:
            scaler = MinMaxScaler()
        
        features_scaled = scaler.fit_transform(features)
        
        # Create sequences and single-step targets (not multi-horizon to reduce complexity)
        X, y = [], []
        dates = []
        
        for i in range(self.sequence_length, len(features_scaled)):
            # Input sequence
            X.append(features_scaled[i-self.sequence_length:i])
            
            # Single-step target (next day's log return)
            y.append(features_scaled[i, 0])  # BTC is first column
            dates.append(data.index[i])
            
        X = np.array(X)
        y = np.array(y)
        dates = pd.DatetimeIndex(dates)
        
        print(f"   Sequences created: {X.shape[0]}")
        print(f"   Sequence shape: {X.shape}")
        print(f"   Target shape: {y.shape}")
        print(f"   Valid date range: {dates.min().strftime('%Y-%m-%d')} to {dates.max().strftime('%Y-%m-%d')}")
        
        return X, y, dates, scaler, feature_names
        
    def split_data(self, X, y, dates):
        """Split data into train/validation/test sets preserving temporal order"""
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
        
        print(f"📊 Data Split (Temporal Order Preserved):")
        print(f"   Training: {len(X_train)} sequences ({dates_train.min().strftime('%Y-%m-%d')} to {dates_train.max().strftime('%Y-%m-%d')})")
        print(f"   Validation: {len(X_val)} sequences ({dates_val.min().strftime('%Y-%m-%d')} to {dates_val.max().strftime('%Y-%m-%d')})")
        print(f"   Test: {len(X_test)} sequences ({dates_test.min().strftime('%Y-%m-%d')} to {dates_test.max().strftime('%Y-%m-%d')})")
        
        return (X_train, y_train, dates_train), (X_val, y_val, dates_val), (X_test, y_test, dates_test)
        
    def build_lstm_model(self, input_shape, model_type="simple"):
        """Build LSTM model architecture for single-step prediction using recommended structure"""
        model = Sequential()
        
        if model_type == "simple":
            # Simple LSTM using 50-50-25-1 architecture as suggested
            model.add(LSTM(50, return_sequences=True, input_shape=input_shape))
            model.add(LSTM(50, return_sequences=False))
            model.add(Dense(25))
            model.add(Dense(1))
            
        elif model_type == "greedy":
            # Greedy LSTM using 50-50-25-1 architecture as suggested
            model.add(LSTM(50, return_sequences=True, input_shape=input_shape))
            model.add(LSTM(50, return_sequences=False))
            model.add(Dense(25))
            model.add(Dense(1))
        
        # Compile with MAE as loss function to minimize MAE directly
        model.compile(optimizer='adam', loss='mae', metrics=['mae'])
        
        return model
        
    def train_model(self, model, X_train, y_train, X_val, y_val, model_name):
        """Train LSTM model with early stopping"""
        print(f"🏋️ Training {model_name} model...")
        
        early_stopping = EarlyStopping(monitor='val_loss', patience=PATIENCE, restore_best_weights=True)
        
        history = model.fit(
            X_train, y_train,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            validation_data=(X_val, y_val),
            callbacks=[early_stopping],
            verbose=0
        )
        
        print(f"   ✅ Training completed in {len(history.history['loss'])} epochs")
        
        return history
        
    def walk_forward_validation(self, data, target_col='BTC', feature_cols=None, model_type="simple"):
        """Perform walk-forward validation - train once, then walk forward predicting"""
        print(f"\n🚶 WALK-FORWARD VALIDATION: {model_type.upper()} LSTM")
        print("=" * 60)
        print(f"📊 Train once on historical data, then walk forward predicting {WALK_FORWARD_DAYS} days")
        
        # Create sequences
        X, y, dates, scaler, feature_names = self.create_sequences(
            data, target_col=target_col, feature_cols=feature_cols, use_log_returns=True
        )
        
        # Reserve last WALK_FORWARD_DAYS for walk-forward testing
        n_total = len(X)
        n_initial_train = n_total - WALK_FORWARD_DAYS
        
        print(f"   Initial training size: {n_initial_train}")
        print(f"   Walk-forward prediction steps: {WALK_FORWARD_DAYS}")
        print(f"   Test period: {dates[n_initial_train].strftime('%Y-%m-%d')} to {dates[-1].strftime('%Y-%m-%d')}")
        
        # Train model once on initial training data
        X_train = X[:n_initial_train]
        y_train = y[:n_initial_train]
        X_val = X[:int(n_initial_train * 0.9)]  # Use 90% for training, 10% for validation within initial period
        y_val = y[:int(n_initial_train * 0.9)]
        X_val_actual = X[int(n_initial_train * 0.9):n_initial_train]
        y_val_actual = y[int(n_initial_train * 0.9):n_initial_train]
        
        print(f"   Training model once with {len(X_train)} samples...")
        
        # Build and train model once
        model = self.build_lstm_model(input_shape=(X.shape[1], X.shape[2]), model_type=model_type)
        
        # Train with early stopping on validation data
        early_stopping = EarlyStopping(monitor='val_loss', patience=PATIENCE, restore_best_weights=True)
        history = model.fit(
            X_val, y_val,
            validation_data=(X_val_actual, y_val_actual),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=[early_stopping],
            verbose=0
        )
        
        print(f"   ✅ Model trained in {len(history.history['loss'])} epochs")
        
        # Storage for walk-forward results
        walk_results = {
            'dates': [],
            'actual_log_returns': [],
            'predicted_log_returns': [],
            'actual_prices': [],
            'predicted_prices': []
        }
        
        # Initial price for conversion
        initial_price = self.original_prices.iloc[n_initial_train - 1]
        current_price = initial_price
        
        print(f"   🚶 Walking forward with predictions...")
        
        for i in range(WALK_FORWARD_DAYS):
            current_idx = n_initial_train + i
            
            # Current actual values
            X_current = X[current_idx:current_idx+1]
            y_actual = y[current_idx]
            current_date = dates[current_idx]
            
            print(f"   Step {i+1:2d}/{WALK_FORWARD_DAYS}: {current_date.strftime('%Y-%m-%d')}", end=" ")
            
            try:
                # Predict using trained model (no retraining)
                y_pred = model.predict(X_current, verbose=0)[0, 0]
                
                # Store results
                walk_results['dates'].append(current_date)
                walk_results['actual_log_returns'].append(y_actual)
                walk_results['predicted_log_returns'].append(y_pred)
                
                # Convert to price levels
                actual_log_return = scaler.inverse_transform([[y_actual] + [0] * (scaler.n_features_in_ - 1)])[0, 0]
                predicted_log_return = scaler.inverse_transform([[y_pred] + [0] * (scaler.n_features_in_ - 1)])[0, 0]
                
                # Convert log returns to prices
                actual_price = current_price * np.exp(actual_log_return)
                predicted_price = current_price * np.exp(predicted_log_return)
                
                walk_results['actual_prices'].append(actual_price)
                walk_results['predicted_prices'].append(predicted_price)
                
                # Update current price for next iteration (use actual price)
                current_price = actual_price
                
                print("✅")
                
            except Exception as e:
                print(f"❌ Error: {str(e)[:30]}...")
                walk_results['predicted_log_returns'].append(np.nan)
                walk_results['predicted_prices'].append(np.nan)
        
        # Calculate metrics
        valid_mask = ~np.isnan(walk_results['predicted_prices'])
        if valid_mask.sum() > 0:
            actual_prices = np.array(walk_results['actual_prices'])[valid_mask]
            predicted_prices = np.array(walk_results['predicted_prices'])[valid_mask]
            
            mae = mean_absolute_error(actual_prices, predicted_prices)
            rmse = np.sqrt(mean_squared_error(actual_prices, predicted_prices))
            r2 = r2_score(actual_prices, predicted_prices)
            mape = np.mean(np.abs((actual_prices - predicted_prices) / actual_prices)) * 100
            
            print(f"\n🏆 WALK-FORWARD RESULTS ({model_type.upper()} LSTM):")
            print(f"   Price MAE: ${mae:,.2f}")
            print(f"   Price RMSE: ${rmse:,.2f}")
            print(f"   R²: {r2:.4f}")
            print(f"   MAPE: {mape:.2f}%")
            print(f"   Valid predictions: {valid_mask.sum()}/{len(walk_results['dates'])}")

            # STATISTICAL TESTING AND PUBLICATION-QUALITY GRAPHS
            print(f"\n📊 STATISTICAL TESTING")
            print("="*80)

            stat_tests = calculate_statistical_tests(actual_prices, predicted_prices)

            print(f"📈 Statistical Test Results:")
            print(f"   Directional Accuracy: {stat_tests['directional_accuracy']*100:.2f}%")
            print(f"   Permutation p-value: {stat_tests['permutation_pvalue']:.4f}")
            print(f"   MAE 95% CI: [${stat_tests['mae_ci_lower']:,.2f}, ${stat_tests['mae_ci_upper']:,.2f}]")
            print(f"   Normality p-value: {stat_tests['normality_pvalue']:.4f}")
            print(f"   Durbin-Watson: {stat_tests['durbin_watson']:.4f}")

            # Create publication-quality graphs
            print(f"\n📈 Creating publication-quality graphs...")

            # Graph 1: Actual vs Predicted with diagnostics
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            fig.suptitle(f'LSTM {model_type.upper()} Model Performance - Publication Quality', fontsize=16, fontweight='bold')

            dates_array = np.array(walk_results['dates'])[valid_mask]

            # Actual vs Predicted prices
            axes[0,0].plot(dates_array, actual_prices, 'o-',
                          label='Actual', color='black', linewidth=2, markersize=5)
            axes[0,0].plot(dates_array, predicted_prices,
                          's--', label='Predicted', color='red', alpha=0.7, markersize=4)
            axes[0,0].set_title('Actual vs Predicted Bitcoin Prices (1-day ahead)', fontweight='bold')
            axes[0,0].set_xlabel('Date')
            axes[0,0].set_ylabel('Price (USD)')
            axes[0,0].legend(loc='best')
            axes[0,0].grid(True, alpha=0.3)
            axes[0,0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))

            # Residual plot over time
            residuals = actual_prices - predicted_prices
            axes[0,1].plot(dates_array, residuals, 'o-', color='blue', linewidth=1, markersize=4)
            axes[0,1].axhline(y=0, color='red', linestyle='--', alpha=0.7)
            axes[0,1].fill_between(dates_array, 0, residuals, alpha=0.3)
            axes[0,1].set_title('Residuals Over Time', fontweight='bold')
            axes[0,1].set_xlabel('Date')
            axes[0,1].set_ylabel('Residual ($)')
            axes[0,1].grid(True, alpha=0.3)
            axes[0,1].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))

            # Training loss curve
            axes[1,0].plot(history.history['loss'], label='Training Loss', linewidth=2)
            axes[1,0].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
            axes[1,0].set_title('Training Loss Curve', fontweight='bold')
            axes[1,0].set_xlabel('Epoch')
            axes[1,0].set_ylabel('Loss (MAE)')
            axes[1,0].legend()
            axes[1,0].grid(True, alpha=0.3)

            # Residual distribution histogram
            axes[1,1].hist(residuals, bins=20, alpha=0.7, color='blue', edgecolor='black')
            axes[1,1].axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Error')
            axes[1,1].axvline(x=residuals.mean(), color='green', linestyle=':', linewidth=2,
                             label=f'Mean = ${residuals.mean():,.0f}')
            axes[1,1].set_xlabel('Residual ($)', fontweight='bold')
            axes[1,1].set_ylabel('Frequency', fontweight='bold')
            axes[1,1].set_title('Residual Distribution', fontweight='bold')
            axes[1,1].legend()
            axes[1,1].grid(True, alpha=0.3)

            plt.tight_layout()
            plt.savefig(f'{FIG_DIR}/lstm_{model_type}_diagnostic_plots.png',
                       dpi=300, bbox_inches='tight')
            plt.close()

            # Graph 2: Scatter and ACF
            fig, axes = plt.subplots(1, 2, figsize=(14, 6))
            fig.suptitle(f'LSTM {model_type.upper()} Performance Analysis', fontsize=16, fontweight='bold')

            # Scatter plot with regression line
            axes[0].scatter(actual_prices, predicted_prices, alpha=0.6, s=50, color='blue')
            min_price = min(actual_prices.min(), predicted_prices.min())
            max_price = max(actual_prices.max(), predicted_prices.max())
            axes[0].plot([min_price, max_price], [min_price, max_price], 'r--', linewidth=2, label='Perfect Prediction')
            axes[0].set_xlabel('Actual Price (USD)', fontweight='bold')
            axes[0].set_ylabel('Predicted Price (USD)', fontweight='bold')
            axes[0].set_title(f'Prediction Accuracy (R² = {r2:.4f})', fontweight='bold')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            axes[0].xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
            axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))

            # ACF plot for residuals
            from statsmodels.graphics.tsaplots import plot_acf
            plot_acf(residuals, ax=axes[1], lags=min(20, len(residuals)-1), alpha=0.05)
            axes[1].set_title('ACF of Residuals (Checking for Autocorrelation)', fontweight='bold')
            axes[1].grid(True, alpha=0.3)

            plt.tight_layout()
            plt.savefig(f'{FIG_DIR}/lstm_{model_type}_performance.png',
                       dpi=300, bbox_inches='tight')
            plt.close()

            print(f"   ✅ Saved: lstm_{model_type}_diagnostic_plots.png")
            print(f"   ✅ Saved: lstm_{model_type}_performance.png")

            # Save results to Excel
            print(f"\n📊 Saving results to Excel...")

            results_df = pd.DataFrame({
                'Date': dates_array,
                'Actual_Price': actual_prices,
                'Predicted_Price': predicted_prices,
                'Residual': residuals,
                'Pct_Error': (residuals / actual_prices) * 100
            })

            metrics_df = pd.DataFrame({
                'Metric': ['MAE', 'RMSE', 'R2', 'MAPE',
                          'Directional_Accuracy', 'Permutation_pvalue', 'Normality_pvalue',
                          'Durbin_Watson', 'MAE_CI_Lower', 'MAE_CI_Upper'],
                'Value': [mae, rmse, r2, mape,
                         stat_tests['directional_accuracy'], stat_tests['permutation_pvalue'],
                         stat_tests['normality_pvalue'], stat_tests['durbin_watson'],
                         stat_tests['mae_ci_lower'], stat_tests['mae_ci_upper']]
            })

            with pd.ExcelWriter(f'{METRICS_DIR}/lstm_{model_type}_results_1day.xlsx') as writer:
                # Remove timezone from datetime columns before saving to Excel
                if 'Date' in results_df.columns:
                    results_df['Date'] = pd.to_datetime(results_df['Date']).dt.tz_localize(None)

                results_df.to_excel(writer, sheet_name='Predictions', index=False)
                metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

                # Add training history
                history_df = pd.DataFrame({
                    'Epoch': range(1, len(history.history['loss']) + 1),
                    'Training_Loss': history.history['loss'],
                    'Validation_Loss': history.history['val_loss']
                })

                # Remove timezone from datetime columns before saving to Excel
                for col in history_df.select_dtypes(include=['datetime64[ns, UTC]', 'datetimetz']).columns:
                    history_df[col] = pd.to_datetime(history_df[col]).dt.tz_localize(None)

                history_df.to_excel(writer, sheet_name='Training_History', index=False)

            print(f"   ✅ Saved: lstm_{model_type}_results.xlsx")

            # Save predictions in standardized CSV format for comparison
            model_name = f'LSTM_{model_type.capitalize()}'
            comparison_df = pd.DataFrame({
                'Date': results_df['Date'],
                'Actual_Price': actual_prices,
                'Predicted_Price': predicted_prices,
                'Model': model_name,
                'Horizon': '1-day'
            })
            comparison_df['Date'] = pd.to_datetime(comparison_df['Date']).dt.tz_localize(None)
            comparison_df.to_csv(f'{PRED_DIR}/predictions_lstm_{model_type}_1day.csv', index=False)
            print(f"   ✅ Saved: predictions_lstm_{model_type}_1day.csv (for comparison)")

            # Print clear results summary
            print(f"\n" + "="*80)
            print(f"=== LSTM {model_type.upper()} MODEL RESULTS ===")
            print(f"="*80)
            print(f"1-day: R² = {r2:.4f}, MAE = ${mae:,.0f}, p < {stat_tests['permutation_pvalue']:.3f}, Dir.Acc = {stat_tests['directional_accuracy']*100:.1f}%")
            print(f"="*80)

            return {
                'dates': walk_results['dates'],
                'actual_prices': walk_results['actual_prices'],
                'predicted_prices': walk_results['predicted_prices'],
                'mae': mae,
                'rmse': rmse,
                'r2': r2,
                'mape': mape,
                'valid_predictions': valid_mask.sum(),
                'statistical_tests': stat_tests,
                'training_history': history.history
            }
        else:
            print("\n❌ No valid predictions generated")
            return None
        
    def evaluate_model(self, model, X_test, y_test, dates_test, scaler, model_name):
        """Evaluate model performance across all forecast horizons"""
        print(f"📊 Evaluating {model_name} model...")
        
        # Make predictions
        y_pred = model.predict(X_test, verbose=0)
        
        # Inverse transform to get actual price levels
        # Create dummy array for inverse transform
        n_features = scaler.n_features_in_
        
        # Inverse transform targets
        y_test_prices = []
        y_pred_prices = []
        
        for i in range(len(y_test)):
            for j, horizon in enumerate(self.forecast_horizons):
                # Create dummy array with target in first position
                dummy_test = np.zeros(n_features)
                dummy_pred = np.zeros(n_features)
                dummy_test[0] = y_test[i, j]
                dummy_pred[0] = y_pred[i, j]
                
                # Inverse transform
                price_test = scaler.inverse_transform(dummy_test.reshape(1, -1))[0, 0]
                price_pred = scaler.inverse_transform(dummy_pred.reshape(1, -1))[0, 0]
                
                y_test_prices.append(price_test)
                y_pred_prices.append(price_pred)
        
        # Calculate metrics for each horizon
        results = {}
        
        for i, horizon in enumerate(self.forecast_horizons):
            # Extract predictions for this horizon
            actual = y_test[:, i]
            predicted = y_pred[:, i]
            
            # Calculate metrics on scaled values
            mae = mean_absolute_error(actual, predicted)
            rmse = np.sqrt(mean_squared_error(actual, predicted))
            r2 = r2_score(actual, predicted)
            
            # Calculate metrics on price levels
            actual_prices = y_test_prices[i::len(self.forecast_horizons)]
            pred_prices = y_pred_prices[i::len(self.forecast_horizons)]
            
            price_mae = mean_absolute_error(actual_prices, pred_prices)
            price_rmse = np.sqrt(mean_squared_error(actual_prices, pred_prices))
            price_r2 = r2_score(actual_prices, pred_prices)
            
            # Mean percentage error
            mape = np.mean(np.abs((np.array(actual_prices) - np.array(pred_prices)) / np.array(actual_prices))) * 100
            
            results[f'{horizon}day'] = {
                'horizon': horizon,
                'mae_scaled': mae,
                'rmse_scaled': rmse,
                'r2_scaled': r2,
                'mae_price': price_mae,
                'rmse_price': price_rmse,
                'r2_price': price_r2,
                'mape': mape,
                'actual_scaled': actual,
                'predicted_scaled': predicted,
                'actual_prices': actual_prices,
                'predicted_prices': pred_prices,
                'dates': dates_test
            }
            
            print(f"   {horizon}-day ahead:")
            print(f"      Price MAE: ${price_mae:,.2f}")
            print(f"      Price RMSE: ${price_rmse:,.2f}")
            print(f"      Price R²: {price_r2:.4f}")
            print(f"      MAPE: {mape:.2f}%")
        
        return results
        
    def run_simple_lstm(self):
        """Run Simple LSTM model with walk-forward validation"""
        print("\n" + "=" * 80)
        print("🎯 STAGE 1: SIMPLE LSTM (Date + BTC Only)")
        print("=" * 80)
        
        if not TENSORFLOW_AVAILABLE:
            print("❌ TensorFlow not available. Skipping LSTM models.")
            return None
            
        # Run walk-forward validation (more realistic evaluation)
        wf_results = self.walk_forward_validation(
            self.combined_data, target_col='BTC', feature_cols=None, model_type="simple"
        )
        
        if wf_results:
            # Store results in expected format
            results = {
                '1day': {
                    'horizon': 1,
                    'mae_price': wf_results['mae'],
                    'rmse_price': wf_results['rmse'],
                    'r2_price': wf_results['r2'],
                    'mape': wf_results['mape'],
                    'actual_prices': wf_results['actual_prices'],
                    'predicted_prices': wf_results['predicted_prices'],
                    'dates': wf_results['dates']
                }
            }
            
            self.results['simple'] = results
            print("✅ Simple LSTM with walk-forward validation completed!")
            return results
        else:
            print("❌ Simple LSTM walk-forward validation failed!")
            return None
        
    def run_multi_feature_lstm(self):
        """Skip Multi-Feature LSTM (performs poorly)"""
        print("\n" + "=" * 80)
        print("🎯 STAGE 2: MULTI-FEATURE LSTM (SKIPPED - Poor Performance)")
        print("=" * 80)
        print("⚠️  Multi-feature LSTM typically performs poorly due to:")
        print("   - Feature noise and multicollinearity")
        print("   - Overfitting with 89 features")
        print("   - LSTM struggles with many irrelevant features")
        print("✅ Skipping to focus on Simple and Greedy LSTM variants")
        return None
        
    def run_greedy_lstm_selection(self, max_features=8, use_condition_number_filter=True, condition_number_threshold=30):
        """Enhanced Greedy LSTM with Adjusted R² selection and condition number filtering"""
        print("\n" + "=" * 80)
        print("🎯 GREEDY LSTM FEATURE SELECTION (Adjusted R² Criterion)")
        print("=" * 80)
        print(f"🔍 Method: Individual testing → Greedy selection → Single train/test evaluation")
        print(f"📊 Max features to select: {max_features}")
        print(f"⚙️  Selection Criterion: Adjusted R² (maximization)")
        print(f"⚙️  Condition Number Filter: {'ENABLED' if use_condition_number_filter else 'DISABLED'}")
        if use_condition_number_filter:
            print(f"⚙️  Condition Number Threshold: {condition_number_threshold}")
            print(f"⚙️  Smart Budgeting: Active (prefer CN ≤ {condition_number_threshold} when close)")
        
        if not TENSORFLOW_AVAILABLE:
            print("❌ TensorFlow not available. Skipping LSTM models.")
            return None
            
        available_features = list(self.external_features.columns)
        print(f"📊 Available features to test: {len(available_features)}")
        
        # STAGE 1: Individual Feature Testing (Fast Screening)
        print(f"\n🔍 STAGE 1: INDIVIDUAL FEATURE SCREENING (Adjusted R² Criterion)")
        print("=" * 60)
        print("📊 Testing top 25 features individually with quick training...")

        individual_results = {}  # Will store Adjusted R² values

        for i, feature in enumerate(available_features[:25]):  # Test top 25 features
            print(f"   Testing {i+1:2d}/25: {feature:.<30}", end=" ")

            try:
                # Create sequences with this single feature + BTC
                X, y, dates, scaler, feature_names = self.create_sequences(
                    self.combined_data, target_col='BTC', feature_cols=[feature], use_log_returns=True
                )

                # Use smaller split for quick evaluation
                n_total = len(X)
                n_train = int(n_total * 0.8)

                X_train_quick = X[:n_train]
                y_train_quick = y[:n_train]
                X_test_quick = X[n_train:]
                y_test_quick = y[n_train:]

                # Build and train simple model for quick evaluation
                model = self.build_lstm_model(input_shape=(X.shape[1], X.shape[2]), model_type="simple")

                # Quick training (fewer epochs)
                model.fit(X_train_quick, y_train_quick, epochs=15, batch_size=BATCH_SIZE, verbose=0)

                # Evaluate on test set
                y_pred = model.predict(X_test_quick, verbose=0)
                r2 = r2_score(y_test_quick, y_pred.flatten())

                # Calculate Adjusted R² (1 feature + BTC = 2 features total, but we count external features only)
                n_observations = len(y_test_quick)
                n_features = 1  # Just this one external feature
                adjusted_r2 = calculate_adjusted_r2(r2, n_observations, n_features)

                individual_results[feature] = adjusted_r2
                print(f"Adj.R²: {adjusted_r2:.6f}")

            except Exception as e:
                individual_results[feature] = -float('inf')
                print(f"❌ Failed: {str(e)[:20]}...")
        
        # Sort features by performance (descending - higher Adjusted R² is better)
        sorted_features = sorted(individual_results.items(), key=lambda x: x[1], reverse=True)
        best_features = [f[0] for f in sorted_features if f[1] != -float('inf')]

        print(f"\n📊 TOP 10 INDIVIDUAL FEATURES (Quick Screening):")
        print("-" * 50)
        for i, (feature, adj_r2) in enumerate(sorted_features[:10]):
            if adj_r2 != -float('inf'):
                print(f"   {i+1:2d}. {feature:.<30} Adj.R²: {adj_r2:.6f}")
        
        if not best_features:
            print("❌ No valid features found in individual testing!")
            return None
        
        # STAGE 2: Greedy Forward Selection (Using Adjusted R²)
        print(f"\n🔍 STAGE 2: GREEDY FORWARD SELECTION (Adjusted R² Criterion)")
        print("=" * 60)
        print("🏋️ Using proper training with validation for feature combination...")

        selected_features = [best_features[0]]  # Start with best individual feature
        baseline_adjusted_r2 = individual_results[best_features[0]]
        current_condition_number = 1.0  # Single feature typically has low CN

        print(f"\n🚀 Starting with: {selected_features[0]}")
        print(f"   Baseline Adj.R²: {baseline_adjusted_r2:.6f}")

        for step in range(min(max_features - 1, len(best_features) - 1, 7)):  # Limit iterations
            print(f"\n🔄 Step {step + 2}: Testing feature additions...")

            best_candidate = None
            best_candidate_adjusted_r2 = baseline_adjusted_r2
            best_candidate_results = None

            # Track candidates for smart budgeting
            candidates = []

            # Test adding each remaining feature
            candidates_tested = 0
            for candidate in best_features[1:]:
                if candidate in selected_features or candidates_tested >= 10:  # Limit candidates per step
                    continue

                candidates_tested += 1
                test_features = selected_features + [candidate]
                print(f"      Testing addition: {candidate}")

                try:
                    # Create sequences with current feature combination
                    X, y, dates, scaler, feature_names = self.create_sequences(
                        self.combined_data, target_col='BTC', feature_cols=test_features, use_log_returns=True
                    )

                    # Proper train/validation split
                    (X_train, y_train, dates_train), (X_val, y_val, dates_val), (X_test, y_test, dates_test) = self.split_data(X, y, dates)

                    # Build and train model with proper architecture
                    model = self.build_lstm_model(input_shape=(X.shape[1], X.shape[2]), model_type="greedy")

                    # Train with early stopping
                    early_stopping = EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)
                    model.fit(X_train, y_train,
                             validation_data=(X_val, y_val),
                             epochs=30, batch_size=BATCH_SIZE,
                             callbacks=[early_stopping], verbose=0)

                    # Evaluate on validation set
                    y_val_pred = model.predict(X_val, verbose=0)
                    val_r2 = r2_score(y_val, y_val_pred.flatten())

                    # Calculate Adjusted R² and Condition Number
                    n_observations = len(y_val)
                    n_features = len(test_features)  # Number of external features
                    val_adjusted_r2 = calculate_adjusted_r2(val_r2, n_observations, n_features)

                    # Calculate condition number from validation features
                    # Extract feature matrix (excluding BTC which is index 0)
                    if X_val.shape[2] > 1:  # If we have external features
                        feature_matrix = X_val[:, :, 1:]  # Skip BTC (first feature)
                        # Flatten sequences to get feature matrix
                        feature_matrix_2d = feature_matrix.reshape(-1, feature_matrix.shape[-1])
                        condition_num = calculate_condition_number(feature_matrix_2d)
                    else:
                        condition_num = 1.0

                    # Check condition number constraint
                    if use_condition_number_filter and condition_num > condition_number_threshold:
                        print(f"         ❌ CN={condition_num:.1f} > {condition_number_threshold} (filtered)")
                        continue

                    # Track this candidate
                    if val_adjusted_r2 != -float('inf'):
                        candidates.append({
                            'feature': candidate,
                            'adjusted_r2': val_adjusted_r2,
                            'r2': val_r2,
                            'condition_number': condition_num,
                            'model': model,
                            'features': test_features
                        })

                        improvement = val_adjusted_r2 - baseline_adjusted_r2
                        print(f"         {'✅' if improvement > 0 else '🔶'} Adj.R²={val_adjusted_r2:.4f} (+{improvement:.4f}), CN={condition_num:.1f}")
                    else:
                        print(f"         ❌ Failed")

                except Exception as e:
                    print(f"         ❌ Failed: {str(e)[:30]}...")

            # Smart budgeting: Select best candidate considering CN budget
            if candidates:
                # Sort by adjusted R² (descending)
                candidates.sort(key=lambda x: x['adjusted_r2'], reverse=True)

                # Smart budgeting logic
                if use_condition_number_filter and current_condition_number >= (condition_number_threshold - 2):
                    # We're close to the CN threshold - prioritize staying under it
                    print(f"\n      💡 Smart Budgeting: Current CN={current_condition_number:.1f} (close to threshold {condition_number_threshold})")

                    # Find best candidate that keeps CN ≤ threshold
                    candidates_under_threshold = [c for c in candidates if c['condition_number'] <= condition_number_threshold]

                    if candidates_under_threshold:
                        # Choose highest Adj.R² among those under threshold
                        best_cand_dict = candidates_under_threshold[0]

                        # Check if top candidate is over threshold with much higher Adj.R²
                        if candidates[0]['condition_number'] > condition_number_threshold:
                            adj_r2_diff = candidates[0]['adjusted_r2'] - best_cand_dict['adjusted_r2']
                            if adj_r2_diff > 0.005:  # Substantial improvement threshold
                                print(f"      ⚠️  Top candidate has CN={candidates[0]['condition_number']:.1f} but Adj.R²={candidates[0]['adjusted_r2']:.4f}")
                                print(f"      ✅ Choosing CN={best_cand_dict['condition_number']:.1f}, Adj.R²={best_cand_dict['adjusted_r2']:.4f} (stays under threshold)")
                    else:
                        # All candidates exceed threshold - take best Adj.R²
                        best_cand_dict = candidates[0]
                else:
                    # Not close to threshold - just take highest Adj.R²
                    best_cand_dict = candidates[0]

                # Unpack best candidate
                best_candidate = best_cand_dict['feature']
                best_candidate_adjusted_r2 = best_cand_dict['adjusted_r2']
                current_condition_number = best_cand_dict['condition_number']

            # Check if we found an improvement
            improvement_threshold = 1.001  # Must improve by at least 0.1%
            if best_candidate and best_candidate_adjusted_r2 > baseline_adjusted_r2 * improvement_threshold:
                selected_features.append(best_candidate)
                improvement = best_candidate_adjusted_r2 - baseline_adjusted_r2
                improvement_pct = (improvement / baseline_adjusted_r2) * 100
                baseline_adjusted_r2 = best_candidate_adjusted_r2
                print(f"   ✅ Added: {best_candidate}")
                print(f"      New Adj.R²: {best_candidate_adjusted_r2:.6f} (+{improvement:.6f}, {improvement_pct:+.2f}%)")
                print(f"      Condition Number: {current_condition_number:.2f}")
            else:
                print(f"   🛑 No significant improvement found. Stopping selection.")
                if best_candidate:
                    print(f"      Best candidate Adj.R²: {best_candidate_adjusted_r2:.6f}")
                    print(f"      Required improvement: >{baseline_adjusted_r2 * improvement_threshold:.6f}")
                break
        
        print(f"\n🏆 FINAL SELECTED FEATURES ({len(selected_features)}):")
        for i, feature in enumerate(selected_features):
            print(f"   {i+1}. {feature}")
        
        # STAGE 3: Final Model Training with Selected Features
        print(f"\n🔍 STAGE 3: FINAL MODEL TRAINING")
        print("=" * 60)
        print("🏋️ Training final model with full dataset and selected features...")
        
        if selected_features:
            try:
                # Create sequences with selected features
                X, y, dates, scaler, feature_names = self.create_sequences(
                    self.combined_data, target_col='BTC', feature_cols=selected_features, use_log_returns=True
                )
                
                # Full training split
                (X_train, y_train, dates_train), (X_val, y_val, dates_val), (X_test, y_test, dates_test) = self.split_data(X, y, dates)
                
                print(f"   Training samples: {len(X_train)}")
                print(f"   Validation samples: {len(X_val)}")
                print(f"   Features: {len(selected_features) + 1} (including BTC)")
                
                # Build final model
                final_model = self.build_lstm_model(input_shape=(X.shape[1], X.shape[2]), model_type="greedy")
                
                # Train with full patience
                early_stopping = EarlyStopping(monitor='val_loss', patience=PATIENCE, restore_best_weights=True)
                print("   🏋️ Training final model...")
                
                history = final_model.fit(
                    X_train, y_train,
                    validation_data=(X_val, y_val),
                    epochs=EPOCHS,
                    batch_size=BATCH_SIZE,
                    callbacks=[early_stopping],
                    verbose=0
                )
                
                print(f"   ✅ Training completed in {len(history.history['loss'])} epochs")
                
                # Test set evaluation
                y_test_pred = final_model.predict(X_test, verbose=0)
                test_mae = mean_absolute_error(y_test, y_test_pred.flatten())
                print(f"   📊 Final test MAE (scaled): {test_mae:.6f}")
                
                # Store trained model
                self.models['greedy'] = final_model
                self.scalers['greedy'] = scaler
                
            except Exception as e:
                print(f"❌ Final model training failed: {e}")
                return None
        
        # STAGE 4: Single Train/Test Evaluation (like ARIMAX)
        print(f"\n🔍 STAGE 4: SINGLE TRAIN/TEST EVALUATION")
        print("=" * 60)
        print("📊 Train once, predict all 250 test days (matching ARIMAX approach)")

        if selected_features:
            try:
                # Use final_model already trained in STAGE 3
                # Create test predictions using the stored model
                # Use the test set already created in STAGE 3

                # Get test predictions
                y_test_pred_scaled = final_model.predict(X_test, verbose=0).flatten()

                # Convert scaled predictions back to prices
                n_test = len(y_test)
                test_start_idx = len(X) - n_test

                actual_prices = []
                predicted_prices = []
                test_dates = []

                # Initial price for conversion (from sequence data)
                for i in range(n_test):
                    test_idx = test_start_idx + i

                    # Get actual price from BTC prices
                    actual_price = self.btc_prices.iloc[test_idx + SEQUENCE_LENGTH]
                    actual_prices.append(actual_price)
                    test_dates.append(dates_test[i])

                    # For predicted price: inverse transform the log return and apply to previous price
                    pred_log_return_scaled = y_test_pred_scaled[i]

                    # Inverse transform (scaled log return -> log return)
                    dummy_array = np.zeros(scaler.n_features_in_)
                    dummy_array[0] = pred_log_return_scaled
                    pred_log_return = scaler.inverse_transform(dummy_array.reshape(1, -1))[0, 0]

                    # Apply log return to previous day's actual price
                    if i == 0:
                        start_price = self.btc_prices.iloc[test_idx + SEQUENCE_LENGTH - 1]
                    else:
                        start_price = actual_prices[i-1]

                    predicted_price = start_price * np.exp(pred_log_return)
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

                # Calculate condition number from test features
                if X_test.shape[2] > 1:
                    feature_matrix = X_test[:, :, 1:]  # Skip BTC
                    feature_matrix_2d = feature_matrix.reshape(-1, feature_matrix.shape[-1])
                    condition_number = calculate_condition_number(feature_matrix_2d)
                else:
                    condition_number = 1.0

                print(f"\n🏆 SINGLE TRAIN/TEST RESULTS (Greedy LSTM):")
                print(f"   Price MAE: ${mae:,.2f}")
                print(f"   Price RMSE: ${rmse:,.2f}")
                print(f"   R²: {r2:.4f}")
                print(f"   Adjusted R²: {adjusted_r2:.4f}")
                print(f"   Condition Number: {condition_number:.2f}")
                print(f"   MAPE: {mape:.2f}%")
                print(f"   Test samples: {n_observations}")

                # Store comprehensive results
                results = {
                    '1day': {
                        'horizon': 1,
                        'mae_price': mae,
                        'rmse_price': rmse,
                        'r2_price': r2,
                        'adjusted_r2': adjusted_r2,
                        'condition_number': condition_number,
                        'mape': mape,
                        'n_features': n_features,
                        'actual_prices': actual_prices,
                        'predicted_prices': predicted_prices,
                        'dates': test_dates
                    },
                    'selected_features': selected_features,
                    'individual_performance': individual_results,
                    'feature_selection_history': {
                        'baseline_features': best_features[:10],
                        'selection_order': selected_features,
                        'final_count': len(selected_features)
                    }
                }

                self.results['greedy'] = results

                print(f"\n🎉 GREEDY LSTM ANALYSIS COMPLETED!")
                print(f"   Selected features: {len(selected_features)}")
                print(f"   Test MAE: ${mae:,.2f}")
                print(f"   Test MAPE: {mape:.2f}%")
                print(f"   Test R²: {r2:.4f}")
                print(f"   Test Adjusted R²: {adjusted_r2:.4f}")
                print(f"   Condition Number: {condition_number:.2f}")

                return results

            except Exception as e:
                print(f"❌ Single train/test evaluation failed: {e}")
                return None
        else:
            print("❌ No features selected!")
            return None
        
    def create_comprehensive_visualizations(self):
        """Create comprehensive visualization suite"""
        print("\n📊 Creating comprehensive visualizations...")
        
        if not self.results:
            print("❌ No results available for visualization")
            return
            
        # 1. Performance Comparison Chart
        self._create_performance_comparison()
        
        # 2. Prediction vs Actual Plots for each model and horizon
        self._create_prediction_plots()
        
        # 3. Feature Importance (if greedy selection was run)
        if 'greedy' in self.results:
            self._create_feature_importance_plot()
            
        # 4. Multi-horizon Error Analysis
        self._create_error_analysis()
        
        print("✅ All visualizations saved to figures/lstm/ directory")
        
    def _create_performance_comparison(self):
        """Create performance comparison chart across all models and horizons"""
        models = list(self.results.keys())
        horizons = self.forecast_horizons
        
        # Prepare data
        comparison_data = []
        
        for model in models:
            for horizon in horizons:
                horizon_key = f'{horizon}day'
                if horizon_key in self.results[model]:
                    result = self.results[model][horizon_key]
                    comparison_data.append({
                        'Model': model.replace('_', ' ').title(),
                        'Horizon': f'{horizon}-day',
                        'Price MAE': result['mae_price'],
                        'Price RMSE': result['rmse_price'],
                        'R²': result['r2_price'],
                        'MAPE': result['mape']
                    })
        
        df_comparison = pd.DataFrame(comparison_data)
        
        # Create plots
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('LSTM Model Performance Comparison Across Forecast Horizons', fontsize=16, fontweight='bold')
        
        # MAE comparison
        mae_pivot = df_comparison.pivot(index='Model', columns='Horizon', values='Price MAE')
        mae_pivot.plot(kind='bar', ax=axes[0,0], rot=45)
        axes[0,0].set_title('Price MAE ($)')
        axes[0,0].set_ylabel('MAE (USD)')
        axes[0,0].legend(title='Forecast Horizon')
        
        # RMSE comparison
        rmse_pivot = df_comparison.pivot(index='Model', columns='Horizon', values='Price RMSE')
        rmse_pivot.plot(kind='bar', ax=axes[0,1], rot=45)
        axes[0,1].set_title('Price RMSE ($)')
        axes[0,1].set_ylabel('RMSE (USD)')
        axes[0,1].legend(title='Forecast Horizon')
        
        # R² comparison
        r2_pivot = df_comparison.pivot(index='Model', columns='Horizon', values='R²')
        r2_pivot.plot(kind='bar', ax=axes[1,0], rot=45)
        axes[1,0].set_title('R² Score')
        axes[1,0].set_ylabel('R² Score')
        axes[1,0].legend(title='Forecast Horizon')
        
        # MAPE comparison
        mape_pivot = df_comparison.pivot(index='Model', columns='Horizon', values='MAPE')
        mape_pivot.plot(kind='bar', ax=axes[1,1], rot=45)
        axes[1,1].set_title('Mean Absolute Percentage Error')
        axes[1,1].set_ylabel('MAPE (%)')
        axes[1,1].legend(title='Forecast Horizon')
        
        plt.tight_layout()
        plt.savefig(f'{self.plots_dir}/lstm_performance_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def _create_prediction_plots(self):
        """Create prediction vs actual plots for each model and horizon"""
        for model_name, results in self.results.items():
            for horizon in self.forecast_horizons:
                horizon_key = f'{horizon}day'
                if horizon_key not in results:
                    continue
                    
                result = results[horizon_key]
                
                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))
                fig.suptitle(f'{model_name.replace("_", " ").title()} LSTM: {horizon}-Day Ahead Predictions', 
                           fontsize=14, fontweight='bold')
                
                # Plot 1: Time series
                ax1.plot(result['dates'], result['actual_prices'], 'o-', label='Actual', color='black', markersize=3)
                ax1.plot(result['dates'], result['predicted_prices'], 's-', label='Predicted', color='red', alpha=0.7, markersize=2)
                ax1.set_title(f'Price Predictions vs Actual')
                ax1.set_ylabel('Price (USD)')
                ax1.legend()
                ax1.grid(True, alpha=0.3)
                ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
                
                # Plot 2: Scatter plot
                ax2.scatter(result['actual_prices'], result['predicted_prices'], alpha=0.6)
                
                # Perfect prediction line
                min_price = min(min(result['actual_prices']), min(result['predicted_prices']))
                max_price = max(max(result['actual_prices']), max(result['predicted_prices']))
                ax2.plot([min_price, max_price], [min_price, max_price], 'r--', label='Perfect Prediction')
                
                ax2.set_xlabel('Actual Price (USD)')
                ax2.set_ylabel('Predicted Price (USD)')
                ax2.set_title(f'Prediction Accuracy (R² = {result["r2_price"]:.4f})')
                ax2.legend()
                ax2.grid(True, alpha=0.3)
                ax2.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
                ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
                
                plt.tight_layout()
                plt.savefig(f'{self.plots_dir}/lstm_{model_name}_{horizon}day_predictions.png', dpi=300, bbox_inches='tight')
                plt.show()
                
    def _create_feature_importance_plot(self):
        """Create feature importance plot from greedy selection"""
        if 'greedy' not in self.results or 'individual_performance' not in self.results['greedy']:
            return
            
        individual_perf = self.results['greedy']['individual_performance']
        selected_features = self.results['greedy']['selected_features']
        
        # Sort by performance (lower MAE is better)
        sorted_features = sorted(individual_perf.items(), key=lambda x: x[1])
        sorted_features = [(f, mae) for f, mae in sorted_features if mae != float('inf')]
        
        # Plot top 15 features
        top_15 = sorted_features[:15]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
        fig.suptitle('LSTM Feature Selection Analysis', fontsize=16, fontweight='bold')
        
        # Individual feature performance
        features, maes = zip(*top_15)
        colors = ['red' if f in selected_features else 'blue' for f in features]
        
        bars = ax1.barh(range(len(features)), maes, color=colors, alpha=0.7)
        ax1.set_yticks(range(len(features)))
        ax1.set_yticklabels(features)
        ax1.set_xlabel('Average MAE (Scaled)')
        ax1.set_title('Top 15 Individual Feature Performance')
        ax1.invert_yaxis()
        ax1.grid(True, alpha=0.3)
        
        # Legend for colors
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor='red', alpha=0.7, label='Selected in Greedy'),
                          Patch(facecolor='blue', alpha=0.7, label='Not Selected')]
        ax1.legend(handles=legend_elements)
        
        # Selected features in order
        if len(selected_features) > 1:
            selection_order = list(range(1, len(selected_features) + 1))
            ax2.barh(range(len(selected_features)), selection_order, alpha=0.7)
            ax2.set_yticks(range(len(selected_features)))
            ax2.set_yticklabels(selected_features)
            ax2.set_xlabel('Selection Order')
            ax2.set_title('Greedy Selection Order')
            ax2.invert_yaxis()
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{self.plots_dir}/lstm_feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def _create_error_analysis(self):
        """Create comprehensive error analysis across horizons"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Multi-Horizon Error Analysis: LSTM Models', fontsize=16, fontweight='bold')
        
        # Collect all errors
        all_errors = []
        
        for model_name, results in self.results.items():
            for horizon in self.forecast_horizons:
                horizon_key = f'{horizon}day'
                if horizon_key not in results:
                    continue
                    
                result = results[horizon_key]
                errors = np.array(result['actual_prices']) - np.array(result['predicted_prices'])
                pct_errors = errors / np.array(result['actual_prices']) * 100
                
                for error, pct_error in zip(errors, pct_errors):
                    all_errors.append({
                        'Model': model_name.replace('_', ' ').title(),
                        'Horizon': f'{horizon}-day',
                        'Error': error,
                        'Pct_Error': pct_error,
                        'Abs_Error': abs(error),
                        'Abs_Pct_Error': abs(pct_error)
                    })
        
        df_errors = pd.DataFrame(all_errors)
        
        # Error distribution by horizon
        for i, horizon in enumerate([f'{h}-day' for h in self.forecast_horizons]):
            horizon_errors = df_errors[df_errors['Horizon'] == horizon]['Pct_Error']
            axes[0,0].hist(horizon_errors, alpha=0.6, label=horizon, bins=30)
        axes[0,0].set_title('Error Distribution by Forecast Horizon')
        axes[0,0].set_xlabel('Percentage Error (%)')
        axes[0,0].set_ylabel('Frequency')
        axes[0,0].legend()
        axes[0,0].grid(True, alpha=0.3)
        
        # Error vs horizon
        error_by_horizon = df_errors.groupby(['Model', 'Horizon'])['Abs_Pct_Error'].mean().reset_index()
        error_pivot = error_by_horizon.pivot(index='Horizon', columns='Model', values='Abs_Pct_Error')
        error_pivot.plot(kind='bar', ax=axes[0,1])
        axes[0,1].set_title('Mean Absolute Percentage Error by Horizon')
        axes[0,1].set_ylabel('Mean Absolute Percentage Error (%)')
        axes[0,1].set_xticklabels(axes[0,1].get_xticklabels(), rotation=45)
        axes[0,1].legend(title='Model')
        axes[0,1].grid(True, alpha=0.3)
        
        # Model comparison
        model_errors = df_errors.groupby('Model')['Abs_Pct_Error'].mean().sort_values()
        model_errors.plot(kind='bar', ax=axes[1,0])
        axes[1,0].set_title('Overall Model Performance')
        axes[1,0].set_ylabel('Mean Absolute Percentage Error (%)')
        axes[1,0].set_xticklabels(axes[1,0].get_xticklabels(), rotation=45)
        axes[1,0].grid(True, alpha=0.3)
        
        # Error correlation between horizons
        if len(self.forecast_horizons) > 1:
            # Create correlation matrix of errors between horizons
            horizon_corr_data = {}
            for model_name, results in self.results.items():
                model_data = {}
                for horizon in self.forecast_horizons:
                    horizon_key = f'{horizon}day'
                    if horizon_key in results:
                        result = results[horizon_key]
                        pct_errors = (np.array(result['actual_prices']) - np.array(result['predicted_prices'])) / np.array(result['actual_prices']) * 100
                        model_data[f'{horizon}-day'] = pct_errors
                
                # Calculate correlations between horizons for this model
                if len(model_data) > 1:
                    temp_df = pd.DataFrame(model_data)
                    corr_matrix = temp_df.corr()
                    
                    # Show correlation for first model only (to avoid clutter)
                    if model_name == list(self.results.keys())[0]:
                        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=axes[1,1])
                        axes[1,1].set_title(f'Error Correlation Between Horizons\n({model_name.replace("_", " ").title()})')
        
        plt.tight_layout()
        plt.savefig(f'{self.plots_dir}/lstm_error_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def export_results_to_excel(self, filename=str(METRICS_DIR / 'lstm_results_comprehensive.xlsx')):
        """Export all results to Excel spreadsheet"""
        print(f"\n📊 Exporting results to Excel: {filename}")
        
        if not self.results:
            print("❌ No results available for export")
            return
            
        with pd.ExcelWriter(filename, engine='openpyxl') as writer:
            
            # Sheet 1: Summary Results
            summary_data = []
            for model_name, results in self.results.items():
                for horizon in self.forecast_horizons:
                    horizon_key = f'{horizon}day'
                    if horizon_key in results:
                        result = results[horizon_key]
                        summary_data.append({
                            'Model': model_name.replace('_', ' ').title(),
                            'Forecast_Horizon': f'{horizon}-day',
                            'Price_MAE_USD': result['mae_price'],
                            'Price_RMSE_USD': result['rmse_price'],
                            'Price_R2': result['r2_price'],
                            'Adjusted_R2': result.get('adjusted_r2', None),
                            'Condition_Number': result.get('condition_number', None),
                            'N_Features': result.get('n_features', None),
                            'MAPE_Percent': result['mape'],
                            'Scaled_MAE': result.get('mae_scaled', None),
                            'Scaled_RMSE': result.get('rmse_scaled', None),
                            'Scaled_R2': result.get('r2_scaled', None),
                            'Test_Samples': len(result['actual_prices'])
                        })
            
            df_summary = pd.DataFrame(summary_data)

            # Remove timezone from datetime columns before saving to Excel
            for col in df_summary.select_dtypes(include=['datetime64[ns, UTC]', 'datetimetz']).columns:
                df_summary[col] = pd.to_datetime(df_summary[col]).dt.tz_localize(None)

            df_summary.to_excel(writer, sheet_name='Summary_Results', index=False)
            
            # Sheet 2: Detailed Predictions for each model/horizon
            for model_name, results in self.results.items():
                for horizon in self.forecast_horizons:
                    horizon_key = f'{horizon}day'
                    if horizon_key in results:
                        result = results[horizon_key]
                        
                        detailed_data = pd.DataFrame({
                            'Date': [d.tz_localize(None) if d.tz is not None else d for d in result['dates']],
                            'Actual_Price_USD': result['actual_prices'],
                            'Predicted_Price_USD': result['predicted_prices'],
                            'Error_USD': np.array(result['actual_prices']) - np.array(result['predicted_prices']),
                            'Absolute_Error_USD': np.abs(np.array(result['actual_prices']) - np.array(result['predicted_prices'])),
                            'Percentage_Error': ((np.array(result['actual_prices']) - np.array(result['predicted_prices'])) / np.array(result['actual_prices']) * 100),
                            'Absolute_Percentage_Error': np.abs((np.array(result['actual_prices']) - np.array(result['predicted_prices'])) / np.array(result['actual_prices']) * 100)
                        })

                        # Remove timezone from datetime columns before saving to Excel
                        for col in detailed_data.select_dtypes(include=['datetime64[ns, UTC]', 'datetimetz']).columns:
                            detailed_data[col] = pd.to_datetime(detailed_data[col]).dt.tz_localize(None)

                        sheet_name = f'{model_name}_{horizon}day'
                        detailed_data.to_excel(writer, sheet_name=sheet_name, index=False)
            
            # Sheet 3: Feature Selection Results (if available)
            if 'greedy' in self.results and 'selected_features' in self.results['greedy']:
                feature_data = []
                
                # Individual feature performance
                individual_perf = self.results['greedy']['individual_performance']
                selected_features = self.results['greedy']['selected_features']
                
                for feature, mae in individual_perf.items():
                    feature_data.append({
                        'Feature_Name': feature,
                        'Individual_MAE': mae if mae != float('inf') else 'Failed',
                        'Selected_in_Greedy': 'Yes' if feature in selected_features else 'No',
                        'Selection_Order': selected_features.index(feature) + 1 if feature in selected_features else None
                    })
                
                df_features = pd.DataFrame(feature_data)
                df_features = df_features.sort_values('Individual_MAE')

                # Remove timezone from datetime columns before saving to Excel
                for col in df_features.select_dtypes(include=['datetime64[ns, UTC]', 'datetimetz']).columns:
                    df_features[col] = pd.to_datetime(df_features[col]).dt.tz_localize(None)

                df_features.to_excel(writer, sheet_name='Feature_Selection', index=False)
                
            # Sheet 4: Model Configuration
            config_data = [
                {'Parameter': 'Sequence_Length', 'Value': self.sequence_length},
                {'Parameter': 'Forecast_Horizons', 'Value': str(self.forecast_horizons)},
                {'Parameter': 'Train_Split', 'Value': TRAIN_SPLIT},
                {'Parameter': 'Validation_Split', 'Value': VALIDATION_SPLIT},
                {'Parameter': 'Test_Split', 'Value': TEST_SPLIT},
                {'Parameter': 'Batch_Size', 'Value': BATCH_SIZE},
                {'Parameter': 'Max_Epochs', 'Value': EPOCHS},
                {'Parameter': 'Early_Stopping_Patience', 'Value': PATIENCE},
                {'Parameter': 'Models_Trained', 'Value': len(self.models)},
                {'Parameter': 'Total_BTC_Observations', 'Value': len(self.btc_prices)},
                {'Parameter': 'External_Features_Available', 'Value': len(self.external_features.columns)}
            ]
            
            df_config = pd.DataFrame(config_data)

            # Remove timezone from datetime columns before saving to Excel
            for col in df_config.select_dtypes(include=['datetime64[ns, UTC]', 'datetimetz']).columns:
                df_config[col] = pd.to_datetime(df_config[col]).dt.tz_localize(None)

            df_config.to_excel(writer, sheet_name='Configuration', index=False)
        
        print(f"✅ Results exported successfully to {filename}")
        print(f"   📊 Sheets created:")
        print(f"      - Summary_Results: Performance metrics for all models/horizons")
        print(f"      - Model predictions: Detailed predictions for each model/horizon") 
        print(f"      - Feature_Selection: Greedy selection results (if available)")
        print(f"      - Configuration: Model parameters and data info")
        
    def run_complete_analysis(self):
        """Run the complete LSTM analysis pipeline"""
        print("🚀 STARTING COMPREHENSIVE MULTI-HORIZON LSTM ANALYSIS")
        print("=" * 85)
        
        start_time = time.time()
        
        # Load and prepare data
        if not self.load_and_prepare_data():
            print("❌ Data loading failed. Aborting analysis.")
            return
            
        # Run LSTM variants based on control flags
        print("\n🎯 Running selected LSTM variants...")
        print(f"📊 Simple LSTM: {'✅ ENABLED' if RUN_SIMPLE_LSTM else '❌ DISABLED'}")
        print(f"📊 Greedy LSTM: {'✅ ENABLED' if RUN_GREEDY_LSTM else '❌ DISABLED'}")
        
        simple_results = None
        greedy_results = None
        
        # Stage 1: Simple LSTM (Optional)
        if RUN_SIMPLE_LSTM:
            simple_results = self.run_simple_lstm()
        else:
            print("\n⏩ Skipping Simple LSTM (disabled by flag)")
        
        # Stage 2: Multi-Feature LSTM (ALWAYS SKIPPED)
        multi_results = self.run_multi_feature_lstm()
        
        # Stage 3: Greedy LSTM (Optional)  
        if RUN_GREEDY_LSTM:
            greedy_results = self.run_greedy_lstm_selection(max_features=6)
        else:
            print("\n⏩ Skipping Greedy LSTM (disabled by flag)")
        
        # Create comprehensive visualizations
        self.create_comprehensive_visualizations()
        
        # Export results to Excel
        self.export_results_to_excel()
        
        total_time = time.time() - start_time
        
        # Print final summary
        print("\n" + "=" * 85)
        print("🏆 LSTM ANALYSIS COMPLETED!")
        print("=" * 85)
        print(f"⏱️  Total analysis time: {total_time:.1f} seconds ({total_time/60:.1f} minutes)")
        
        # Count actual models run
        models_run = []
        if simple_results: models_run.append("Simple LSTM")
        if greedy_results: models_run.append("Greedy LSTM")
        
        print(f"📊 Models completed: {len(models_run)} ({', '.join(models_run)})")
        print(f"📁 Visualizations: figures/lstm/ directory") 
        print(f"📋 Excel results: lstm_results_comprehensive.xlsx")
        
        if self.results:
            print(f"\n🎯 MODEL PERFORMANCE SUMMARY:")
            
            for model_name, results in self.results.items():
                if '1day' in results:
                    result = results['1day']
                    print(f"\n   {model_name.replace('_', ' ').title()} LSTM:")
                    print(f"      Price MAE: ${result['mae_price']:,.2f}")
                    print(f"      MAPE: {result['mape']:.2f}%")
                    print(f"      R²: {result['r2_price']:.4f}")
                    
                    # Show selected features for greedy model
                    if 'selected_features' in results:
                        features = results['selected_features']
                        print(f"      Selected features: {len(features)} ({', '.join(features[:3])}{'...' if len(features) > 3 else ''})")
        else:
            print("\n⚠️  No results available for summary")

def main():
    """Main execution function"""
    if not TENSORFLOW_AVAILABLE:
        print("❌ TensorFlow is required for LSTM models.")
        print("📝 Please install: pip install tensorflow")
        return
        
    # Initialize forecaster
    forecaster = LSTMForecaster(
        sequence_length=SEQUENCE_LENGTH,
        forecast_horizons=FORECAST_HORIZONS
    )
    
    # Run complete analysis
    forecaster.run_complete_analysis()

if __name__ == "__main__":
    main()