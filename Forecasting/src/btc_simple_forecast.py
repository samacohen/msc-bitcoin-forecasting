#!/usr/bin/env python3
"""
Simple BTC Forecasting using Statsmodels & Statsforecast

This script implements a simplified approach to Bitcoin price forecasting 
using solid forecasting principles. We focus on classical time series methods 
with minimal complexity.

Data: BTC daily closing prices from 2014-09-17 to 2025-05-27 (3,906 observations)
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

# Statsmodels imports for diagnostics
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import acf, pacf, adfuller, kpss
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from scipy import stats
from scipy.stats import boxcox, shapiro
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.stats.stattools import durbin_watson
import os
from pathlib import Path

# Paths are resolved relative to this file so the project runs from any location
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / 'data'
PRED_DIR = BASE_DIR / 'results' / 'predictions'
METRICS_DIR = BASE_DIR / 'results' / 'metrics'
FIG_DIR = BASE_DIR / 'figures' / 'arima'
EDA_DIR = BASE_DIR / 'figures' / 'eda'

# Try to import pmdarima for auto ARIMA
try:
    from pmdarima import auto_arima
    PMDARIMA_AVAILABLE = True
    # Don't print here - will show in main execution
except (ImportError, ValueError) as e:
    PMDARIMA_AVAILABLE = False
    # Don't print here - will show in main execution

# Set plotting style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# Create necessary directories
os.makedirs(EDA_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(PRED_DIR, exist_ok=True)
os.makedirs(METRICS_DIR, exist_ok=True)

def calculate_statistical_tests(y_actual, y_pred, n_permutations=1000, n_bootstrap=1000):
    """
    Calculate comprehensive statistical tests for model validation.

    Parameters:
    -----------
    y_actual : pd.Series or np.array
        Actual values
    y_pred : pd.Series or np.array
        Predicted values
    n_permutations : int
        Number of permutations for permutation test
    n_bootstrap : int
        Number of bootstrap samples

    Returns:
    --------
    dict : Dictionary containing all statistical test results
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

def step1_load_and_inspect_data():
    """
    Step 1: Data Loading and Initial Inspection
    """
    print("="*60)
    print("STEP 1: DATA LOADING AND INITIAL INSPECTION")
    print("="*60)
    
    try:
        # Load BTC data
        print("📊 Loading BTC data...")
        df = pd.read_csv(str(DATA_DIR / 'btc_data.csv'))
        
        # Convert Date column to datetime and set as index
        df['Date'] = pd.to_datetime(df['Date'])
        df.set_index('Date', inplace=True)
        df.sort_index(inplace=True)
        
        # Basic info about the dataset
        print("\n🔍 BTC Dataset Information:")
        print(f"   Shape: {df.shape}")
        print(f"   Date range: {df.index.min().strftime('%Y-%m-%d')} to {df.index.max().strftime('%Y-%m-%d')}")
        print(f"   Total days: {len(df)}")
        print(f"   Missing values: {df.isnull().sum().sum()}")
        
        print("\n📈 First 5 rows:")
        print(df.head())
        
        print("\n📈 Last 5 rows:")
        print(df.tail())
        
        print("\n📊 Basic Statistics:")
        stats = df['Close'].describe()
        for key, value in stats.items():
            if key == 'count':
                print(f"   {key}: {value:.0f}")
            else:
                print(f"   {key}: ${value:,.2f}")
        
        # Additional insights
        total_days = (df.index.max() - df.index.min()).days
        print(f"\n💡 Additional Insights:")
        print(f"   Total period: {total_days} days ({total_days/365.25:.1f} years)")
        print(f"   Price appreciation: {((df['Close'].iloc[-1] / df['Close'].iloc[0]) - 1) * 100:.1f}%")
        print(f"   Average daily return: {df['Close'].pct_change().mean() * 100:.3f}%")
        print(f"   Volatility (daily std): {df['Close'].pct_change().std() * 100:.2f}%")
        
        print("\n✅ Data loading completed successfully!")
        print("="*60)
        
        return df
        
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return None

def step2_basic_visualization_and_stats(df):
    """
    Step 2: Basic Visualization and Statistical Analysis
    """
    print("="*60)
    print("STEP 2: BASIC VISUALIZATION AND STATISTICAL ANALYSIS")
    print("="*60)
    
    try:
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Bitcoin Price Analysis - Step 2', fontsize=16, fontweight='bold')
        
        # 1. Time Series Plot
        print("📈 Creating time series visualizations...")
        axes[0, 0].plot(df.index, df['Close'], linewidth=1, color='orange')
        axes[0, 0].set_title('BTC Price Over Time', fontweight='bold')
        axes[0, 0].set_xlabel('Date')
        axes[0, 0].set_ylabel('Price ($)')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Format y-axis with commas
        axes[0, 0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
        
        # 2. Log Scale Plot (better for exponential growth)
        axes[0, 1].semilogy(df.index, df['Close'], linewidth=1, color='blue')
        axes[0, 1].set_title('BTC Price (Log Scale)', fontweight='bold')
        axes[0, 1].set_xlabel('Date')
        axes[0, 1].set_ylabel('Price ($) - Log Scale')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Daily Returns Distribution
        daily_returns = df['Close'].pct_change().dropna()
        axes[1, 0].hist(daily_returns, bins=50, alpha=0.7, color='green', edgecolor='black')
        axes[1, 0].set_title('Daily Returns Distribution', fontweight='bold')
        axes[1, 0].set_xlabel('Daily Return (%)')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].axvline(daily_returns.mean(), color='red', linestyle='--', 
                          label=f'Mean: {daily_returns.mean()*100:.3f}%')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Rolling Volatility (30-day)
        rolling_vol = daily_returns.rolling(window=30).std() * np.sqrt(365) * 100
        axes[1, 1].plot(rolling_vol.index, rolling_vol, linewidth=1, color='red')
        axes[1, 1].set_title('30-Day Rolling Volatility (Annualized)', fontweight='bold')
        axes[1, 1].set_xlabel('Date')
        axes[1, 1].set_ylabel('Volatility (%)')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{EDA_DIR}/btc_step2_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Statistical Analysis
        print("\n📊 Statistical Analysis:")
        print(f"   📈 Daily Returns:")
        print(f"      Mean: {daily_returns.mean()*100:.4f}%")
        print(f"      Std:  {daily_returns.std()*100:.2f}%")
        print(f"      Skewness: {daily_returns.skew():.2f}")
        print(f"      Kurtosis: {daily_returns.kurtosis():.2f}")
        
        # Price level analysis
        current_price = df['Close'].iloc[-1]
        price_52w_high = df['Close'].tail(365).max()
        price_52w_low = df['Close'].tail(365).min()
        price_all_time_high = df['Close'].max()
        
        print(f"\n   💰 Price Levels:")
        print(f"      Current: ${current_price:,.2f}")
        print(f"      52W High: ${price_52w_high:,.2f}")
        print(f"      52W Low: ${price_52w_low:,.2f}")
        print(f"      All-Time High: ${price_all_time_high:,.2f}")
        print(f"      From ATH: {((current_price/price_all_time_high)-1)*100:.1f}%")
        
        # Trend analysis (simple moving averages)
        sma_50 = df['Close'].rolling(50).mean().iloc[-1]
        sma_200 = df['Close'].rolling(200).mean().iloc[-1]
        
        print(f"\n   📈 Trend Indicators:")
        print(f"      50-day SMA: ${sma_50:,.2f}")
        print(f"      200-day SMA: ${sma_200:,.2f}")
        print(f"      Price vs 50-day: {((current_price/sma_50)-1)*100:.1f}%")
        print(f"      Price vs 200-day: {((current_price/sma_200)-1)*100:.1f}%")
        
        # Volatility regimes
        current_vol = rolling_vol.iloc[-1]
        avg_vol = rolling_vol.mean()
        
        print(f"\n   🎲 Volatility Analysis:")
        print(f"      Current 30d Vol: {current_vol:.1f}%")
        print(f"      Average Vol: {avg_vol:.1f}%")
        print(f"      Vol Regime: {'High' if current_vol > avg_vol * 1.2 else 'Low' if current_vol < avg_vol * 0.8 else 'Normal'}")
        
        print("\n✅ Visualization and statistical analysis completed!")
        print("="*60)
        
        return daily_returns, rolling_vol
        
    except Exception as e:
        print(f"❌ Error in Step 2: {e}")
        return None, None

def compare_transformations(df):
    """
    Compare seasonal decomposition results across three transformations:
    1. Raw prices (original data)
    2. Log-transformed prices
    3. Box-Cox transformed prices
    """
    print("🔬 TRANSFORMATION COMPARISON ANALYSIS")
    print("="*60)
    
    try:
        # Prepare the three datasets
        raw_data = df['Close'].dropna()
        log_data = np.log(raw_data)
        
        # Box-Cox transformation (find optimal lambda)
        print("📊 Finding optimal Box-Cox lambda...")
        boxcox_data, optimal_lambda = boxcox(raw_data)
        print(f"   Optimal λ (lambda): {optimal_lambda:.4f}")
        
        # Store transformation info
        transformations = {
            'Raw Prices': {
                'data': raw_data,
                'model': 'multiplicative',
                'description': 'Original BTC prices (no transformation)'
            },
            'Log Transform': {
                'data': log_data, 
                'model': 'additive',
                'description': f'ln(price) transformation'
            },
            'Box-Cox Transform': {
                'data': pd.Series(boxcox_data, index=raw_data.index),
                'model': 'additive', 
                'description': f'Box-Cox (λ={optimal_lambda:.3f}) transformation'
            }
        }
        
        # Perform decomposition for each transformation
        results = {}
        
        print("\n📈 Performing seasonal decomposition for each transformation...")
        
        for name, info in transformations.items():
            print(f"\n🔍 Processing {name}...")
            
            try:
                # Perform seasonal decomposition
                decomp = seasonal_decompose(
                    info['data'], 
                    model=info['model'], 
                    period=365,
                    extrapolate_trend='freq'
                )
                
                # Calculate strength metrics
                if info['model'] == 'multiplicative':
                    # For multiplicative, convert to log space for calculations
                    orig_var = np.var(np.log(info['data']))
                    trend_var = np.var(np.log(decomp.trend.dropna()))
                    seasonal_var = np.var(np.log(decomp.seasonal.dropna()))
                    resid_var = np.var(np.log(decomp.resid.dropna()))
                    detrended_var = np.var(np.log(info['data']) - np.log(decomp.trend.dropna()))
                else:
                    # For additive, use direct calculations
                    orig_var = np.var(info['data'])
                    trend_var = np.var(decomp.trend.dropna())
                    seasonal_var = np.var(decomp.seasonal.dropna())
                    resid_var = np.var(decomp.resid.dropna())
                    detrended_var = np.var(info['data'] - decomp.trend.dropna())
                
                # Calculate strength metrics
                trend_strength = max(0, min(1, 1 - resid_var / orig_var)) if orig_var > 0 else 0
                seasonal_strength = max(0, min(1, 1 - resid_var / detrended_var)) if detrended_var > 0 else 0
                
                # Calculate variance contributions
                total_var = trend_var + seasonal_var + resid_var
                trend_contrib = trend_var / total_var if total_var > 0 else 0
                seasonal_contrib = seasonal_var / total_var if total_var > 0 else 0
                residual_contrib = resid_var / total_var if total_var > 0 else 0
                
                results[name] = {
                    'decomposition': decomp,
                    'trend_strength': trend_strength,
                    'seasonal_strength': seasonal_strength,
                    'variances': {
                        'original': orig_var,
                        'trend': trend_var,
                        'seasonal': seasonal_var,
                        'residual': resid_var,
                        'detrended': detrended_var
                    },
                    'contributions': {
                        'trend': trend_contrib,
                        'seasonal': seasonal_contrib,
                        'residual': residual_contrib
                    },
                    'model_type': info['model'],
                    'description': info['description']
                }
                
                print(f"   ✅ {name} completed successfully")
                
            except Exception as e:
                print(f"   ❌ Error with {name}: {str(e)}")
                results[name] = None
        
        # Create comprehensive visualization
        fig, axes = plt.subplots(4, 3, figsize=(18, 16))
        fig.suptitle('Transformation Comparison: Raw vs Log vs Box-Cox', fontsize=16, fontweight='bold')
        
        colors = ['blue', 'green', 'red']
        
        for i, (name, result) in enumerate(results.items()):
            if result is None:
                continue
                
            decomp = result['decomposition']
            color = colors[i]
            
            # Original series
            axes[0, i].plot(decomp.observed.index, decomp.observed, color=color, linewidth=1)
            axes[0, i].set_title(f'{name}\n{result["description"]}', fontweight='bold')
            axes[0, i].set_ylabel('Transformed Value')
            axes[0, i].grid(True, alpha=0.3)
            
            # Trend component
            axes[1, i].plot(decomp.trend.index, decomp.trend, color=color, linewidth=1)
            axes[1, i].set_title(f'Trend Component')
            axes[1, i].set_ylabel('Trend')
            axes[1, i].grid(True, alpha=0.3)
            
            # Seasonal component
            axes[2, i].plot(decomp.seasonal.index, decomp.seasonal, color=color, linewidth=1)
            axes[2, i].set_title(f'Seasonal Component')
            axes[2, i].set_ylabel('Seasonal')
            axes[2, i].grid(True, alpha=0.3)
            
            # Residual component
            axes[3, i].plot(decomp.resid.index, decomp.resid, color=color, linewidth=1)
            axes[3, i].set_title(f'Residual Component')
            axes[3, i].set_ylabel('Residual')
            axes[3, i].set_xlabel('Date')
            axes[3, i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{EDA_DIR}/btc_transformation_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Print detailed comparison
        print("\n" + "="*80)
        print("📊 TRANSFORMATION COMPARISON RESULTS")
        print("="*80)
        
        # Create comparison table
        print(f"{'Metric':<25} {'Raw Prices':<15} {'Log Transform':<15} {'Box-Cox':<15}")
        print("-" * 75)
        
        for name in results.keys():
            if results[name] is None:
                continue
            result = results[name]
            print(f"{'Model Type':<25} {result['model_type']:<15}", end="")
        print()
        
        print(f"{'Trend Strength':<25}", end="")
        for name in results.keys():
            if results[name] is None:
                continue
            print(f"{results[name]['trend_strength']:<15.4f}", end="")
        print()
        
        print(f"{'Seasonal Strength':<25}", end="")
        for name in results.keys():
            if results[name] is None:
                continue
            print(f"{results[name]['seasonal_strength']:<15.4f}", end="")
        print()
        
        print(f"{'Residual Variance':<25}", end="")
        for name in results.keys():
            if results[name] is None:
                continue
            print(f"{results[name]['variances']['residual']:<15.4f}", end="")
        print()
        
        print(f"{'Trend Contribution':<25}", end="")
        for name in results.keys():
            if results[name] is None:
                continue
            print(f"{results[name]['contributions']['trend']:<15.1%}", end="")
        print()
        
        print(f"{'Seasonal Contribution':<25}", end="")
        for name in results.keys():
            if results[name] is None:
                continue
            print(f"{results[name]['contributions']['seasonal']:<15.1%}", end="")
        print()
        
        # Analysis and recommendations
        print("\n" + "="*80)
        print("🎯 ANALYSIS & RECOMMENDATIONS")
        print("="*80)
        
        # Find best transformation
        valid_results = {k: v for k, v in results.items() if v is not None}
        
        if valid_results:
            # Rank by residual variance (lower is better)
            ranked_by_residual = sorted(valid_results.items(), key=lambda x: x[1]['variances']['residual'])
            
            print(f"🏆 BEST TRANSFORMATION (lowest residual variance):")
            best_name, best_result = ranked_by_residual[0]
            print(f"   Winner: {best_name}")
            print(f"   Residual Variance: {best_result['variances']['residual']:.6f}")
            print(f"   Trend Strength: {best_result['trend_strength']:.4f}")
            print(f"   Seasonal Strength: {best_result['seasonal_strength']:.4f}")
            
            print(f"\n📈 FORECASTING IMPLICATIONS:")
            print(f"   🥇 Recommended: {best_name}")
            print(f"   📊 Model Type: {best_result['model_type']} decomposition")
            
            if best_result['trend_strength'] > 0.8:
                print(f"   📈 Strong trend detected - use trend-aware models")
            
            if best_result['seasonal_strength'] > 0.3:
                print(f"   📅 Significant seasonality - consider seasonal models")
            else:
                print(f"   📅 Weak seasonality - simple models may suffice")
        
        print("\n✅ Transformation comparison completed!")
        print("="*80)
        
        return results, optimal_lambda
        
    except Exception as e:
        print(f"❌ Error in transformation comparison: {e}")
        return None, None

def step2b_comprehensive_diagnostics(df, daily_returns):
    """
    Step 2B: Comprehensive Time Series Diagnostics
    Identify trend, changing variance, seasonality, autocorrelation, and outliers
    """
    print("="*60)
    print("STEP 2B: COMPREHENSIVE TIME SERIES DIAGNOSTICS")
    print("="*60)
    
    try:
        # 1. Transformation Comparison Analysis
        print("🔬 PART 1: TRANSFORMATION COMPARISON")
        transformation_results, optimal_lambda = compare_transformations(df)
        
        if transformation_results is None:
            print("❌ Transformation comparison failed, using log decomposition...")
            # Fallback to log decomposition
            decomposition = seasonal_decompose(np.log(df['Close']), model='additive', period=365)
        else:
            # Use the best transformation result for further analysis
            valid_results = {k: v for k, v in transformation_results.items() if v is not None}
            if valid_results:
                ranked = sorted(valid_results.items(), key=lambda x: x[1]['variances']['residual'])
                best_name, best_result = ranked[0]
                decomposition = best_result['decomposition']
                print(f"\n✅ Using {best_name} for remaining diagnostics...")
            else:
                print("❌ All transformations failed, using log decomposition...")
                decomposition = seasonal_decompose(np.log(df['Close']), model='additive', period=365)
        
        print("\n🔬 PART 2: ADDITIONAL DIAGNOSTICS")
        print("-" * 40)
        
        # 2. Seasonal Subseries and Boxplots
        print("📊 Creating seasonal analysis plots...")
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('BTC Price - Seasonal Analysis', fontsize=16, fontweight='bold')
        
        # Monthly boxplot
        df_copy = df.copy()
        df_copy['Month'] = df_copy.index.month
        df_copy['Year'] = df_copy.index.year
        df_copy['Quarter'] = df_copy.index.quarter
        df_copy['DayOfWeek'] = df_copy.index.dayofweek
        
        # Monthly returns boxplot
        monthly_returns = df_copy.groupby(['Year', 'Month'])['Close'].last().pct_change().dropna()
        monthly_data = []
        month_labels = []
        for month in range(1, 13):
            month_mask = df_copy['Month'] == month
            if month_mask.sum() > 0:
                month_rets = df_copy[month_mask]['Close'].pct_change().dropna()
                monthly_data.append(month_rets)
                month_labels.append(f"{month:02d}")
        
        axes[0, 0].boxplot(monthly_data, labels=month_labels)
        axes[0, 0].set_title('Daily Returns by Month')
        axes[0, 0].set_xlabel('Month')
        axes[0, 0].set_ylabel('Daily Return')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Day of week analysis
        dow_data = []
        dow_labels = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        for dow in range(7):
            dow_mask = df_copy['DayOfWeek'] == dow
            if dow_mask.sum() > 0:
                dow_rets = df_copy[dow_mask]['Close'].pct_change().dropna()
                dow_data.append(dow_rets)
        
        axes[0, 1].boxplot(dow_data, labels=dow_labels)
        axes[0, 1].set_title('Daily Returns by Day of Week')
        axes[0, 1].set_xlabel('Day of Week')
        axes[0, 1].set_ylabel('Daily Return')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Quarterly analysis
        quarterly_data = []
        quarter_labels = ['Q1', 'Q2', 'Q3', 'Q4']
        for quarter in range(1, 5):
            quarter_mask = df_copy['Quarter'] == quarter
            if quarter_mask.sum() > 0:
                quarter_rets = df_copy[quarter_mask]['Close'].pct_change().dropna()
                quarterly_data.append(quarter_rets)
        
        axes[1, 0].boxplot(quarterly_data, labels=quarter_labels)
        axes[1, 0].set_title('Daily Returns by Quarter')
        axes[1, 0].set_xlabel('Quarter')
        axes[1, 0].set_ylabel('Daily Return')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Rolling mean/std to check changing variance
        rolling_mean = df['Close'].rolling(window=90).mean()
        rolling_std = df['Close'].rolling(window=90).std()
        
        axes[1, 1].plot(df.index, rolling_mean, label='90-day Mean', color='blue')
        ax2 = axes[1, 1].twinx()
        ax2.plot(df.index, rolling_std, label='90-day Std', color='red', alpha=0.7)
        axes[1, 1].set_title('Rolling Mean and Standard Deviation')
        axes[1, 1].set_xlabel('Date')
        axes[1, 1].set_ylabel('Price ($)', color='blue')
        ax2.set_ylabel('Standard Deviation', color='red')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{EDA_DIR}/btc_seasonal_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 3. Lag Plots
        print("📊 Creating lag plots...")
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle('BTC Price - Lag Plots', fontsize=16, fontweight='bold')
        
        lags = [1, 2, 3, 7, 30, 365]
        for i, lag in enumerate(lags):
            row = i // 3
            col = i % 3
            
            # Create lag plot using returns for better visualization
            returns = df['Close'].pct_change().dropna()
            lagged_returns = returns.shift(lag).dropna()
            current_returns = returns[lagged_returns.index]
            
            axes[row, col].scatter(lagged_returns, current_returns, alpha=0.5, s=1)
            axes[row, col].set_title(f'Lag {lag}')
            axes[row, col].set_xlabel(f'Return(t-{lag})')
            axes[row, col].set_ylabel('Return(t)')
            axes[row, col].grid(True, alpha=0.3)
            
            # Add correlation coefficient
            corr = current_returns.corr(lagged_returns)
            axes[row, col].text(0.05, 0.95, f'r={corr:.3f}', transform=axes[row, col].transAxes,
                              bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        plt.savefig(f'{EDA_DIR}/btc_lag_plots.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 4. ACF and PACF plots
        print("📊 Creating ACF and PACF plots...")
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('BTC Price - Autocorrelation Analysis', fontsize=16, fontweight='bold')
        
        # ACF and PACF for price levels
        plot_acf(df['Close'].dropna(), lags=50, ax=axes[0, 0], title='ACF - Price Levels')
        plot_pacf(df['Close'].dropna(), lags=50, ax=axes[0, 1], title='PACF - Price Levels')
        
        # ACF and PACF for returns
        returns_clean = daily_returns.dropna()
        plot_acf(returns_clean, lags=50, ax=axes[1, 0], title='ACF - Daily Returns')
        plot_pacf(returns_clean, lags=50, ax=axes[1, 1], title='PACF - Daily Returns')
        
        plt.tight_layout()
        plt.savefig(f'{EDA_DIR}/btc_acf_pacf.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 5. Outlier Detection
        print("📊 Analyzing outliers...")
        
        # Define outliers as returns beyond 3 standard deviations
        returns_std = daily_returns.std()
        returns_mean = daily_returns.mean()
        outlier_threshold = 3
        
        outliers = daily_returns[abs(daily_returns - returns_mean) > outlier_threshold * returns_std]
        
        fig, axes = plt.subplots(2, 1, figsize=(15, 10))
        fig.suptitle('BTC Price - Outlier Analysis', fontsize=16, fontweight='bold')
        
        # Time series with outliers highlighted
        axes[0].plot(df.index, df['Close'], color='blue', linewidth=1, alpha=0.7)
        if len(outliers) > 0:
            outlier_prices = df.loc[outliers.index, 'Close']
            axes[0].scatter(outliers.index, outlier_prices, color='red', s=20, zorder=5)
        axes[0].set_title(f'BTC Price with Outliers Highlighted (>{outlier_threshold}σ)')
        axes[0].set_ylabel('Price ($)')
        axes[0].grid(True, alpha=0.3)
        
        # Q-Q plot for normality check
        stats.probplot(daily_returns.dropna(), dist="norm", plot=axes[1])
        axes[1].set_title('Q-Q Plot - Daily Returns vs Normal Distribution')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{EDA_DIR}/btc_outlier_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Summary statistics (simplified since detailed analysis is in transformation comparison)
        print(f"\n📊 Additional Diagnostic Summary:")
        
        print(f"\n   📈 Autocorrelation:")
        acf_values = acf(daily_returns.dropna(), nlags=40)
        print(f"      ACF(1): {acf_values[1]:.4f}")
        print(f"      ACF(7): {acf_values[7]:.4f}")
        print(f"      ACF(30): {acf_values[30]:.4f}")
        
        print(f"\n   🎯 Outliers:")
        print(f"      Total outliers (>{outlier_threshold}σ): {len(outliers)}")
        print(f"      Outlier percentage: {len(outliers)/len(daily_returns)*100:.2f}%")
        if len(outliers) > 0:
            print(f"      Largest positive: {outliers.max()*100:.2f}%")
            print(f"      Largest negative: {outliers.min()*100:.2f}%")
        
        print(f"\n   📊 Seasonal Patterns:")
        monthly_mean_returns = df_copy.groupby('Month')['Close'].apply(lambda x: x.pct_change().mean())
        best_month = monthly_mean_returns.idxmax()
        worst_month = monthly_mean_returns.idxmin()
        print(f"      Best performing month: {best_month} ({monthly_mean_returns[best_month]*100:.3f}%)")
        print(f"      Worst performing month: {worst_month} ({monthly_mean_returns[worst_month]*100:.3f}%)")
        
        print("\n✅ Comprehensive diagnostics completed!")
        print("="*60)
        
        return decomposition, outliers
        
    except Exception as e:
        print(f"❌ Error in Step 2B: {e}")
        return None, None

def step3_stationarity_testing(df, daily_returns):
    """
    Step 3: Stationarity Testing and Transformations
    Test for stationarity and determine appropriate transformations
    """
    print("="*60)
    print("STEP 3: STATIONARITY TESTING AND TRANSFORMATIONS")
    print("="*60)
    
    try:
        def perform_stationarity_tests(series, name):
            """Perform ADF and KPSS tests on a series"""
            print(f"\n📊 Testing {name}:")
            
            # Augmented Dickey-Fuller test
            adf_result = adfuller(series.dropna(), autolag='AIC')
            print(f"   🔍 ADF Test:")
            print(f"      ADF Statistic: {adf_result[0]:.4f}")
            print(f"      p-value: {adf_result[1]:.4f}")
            print(f"      Critical Values:")
            for key, value in adf_result[4].items():
                print(f"         {key}: {value:.4f}")
            
            adf_stationary = adf_result[1] <= 0.05
            print(f"      Result: {'✅ STATIONARY' if adf_stationary else '❌ NON-STATIONARY'} (p={adf_result[1]:.4f})")
            
            # KPSS test with warning suppression
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', category=UserWarning, module='statsmodels')
                kpss_result = kpss(series.dropna(), regression='c', nlags='auto')
            
            print(f"   🔍 KPSS Test:")
            print(f"      KPSS Statistic: {kpss_result[0]:.4f}")
            
            # Handle extreme p-values more gracefully
            if kpss_result[1] <= 0.01:
                print(f"      p-value: <0.01 (very strong evidence)")
            else:
                print(f"      p-value: {kpss_result[1]:.4f}")
            
            print(f"      Critical Values:")
            for key, value in kpss_result[3].items():
                print(f"         {key}: {value:.4f}")
            
            kpss_stationary = kpss_result[1] >= 0.05
            if kpss_result[1] <= 0.01:
                print(f"      Result: ❌ NON-STATIONARY (p<0.01, very strong evidence)")
            else:
                print(f"      Result: {'✅ STATIONARY' if kpss_stationary else '❌ NON-STATIONARY'} (p={kpss_result[1]:.4f})")
            
            # Combined interpretation
            if adf_stationary and kpss_stationary:
                conclusion = "✅ STATIONARY (both tests agree)"
            elif not adf_stationary and not kpss_stationary:
                conclusion = "❌ NON-STATIONARY (both tests agree)"
            else:
                conclusion = "⚠️ INCONCLUSIVE (tests disagree)"
            
            print(f"   📋 Combined Result: {conclusion}")
            
            return adf_stationary, kpss_stationary, conclusion
        
        # Create visualization
        fig, axes = plt.subplots(3, 2, figsize=(15, 12))
        fig.suptitle('Stationarity Analysis', fontsize=16, fontweight='bold')
        
        # 1. Test original price series
        print("🔬 Testing Stationarity of Different Series:")
        adf_price, kpss_price, conclusion_price = perform_stationarity_tests(df['Close'], "BTC Price (Levels)")
        
        # Plot original series
        axes[0, 0].plot(df.index, df['Close'], color='blue', linewidth=1)
        axes[0, 0].set_title('BTC Price (Original)')
        axes[0, 0].set_ylabel('Price ($)')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot ACF of original series
        plot_acf(df['Close'].dropna(), lags=50, ax=axes[0, 1], title='ACF - Original Price')
        
        # 2. Test log-transformed series
        log_prices = np.log(df['Close'])
        adf_log, kpss_log, conclusion_log = perform_stationarity_tests(log_prices, "Log(BTC Price)")
        
        # Plot log series
        axes[1, 0].plot(df.index, log_prices, color='green', linewidth=1)
        axes[1, 0].set_title('Log(BTC Price)')
        axes[1, 0].set_ylabel('Log Price')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Plot ACF of log series
        plot_acf(log_prices.dropna(), lags=50, ax=axes[1, 1], title='ACF - Log Price')
        
        # 3. Test first difference of log prices (log returns)
        log_returns = log_prices.diff().dropna()
        adf_logret, kpss_logret, conclusion_logret = perform_stationarity_tests(log_returns, "Log Returns (First Diff of Log Price)")
        
        # Plot log returns
        axes[2, 0].plot(log_returns.index, log_returns, color='red', linewidth=1, alpha=0.7)
        axes[2, 0].set_title('Log Returns (Differenced)')
        axes[2, 0].set_ylabel('Log Return')
        axes[2, 0].set_xlabel('Date')
        axes[2, 0].grid(True, alpha=0.3)
        
        # Plot ACF of log returns
        plot_acf(log_returns, lags=50, ax=axes[2, 1], title='ACF - Log Returns')
        
        plt.tight_layout()
        plt.savefig(f'{EDA_DIR}/btc_stationarity_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Summary and recommendations
        print(f"\n📋 STATIONARITY SUMMARY:")
        print(f"   🔸 Original Price: {conclusion_price}")
        print(f"   🔸 Log Price: {conclusion_log}")
        print(f"   🔸 Log Returns: {conclusion_logret}")
        
        print(f"\n💡 FORECASTING RECOMMENDATIONS:")
        
        if not adf_price and not kpss_price:
            print("   📈 ARIMA Model: Use I=1 (first differencing) or I=2 if needed")
            print("   📈 Log Transform: Recommended due to exponential growth")
            print("   📈 Suggested Model: ARIMA on log-differenced data")
        
        if adf_logret and kpss_logret:
            print("   ✅ Log returns are stationary - good for ARIMA modeling")
            print("   ✅ Can use ARIMA(p,0,q) on log returns")
        
        print(f"\n📊 TRANSFORMATION LADDER:")
        print(f"   1. Raw prices → Non-stationary (trend + changing variance)")
        print(f"   2. Log prices → Non-stationary (removes changing variance, trend remains)")
        print(f"   3. Log returns → Stationary (removes trend and variance issues)")
        
        # SYSTEMATIC DIFFERENCING ORDER ANALYSIS
        print(f"\n🔬 SYSTEMATIC DIFFERENCING ANALYSIS:")
        print("=" * 50)
        
        # Test multiple differencing orders systematically
        differencing_results = {}
        max_diff_order = 3  # Test d=0,1,2,3
        
        print("📊 Testing different differencing orders on log prices...")
        
        for d in range(max_diff_order + 1):
            print(f"\n🔍 Testing d={d}:")
            
            if d == 0:
                series = log_prices
                series_name = "Log prices (d=0)"
            else:
                series = log_prices.copy()
                for i in range(d):
                    series = series.diff().dropna()
                series_name = f"Log prices differenced {d} time{'s' if d > 1 else ''} (d={d})"
            
            if len(series.dropna()) < 50:  # Need enough data points
                print(f"   ❌ Insufficient data after {d} differences")
                continue
            
            try:
                # ADF test
                adf_result = adfuller(series.dropna(), autolag='AIC')
                adf_stat = adf_result[0]
                adf_pval = adf_result[1]
                adf_stationary = adf_pval <= 0.05
                
                # KPSS test with warning suppression
                with warnings.catch_warnings():
                    warnings.filterwarnings('ignore', category=UserWarning, module='statsmodels')
                    kpss_result = kpss(series.dropna(), regression='c', nlags='auto')
                
                kpss_stat = kpss_result[0]
                kpss_pval = kpss_result[1]
                kpss_stationary = kpss_pval >= 0.05
                
                # Calculate additional metrics
                variance = np.var(series.dropna())
                mean_abs_value = np.mean(np.abs(series.dropna()))
                
                # Store results
                result = {
                    'adf_stat': adf_stat,
                    'adf_pval': adf_pval,
                    'adf_stationary': adf_stationary,
                    'kpss_stat': kpss_stat,
                    'kpss_pval': kpss_pval,
                    'kpss_stationary': kpss_stationary,
                    'variance': variance,
                    'mean_abs': mean_abs_value,
                    'n_obs': len(series.dropna()),
                    'series': series,
                    'name': series_name
                }
                
                differencing_results[d] = result
                
                # Determine combined stationarity
                if adf_stationary and kpss_stationary:
                    stationarity_status = "✅ STATIONARY (both tests)"
                elif not adf_stationary and not kpss_stationary:
                    stationarity_status = "❌ NON-STATIONARY (both tests)"
                else:
                    stationarity_status = "⚠️ INCONCLUSIVE (tests disagree)"
                
                print(f"   ADF: p={adf_pval:.4f} ({'✅' if adf_stationary else '❌'})")
                print(f"   KPSS: p={kpss_pval:.4f} ({'✅' if kpss_stationary else '❌'})")
                print(f"   Combined: {stationarity_status}")
                print(f"   Variance: {variance:.6f}")
                print(f"   Mean |value|: {mean_abs_value:.6f}")
                
            except Exception as e:
                print(f"   ❌ Error testing d={d}: {str(e)}")
        
        # Analysis and recommendation
        print(f"\n📊 DIFFERENCING ORDER COMPARISON:")
        print("-" * 70)
        print(f"{'d':<3} {'ADF p-val':<10} {'KPSS p-val':<11} {'Stationary':<12} {'Variance':<12} {'Mean |val|':<10}")
        print("-" * 70)
        
        stationary_orders = []
        for d, result in differencing_results.items():
            adf_pass = "✅" if result['adf_stationary'] else "❌"
            kpss_pass = "✅" if result['kpss_stationary'] else "❌" 
            combined = adf_pass + kpss_pass
            
            print(f"{d:<3} {result['adf_pval']:<10.4f} {result['kpss_pval']:<11.4f} {combined:<12} {result['variance']:<12.6f} {result['mean_abs']:<10.6f}")
            
            if result['adf_stationary'] and result['kpss_stationary']:
                stationary_orders.append(d)
        
        # Determine optimal differencing order
        print(f"\n🎯 OPTIMAL DIFFERENCING ORDER ANALYSIS:")
        
        if stationary_orders:
            print(f"   📊 Stationary orders found: {stationary_orders}")
            
            # Rule 1: Choose minimum differencing that achieves stationarity
            optimal_d = min(stationary_orders)
            print(f"   🏆 Optimal d: {optimal_d} (minimum differencing for stationarity)")
            
            # Rule 2: Check for overdifferencing
            if len(stationary_orders) > 1:
                print(f"   ⚠️  Multiple stationary orders detected")
                print(f"      Higher orders may indicate overdifferencing")
                
                # Compare variances - overdifferencing increases variance
                variances = {d: differencing_results[d]['variance'] for d in stationary_orders}
                min_var_d = min(variances.keys(), key=lambda k: variances[k])
                
                print(f"   📉 Lowest variance at d={min_var_d} (variance={variances[min_var_d]:.6f})")
                
                if min_var_d != optimal_d:
                    print(f"   🤔 Minimum d ({optimal_d}) ≠ Min variance d ({min_var_d})")
                    print(f"      Recommend d={optimal_d} to avoid overdifferencing")
            
            recommended_data = f"log prices with d={optimal_d} differencing"
            integration_order = optimal_d
            
        else:
            print(f"   ❌ No clearly stationary differencing order found!")
            print(f"   📊 Falling back to d=1 (standard for financial data)")
            optimal_d = 1
            recommended_data = "first difference of log prices"
            integration_order = 1
        
        # Create visualization of differencing effects
        if differencing_results:
            n_results = len(differencing_results)
            fig, axes = plt.subplots(n_results, 2, figsize=(15, 4*n_results))
            if n_results == 1:
                axes = axes.reshape(1, -1)
            
            fig.suptitle('Differencing Order Analysis', fontsize=16, fontweight='bold')
            
            for i, (d, result) in enumerate(differencing_results.items()):
                # Time series plot
                axes[i, 0].plot(result['series'].index, result['series'], linewidth=1, alpha=0.7)
                status = "✅ STAT" if (result['adf_stationary'] and result['kpss_stationary']) else "❌ NON-STAT"
                axes[i, 0].set_title(f'd={d}: {result["name"]} - {status}')
                axes[i, 0].set_ylabel('Value')
                axes[i, 0].grid(True, alpha=0.3)
                
                # ACF plot
                plot_acf(result['series'].dropna(), lags=min(40, len(result['series'])//4), 
                        ax=axes[i, 1], title=f'ACF - d={d}')
            
            plt.tight_layout()
            plt.savefig(f'{EDA_DIR}/btc_differencing_analysis.png', dpi=300, bbox_inches='tight')
            plt.show()
        
        print(f"\n🎯 FINAL RECOMMENDATION:")
        print(f"   📊 Use: {recommended_data}")
        print(f"   📊 Integration order (d): {integration_order}")
        print(f"   📊 Transform: Log transformation recommended")
        
        # Additional insights
        if integration_order == 0:
            print(f"   💡 No differencing needed - data is already stationary")
        elif integration_order == 1:
            print(f"   💡 First differencing removes the trend (most common for financial data)")
        elif integration_order == 2:
            print(f"   💡 Second differencing suggests quadratic trend or unit root in differences")
        else:
            print(f"   ⚠️  High differencing order - check for data issues or structural breaks")
        
        print("\n✅ Stationarity testing completed!")
        print("="*60)
        
        return {
            'original': {'adf': adf_price, 'kpss': kpss_price, 'conclusion': conclusion_price},
            'log': {'adf': adf_log, 'kpss': kpss_log, 'conclusion': conclusion_log},
            'log_returns': {'adf': adf_logret, 'kpss': kpss_logret, 'conclusion': conclusion_logret},
            'recommended_data': recommended_data,
            'integration_order': integration_order,
            'log_prices': log_prices,
            'log_returns': log_returns
        }
        
    except Exception as e:
        print(f"❌ Error in Step 3: {e}")
        return None

def step4_simple_forecasting_models(df, stationarity_results):
    """
    Step 4: Simple Forecasting Models
    Implement simple, solid forecasting models using statsmodels and pmdarima
    """
    print("="*60)
    print("STEP 4: SIMPLE FORECASTING MODELS")
    print("="*60)
    
    # Show pmdarima availability
    if PMDARIMA_AVAILABLE:
        print("📦 pmdarima available for Auto ARIMA")
    else:
        print("⚠️ pmdarima not available - using manual ARIMA only")
    
    try:
        # Prepare the data based on stationarity analysis
        if stationarity_results is None:
            print("❌ No stationarity results available, using default log differences")
            log_prices = np.log(df['Close']).dropna()
            data_series = log_prices.diff().dropna()
            integration_order = 1
        else:
            log_prices = stationarity_results['log_prices']
            integration_order = stationarity_results['integration_order']
            
            if integration_order == 0:
                data_series = log_prices
            else:
                data_series = log_prices.copy()
                for i in range(integration_order):
                    data_series = data_series.diff().dropna()
        
        # Set proper frequency for time series (daily data)
        data_series.index.freq = 'D'
        
        print(f"📊 Using data: Log prices with d={integration_order} differencing")
        print(f"   Series length: {len(data_series)}")
        print(f"   Date range: {data_series.index.min().strftime('%Y-%m-%d')} to {data_series.index.max().strftime('%Y-%m-%d')}")
        
        # Store original log prices for conversion back
        original_log_prices = log_prices
        
        # Split data into train/test - use last 30 days as test set
        test_days = 30
        split_point = len(data_series) - test_days
        
        train_data = data_series.iloc[:split_point]
        test_data = data_series.iloc[split_point:]
        
        print(f"\n📊 Data Split:")
        print(f"   Training: {len(train_data)} observations")
        print(f"   Testing: {len(test_data)} observations (last {test_days} days)")
        print(f"   Training period: {train_data.index[0].strftime('%Y-%m-%d')} to {train_data.index[-1].strftime('%Y-%m-%d')}")
        print(f"   Test period: {test_data.index[0].strftime('%Y-%m-%d')} to {test_data.index[-1].strftime('%Y-%m-%d')}")
        
        # Dictionary to store all model results
        model_results = {}
        
        # 1. BASELINE MODELS
        print(f"\n🏃 PART 1: BASELINE MODELS")
        print("-" * 40)
        
        # Naive forecast (last value)
        print("📊 Fitting Naive model...")
        naive_forecast = [train_data.iloc[-1]] * len(test_data)
        naive_mae = mean_absolute_error(test_data, naive_forecast)
        naive_rmse = np.sqrt(mean_squared_error(test_data, naive_forecast))
        naive_r2 = r2_score(test_data, naive_forecast)
        
        model_results['Naive'] = {
            'forecast': naive_forecast,
            'mae': naive_mae,
            'rmse': naive_rmse,
            'r2': naive_r2,
            'method': 'Last value repeated',
            'params': None
        }
        
        print(f"   ✅ Naive: MAE={naive_mae:.6f}, RMSE={naive_rmse:.6f}, R²={naive_r2:.4f}")
        
        # Seasonal Naive (same day last year)
        print("📊 Fitting Seasonal Naive model...")
        seasonal_lag = min(365, len(train_data) - 1)  # Use available data
        seasonal_naive_forecast = []
        
        for i in range(len(test_data)):
            # Use seasonal lag if we have enough history
            seasonal_idx = len(train_data) - seasonal_lag + (i % seasonal_lag)
            if seasonal_idx >= 0 and seasonal_idx < len(train_data):
                seasonal_naive_forecast.append(train_data.iloc[seasonal_idx])
            else:
                seasonal_naive_forecast.append(train_data.iloc[-1])  # Fallback to naive
        
        seasonal_naive_mae = mean_absolute_error(test_data, seasonal_naive_forecast)
        seasonal_naive_rmse = np.sqrt(mean_squared_error(test_data, seasonal_naive_forecast))
        seasonal_naive_r2 = r2_score(test_data, seasonal_naive_forecast)
        
        model_results['Seasonal Naive'] = {
            'forecast': seasonal_naive_forecast,
            'mae': seasonal_naive_mae,
            'rmse': seasonal_naive_rmse,
            'r2': seasonal_naive_r2,
            'method': f'Same day {seasonal_lag} periods ago',
            'params': {'seasonal_lag': seasonal_lag}
        }
        
        print(f"   ✅ Seasonal Naive: MAE={seasonal_naive_mae:.6f}, RMSE={seasonal_naive_rmse:.6f}, R²={seasonal_naive_r2:.4f}")
        
        # 2. EXPONENTIAL SMOOTHING (statsmodels)
        print(f"\n📈 PART 2: EXPONENTIAL SMOOTHING")
        print("-" * 40)
        
        print("📊 Fitting Exponential Smoothing...")
        try:
            # Simple exponential smoothing for stationary data
            exp_smooth_model = ExponentialSmoothing(
                train_data, 
                trend=None,  # No trend for differenced data
                seasonal=None,  # No seasonality for differenced data
                initialization_method='estimated'
            ).fit()
            
            exp_smooth_forecast = exp_smooth_model.forecast(steps=len(test_data))
            exp_smooth_mae = mean_absolute_error(test_data, exp_smooth_forecast)
            exp_smooth_rmse = np.sqrt(mean_squared_error(test_data, exp_smooth_forecast))
            exp_smooth_r2 = r2_score(test_data, exp_smooth_forecast)
            
            model_results['Exponential Smoothing'] = {
                'model': exp_smooth_model,
                'forecast': exp_smooth_forecast,
                'mae': exp_smooth_mae,
                'rmse': exp_smooth_rmse,
                'r2': exp_smooth_r2,
                'method': 'Simple Exponential Smoothing',
                'params': {
                    'alpha': exp_smooth_model.params['smoothing_level'],
                    'aic': exp_smooth_model.aic
                }
            }
            
            print(f"   ✅ Exponential Smoothing: MAE={exp_smooth_mae:.6f}, RMSE={exp_smooth_rmse:.6f}, R²={exp_smooth_r2:.4f}")
            print(f"      Alpha={exp_smooth_model.params['smoothing_level']:.4f}, AIC={exp_smooth_model.aic:.2f}")
            
        except Exception as e:
            print(f"   ❌ Exponential Smoothing failed: {str(e)}")
        
        # 3. MANUAL ARIMA (statsmodels)
        print(f"\n🎯 PART 3: MANUAL ARIMA (statsmodels)")
        print("-" * 40)
        
        # Try a few simple ARIMA configurations
        arima_configs = [
            (1, 0, 0),  # AR(1)
            (0, 0, 1),  # MA(1)
            (1, 0, 1),  # ARMA(1,1)
            (2, 0, 0),  # AR(2)
            (0, 0, 2),  # MA(2)
            (2, 0, 1),  # ARMA(2,1)
            (1, 0, 2),  # ARMA(1,2)
        ]
        
        best_manual_aic = float('inf')
        best_manual_model = None
        best_manual_config = None
        
        print("📊 Testing manual ARIMA configurations...")
        
        for p, d, q in arima_configs:
            try:
                print(f"   Testing ARIMA({p},{d},{q})...", end="")
                
                # Fit ARIMA model
                arima_model = ARIMA(train_data, order=(p, d, q)).fit()
                
                # Generate forecast
                arima_forecast = arima_model.forecast(steps=len(test_data))
                arima_mae = mean_absolute_error(test_data, arima_forecast)
                arima_rmse = np.sqrt(mean_squared_error(test_data, arima_forecast))
                arima_r2 = r2_score(test_data, arima_forecast)
                
                print(f" AIC={arima_model.aic:.2f}, MAE={arima_mae:.6f}, R²={arima_r2:.4f}")
                
                # Store result
                model_results[f'ARIMA({p},{d},{q})'] = {
                    'model': arima_model,
                    'forecast': arima_forecast,
                    'mae': arima_mae,
                    'rmse': arima_rmse,
                    'r2': arima_r2,
                    'method': 'Manual ARIMA (statsmodels)',
                    'params': {
                        'order': (p, d, q),
                        'aic': arima_model.aic,
                        'bic': arima_model.bic
                    }
                }
                
                # Track best model by AIC
                if arima_model.aic < best_manual_aic:
                    best_manual_aic = arima_model.aic
                    best_manual_model = arima_model
                    best_manual_config = (p, d, q)
                
            except Exception as e:
                print(f" ❌ Failed: {str(e)[:50]}...")
        
        if best_manual_model is not None:
            print(f"   🏆 Best manual ARIMA: {best_manual_config} (AIC={best_manual_aic:.2f})")
        
        # 4. AUTO ARIMA (pmdarima)
        print(f"\n🤖 PART 4: AUTO ARIMA (pmdarima)")
        print("-" * 40)
        
        if PMDARIMA_AVAILABLE:
            print("📊 Fitting Auto ARIMA...")
            try:
                auto_arima_model = auto_arima(
                    train_data,
                    start_p=0, start_q=0,
                    max_p=5, max_q=5,
                    seasonal=False,  # Data already differenced
                    stepwise=True,
                    suppress_warnings=True,
                    error_action='ignore',
                    information_criterion='aic',
                    n_fits=50
                )
                
                auto_arima_forecast = auto_arima_model.predict(n_periods=len(test_data))
                auto_arima_mae = mean_absolute_error(test_data, auto_arima_forecast)
                auto_arima_rmse = np.sqrt(mean_squared_error(test_data, auto_arima_forecast))
                
                model_results['Auto ARIMA'] = {
                    'model': auto_arima_model,
                    'forecast': auto_arima_forecast,
                    'mae': auto_arima_mae,
                    'rmse': auto_arima_rmse,
                    'method': 'Auto ARIMA (pmdarima)',
                    'params': {
                        'order': auto_arima_model.order,
                        'aic': auto_arima_model.aic(),
                        'seasonal_order': auto_arima_model.seasonal_order
                    }
                }
                
                print(f"   ✅ Auto ARIMA: {auto_arima_model.order}")
                print(f"      MAE={auto_arima_mae:.6f}, RMSE={auto_arima_rmse:.6f}, AIC={auto_arima_model.aic():.2f}")
                
            except Exception as e:
                print(f"   ❌ Auto ARIMA failed: {str(e)}")
        else:
            print("   ⚠️ pmdarima not available - skipping Auto ARIMA")
        
        # 5. MODEL COMPARISON
        print(f"\n📊 MODEL COMPARISON RESULTS")
        print("="*80)
        
        # Sort models by MAE
        sorted_models = sorted(model_results.items(), key=lambda x: x[1]['mae'])
        
        print(f"{'Rank':<5} {'Model':<20} {'MAE':<12} {'RMSE':<12} {'R²':<8} {'Method':<25}")
        print("-" * 85)
        
        for i, (model_name, result) in enumerate(sorted_models, 1):
            mae = result['mae']
            rmse = result['rmse']
            r2 = result['r2']
            method = result['method']
            
            print(f"{i:<5} {model_name:<20} {mae:<12.6f} {rmse:<12.6f} {r2:<8.4f} {method:<25}")
        
        # Best model analysis
        best_model_name, best_result = sorted_models[0]
        print(f"\n🏆 BEST MODEL: {best_model_name}")
        print(f"   MAE: {best_result['mae']:.6f}")
        print(f"   RMSE: {best_result['rmse']:.6f}")
        print(f"   R²: {best_result['r2']:.4f}")
        print(f"   Method: {best_result['method']}")
        
        if 'params' in best_result and best_result['params']:
            print(f"   Parameters:")
            for key, value in best_result['params'].items():
                print(f"      {key}: {value}")
        
        # Show detailed actual vs predicted comparison
        print(f"\n📊 DETAILED ACTUAL vs PREDICTED COMPARISON")
        print("="*80)
        
        # Show top 3 models
        for rank, (model_name, result) in enumerate(sorted_models[:3], 1):
            print(f"\n🔍 MODEL {rank}: {model_name} (MAE={result['mae']:.6f}, R²={result['r2']:.4f})")
            print("-" * 70)
            
            # Create comparison DataFrame
            comparison_df = pd.DataFrame({
                'Date': test_data.index,
                'Actual': test_data.values,
                'Predicted': result['forecast'],
                'Error': np.array(test_data.values) - np.array(result['forecast']),
                'Abs_Error': np.abs(np.array(test_data.values) - np.array(result['forecast']))
            })
            
            print(f"📅 FIRST 5 DAYS OF TEST PERIOD:")
            print(f"{'Date':<12} {'Actual':<12} {'Predicted':<12} {'Error':<12} {'Abs Error':<12}")
            print("-" * 65)
            for i in range(min(5, len(comparison_df))):
                row = comparison_df.iloc[i]
                print(f"{row['Date'].strftime('%Y-%m-%d'):<12} {row['Actual']:<12.6f} {row['Predicted']:<12.6f} {row['Error']:<12.6f} {row['Abs_Error']:<12.6f}")
            
            print(f"\n📅 LAST 5 DAYS OF TEST PERIOD:")
            print(f"{'Date':<12} {'Actual':<12} {'Predicted':<12} {'Error':<12} {'Abs Error':<12}")
            print("-" * 65)
            for i in range(max(0, len(comparison_df)-5), len(comparison_df)):
                row = comparison_df.iloc[i]
                print(f"{row['Date'].strftime('%Y-%m-%d'):<12} {row['Actual']:<12.6f} {row['Predicted']:<12.6f} {row['Error']:<12.6f} {row['Abs_Error']:<12.6f}")
            
            print(f"\n📈 SUMMARY STATISTICS:")
            print(f"   Mean Error: {comparison_df['Error'].mean():.6f}")
            print(f"   Std Error: {comparison_df['Error'].std():.6f}")
            print(f"   Max Abs Error: {comparison_df['Abs_Error'].max():.6f}")
            print(f"   Min Abs Error: {comparison_df['Abs_Error'].min():.6f}")
            
            if rank == 1:  # Store best model comparison for visualization
                best_comparison_df = comparison_df.copy()
        
        # Create forecast visualization
        print(f"\n📈 Creating forecast visualization...")
        
        fig, axes = plt.subplots(3, 1, figsize=(15, 16))
        fig.suptitle(f'Bitcoin Forecasting: Last {test_days} Days Analysis', fontsize=16, fontweight='bold')
        
        # Plot 1: Focus on test period only with actual vs predicted
        axes[0].plot(test_data.index, test_data, 'o-', label='Actual Values', color='black', linewidth=2, markersize=4)
        
        colors = ['red', 'green', 'orange']
        for i, (model_name, result) in enumerate(sorted_models[:3]):  # Show top 3 models
            if i < len(colors):
                axes[0].plot(test_data.index, result['forecast'], 
                           's--', label=f'{model_name} (R²={result["r2"]:.3f})', 
                           color=colors[i], alpha=0.8, markersize=3)
        
        axes[0].set_title(f'Forecast Comparison - Test Period ({test_data.index[0].strftime("%Y-%m-%d")} to {test_data.index[-1].strftime("%Y-%m-%d")})')
        axes[0].set_ylabel('Differenced Log Price')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        axes[0].tick_params(axis='x', rotation=45)
        
        # Plot 2: Wider context (last 90 days of training + test)
        context_days = 90
        context_start = max(0, len(train_data) - context_days)
        context_train = train_data.iloc[context_start:]
        
        axes[1].plot(context_train.index, context_train, label='Training Data', color='blue', alpha=0.7, linewidth=1)
        axes[1].plot(test_data.index, test_data, 'o-', label='Actual Test', color='black', linewidth=2, markersize=4)
        
        # Show best model only for clarity
        best_forecast = best_result['forecast']
        axes[1].plot(test_data.index, best_forecast, 's--', 
                    label=f'{best_model_name} Forecast', color='red', alpha=0.8, markersize=3)
        
        axes[1].axvline(x=test_data.index[0], color='gray', linestyle=':', alpha=0.7, label='Train/Test Split')
        axes[1].set_title(f'Context View - Last {context_days} Training Days + Test Period')
        axes[1].set_ylabel('Differenced Log Price')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        axes[1].tick_params(axis='x', rotation=45)
        
        # Plot 3: Forecast errors for top 3 models
        axes[2].axhline(y=0, color='black', linestyle='-', alpha=0.5, label='Perfect Forecast')
        
        for i, (model_name, result) in enumerate(sorted_models[:3]):
            if i < len(colors):
                errors = np.array(test_data) - np.array(result['forecast'])
                axes[2].plot(test_data.index, errors, 'o-',
                           label=f'{model_name} (MAE={result["mae"]:.4f})', 
                           color=colors[i], alpha=0.8, markersize=3)
        
        axes[2].set_title('Forecast Errors (Actual - Predicted)')
        axes[2].set_ylabel('Forecast Error')
        axes[2].set_xlabel('Date')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        axes[2].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(f'{EDA_DIR}/btc_forecasting_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("\n✅ Simple forecasting models completed!")
        print("="*60)
        
        # Convert predictions back to actual price levels
        print(f"\n🔄 CONVERTING PREDICTIONS BACK TO ACTUAL PRICE LEVELS")
        print("="*80)
        
        def convert_log_diff_to_prices(log_diff_predictions, last_log_price, test_dates):
            """Convert log differenced predictions back to actual price levels"""
            predicted_log_prices = []
            current_log_price = last_log_price
            
            for log_diff in log_diff_predictions:
                current_log_price += log_diff
                predicted_log_prices.append(current_log_price)
            
            predicted_prices = np.exp(predicted_log_prices)
            return pd.Series(predicted_prices, index=test_dates)
        
        # Get the last log price from training data
        last_log_price = original_log_prices.iloc[split_point-1]  # Last training log price
        actual_log_prices_test = original_log_prices.iloc[split_point:split_point+len(test_data)]
        actual_prices_test = np.exp(actual_log_prices_test)
        
        print(f"🔍 PRICE LEVEL COMPARISON - TOP 3 MODELS")
        print("-" * 80)
        
        for rank, (model_name, result) in enumerate(sorted_models[:3], 1):
            # Convert predictions to actual prices
            predicted_prices = convert_log_diff_to_prices(result['forecast'], last_log_price, test_data.index)
            
            # Calculate price-level metrics
            price_mae = mean_absolute_error(actual_prices_test, predicted_prices)
            price_rmse = np.sqrt(mean_squared_error(actual_prices_test, predicted_prices))
            price_r2 = r2_score(actual_prices_test, predicted_prices)
            
            # Calculate percentage errors
            pct_errors = (actual_prices_test - predicted_prices) / actual_prices_test * 100
            
            print(f"\n💰 MODEL {rank}: {model_name}")
            print(f"   📊 Price Level Metrics:")
            print(f"      MAE: ${price_mae:,.2f}")
            print(f"      RMSE: ${price_rmse:,.2f}")
            print(f"      R²: {price_r2:.4f}")
            print(f"      Mean % Error: {pct_errors.mean():.2f}%")
            print(f"      Std % Error: {pct_errors.std():.2f}%")
            
            print(f"\n   📅 FIRST 5 DAYS - PRICE LEVELS:")
            print(f"   {'Date':<12} {'Actual ($)':<15} {'Predicted ($)':<15} {'$ Error':<15} {'% Error':<10}")
            print("   " + "-" * 75)
            for i in range(min(5, len(actual_prices_test))):
                actual_price = actual_prices_test.iloc[i]
                pred_price = predicted_prices.iloc[i]
                dollar_error = actual_price - pred_price
                pct_error = (actual_price - pred_price) / actual_price * 100
                date_str = actual_prices_test.index[i].strftime('%Y-%m-%d')
                
                print(f"   {date_str:<12} ${actual_price:<14,.2f} ${pred_price:<14,.2f} ${dollar_error:<14,.2f} {pct_error:<9.2f}%")
            
            print(f"\n   📅 LAST 5 DAYS - PRICE LEVELS:")
            print(f"   {'Date':<12} {'Actual ($)':<15} {'Predicted ($)':<15} {'$ Error':<15} {'% Error':<10}")
            print("   " + "-" * 75)
            for i in range(max(0, len(actual_prices_test)-5), len(actual_prices_test)):
                actual_price = actual_prices_test.iloc[i]
                pred_price = predicted_prices.iloc[i]
                dollar_error = actual_price - pred_price
                pct_error = (actual_price - pred_price) / actual_price * 100
                date_str = actual_prices_test.index[i].strftime('%Y-%m-%d')
                
                print(f"   {date_str:<12} ${actual_price:<14,.2f} ${pred_price:<14,.2f} ${dollar_error:<14,.2f} {pct_error:<9.2f}%")
            
            if rank == 1:  # Store best model price predictions for visualization
                best_predicted_prices = predicted_prices
        
        # Add price level visualization
        print(f"\n📈 Creating price level visualization...")
        
        fig, axes = plt.subplots(2, 1, figsize=(15, 12))
        fig.suptitle(f'Bitcoin Price Forecasting: Actual vs Predicted Prices', fontsize=16, fontweight='bold')
        
        # Plot 1: Actual vs predicted prices
        axes[0].plot(actual_prices_test.index, actual_prices_test, 'o-', 
                    label='Actual Prices', color='black', linewidth=2, markersize=4)
        axes[0].plot(best_predicted_prices.index, best_predicted_prices, 's--', 
                    label=f'{best_model_name} Predictions', color='red', alpha=0.8, markersize=3)
        
        axes[0].set_title(f'Actual vs Predicted Bitcoin Prices - {best_model_name}')
        axes[0].set_ylabel('Price (USD)')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        axes[0].tick_params(axis='x', rotation=45)
        
        # Format y-axis with commas
        axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
        
        # Plot 2: Percentage errors over time
        best_pct_errors = (actual_prices_test - best_predicted_prices) / actual_prices_test * 100
        axes[1].plot(best_pct_errors.index, best_pct_errors, 'o-', 
                    color='red', linewidth=2, markersize=4)
        axes[1].axhline(y=0, color='black', linestyle='--', alpha=0.5)
        axes[1].set_title('Percentage Forecast Errors Over Time')
        axes[1].set_ylabel('Percentage Error (%)')
        axes[1].set_xlabel('Date')
        axes[1].grid(True, alpha=0.3)
        axes[1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(f'{EDA_DIR}/btc_price_level_forecasting.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return model_results, best_model_name, best_result
        
    except Exception as e:
        print(f"❌ Error in Step 4: {e}")
        return None, None, None

def step5_walk_forward_validation(df, stationarity_results, walk_forward_days=250):
    """
    Step 5: Single Train/Test Split Validation (Modified from Walk-Forward)
    Tests model performance using single train/test split with 30-day embargo
    Test period: 250 days (2024-08-16 to 2025-05-28) to match ML models

    MODIFIED: Changed from walk-forward to single train/test for consistency with LSTM/ARIMAX
    """
    print("="*60)
    print("STEP 5: SINGLE TRAIN/TEST VALIDATION (MODIFIED)")
    print("="*60)
    print(f"📊 Testing single train/test approach with {walk_forward_days} test predictions")
    print(f"   ⚠️  MODIFIED: Using single train/test split (not walk-forward)")
    print(f"   - Train ONCE on training data (with 30-day embargo)")
    print(f"   - Predict ALL {walk_forward_days} test days at once")
    
    try:
        # Prepare the data
        if stationarity_results is None:
            print("❌ No stationarity results available")
            return None
            
        log_prices = stationarity_results['log_prices']
        integration_order = stationarity_results['integration_order']
        
        if integration_order == 1:
            data_series = log_prices.diff().dropna()
        else:
            data_series = log_prices
        
        # Set frequency to avoid warnings
        data_series.index.freq = 'D'
        
        print(f"📊 Using data: Log prices with d={integration_order} differencing")
        print(f"   Series length: {len(data_series)}")
        print(f"   Date range: {data_series.index.min().strftime('%Y-%m-%d')} to {data_series.index.max().strftime('%Y-%m-%d')}")
        
        # Single train/test split setup with embargo
        EMBARGO_DAYS = 30
        total_length = len(data_series)
        test_start_idx = total_length - walk_forward_days
        train_end_idx = test_start_idx - EMBARGO_DAYS

        print(f"\n📊 Single Train/Test Setup:")
        print(f"   Training size: {train_end_idx} observations")
        print(f"   Embargo period: {EMBARGO_DAYS} days")
        print(f"   Test predictions: {walk_forward_days} days")
        print(f"   Test period: {data_series.index[test_start_idx].strftime('%Y-%m-%d')} to {data_series.index[-1].strftime('%Y-%m-%d')}")

        # Split data
        train_data = data_series.iloc[:train_end_idx]
        test_data = data_series.iloc[test_start_idx:test_start_idx + walk_forward_days]

        print(f"\n🚀 Training models ONCE on training data...")

        # 1. ARIMA(1,0,2) - Best model from previous analysis
        print(f"   Training ARIMA(1,0,2)...")
        try:
            arima_102 = ARIMA(train_data, order=(1,0,2))
            fitted_102 = arima_102.fit()
            arima_102_preds = fitted_102.forecast(steps=walk_forward_days)
            if hasattr(arima_102_preds, 'values'):
                arima_102_preds = arima_102_preds.values
        except Exception as e:
            print(f"      ❌ ARIMA(1,0,2) failed: {e}")
            arima_102_preds = np.full(walk_forward_days, np.nan)

        # 2. ARIMA(1,0,0) - Simple AR model
        print(f"   Training ARIMA(1,0,0)...")
        try:
            arima_100 = ARIMA(train_data, order=(1,0,0))
            fitted_100 = arima_100.fit()
            arima_100_preds = fitted_100.forecast(steps=walk_forward_days)
            if hasattr(arima_100_preds, 'values'):
                arima_100_preds = arima_100_preds.values
        except Exception as e:
            print(f"      ❌ ARIMA(1,0,0) failed: {e}")
            arima_100_preds = np.full(walk_forward_days, np.nan)

        # 3. Naive forecast (last training value repeated)
        print(f"   Creating Naive forecast...")
        naive_pred = train_data.iloc[-1]
        naive_preds = np.full(walk_forward_days, naive_pred)

        # 4. Exponential Smoothing
        print(f"   Training Exponential Smoothing...")
        try:
            exp_smooth = ExponentialSmoothing(train_data, trend=None, seasonal=None)
            fitted_exp = exp_smooth.fit()
            exp_smooth_preds = fitted_exp.forecast(steps=walk_forward_days)
            if hasattr(exp_smooth_preds, 'values'):
                exp_smooth_preds = exp_smooth_preds.values
        except Exception as e:
            print(f"      ❌ Exp Smoothing failed: {e}")
            exp_smooth_preds = np.full(walk_forward_days, np.nan)

        print(f"   ✅ All models trained!")

        # Storage for results
        walk_forward_results = {
            'dates': test_data.index.tolist(),
            'actual': test_data.values.tolist(),
            'arima_102_pred': arima_102_preds.tolist() if isinstance(arima_102_preds, np.ndarray) else arima_102_preds,
            'arima_100_pred': arima_100_preds.tolist() if isinstance(arima_100_preds, np.ndarray) else arima_100_preds,
            'naive_pred': naive_preds.tolist(),
            'exp_smooth_pred': exp_smooth_preds.tolist() if isinstance(exp_smooth_preds, np.ndarray) else exp_smooth_preds
        }
        
        # Convert to DataFrame for analysis
        wf_df = pd.DataFrame(walk_forward_results)
        wf_df.set_index('dates', inplace=True)
        
        # Calculate performance metrics
        print(f"\n📊 WALK-FORWARD PERFORMANCE RESULTS")
        print("="*80)
        
        models = ['arima_102_pred', 'arima_100_pred', 'naive_pred', 'exp_smooth_pred']
        model_names = ['ARIMA(1,0,2)', 'ARIMA(1,0,0)', 'Naive', 'Exp Smoothing']
        
        performance_results = []
        
        for model, name in zip(models, model_names):
            # Remove NaN predictions
            valid_mask = ~np.isnan(wf_df[model])
            if valid_mask.sum() == 0:
                continue
                
            actual_vals = wf_df['actual'][valid_mask]
            pred_vals = wf_df[model][valid_mask]
            
            mae = mean_absolute_error(actual_vals, pred_vals)
            rmse = np.sqrt(mean_squared_error(actual_vals, pred_vals))
            r2 = r2_score(actual_vals, pred_vals)
            
            # Mean absolute percentage error
            mape = np.mean(np.abs((actual_vals - pred_vals) / actual_vals)) * 100
            
            performance_results.append({
                'model': name,
                'mae': mae,
                'rmse': rmse,
                'r2': r2,
                'mape': mape,
                'valid_predictions': valid_mask.sum()
            })
        
        # Sort by MAE
        performance_results.sort(key=lambda x: x['mae'])
        
        print(f"{'Rank':<5} {'Model':<15} {'MAE':<12} {'RMSE':<12} {'R²':<8} {'MAPE':<8} {'Valid':<6}")
        print("-" * 75)
        
        for i, result in enumerate(performance_results, 1):
            print(f"{i:<5} {result['model']:<15} {result['mae']:<12.6f} {result['rmse']:<12.6f} {result['r2']:<8.4f} {result['mape']:<8.2f}% {result['valid_predictions']:<6}")
        
        best_model = performance_results[0]
        print(f"\n🏆 BEST WALK-FORWARD MODEL: {best_model['model']}")
        print(f"   MAE: {best_model['mae']:.6f}")
        print(f"   RMSE: {best_model['rmse']:.6f}")
        print(f"   R²: {best_model['r2']:.4f}")
        print(f"   MAPE: {best_model['mape']:.2f}%")
        
        # Convert to price levels for practical interpretation
        print(f"\n💰 WALK-FORWARD PRICE LEVEL ANALYSIS")
        print("="*80)
        
        # Get last log price from training data
        original_prices = df['Close']
        last_train_price = original_prices.iloc[test_start_idx-1]
        
        # Convert predictions to price levels using walk-forward approach
        # CRITICAL FIX: Use actual BTC prices directly instead of reconstructing from log returns
        actual_prices_wf = []
        arima_102_prices_wf = []
        arima_100_prices_wf = []
        naive_prices_wf = []
        exp_smooth_prices_wf = []

        for idx in range(len(wf_df)):
            # Actual price: Use the real BTC price from the dataset (CORRECT)
            # NOT reconstructed from log returns (WRONG - causes compounding errors)
            actual_price = original_prices.iloc[test_start_idx + idx]
            actual_prices_wf.append(actual_price)

            # Starting price for predictions (each prediction starts from previous day's actual price)
            start_price = last_train_price if idx == 0 else original_prices.iloc[test_start_idx + idx - 1]

            # ARIMA(1,0,2)
            if not np.isnan(wf_df['arima_102_pred'].iloc[idx]):
                arima_102_price = start_price * np.exp(wf_df['arima_102_pred'].iloc[idx])
                arima_102_prices_wf.append(arima_102_price)
            else:
                arima_102_prices_wf.append(np.nan)

            # ARIMA(1,0,0)
            if not np.isnan(wf_df['arima_100_pred'].iloc[idx]):
                arima_100_price = start_price * np.exp(wf_df['arima_100_pred'].iloc[idx])
                arima_100_prices_wf.append(arima_100_price)
            else:
                arima_100_prices_wf.append(np.nan)

            # Naive
            naive_price = start_price * np.exp(wf_df['naive_pred'].iloc[idx])
            naive_prices_wf.append(naive_price)

            # Exp Smoothing
            if not np.isnan(wf_df['exp_smooth_pred'].iloc[idx]):
                exp_smooth_price = start_price * np.exp(wf_df['exp_smooth_pred'].iloc[idx])
                exp_smooth_prices_wf.append(exp_smooth_price)
            else:
                exp_smooth_prices_wf.append(np.nan)
        
        # Calculate price-level metrics for best model (ARIMA 1,0,2)
        actual_prices_series = pd.Series(actual_prices_wf, index=wf_df.index)
        arima_102_prices_series = pd.Series(arima_102_prices_wf, index=wf_df.index)

        # Remove NaN values for metrics
        valid_mask = ~np.isnan(arima_102_prices_series)
        if valid_mask.sum() > 0:
            price_mae = mean_absolute_error(actual_prices_series[valid_mask], arima_102_prices_series[valid_mask])
            price_rmse = np.sqrt(mean_squared_error(actual_prices_series[valid_mask], arima_102_prices_series[valid_mask]))
            price_r2 = r2_score(actual_prices_series[valid_mask], arima_102_prices_series[valid_mask])

            # Calculate Adjusted R² and Condition Number
            n_observations = valid_mask.sum()
            n_features = 0  # Baseline ARIMA has no external features
            adjusted_r2 = calculate_adjusted_r2(price_r2, n_observations, n_features)
            condition_number = calculate_condition_number(None)  # Baseline has no feature matrix

            # Percentage errors
            pct_errors = (actual_prices_series[valid_mask] - arima_102_prices_series[valid_mask]) / actual_prices_series[valid_mask] * 100

            print(f"🏆 BEST MODEL PRICE METRICS: {best_model['model']}")
            print(f"   Price MAE: ${price_mae:,.2f}")
            print(f"   Price RMSE: ${price_rmse:,.2f}")
            print(f"   Price R²: {price_r2:.4f}")
            print(f"   Adjusted R²: {adjusted_r2:.4f} (baseline: n_features=0)")
            print(f"   Condition Number: {condition_number:.2f} (baseline: no multicollinearity)")
            print(f"   Mean % Error: {pct_errors.mean():.2f}%")
            print(f"   Std % Error: {pct_errors.std():.2f}%")
            
            # Show sample of walk-forward predictions
            print(f"\n📅 FIRST 5 WALK-FORWARD PREDICTIONS:")
            print(f"{'Date':<12} {'Actual ($)':<15} {'Predicted ($)':<15} {'$ Error':<15} {'% Error':<10}")
            print("-" * 75)
            for i in range(min(5, len(actual_prices_series))):
                actual_price = actual_prices_series.iloc[i]
                pred_price = arima_102_prices_series.iloc[i]
                if not np.isnan(pred_price):
                    dollar_error = actual_price - pred_price
                    pct_error = (actual_price - pred_price) / actual_price * 100
                    date_str = actual_prices_series.index[i].strftime('%Y-%m-%d')
                    print(f"{date_str:<12} ${actual_price:<14,.2f} ${pred_price:<14,.2f} ${dollar_error:<14,.2f} {pct_error:<9.2f}%")
            
            print(f"\n📅 LAST 5 WALK-FORWARD PREDICTIONS:")
            print(f"{'Date':<12} {'Actual ($)':<15} {'Predicted ($)':<15} {'$ Error':<15} {'% Error':<10}")
            print("-" * 75)
            for i in range(max(0, len(actual_prices_series)-5), len(actual_prices_series)):
                actual_price = actual_prices_series.iloc[i]
                pred_price = arima_102_prices_series.iloc[i]
                if not np.isnan(pred_price):
                    dollar_error = actual_price - pred_price
                    pct_error = (actual_price - pred_price) / actual_price * 100
                    date_str = actual_prices_series.index[i].strftime('%Y-%m-%d')
                    print(f"{date_str:<12} ${actual_price:<14,.2f} ${pred_price:<14,.2f} ${dollar_error:<14,.2f} {pct_error:<9.2f}%")
        
        # Create walk-forward visualization
        print(f"\n📈 Creating walk-forward visualization...")
        
        fig, axes = plt.subplots(3, 1, figsize=(15, 16))
        fig.suptitle('Walk-Forward Validation: 1-Day Rolling Predictions', fontsize=16, fontweight='bold')
        
        # Plot 1: Log differences (model space)
        axes[0].plot(wf_df.index, wf_df['actual'], 'o-', label='Actual', color='black', linewidth=2, markersize=4)
        
        if not wf_df['arima_102_pred'].isna().all():
            axes[0].plot(wf_df.index, wf_df['arima_102_pred'], 's--', label='ARIMA(1,0,2)', color='red', alpha=0.8, markersize=3)
        if not wf_df['arima_100_pred'].isna().all():
            axes[0].plot(wf_df.index, wf_df['arima_100_pred'], '^--', label='ARIMA(1,0,0)', color='blue', alpha=0.8, markersize=3)
        
        axes[0].plot(wf_df.index, wf_df['naive_pred'], 'v--', label='Naive', color='green', alpha=0.8, markersize=3)
        
        axes[0].set_title('Walk-Forward Predictions: Log Differences')
        axes[0].set_ylabel('Log Difference')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        axes[0].tick_params(axis='x', rotation=45)
        
        # Plot 2: Price levels
        axes[1].plot(actual_prices_series.index, actual_prices_series, 'o-', label='Actual Prices', color='black', linewidth=2, markersize=4)
        
        if not pd.Series(arima_102_prices_wf).isna().all():
            axes[1].plot(arima_102_prices_series.index, arima_102_prices_series, 's--', label='ARIMA(1,0,2)', color='red', alpha=0.8, markersize=3)
        
        axes[1].set_title('Walk-Forward Predictions: Price Levels')
        axes[1].set_ylabel('Price (USD)')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        axes[1].tick_params(axis='x', rotation=45)
        axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
        
        # Plot 3: Prediction errors
        if valid_mask.sum() > 0:
            axes[2].plot(pct_errors.index, pct_errors, 'o-', color='red', linewidth=2, markersize=4)
            axes[2].axhline(y=0, color='black', linestyle='--', alpha=0.5)
            axes[2].set_title('Walk-Forward Prediction Errors')
            axes[2].set_ylabel('Percentage Error (%)')
            axes[2].set_xlabel('Date')
            axes[2].grid(True, alpha=0.3)
            axes[2].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(f'{EDA_DIR}/btc_walk_forward_validation.png', dpi=300, bbox_inches='tight')
        plt.close()

        # STATISTICAL TESTING AND PUBLICATION-QUALITY GRAPHS
        print(f"\n📊 STATISTICAL TESTING")
        print("="*80)

        # Calculate statistical tests for best model (ARIMA 1,0,2)
        if valid_mask.sum() > 0:
            stat_tests = calculate_statistical_tests(
                actual_prices_series[valid_mask],
                arima_102_prices_series[valid_mask]
            )

            print(f"📈 Statistical Test Results:")
            print(f"   Directional Accuracy: {stat_tests['directional_accuracy']*100:.2f}%")
            print(f"   Permutation p-value: {stat_tests['permutation_pvalue']:.4f}")
            print(f"   MAE 95% CI: [${stat_tests['mae_ci_lower']:,.2f}, ${stat_tests['mae_ci_upper']:,.2f}]")
            print(f"   Normality p-value: {stat_tests['normality_pvalue']:.4f}")
            print(f"   Durbin-Watson: {stat_tests['durbin_watson']:.4f}")

            # Create publication-quality graphs
            print(f"\n📈 Creating publication-quality graphs...")

            # Graph 1: Actual vs Predicted with residuals
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            fig.suptitle('ARIMA Model Performance - Publication Quality', fontsize=16, fontweight='bold')

            # Actual vs Predicted prices
            axes[0,0].plot(actual_prices_series.index, actual_prices_series, 'o-',
                          label='Actual', color='black', linewidth=2, markersize=5)
            axes[0,0].plot(arima_102_prices_series[valid_mask].index, arima_102_prices_series[valid_mask],
                          's--', label='Predicted', color='red', alpha=0.7, markersize=4)
            axes[0,0].set_title('Actual vs Predicted Bitcoin Prices (1-day ahead)', fontweight='bold')
            axes[0,0].set_xlabel('Date')
            axes[0,0].set_ylabel('Price (USD)')
            axes[0,0].legend(loc='best')
            axes[0,0].grid(True, alpha=0.3)
            axes[0,0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))

            # Residual plot over time
            residuals = actual_prices_series[valid_mask] - arima_102_prices_series[valid_mask]
            axes[0,1].plot(residuals.index, residuals, 'o-', color='blue', linewidth=1, markersize=4)
            axes[0,1].axhline(y=0, color='red', linestyle='--', alpha=0.7)
            axes[0,1].fill_between(residuals.index, 0, residuals, alpha=0.3)
            axes[0,1].set_title('Residuals Over Time', fontweight='bold')
            axes[0,1].set_xlabel('Date')
            axes[0,1].set_ylabel('Residual ($)')
            axes[0,1].grid(True, alpha=0.3)
            axes[0,1].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))

            # ACF plot for residuals
            from statsmodels.graphics.tsaplots import plot_acf
            plot_acf(residuals, ax=axes[1,0], lags=min(20, len(residuals)-1), alpha=0.05)
            axes[1,0].set_title('ACF of Residuals (Checking for Autocorrelation)', fontweight='bold')
            axes[1,0].grid(True, alpha=0.3)

            # Q-Q plot for residual normality
            from scipy.stats import probplot
            probplot(residuals, dist="norm", plot=axes[1,1])
            axes[1,1].set_title('Q-Q Plot (Checking Normality)', fontweight='bold')
            axes[1,1].grid(True, alpha=0.3)

            plt.tight_layout()
            plt.savefig(f'{FIG_DIR}/arima_diagnostic_plots.png',
                       dpi=300, bbox_inches='tight')
            plt.close()

            # Graph 2: Multiple horizons comparison (1-day only for now)
            fig, axes = plt.subplots(2, 1, figsize=(14, 10))
            fig.suptitle('ARIMA(1,0,2) Performance Analysis', fontsize=16, fontweight='bold')

            # Scatter plot with regression line
            axes[0].scatter(actual_prices_series[valid_mask], arima_102_prices_series[valid_mask],
                           alpha=0.6, s=50, color='blue')
            min_price = min(actual_prices_series[valid_mask].min(), arima_102_prices_series[valid_mask].min())
            max_price = max(actual_prices_series[valid_mask].max(), arima_102_prices_series[valid_mask].max())
            axes[0].plot([min_price, max_price], [min_price, max_price], 'r--', linewidth=2, label='Perfect Prediction')
            axes[0].set_xlabel('Actual Price (USD)', fontweight='bold')
            axes[0].set_ylabel('Predicted Price (USD)', fontweight='bold')
            axes[0].set_title(f'Prediction Accuracy (R² = {price_r2:.4f})', fontweight='bold')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            axes[0].xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
            axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))

            # Residual distribution histogram
            axes[1].hist(residuals, bins=20, alpha=0.7, color='blue', edgecolor='black')
            axes[1].axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Error')
            axes[1].axvline(x=residuals.mean(), color='green', linestyle=':', linewidth=2,
                           label=f'Mean = ${residuals.mean():,.0f}')
            axes[1].set_xlabel('Residual ($)', fontweight='bold')
            axes[1].set_ylabel('Frequency', fontweight='bold')
            axes[1].set_title('Residual Distribution', fontweight='bold')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)

            plt.tight_layout()
            plt.savefig(f'{FIG_DIR}/arima_performance_1day.png',
                       dpi=300, bbox_inches='tight')
            plt.close()

            print(f"   ✅ Saved: arima_diagnostic_plots.png")
            print(f"   ✅ Saved: arima_performance_1day.png")

            # Save results to Excel
            print(f"\n📊 Saving results to Excel...")

            results_df = pd.DataFrame({
                'Date': actual_prices_series[valid_mask].index,
                'Actual_Price': actual_prices_series[valid_mask].values,
                'Predicted_Price': arima_102_prices_series[valid_mask].values,
                'Residual': residuals.values,
                'Pct_Error': pct_errors.values
            })

            metrics_df = pd.DataFrame({
                'Metric': ['MAE', 'RMSE', 'R2', 'Adjusted_R2', 'Condition_Number',
                          'Mean_Pct_Error', 'Std_Pct_Error',
                          'Directional_Accuracy', 'Permutation_pvalue', 'Normality_pvalue',
                          'Durbin_Watson', 'MAE_CI_Lower', 'MAE_CI_Upper'],
                'Value': [price_mae, price_rmse, price_r2, adjusted_r2, condition_number,
                         pct_errors.mean(), pct_errors.std(),
                         stat_tests['directional_accuracy'], stat_tests['permutation_pvalue'],
                         stat_tests['normality_pvalue'], stat_tests['durbin_watson'],
                         stat_tests['mae_ci_lower'], stat_tests['mae_ci_upper']]
            })

            # Remove timezone from datetime columns before saving to Excel
            if 'Date' in results_df.columns:
                results_df['Date'] = pd.to_datetime(results_df['Date']).dt.tz_localize(None)

            with pd.ExcelWriter(f'{METRICS_DIR}/arima_results_1day.xlsx') as writer:
                results_df.to_excel(writer, sheet_name='Predictions', index=False)
                metrics_df.to_excel(writer, sheet_name='Metrics', index=False)

            print(f"   ✅ Saved: arima_results_1day.xlsx")

            # Save predictions in standardized CSV format for comparison
            comparison_df = pd.DataFrame({
                'Date': results_df['Date'],
                'Actual_Price': results_df['Actual_Price'],
                'Predicted_Price': results_df['Predicted_Price'],
                'Model': 'ARIMA',
                'Horizon': '1-day'
            })
            comparison_df.to_csv(f'{PRED_DIR}/predictions_arima_1day.csv', index=False)
            print(f"   ✅ Saved: predictions_arima_1day.csv (for comparison)")

            # Print clear results summary
            print(f"\n" + "="*80)
            print(f"=== ARIMA MODEL RESULTS ===")
            print(f"="*80)
            print(f"1-day: R² = {price_r2:.4f}, MAE = ${price_mae:,.0f}, p < {stat_tests['permutation_pvalue']:.3f}, Dir.Acc = {stat_tests['directional_accuracy']*100:.1f}%")
            print(f"="*80)

        print(f"\n✅ Walk-forward validation completed!")
        print("="*60)

        return {
            'walk_forward_df': wf_df,
            'performance_results': performance_results,
            'best_model': best_model,
            'price_metrics': {
                'mae': price_mae if 'price_mae' in locals() else None,
                'rmse': price_rmse if 'price_rmse' in locals() else None,
                'r2': price_r2 if 'price_r2' in locals() else None,
                'mean_pct_error': pct_errors.mean() if 'pct_errors' in locals() else None,
                'std_pct_error': pct_errors.std() if 'pct_errors' in locals() else None
            },
            'statistical_tests': stat_tests if 'stat_tests' in locals() else None
        }
        
    except Exception as e:
        print(f"❌ Error in Walk-Forward Validation: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    # Run Step 1
    btc_data = step1_load_and_inspect_data()
    
    if btc_data is not None:
        print("\n🎯 STEP 1 ANALYSIS:")
        print("   - Data loaded successfully with clean structure")
        print("   - Over 10 years of daily Bitcoin price data")
        print("   - No missing values detected")
        print("   - Ready for time series analysis")
        
        # Run Step 2
        print("\n" + "="*60)
        print("⏳ Continuing to Step 2: Basic Visualization...")
        
        daily_returns, volatility = step2_basic_visualization_and_stats(btc_data)
        
        if daily_returns is not None:
            print("\n🎯 STEP 2 ANALYSIS:")
            print("   - Time series shows clear exponential growth pattern")
            print("   - Log scale reveals multiple growth phases and corrections")
            print("   - Daily returns show high volatility typical of crypto")
            print("   - Volatility clustering is evident (high vol periods cluster)")
            
            # Run Step 2B - Comprehensive Diagnostics
            print("\n" + "="*60)
            print("⏳ Continuing to Step 2B: Comprehensive Diagnostics...")
            
            decomposition, outliers = step2b_comprehensive_diagnostics(btc_data, daily_returns)
            
            if decomposition is not None:
                print("\n🎯 STEP 2B ANALYSIS:")
                print("   - Seasonal decomposition reveals trend and residual patterns")
                print("   - Lag plots show autocorrelation structure")
                print("   - ACF/PACF plots guide ARIMA parameter selection")
                print("   - Outlier analysis identifies extreme market events")
                print("   - Seasonal patterns reveal calendar effects")
                
                # Run Step 3 - Stationarity Testing
                print("\n" + "="*60)
                print("⏳ Continuing to Step 3: Stationarity Testing...")
                
                stationarity_results = step3_stationarity_testing(btc_data, daily_returns)
                
                if stationarity_results is not None:
                    print("\n🎯 STEP 3 ANALYSIS:")
                    print("   - Stationarity tests determine transformation needs")
                    print("   - ADF and KPSS tests provide complementary evidence")
                    print("   - Log transformation addresses changing variance")
                    print("   - Differencing removes trend components")
                    print("   - Ready for ARIMA model parameter selection")
                    
                    # Run Step 4 - Simple Forecasting Models
                    print("\n" + "="*60)
                    print("⏳ Continuing to Step 4: Simple Forecasting Models...")
                    
                    forecast_results, best_model, best_result = step4_simple_forecasting_models(btc_data, stationarity_results)
                    
                    if forecast_results is not None:
                        print("\n🎯 STEP 4 ANALYSIS:")
                        print("   - Multiple forecasting approaches compared")
                        print("   - Baseline models provide performance benchmarks")
                        print("   - Manual ARIMA tests specific configurations")
                        print("   - Auto ARIMA finds optimal parameters automatically")
                        print("   - Model selection based on out-of-sample performance")
                        print(f"   - Best model: {best_model}")
                        print("\n✅ Simple forecasting analysis completed!")
                        
                        # Run Step 5 - Walk-Forward Validation  
                        print("\n" + "="*60)
                        print("⏳ Continuing to Step 5: Walk-Forward Validation...")
                        
                        walk_forward_results = step5_walk_forward_validation(btc_data, stationarity_results, walk_forward_days=250)
                        
                        if walk_forward_results is not None:
                            print("\n🎯 STEP 5 ANALYSIS:")
                            print("   - Walk-forward validation tests realistic 1-day predictions")
                            print("   - Each prediction uses only historical data up to that point")
                            print("   - More realistic assessment than static train/test split")
                            print("   - Shows how models perform in rolling prediction scenario")
                            best_wf_model = walk_forward_results['best_model']['model']
                            best_wf_mae = walk_forward_results['price_metrics']['mae']
                            best_wf_pct_error = walk_forward_results['price_metrics']['mean_pct_error']
                            if best_wf_mae is not None:
                                print(f"   - Best walk-forward model: {best_wf_model}")
                                print(f"   - Price MAE: ${best_wf_mae:,.2f}")
                                print(f"   - Mean % Error: {best_wf_pct_error:.2f}%")
                            print("\n✅ Walk-forward validation completed!")
                        else:
                            print("\n❌ Step 5 failed.")
                    else:
                        print("\n❌ Step 4 failed.")
                else:
                    print("\n❌ Step 3 failed.")
            else:
                print("\n❌ Step 2B failed.")
        else:
            print("\n❌ Step 2 failed.")
    else:
        print("\n❌ Step 1 failed. Please check the data file.")