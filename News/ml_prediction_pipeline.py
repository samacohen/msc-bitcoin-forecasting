"""
Machine Learning Bitcoin Prediction Pipeline
Comprehensive ML analysis using engineered news sentiment features
Includes classification for multiple time horizons and price transformations
"""

# CRITICAL: Set matplotlib backend BEFORE any pyplot imports
# This prevents Tkinter threading issues when saving figures
import matplotlib
matplotlib.use('Agg')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit, cross_val_score, BaseCrossValidator
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, classification_report, confusion_matrix,
                             roc_curve, precision_recall_curve, auc)
from sklearn.feature_selection import SelectKBest, f_classif, RFE
import joblib
from copy import deepcopy
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils.dataframe import dataframe_to_rows
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from scipy import stats
from statsmodels.stats.stattools import durbin_watson
from scipy.stats import shapiro
import os

# All relative paths below (processed/, plots/, Results/, ml_results/) resolve against this folder
BASE_DIR = Path(__file__).resolve().parent
os.chdir(BASE_DIR)

# Set random seed for reproducibility
np.random.seed(42)


class PurgedTimeSeriesSplit(BaseCrossValidator):
    """
    Purged Time Series Split with Embargoing for Financial Data
    
    Implements purging and embargoing to prevent look-ahead bias in financial time series:
    - Purging: Removes training samples that are too close to test samples
    - Embargoing: Creates a gap between training and test periods
    """
    
    def __init__(self, n_splits=5, embargo_td=3, pct_embargo=0.0):
        """
        Parameters:
        -----------
        n_splits : int, default=5
            Number of splits
        embargo_td : int, default=3  
            Embargo period in time units (days)
        pct_embargo : float, default=0.0
            Embargo as percentage of test set size (alternative to embargo_td)
        """
        self.n_splits = n_splits
        self.embargo_td = embargo_td
        self.pct_embargo = pct_embargo
    
    def split(self, X, y=None, groups=None):
        """
        Generate indices to split data into training and test set
        """
        n_samples = len(X)
        if n_samples <= self.n_splits:
            raise ValueError(f"Cannot have number of splits={self.n_splits} greater than samples={n_samples}")
        
        # Calculate test size for each fold
        test_size = n_samples // self.n_splits
        
        for i in range(self.n_splits):
            # Test indices
            test_start = i * test_size
            test_end = test_start + test_size
            if i == self.n_splits - 1:  # Last fold gets remaining samples
                test_end = n_samples
            
            test_indices = list(range(test_start, test_end))
            
            # Calculate embargo
            if self.pct_embargo > 0:
                embargo = int(len(test_indices) * self.pct_embargo)
            else:
                embargo = self.embargo_td
            
            # Training indices (before test set, with embargo gap)
            train_end = max(0, test_start - embargo)
            train_indices = list(range(0, train_end))
            
            # Purging: Remove training samples that are too close to test
            # (This is already handled by the embargo, but we can add additional purging logic)
            purge_buffer = max(1, embargo // 2)  # Additional purge buffer
            train_indices = [idx for idx in train_indices if idx < test_start - embargo - purge_buffer]
            
            # Skip if insufficient training data
            if len(train_indices) < 10:  # Minimum training samples
                continue
                
            yield np.array(train_indices), np.array(test_indices)
    
    def get_n_splits(self, X=None, y=None, groups=None):
        """Returns the number of splitting iterations"""
        return self.n_splits

class BitcoinMLPredictor:
    """Machine Learning Bitcoin Price Prediction using News Sentiment"""
    
    def __init__(self, analysis_file: str, market_data_file: str = "processed/combined_data_cleaned.csv"):
        """
        Initialize ML predictor
        
        Args:
            analysis_file: Path to _analysis Excel file 
            market_data_file: Path to combined market data CSV
        """
        self.analysis_file = analysis_file
        self.market_data_file = market_data_file
        self.analysis_df = None
        self.market_df = None
        self.merged_df = None
        
        # ML components
        self.feature_columns = []
        self.models = {}
        self.scalers = {}
        self.results = {}
        self.selected_features = {}  # Store selected features for each model
        self.train_test_results = {}  # Store train/test split results
        self.confusion_matrices = {}  # Store confusion matrices
        
        # Target definitions
        self.time_horizons = [1, 3, 7]
        self.price_types = ['normal', 'log', 'pct']

        #self.time_horizons = [1]
        #self.price_types = ['normal', 'log', 'pct']
        
        # Statistical testing results
        self.statistical_results = {}
        self.roc_data = {}  # Store ROC curve data
        self.pr_data = {}   # Store Precision-Recall curve data

        # Output directories for thesis
        self.images_dir = BASE_DIR / "Results" / "figures"
        self.results_dir = BASE_DIR / "Results"

        # Create output directories
        self.setup_directories()

    def setup_directories(self):
        """Create organized directory structure for ML outputs"""
        base_dir = Path("ml_results")

        subdirs = [
            "models", "plots", "reports", "feature_importance"
        ]

        for subdir in subdirs:
            (base_dir / subdir).mkdir(parents=True, exist_ok=True)

        # Create thesis output directories
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)

        print("Created ML output directories")
    
    def load_and_prepare_data(self):
        """Load and prepare data with feature engineering"""
        print("📊 Loading and preparing data...")
        
        # Load analysis data
        try:
            self.analysis_df = pd.read_excel(self.analysis_file)
            print(f"  ✅ Loaded analysis data: {len(self.analysis_df)} rows")
        except Exception as e:
            raise Exception(f"Failed to load analysis file: {e}")
            
        # Load market data
        try:
            self.market_df = pd.read_csv(self.market_data_file)
            print(f"  ✅ Loaded market data: {len(self.market_df)} rows")
        except Exception as e:
            raise Exception(f"Failed to load market data: {e}")
        
        # Convert date columns and remove timezone info
        if 'Date' in self.market_df.columns:
            self.market_df['Date'] = pd.to_datetime(self.market_df['Date']).dt.tz_localize(None)
        if 'date' in self.analysis_df.columns:
            self.analysis_df['date'] = pd.to_datetime(self.analysis_df['date']).dt.tz_localize(None)
            
        # Merge datasets
        print("🔗 Merging datasets...")
        btc_data = self.market_df[['Date', 'BTC']].copy()
        btc_data.columns = ['date', 'btc_price']
        
        self.merged_df = pd.merge(
            self.analysis_df, 
            btc_data, 
            on='date', 
            how='inner'
        )
        
        print(f"  ✅ Merged data: {len(self.merged_df)} rows")
        
        if len(self.merged_df) == 0:
            raise Exception("No matching dates found between datasets")
    
    def engineer_features(self):
        """Apply the same feature engineering from analysis script"""
        print("🔧 Engineering features...")
        
        # Sort by date for time series features
        self.merged_df = self.merged_df.sort_values('date').reset_index(drop=True)
        
        # Create price transformations
        self.merged_df['btc_log_price'] = np.log(self.merged_df['btc_price'])
        self.merged_df['btc_pct_change'] = self.merged_df['btc_price'].pct_change() * 100
        
        # Apply the same feature engineering as analysis script
        self._create_all_engineered_features()
        
        # Add comprehensive time-aware features (same as analysis script)
        self._create_time_aware_features()
        
        # Keep only numeric features
        self._select_numeric_features()
        
        print(f"  ✅ Feature engineering complete: {len(self.feature_columns)} features")
    
    def _create_all_engineered_features(self):
        """Create all engineered features (same as analysis script)"""
        
        # 1. Rolling/momentum features
        key_features = ['sentiment_direction', 'impact_magnitude', 'certainty_level', 'attention_weight']
        for feature in key_features:
            if feature in self.merged_df.columns:
                self.merged_df[f'{feature}_3d_ma'] = self.merged_df[feature].rolling(3, min_periods=1).mean()
                self.merged_df[f'{feature}_5d_ma'] = self.merged_df[feature].rolling(5, min_periods=1).mean()
                self.merged_df[f'{feature}_momentum_3d'] = (
                    self.merged_df[feature] - self.merged_df[f'{feature}_3d_ma']
                )
                self.merged_df[f'{feature}_volatility_3d'] = self.merged_df[feature].rolling(3, min_periods=1).std()
        
        # 2. Article count momentum
        if 'total_articles' in self.merged_df.columns:
            self.merged_df['total_articles_3d_ma'] = self.merged_df['total_articles'].rolling(3, min_periods=1).mean()
            self.merged_df['total_articles_momentum'] = (
                self.merged_df['total_articles'] - self.merged_df['total_articles_3d_ma']
            )
        
        # 3. Composite sentiment scores
        if 'sentiment_direction' in self.merged_df.columns and 'impact_magnitude' in self.merged_df.columns:
            self.merged_df['sentiment_strength'] = (
                self.merged_df['sentiment_direction'] * self.merged_df['impact_magnitude'] / 10
            )
        
        # 4. Binary sentiment indicators
        if 'sentiment_direction' in self.merged_df.columns:
            self.merged_df['is_bullish'] = (self.merged_df['sentiment_direction'] > 0).astype(int)
            self.merged_df['is_bearish'] = (self.merged_df['sentiment_direction'] < 0).astype(int)
            self.merged_df['is_very_bullish'] = (self.merged_df['sentiment_direction'] >= 5).astype(int)
            self.merged_df['is_very_bearish'] = (self.merged_df['sentiment_direction'] <= -5).astype(int)
        
        # 5. Impact combinations
        if 'impact_scope' in self.merged_df.columns and 'impact_magnitude' in self.merged_df.columns:
            self.merged_df['direct_btc_high_impact'] = (
                (self.merged_df['impact_scope'] == 1) & (self.merged_df['impact_magnitude'] >= 7)
            ).astype(int)
            self.merged_df['crypto_medium_impact'] = (
                (self.merged_df['impact_scope'] == 2) & (self.merged_df['impact_magnitude'] >= 5)
            ).astype(int)
        
        # 6. News category features
        if 'news_category' in self.merged_df.columns:
            categories = {
                'is_regulatory_news': 1, 'is_adoption_news': 2, 'is_technical_news': 3,
                'is_trading_news': 4, 'is_macro_news': 5, 'is_other_crypto_news': 6
            }
            for category_name, category_value in categories.items():
                self.merged_df[category_name] = (self.merged_df['news_category'] == category_value).astype(int)
        
        # 7. Relevance combinations
        relevance_cols = [col for col in self.merged_df.columns if 'relevance' in col and col != 'avg_financial_relevance']
        if relevance_cols:
            for col in relevance_cols:
                self.merged_df[f'high_{col}'] = (self.merged_df[col] >= 50).astype(int)
            
            if len(relevance_cols) >= 2:
                relevance_matrix = self.merged_df[relevance_cols]
                dominant_relevance = relevance_matrix.idxmax(axis=1)
                for col in relevance_cols:
                    self.merged_df[f'dominant_{col}'] = (dominant_relevance == col).astype(int)
        
        # 8. Quality and attention features
        if 'avg_quality_score' in self.merged_df.columns:
            self.merged_df['is_high_quality'] = (self.merged_df['avg_quality_score'] >= 70).astype(int)
        
        if 'attention_weight' in self.merged_df.columns:
            self.merged_df['high_attention'] = (self.merged_df['attention_weight'] >= 0.8).astype(int)
        
        # 9. Binary combinations
        crisis_fields = ['is_breaking_news', 'requires_immediate_attention', 'has_urgent_language']
        crisis_available = [field for field in crisis_fields if field in self.merged_df.columns]
        if crisis_available:
            self.merged_df['crisis_indicator'] = self.merged_df[crisis_available].sum(axis=1)
            self.merged_df['is_crisis_day'] = (self.merged_df['crisis_indicator'] >= 2).astype(int)
        
        # 10. Lag features
        lag_features = ['sentiment_direction', 'impact_magnitude', 'attention_weight']
        for feature in lag_features:
            if feature in self.merged_df.columns:
                self.merged_df[f'{feature}_lag1'] = self.merged_df[feature].shift(1)
        
        # 11. Key binary interactions (top performing ones)
        key_interactions = [
            ('has_percentage', 'dominant_avg_forex_relevance'),
            ('has_percentage', 'high_avg_crypto_relevance'), 
            ('is_high_quality', 'high_attention'),
            ('is_breaking_news', 'is_very_bullish'),
            ('is_high_impact', 'breakthrough_event')
        ]
        
        for field1, field2 in key_interactions:
            if field1 in self.merged_df.columns and field2 in self.merged_df.columns:
                interaction_name = f"{field1[:15]}_X_{field2[:15]}"
                self.merged_df[interaction_name] = (
                    self.merged_df[field1] * self.merged_df[field2]
                ).astype(int)
        
        # Fill NaN values
        feature_cols = [col for col in self.merged_df.columns 
                       if col not in ['date', 'btc_price', 'btc_log_price', 'btc_pct_change']]
        self.merged_df[feature_cols] = self.merged_df[feature_cols].fillna(0)
    
    def _create_time_aware_features(self):
        """Create comprehensive time-aware features for ML to discover temporal patterns"""
        print("  ⏰ Creating time-aware features...")
        
        # Ensure we have a proper datetime index
        self.merged_df = self.merged_df.sort_values('date').reset_index(drop=True)
        
        # 1. BASIC TEMPORAL FEATURES
        self.merged_df['day_of_week'] = self.merged_df['date'].dt.dayofweek  # 0=Monday, 6=Sunday
        self.merged_df['month'] = self.merged_df['date'].dt.month
        self.merged_df['quarter'] = self.merged_df['date'].dt.quarter
        self.merged_df['day_of_month'] = self.merged_df['date'].dt.day
        self.merged_df['week_of_year'] = self.merged_df['date'].dt.isocalendar().week
        self.merged_df['days_since_start'] = (self.merged_df['date'] - self.merged_df['date'].min()).dt.days
        
        # 2. ROLLING PRICE RELATIONSHIPS (Let ML learn when correlations change)
        key_sentiment_fields = ['sentiment_direction', 'sentiment_strength', 'sentiment_direction_btc']
        # Get available sentiment fields
        available_sentiment = [field for field in key_sentiment_fields if field in self.merged_df.columns][:3]
        
        for field in available_sentiment:
            # Rolling correlations (30, 60, 90 day windows)
            for window in [30, 60, 90]:
                if len(self.merged_df) > window:
                    # Calculate rolling correlation
                    rolling_corr = self.merged_df[field].rolling(window, min_periods=window//2).corr(
                        self.merged_df['btc_price']
                    )
                    self.merged_df[f'{field}_btc_corr_{window}d'] = rolling_corr
                    
                    # Correlation change (how correlation is evolving)
                    if window == 30:  # Only for shortest window to avoid too many features
                        corr_change = rolling_corr.diff(7)  # Change over past week
                        self.merged_df[f'{field}_corr_change_7d'] = corr_change
        
        # 3. VOLATILITY REGIME DETECTION (Auto-detected, not manual)
        # Price volatility indicators
        self.merged_df['btc_volatility_7d'] = self.merged_df['btc_pct_change'].rolling(7, min_periods=1).std()
        self.merged_df['btc_volatility_30d'] = self.merged_df['btc_pct_change'].rolling(30, min_periods=1).std()
        
        # Volatility regime indicators (relative to recent history)
        vol_30d = self.merged_df['btc_volatility_30d']
        vol_90d_median = vol_30d.rolling(90, min_periods=30).median()
        self.merged_df['is_high_volatility_regime'] = (vol_30d > vol_90d_median * 1.5).astype(int)
        self.merged_df['is_low_volatility_regime'] = (vol_30d < vol_90d_median * 0.5).astype(int)
        
        # 4-STATE REGIME INDICATORS (High/Low Volatility × Up/Down Trend)
        print("    🎯 Creating 4-state regime indicators...")
        # Use 30-day MA to determine trend direction (up/down) - ensure btc_above_ma_30d exists
        if 'btc_above_ma_30d' not in self.merged_df.columns:
            self.merged_df['btc_above_ma_30d'] = (
                self.merged_df['btc_price'] > self.merged_df['btc_price'].rolling(30).mean()
            ).astype(int)
        
        trend_up_30d = self.merged_df['btc_above_ma_30d']
        high_vol = self.merged_df['is_high_volatility_regime']
        low_vol = self.merged_df['is_low_volatility_regime']
        
        # Create 4 distinct regime states
        self.merged_df['regime_high_vol_up'] = ((high_vol == 1) & (trend_up_30d == 1)).astype(int)
        self.merged_df['regime_high_vol_down'] = ((high_vol == 1) & (trend_up_30d == 0)).astype(int)
        self.merged_df['regime_low_vol_up'] = ((low_vol == 1) & (trend_up_30d == 1)).astype(int)
        self.merged_df['regime_low_vol_down'] = ((low_vol == 1) & (trend_up_30d == 0)).astype(int)
        
        # Create a single categorical regime variable (useful for analysis)
        regime_conditions = [
            (self.merged_df['regime_high_vol_up'] == 1),
            (self.merged_df['regime_high_vol_down'] == 1),
            (self.merged_df['regime_low_vol_up'] == 1),
            (self.merged_df['regime_low_vol_down'] == 1)
        ]
        regime_labels = ['high_vol_up', 'high_vol_down', 'low_vol_up', 'low_vol_down']
        self.merged_df['market_regime_4state'] = np.select(regime_conditions, regime_labels, default='neutral')
        
        print(f"      ✅ Created 4-state regime indicators:")
        print(f"         High Vol Up: {self.merged_df['regime_high_vol_up'].sum()} days")
        print(f"         High Vol Down: {self.merged_df['regime_high_vol_down'].sum()} days")
        print(f"         Low Vol Up: {self.merged_df['regime_low_vol_up'].sum()} days")
        print(f"         Low Vol Down: {self.merged_df['regime_low_vol_down'].sum()} days")
        
        # 4. MOMENTUM AND TREND FEATURES
        # Price momentum over different windows
        for window in [7, 14, 30]:
            self.merged_df[f'btc_momentum_{window}d'] = (
                self.merged_df['btc_price'] / self.merged_df['btc_price'].shift(window) - 1
            ) * 100
        
        # Trend strength (how consistently prices move in one direction)
        self.merged_df['price_trend_strength_7d'] = (
            self.merged_df['btc_pct_change'].rolling(7).apply(
                lambda x: (x > 0).sum() / len(x) if len(x) > 0 else 0.5
            )
        )
        
        # 5. SENTIMENT-PRICE RELATIONSHIP EVOLUTION
        sentiment_field = None
        for field in ['sentiment_direction_btc', 'sentiment_direction', 'sentiment_strength']:
            if field in self.merged_df.columns:
                sentiment_field = field
                break
                
        if sentiment_field:
            # Rolling average sentiment
            self.merged_df['sentiment_ma_30d'] = self.merged_df[sentiment_field].rolling(30, min_periods=1).mean()
            self.merged_df['sentiment_ma_90d'] = self.merged_df[sentiment_field].rolling(90, min_periods=1).mean()
            
            # Sentiment momentum
            self.merged_df['sentiment_momentum_7d'] = (
                self.merged_df['sentiment_ma_30d'] - self.merged_df['sentiment_ma_30d'].shift(7)
            )
            
            # Sentiment vs price direction alignment
            price_direction = (self.merged_df['btc_pct_change'] > 0).astype(int)
            sentiment_direction = (self.merged_df[sentiment_field] > 0).astype(int)
            self.merged_df['sentiment_price_alignment'] = (price_direction == sentiment_direction).astype(int)
            
            # Rolling alignment rate (how often sentiment and price agree)
            self.merged_df['sentiment_price_alignment_30d'] = (
                self.merged_df['sentiment_price_alignment'].rolling(30, min_periods=1).mean()
            )
        
        # 6. NEWS FLOW INTENSITY FEATURES
        if 'total_articles' in self.merged_df.columns:
            # News flow momentum
            self.merged_df['news_flow_7d'] = self.merged_df['total_articles'].rolling(7, min_periods=1).sum()
            self.merged_df['news_flow_30d'] = self.merged_df['total_articles'].rolling(30, min_periods=1).sum()
            
            # News intensity spikes
            news_30d_median = self.merged_df['news_flow_30d'].rolling(90, min_periods=30).median()
            self.merged_df['news_intensity_spike'] = (
                self.merged_df['news_flow_7d'] > news_30d_median * 2
            ).astype(int)
        
        # 7. CYCLICAL FEATURES (Let ML discover weekly/monthly patterns)
        import math
        
        # Weekly cycle
        self.merged_df['week_sin'] = np.sin(2 * math.pi * self.merged_df['day_of_week'] / 7)
        self.merged_df['week_cos'] = np.cos(2 * math.pi * self.merged_df['day_of_week'] / 7)
        
        # Monthly cycle
        self.merged_df['month_sin'] = np.sin(2 * math.pi * self.merged_df['month'] / 12)
        self.merged_df['month_cos'] = np.cos(2 * math.pi * self.merged_df['month'] / 12)
        
        # 8. MARKET REGIME PROXIES (Data-driven, not manual)
        # Trend regime (based on moving averages)
        self.merged_df['btc_above_ma_30d'] = (
            self.merged_df['btc_price'] > self.merged_df['btc_price'].rolling(30).mean()
        ).astype(int)
        self.merged_df['btc_above_ma_90d'] = (
            self.merged_df['btc_price'] > self.merged_df['btc_price'].rolling(90).mean()
        ).astype(int)
        
        # Regime stability (how long in current regime)
        trend_regime = self.merged_df['btc_above_ma_30d']
        regime_changes = trend_regime.diff().fillna(0) != 0
        regime_duration = trend_regime.groupby(regime_changes.cumsum()).cumcount()
        self.merged_df['regime_duration_days'] = regime_duration
        
        print(f"    ✅ Created comprehensive time-aware features for ML")
    
    def _select_numeric_features(self):
        """Select only numeric features for ML"""
        # Skip non-numeric and target columns
        skip_cols = ['date', 'btc_price', 'btc_log_price', 'btc_pct_change']

        # Get numeric columns only
        self.feature_columns = []
        for col in self.merged_df.columns:
            if col not in skip_cols and self.merged_df[col].dtype != 'object':
                self.feature_columns.append(col)

        print(f"  📊 Selected {len(self.feature_columns)} numeric features")

        # Clean data to handle infinity and NaN values
        self._clean_numeric_data()

    def _clean_numeric_data(self):
        """
        Clean numeric data to handle infinity and NaN values.
        This prevents model failures like:
        'Input X contains infinity or a value too large for dtype(float64)'
        """
        print("  🧹 Cleaning numeric data (handling inf/NaN values)...")

        # Get feature columns that are numeric
        feature_cols = [col for col in self.feature_columns
                       if col in self.merged_df.columns]

        if not feature_cols:
            print("    No feature columns to clean")
            return

        # Count problematic values before cleaning
        inf_count = 0
        nan_count = 0

        for col in feature_cols:
            col_data = self.merged_df[col]
            col_inf = np.isinf(col_data).sum() if col_data.dtype in ['float64', 'float32'] else 0
            col_nan = col_data.isna().sum()
            inf_count += col_inf
            nan_count += col_nan

        if inf_count > 0 or nan_count > 0:
            print(f"    ⚠️  Found {inf_count} infinity values and {nan_count} NaN values in features")

        # Clean each feature column
        cleaned_count = 0
        for col in feature_cols:
            if self.merged_df[col].dtype in ['float64', 'float32', 'int64', 'int32']:
                original_values = self.merged_df[col].copy()

                # Step 1: Replace infinities with NaN
                self.merged_df[col] = self.merged_df[col].replace([np.inf, -np.inf], np.nan)

                # Step 2: Fill NaN with 0 (safe default for most features)
                self.merged_df[col] = self.merged_df[col].fillna(0)

                # Step 3: Clip extreme values to prevent overflow
                # Use a reasonable range that won't cause float64 overflow
                self.merged_df[col] = np.clip(self.merged_df[col], -1e10, 1e10)

                # Count changes
                if not original_values.equals(self.merged_df[col]):
                    cleaned_count += 1

        if cleaned_count > 0:
            print(f"    ✅ Cleaned {cleaned_count} columns with problematic values")
        else:
            print(f"    ✅ No problematic values found - data is clean")

        # Verify no problematic values remain
        remaining_issues = 0
        for col in feature_cols:
            if self.merged_df[col].dtype in ['float64', 'float32']:
                remaining_issues += np.isinf(self.merged_df[col]).sum()
                remaining_issues += self.merged_df[col].isna().sum()

        if remaining_issues > 0:
            print(f"    ⚠️  WARNING: {remaining_issues} problematic values still remain!")
        else:
            print(f"    ✅ All infinity/NaN values successfully handled")

    def create_targets(self):
        """Create classification targets for different time horizons and price types"""
        print("🎯 Creating prediction targets...")
        
        target_count = 0
        
        for horizon in self.time_horizons:
            for price_type in self.price_types:
                # Get the appropriate price column
                if price_type == 'normal':
                    price_col = 'btc_price'
                elif price_type == 'log':
                    price_col = 'btc_log_price'
                else:  # pct
                    price_col = 'btc_pct_change'
                
                # Create target based on price type
                if price_type == 'pct':
                    # For pct change, target is whether next period change > 0
                    target_col = f'target_{price_type}_{horizon}d'
                    future_values = self.merged_df[price_col].shift(-horizon)
                    # Only create target where future values exist (not NaN)
                    self.merged_df[target_col] = np.where(
                        future_values.notna(),
                        (future_values > 0).astype(int),
                        np.nan
                    )
                else:
                    # For normal and log, target is whether future price > current price
                    target_col = f'target_{price_type}_{horizon}d'
                    future_values = self.merged_df[price_col].shift(-horizon)
                    # Only create target where future values exist (not NaN)
                    self.merged_df[target_col] = np.where(
                        future_values.notna(),
                        (future_values > self.merged_df[price_col]).astype(int),
                        np.nan
                    )
                
                target_count += 1
        
        # Remove rows with NaN targets (created by forward shifts)
        max_horizon = max(self.time_horizons)
        print(f"  🔍 Before NaN removal: {len(self.merged_df)} rows")
        
        # Check for NaN values in targets
        target_cols = [col for col in self.merged_df.columns if col.startswith('target_')]
        nan_mask = self.merged_df[target_cols].isna().any(axis=1)
        
        print(f"  🔍 Rows with NaN targets: {nan_mask.sum()}")
        
        # Remove rows with any NaN targets
        self.merged_df = self.merged_df[~nan_mask].copy()
        print(f"  🔍 After NaN removal: {len(self.merged_df)} rows")
        
        # Verify no NaN targets remain
        remaining_nans = self.merged_df[target_cols].isna().sum().sum()
        if remaining_nans > 0:
            print(f"  ⚠️  WARNING: {remaining_nans} NaN targets still remain!")
        else:
            print(f"  ✅ All NaN targets removed successfully")
        
        print(f"  ✅ Created {target_count} prediction targets")
        print(f"  📊 Final dataset: {len(self.merged_df)} samples")
    
    def greedy_feature_selection(self, X, y, model, model_key, max_features=50, patience=5):
        """
        Perform greedy forward feature selection
        
        Args:
            X: Feature matrix
            y: Target vector
            model: Sklearn model to use for selection
            model_key: Unique identifier for this model
            max_features: Maximum number of features to select
            patience: Stop if no improvement for this many iterations
        
        Returns:
            selected_features: List of selected feature names
            best_score: Best cross-validation score achieved
        """
        print(f"    🔍 Greedy feature selection for {model_key}...")
        
        # Purged time series cross-validation with embargoing (consistent with final evaluation)
        tscv = PurgedTimeSeriesSplit(n_splits=5, embargo_td=3)  # Same as final evaluation for consistency
        
        # Initialize
        available_features = list(X.columns)
        selected_features = []
        best_score = 0.0
        scores_history = []
        no_improvement_count = 0
        
        # Track selection process
        selection_history = []
        
        for iteration in range(min(max_features, len(available_features))):
            best_feature = None
            best_iteration_score = best_score
            
            # Test each remaining feature
            for feature in available_features:
                # Create candidate feature set
                candidate_features = selected_features + [feature]
                X_candidate = X[candidate_features]
                
                try:
                    # Cross-validate with candidate feature set
                    if 'LinearRegression' in model_key:
                        # For LinearRegression, manually calculate accuracy across folds
                        fold_scores = []
                        for train_idx, test_idx in tscv.split(X_candidate, y):
                            # Split data
                            X_train_fold = X_candidate.iloc[train_idx]
                            X_test_fold = X_candidate.iloc[test_idx]
                            y_train_fold = y.iloc[train_idx]
                            y_test_fold = y.iloc[test_idx]
                            
                            # Train and predict
                            fold_model = deepcopy(model)
                            fold_model.fit(X_train_fold, y_train_fold)
                            predictions = fold_model.predict(X_test_fold)
                            predictions_binary = (predictions > 0.5).astype(int)
                            
                            # Calculate accuracy for this fold
                            fold_accuracy = accuracy_score(y_test_fold, predictions_binary)
                            fold_scores.append(fold_accuracy)
                        
                        score = np.mean(fold_scores)
                    else:
                        cv_scores = cross_val_score(
                            deepcopy(model), X_candidate, y, 
                            cv=tscv, 
                            scoring='accuracy',
                            n_jobs=1  # Avoid nested parallelization
                        )
                        score = cv_scores.mean()
                    
                    # Check if this is the best feature for this iteration
                    if score > best_iteration_score:
                        best_iteration_score = score
                        best_feature = feature
                        
                except Exception as e:
                    # Skip problematic features
                    continue
            
            # Check if we found an improvement
            if best_feature is not None and best_iteration_score > best_score:
                # Add the best feature
                selected_features.append(best_feature)
                available_features.remove(best_feature)
                best_score = best_iteration_score
                no_improvement_count = 0
                
                selection_history.append({
                    'iteration': iteration + 1,
                    'feature': best_feature,
                    'score': best_score,
                    'n_features': len(selected_features)
                })
                
                print(f"      Step {iteration + 1:2d}: Added '{best_feature[:30]}...' (Score: {best_score:.4f}, Total: {len(selected_features)})")
                
            else:
                # No improvement found
                no_improvement_count += 1
                print(f"      Step {iteration + 1:2d}: No improvement found (Patience: {no_improvement_count}/{patience})")
                
                if no_improvement_count >= patience:
                    print(f"      🛑 Early stopping - no improvement for {patience} iterations")
                    break
        
        # Final summary
        print(f"      ✅ Selected {len(selected_features)} features (Best score: {best_score:.4f})")
        
        # Store selection history for this model
        self.results[f"{model_key}_selection_history"] = selection_history
        
        return selected_features, best_score
    
    def train_models(self):
        """Train ML models for all target combinations"""
        print("🤖 Training ML models...")
        
        # Initialize models
        models_config = {
            'RandomForest': RandomForestClassifier(
                n_estimators=100, 
                max_depth=10, 
                min_samples_split=20,
                random_state=42,
                n_jobs=-1
            ),
            'GradientBoosting': GradientBoostingClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42
            ),
            'LogisticRegression': LogisticRegression(
                max_iter=1000,
                random_state=42
            ),
            'LinearRegression': LinearRegression()
        }
        
        # Purged time series cross-validation with embargoing
        tscv = PurgedTimeSeriesSplit(n_splits=5, embargo_td=3)  # 5 splits, 3-day embargo
        
        # Prepare features
        X = self.merged_df[self.feature_columns].copy()
        
        total_models = len(models_config) * len(self.time_horizons) * len(self.price_types)
        model_count = 0
        
        for horizon in self.time_horizons:
            for price_type in self.price_types:
                target_col = f'target_{price_type}_{horizon}d'
                y = self.merged_df[target_col].copy()
                
                print(f"\n  📈 Training models for {price_type} price, {horizon}-day horizon...")
                print(f"     Target distribution: {y.value_counts().to_dict()}")
                
                # Skip if target has insufficient variation
                if len(y.unique()) < 2:
                    print(f"     ⚠️  Skipping - insufficient target variation")
                    continue
                
                for model_name, model in models_config.items():
                    model_key = f"{model_name}_{price_type}_{horizon}d"
                    
                    try:
                        # Prepare features for greedy selection
                        X_for_selection = X.copy()
                        
                        # Scale features for LogisticRegression and LinearRegression during selection
                        if model_name in ['LogisticRegression', 'LinearRegression']:
                            scaler = StandardScaler()
                            X_scaled = pd.DataFrame(
                                scaler.fit_transform(X_for_selection),
                                columns=X_for_selection.columns,
                                index=X_for_selection.index
                            )
                            self.scalers[model_key] = scaler
                            selection_model = deepcopy(model)
                        else:
                            X_scaled = X_for_selection
                            selection_model = deepcopy(model)
                        
                        # Perform greedy feature selection
                        selected_features, best_cv_score = self.greedy_feature_selection(
                            X_scaled, y, selection_model, model_key,
                            max_features=15,  # Reduced limit for speed
                            patience=2        # Stop if no improvement for 2 iterations
                        )
                        
                        if len(selected_features) == 0:
                            if model_name == 'LinearRegression':
                                # For LinearRegression, fallback to top 5 features by correlation
                                print(f"     🔄 {model_name}: No greedy features found, using top 5 correlated features")
                                feature_correlations = X_for_selection.corrwith(y).abs().sort_values(ascending=False)
                                selected_features = feature_correlations.head(5).index.tolist()
                                print(f"     📊 Using fallback features: {selected_features}")
                            else:
                                print(f"     ❌ {model_name}: No features selected")
                                continue
                        
                        # Store selected features
                        self.selected_features[model_key] = selected_features
                        
                        # Train final model with selected features only
                        if model_name in ['LogisticRegression', 'LinearRegression']:
                            X_final = X_scaled[selected_features]
                        else:
                            X_final = X[selected_features]
                        
                        # Final cross-validation with selected features
                        if model_name == 'LinearRegression':
                            # For LinearRegression, manually calculate accuracy across folds
                            final_cv_scores = []
                            for train_idx, test_idx in tscv.split(X_final, y):
                                # Split data
                                X_train_fold = X_final.iloc[train_idx]
                                X_test_fold = X_final.iloc[test_idx]
                                y_train_fold = y.iloc[train_idx]
                                y_test_fold = y.iloc[test_idx]
                                
                                # Train and predict
                                fold_model = deepcopy(model)
                                fold_model.fit(X_train_fold, y_train_fold)
                                predictions = fold_model.predict(X_test_fold)
                                predictions_binary = (predictions > 0.5).astype(int)
                                
                                # Calculate accuracy for this fold
                                fold_accuracy = accuracy_score(y_test_fold, predictions_binary)
                                final_cv_scores.append(fold_accuracy)
                            
                            final_cv_scores = np.array(final_cv_scores)
                        else:
                            final_cv_scores = cross_val_score(
                                deepcopy(model), X_final, y,
                                cv=tscv,
                                scoring='accuracy',
                                n_jobs=-1
                            )
                        
                        # Train final model
                        final_model = deepcopy(model)
                        final_model.fit(X_final, y)
                        
                        # Store results
                        self.models[model_key] = final_model
                        self.results[model_key] = {
                            'cv_mean': final_cv_scores.mean(),
                            'cv_std': final_cv_scores.std(),
                            'cv_scores': final_cv_scores,
                            'greedy_cv_score': best_cv_score,
                            'n_selected_features': len(selected_features),
                            'selected_features': selected_features,
                            'model_name': model_name,
                            'price_type': price_type,
                            'horizon': horizon,
                            'target_col': target_col,
                            'n_samples': len(y),
                            'positive_rate': y.mean()
                        }
                        
                        model_count += 1
                        print(f"     ✅ {model_name}: CV Accuracy = {final_cv_scores.mean():.3f} ± {final_cv_scores.std():.3f} ({len(selected_features)} features)")
                        
                    except Exception as e:
                        print(f"     ❌ {model_name} failed: {e}")
        
        print(f"\n  🎯 Successfully trained {model_count}/{total_models} models")
    
    def evaluate_models_temporal_split(self, train_ratio=0.8):
        """Evaluate models using temporal 80/20 split"""
        print(f"📊 Evaluating models with {int(train_ratio*100)}%/{int((1-train_ratio)*100)}% temporal split...")
        
        # Prepare features
        X = self.merged_df[self.feature_columns].copy()
        
        # Sort by date to ensure temporal order
        sorted_df = self.merged_df.sort_values('date').reset_index(drop=True)
        
        # Calculate split point for 80/20 temporal split
        split_idx = int(len(sorted_df) * train_ratio)
        
        # Create temporal split masks
        train_mask = sorted_df.index < split_idx
        test_mask = sorted_df.index >= split_idx
        
        train_dates = sorted_df[train_mask]['date']
        test_dates = sorted_df[test_mask]['date']
        
        # Check if we have both training and testing data
        if train_mask.sum() == 0:
            raise ValueError(f"No training data found")
        if test_mask.sum() == 0:
            raise ValueError(f"No testing data found")
        
        print(f"  📅 Training period: {train_dates.min().strftime('%Y-%m-%d')} to {train_dates.max().strftime('%Y-%m-%d')}")
        print(f"  📅 Testing period: {test_dates.min().strftime('%Y-%m-%d')} to {test_dates.max().strftime('%Y-%m-%d')}")
        print(f"  📊 Training samples: {train_mask.sum()}, Testing samples: {test_mask.sum()}")
        print(f"  📊 Training/Testing ratio: {int(train_mask.sum() / len(sorted_df) * 100)}% / {int(test_mask.sum() / len(sorted_df) * 100)}%")
        
        evaluation_results = []
        
        for horizon in self.time_horizons:
            for price_type in self.price_types:
                target_col = f'target_{price_type}_{horizon}d'
                y = self.merged_df[target_col].copy()
                
                print(f"\n  📈 Evaluating {price_type} price, {horizon}-day horizon...")
                
                # Split data by temporal masks (using sorted data indices)
                X_sorted = X.reindex(sorted_df.index)
                y_sorted = y.reindex(sorted_df.index)
                X_train, X_test = X_sorted[train_mask], X_sorted[test_mask]
                y_train, y_test = y_sorted[train_mask], y_sorted[test_mask]
                
                for model_name in ['RandomForest', 'GradientBoosting', 'LogisticRegression', 'LinearRegression']:
                    model_key = f"{model_name}_{price_type}_{horizon}d"
                    
                    if model_key not in self.selected_features:
                        continue
                    
                    try:
                        # Get selected features from the CV training
                        selected_features = self.selected_features[model_key]
                        
                        # Create a NEW model with same config and retrain on temporal training data only
                        if model_name == 'RandomForest':
                            fresh_model = RandomForestClassifier(
                                n_estimators=100, max_depth=10, min_samples_split=20,
                                random_state=42, n_jobs=-1
                            )
                        elif model_name == 'GradientBoosting':
                            fresh_model = GradientBoostingClassifier(
                                n_estimators=100, max_depth=6, learning_rate=0.1,
                                random_state=42
                            )
                        elif model_name == 'LogisticRegression':
                            fresh_model = LogisticRegression(max_iter=1000, random_state=42)
                        else:  # LinearRegression
                            fresh_model = LinearRegression()
                        
                        # Prepare data with selected features and retrain model
                        if model_name in ['LogisticRegression', 'LinearRegression']:
                            # Create new scaler and fit on training data only
                            fresh_scaler = StandardScaler()
                            X_train_scaled = pd.DataFrame(
                                fresh_scaler.fit_transform(X_train),
                                columns=X_train.columns,
                                index=X_train.index
                            )
                            X_test_scaled = pd.DataFrame(
                                fresh_scaler.transform(X_test),
                                columns=X_test.columns,
                                index=X_test.index
                            )
                            X_train_final = X_train_scaled[selected_features]
                            X_test_final = X_test_scaled[selected_features]
                        else:
                            X_train_final = X_train[selected_features]
                            X_test_final = X_test[selected_features]
                        
                        # Train fresh model on temporal training data only
                        fresh_model.fit(X_train_final, y_train)
                        
                        # Make predictions
                        if model_name == 'LinearRegression':
                            # For LinearRegression, predict continuous values then threshold
                            y_pred_continuous = fresh_model.predict(X_test_final)
                            y_pred = (y_pred_continuous > 0.5).astype(int)
                            # For AUC calculation, use continuous predictions as probabilities
                            y_pred_proba = y_pred_continuous
                        else:
                            y_pred = fresh_model.predict(X_test_final)
                            y_pred_proba = fresh_model.predict_proba(X_test_final)[:, 1]
                        
                        # Calculate metrics
                        accuracy = accuracy_score(y_test, y_pred)
                        precision = precision_score(y_test, y_pred, zero_division=0)
                        recall = recall_score(y_test, y_pred, zero_division=0)
                        f1 = f1_score(y_test, y_pred, zero_division=0)
                        try:
                            auc_score = roc_auc_score(y_test, y_pred_proba)
                            # Calculate and store ROC curve data
                            fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
                            self.roc_data[model_key] = {
                                'fpr': fpr,
                                'tpr': tpr,
                                'thresholds': thresholds,
                                'auc': auc_score
                            }
                        except:
                            auc_score = 0.5

                        # Generate confusion matrix
                        cm = confusion_matrix(y_test, y_pred)
                        self.confusion_matrices[model_key] = {
                            'matrix': cm,
                            'y_test': y_test,
                            'y_pred': y_pred,
                            'y_pred_proba': y_pred_proba,
                            'accuracy': accuracy
                        }
                        
                        # Store results
                        result = {
                            'model_key': model_key,
                            'model_name': model_name,
                            'price_type': price_type,
                            'horizon': horizon,
                            'accuracy': accuracy,
                            'precision': precision,
                            'recall': recall,
                            'f1_score': f1,
                            'auc': auc_score,
                            'n_selected_features': len(selected_features),
                            'selected_features': selected_features,
                            'train_samples': len(y_train),
                            'test_samples': len(y_test),
                            'test_positive_rate': y_test.mean(),
                            'confusion_matrix': cm.tolist()
                        }
                        
                        evaluation_results.append(result)
                        self.train_test_results[model_key] = result
                        
                        print(f"     ✅ {model_name}: Accuracy = {accuracy:.3f}, Precision = {precision:.3f}, Recall = {recall:.3f} ({len(selected_features)} features)")
                        
                    except Exception as e:
                        print(f"     ❌ {model_name} evaluation failed: {e}")
        
        return pd.DataFrame(evaluation_results)
    
    def evaluate_models(self):
        """Evaluate and compare all trained models"""
        print("📊 Evaluating model performance...")
        
        # Create results summary
        results_summary = []
        
        for model_key, result in self.results.items():
            # Skip selection history entries
            if 'selection_history' in model_key:
                continue
                
            results_summary.append({
                'model_key': model_key,
                'model_name': result['model_name'],
                'price_type': result['price_type'],
                'horizon': result['horizon'],
                'cv_accuracy': result['cv_mean'],
                'cv_std': result['cv_std'],
                'greedy_cv_score': result.get('greedy_cv_score', 0),
                'n_selected_features': result.get('n_selected_features', 0),
                'n_samples': result['n_samples'],
                'positive_rate': result['positive_rate']
            })
        
        results_df = pd.DataFrame(results_summary)
        results_df = results_df.sort_values('cv_accuracy', ascending=False)
        
        # Save results
        results_df.to_excel('ml_results/model_performance_summary.xlsx', index=False)
        
        # Print top performers
        print("\n🏆 Top 10 Model Performances:")
        for _, row in results_df.head(10).iterrows():
            print(f"  {row['model_key']:35} Accuracy: {row['cv_accuracy']:.3f} ± {row['cv_std']:.3f} ({int(row['n_selected_features'])} features)")
        
        # Analyze by categories
        print("\n📊 Performance by Category:")
        
        # By model type
        print("\n  By Model Type:")
        model_avg = results_df.groupby('model_name')['cv_accuracy'].agg(['mean', 'std']).round(3)
        for model_name, row in model_avg.iterrows():
            print(f"    {model_name:20}: {row['mean']:.3f} ± {row['std']:.3f}")
        
        # By price type
        print("\n  By Price Type:")
        price_avg = results_df.groupby('price_type')['cv_accuracy'].agg(['mean', 'std']).round(3)
        for price_type, row in price_avg.iterrows():
            print(f"    {price_type:20}: {row['mean']:.3f} ± {row['std']:.3f}")
        
        # By horizon
        print("\n  By Time Horizon:")
        horizon_avg = results_df.groupby('horizon')['cv_accuracy'].agg(['mean', 'std']).round(3)
        for horizon, row in horizon_avg.iterrows():
            print(f"    {horizon}-day:              {row['mean']:.3f} ± {row['std']:.3f}")
        
        return results_df
    
    def analyze_feature_importance(self):
        """Analyze feature importance from tree-based models"""
        print("🔍 Analyzing feature importance...")
        
        # Get RandomForest models for feature importance
        rf_models = {k: v for k, v in self.models.items() if 'RandomForest' in k}
        
        if not rf_models:
            print("  ⚠️  No RandomForest models found for feature importance")
            return
        
        # Aggregate feature importance across all RF models (using selected features)
        all_feature_importances = {}
        model_count = 0
        
        for model_key, model in rf_models.items():
            if model_key in self.selected_features:
                selected_features = self.selected_features[model_key]
                importances = model.feature_importances_
                
                # Store importance for each selected feature
                for i, feature in enumerate(selected_features):
                    if feature not in all_feature_importances:
                        all_feature_importances[feature] = []
                    all_feature_importances[feature].append(importances[i])
                
                model_count += 1
        
        # Calculate average importance for each feature
        feature_importance_avg = {}
        for feature, importance_list in all_feature_importances.items():
            feature_importance_avg[feature] = sum(importance_list) / len(importance_list)
        
        # Convert to Series and sort
        feature_importance_avg = pd.Series(feature_importance_avg).sort_values(ascending=False)
        
        if len(feature_importance_avg) == 0:
            print("  ⚠️  No feature importances to analyze")
            return None
        
        # Save feature importance
        feature_importance_df = pd.DataFrame({
            'feature': feature_importance_avg.index,
            'importance': feature_importance_avg.values
        })
        feature_importance_df.to_excel('ml_results/feature_importance.xlsx', index=False)
        
        # Print top features
        print(f"\n🏆 Top {min(20, len(feature_importance_avg))} Most Important Features:")
        for i, (feature, importance) in enumerate(feature_importance_avg.head(20).items()):
            print(f"  {i+1:2d}. {feature:35} {importance:.4f}")
        
        return feature_importance_df
    
    def analyze_selected_features(self):
        """Analyze which features are selected most frequently across models"""
        print("🔍 Analyzing feature selection patterns...")
        
        # Count feature selections across all models
        feature_counts = {}
        total_models = 0
        
        for model_key, selected_features in self.selected_features.items():
            total_models += 1
            for feature in selected_features:
                feature_counts[feature] = feature_counts.get(feature, 0) + 1
        
        if total_models == 0:
            print("  ⚠️  No selected features found")
            return
        
        # Convert to DataFrame and sort
        feature_selection_df = pd.DataFrame([
            {
                'feature': feature,
                'selection_count': count,
                'selection_rate': count / total_models
            }
            for feature, count in feature_counts.items()
        ])
        feature_selection_df = feature_selection_df.sort_values('selection_count', ascending=False)
        
        # Save feature selection analysis
        feature_selection_df.to_excel('ml_results/feature_selection_analysis.xlsx', index=False)
        
        # Print most frequently selected features
        print(f"\n🏆 Most Frequently Selected Features (across {total_models} models):")
        for i, (_, row) in enumerate(feature_selection_df.head(20).iterrows()):
            print(f"  {i+1:2d}. {row['feature']:35} Selected in {row['selection_count']:2d}/{total_models} models ({row['selection_rate']:.1%})")
        
        # Analyze selection by model type
        print("\n📊 Average Features Selected by Model Type:")
        model_types = {}
        for model_key, selected_features in self.selected_features.items():
            model_type = model_key.split('_')[0]  # Extract model name
            if model_type not in model_types:
                model_types[model_type] = []
            model_types[model_type].append(len(selected_features))
        
        for model_type, feature_counts in model_types.items():
            avg_features = sum(feature_counts) / len(feature_counts)
            print(f"  {model_type:20}: {avg_features:.1f} features on average")
        
        return feature_selection_df
    
    def generate_comprehensive_report(self):
        """Generate comprehensive Excel report with all results"""
        print("📋 Generating comprehensive report...")
        
        # Create workbook
        wb = Workbook()
        wb.remove(wb.active)  # Remove default sheet
        
        # 1. Model Performance Summary
        if hasattr(self, 'temporal_results') and self.temporal_results is not None:
            ws_performance = wb.create_sheet("Model Performance")
            
            # Sort by accuracy
            sorted_results = self.temporal_results.sort_values('accuracy', ascending=False)
            
            # Add headers
            headers = ['Rank', 'Model', 'Price Type', 'Horizon', 'Accuracy', 'Precision', 
                      'Recall', 'F1 Score', 'AUC', 'Features Used', 'Test Samples']
            ws_performance.append(headers)
            
            # Style headers
            for col in range(1, len(headers) + 1):
                cell = ws_performance.cell(1, col)
                cell.font = Font(bold=True)
                cell.fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
                cell.font = Font(color="FFFFFF", bold=True)
            
            # Add data
            for rank, (_, row) in enumerate(sorted_results.iterrows(), 1):
                ws_performance.append([
                    rank,
                    row['model_name'],
                    row['price_type'],
                    f"{row['horizon']} days",
                    f"{row['accuracy']:.4f}",
                    f"{row['precision']:.4f}",
                    f"{row['recall']:.4f}",
                    f"{row['f1_score']:.4f}",
                    f"{row['auc']:.4f}",
                    row['n_selected_features'],
                    row['test_samples']
                ])
            
            # Auto-adjust column widths
            for column in ws_performance.columns:
                max_length = 0
                column_letter = column[0].column_letter
                for cell in column:
                    try:
                        if len(str(cell.value)) > max_length:
                            max_length = len(str(cell.value))
                    except:
                        pass
                adjusted_width = min(max_length + 2, 50)
                ws_performance.column_dimensions[column_letter].width = adjusted_width
        
        # 2. Selected Features by Model
        ws_features = wb.create_sheet("Selected Features")
        ws_features.append(['Model', 'Price Type', 'Horizon', 'Accuracy', 'Feature Rank', 'Feature Name'])
        
        # Style headers
        for col in range(1, 7):
            cell = ws_features.cell(1, col)
            cell.font = Font(bold=True)
            cell.fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
            cell.font = Font(color="FFFFFF", bold=True)
        
        # Add feature details for each model
        if hasattr(self, 'temporal_results') and self.temporal_results is not None:
            for _, row in self.temporal_results.sort_values('accuracy', ascending=False).iterrows():
                model_key = row['model_key']
                for rank, feature in enumerate(row['selected_features'], 1):
                    ws_features.append([
                        row['model_name'],
                        row['price_type'],
                        f"{row['horizon']} days",
                        f"{row['accuracy']:.4f}",
                        rank,
                        feature
                    ])
        
        # Auto-adjust column widths
        for column in ws_features.columns:
            max_length = 0
            column_letter = column[0].column_letter
            for cell in column:
                try:
                    if len(str(cell.value)) > max_length:
                        max_length = len(str(cell.value))
                except:
                    pass
            adjusted_width = min(max_length + 2, 50)
            ws_features.column_dimensions[column_letter].width = adjusted_width
        
        # 3. Feature Selection Frequency
        if hasattr(self, 'feature_selection_df') and self.feature_selection_df is not None:
            ws_freq = wb.create_sheet("Feature Frequency")
            
            # Add headers
            ws_freq.append(['Rank', 'Feature Name', 'Times Selected', 'Selection Rate'])
            
            # Style headers
            for col in range(1, 5):
                cell = ws_freq.cell(1, col)
                cell.font = Font(bold=True)
                cell.fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
                cell.font = Font(color="FFFFFF", bold=True)
            
            # Add data
            for rank, (_, row) in enumerate(self.feature_selection_df.iterrows(), 1):
                ws_freq.append([
                    rank,
                    row['feature'],
                    row['selection_count'],
                    f"{row['selection_rate']:.1%}"
                ])
            
            # Auto-adjust column widths
            for column in ws_freq.columns:
                max_length = 0
                column_letter = column[0].column_letter
                for cell in column:
                    try:
                        if len(str(cell.value)) > max_length:
                            max_length = len(str(cell.value))
                    except:
                        pass
                adjusted_width = min(max_length + 2, 50)
                ws_freq.column_dimensions[column_letter].width = adjusted_width
        
        # 4. Confusion Matrices
        ws_confusion = wb.create_sheet("Confusion Matrices")
        ws_confusion.append(['Model', 'Price Type', 'Horizon', 'Accuracy', 'True Neg', 'False Pos', 'False Neg', 'True Pos'])
        
        # Style headers
        for col in range(1, 9):
            cell = ws_confusion.cell(1, col)
            cell.font = Font(bold=True)
            cell.fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
            cell.font = Font(color="FFFFFF", bold=True)
        
        # Add confusion matrix data
        for model_key, cm_data in self.confusion_matrices.items():
            model_parts = model_key.split('_')
            model_name = model_parts[0]
            price_type = model_parts[1]
            horizon = model_parts[2]
            
            cm = cm_data['matrix']
            accuracy = cm_data['accuracy']
            
            # Extract confusion matrix values
            tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
            
            ws_confusion.append([
                model_name,
                price_type,
                horizon,
                f"{accuracy:.4f}",
                tn, fp, fn, tp
            ])
        
        # Auto-adjust column widths
        for column in ws_confusion.columns:
            max_length = 0
            column_letter = column[0].column_letter
            for cell in column:
                try:
                    if len(str(cell.value)) > max_length:
                        max_length = len(str(cell.value))
                except:
                    pass
            adjusted_width = min(max_length + 2, 15)
            ws_confusion.column_dimensions[column_letter].width = adjusted_width
        
        # 5. Data Summary
        ws_summary = wb.create_sheet("Data Summary")
        
        # Add summary information
        summary_data = [
            ['Bitcoin ML Prediction Report', ''],
            ['Generated on', datetime.now().strftime('%Y-%m-%d %H:%M:%S')],
            ['', ''],
            ['Data Overview', ''],
            ['Total samples', len(self.merged_df)],
            ['Training samples (80%)', int(len(self.merged_df) * 0.8)],
            ['Testing samples (20%)', len(self.merged_df) - int(len(self.merged_df) * 0.8)],
            ['Date range', f"{self.merged_df['date'].min().strftime('%Y-%m-%d')} to {self.merged_df['date'].max().strftime('%Y-%m-%d')}"],
            ['Original features', len(self.feature_columns)],
            ['', ''],
            ['Model Configuration', ''],
            ['Algorithms tested', 'RandomForest, GradientBoosting, LogisticRegression, LinearRegression'],
            ['Time horizons', '1, 3, 7 days'],
            ['Price types', 'normal, log, pct'],
            ['Total models trained', len(self.models)],
            ['Feature selection method', 'Greedy forward selection'],
            ['Validation method', '80/20 temporal split'],
        ]
        
        for row_data in summary_data:
            ws_summary.append(row_data)
        
        # Style the summary
        ws_summary.cell(1, 1).font = Font(size=16, bold=True)
        ws_summary.cell(1, 1).fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
        ws_summary.cell(1, 1).font = Font(color="FFFFFF", bold=True, size=16)
        
        for row in [4, 11]:  # Section headers
            ws_summary.cell(row, 1).font = Font(bold=True, size=14)
            ws_summary.cell(row, 1).fill = PatternFill(start_color="D9E2F3", end_color="D9E2F3", fill_type="solid")
        
        # Auto-adjust column widths
        ws_summary.column_dimensions['A'].width = 30
        ws_summary.column_dimensions['B'].width = 30
        
        # Save the workbook
        report_filename = 'ml_results/comprehensive_bitcoin_ml_report.xlsx'
        wb.save(report_filename)
        print(f"  ✅ Comprehensive report saved: {report_filename}")
        
        return report_filename
    
    def save_models(self):
        """Save trained models and scalers"""
        print("💾 Saving trained models...")
        
        for model_key, model in self.models.items():
            joblib.dump(model, f'ml_results/models/{model_key}.pkl')
        
        for scaler_key, scaler in self.scalers.items():
            joblib.dump(scaler, f'ml_results/models/{scaler_key}_scaler.pkl')

        print(f"  Saved {len(self.models)} models and {len(self.scalers)} scalers")

    def perform_statistical_tests(self, n_permutations=1000, n_bootstrap=1000):
        """
        Perform comprehensive statistical significance testing.

        This includes:
        - Permutation tests for classification accuracy/F1
        - Bootstrap confidence intervals for all metrics
        - Cross-validation stability analysis

        Args:
            n_permutations: Number of permutations for permutation test
            n_bootstrap: Number of bootstrap resamples for confidence intervals

        Returns:
            DataFrame with statistical test results
        """
        print(f"\nPerforming statistical significance testing...")
        print(f"  Permutation test: {n_permutations} shuffles")
        print(f"  Bootstrap CI: {n_bootstrap} resamples")

        statistical_results = []

        for model_key, result in self.train_test_results.items():
            print(f"  Testing {model_key}...")

            y_true = result.get('y_test', None)
            y_pred = result.get('y_pred', None)

            # Get from confusion_matrices if not in train_test_results
            if y_true is None and model_key in self.confusion_matrices:
                y_true = self.confusion_matrices[model_key]['y_test']
                y_pred = self.confusion_matrices[model_key]['y_pred']

            if y_true is None or y_pred is None:
                print(f"    Skipping {model_key} - missing predictions")
                continue

            y_true = np.array(y_true)
            y_pred = np.array(y_pred)

            # Calculate observed metrics
            observed_accuracy = accuracy_score(y_true, y_pred)
            observed_precision = precision_score(y_true, y_pred, zero_division=0)
            observed_recall = recall_score(y_true, y_pred, zero_division=0)
            observed_f1 = f1_score(y_true, y_pred, zero_division=0)

            # 1. PERMUTATION TEST for accuracy
            permuted_accuracies = []
            for _ in range(n_permutations):
                y_shuffled = np.random.permutation(y_true)
                perm_acc = accuracy_score(y_shuffled, y_pred)
                permuted_accuracies.append(perm_acc)

            permuted_accuracies = np.array(permuted_accuracies)
            p_value_accuracy = np.mean(permuted_accuracies >= observed_accuracy)

            # Permutation test for F1
            permuted_f1s = []
            for _ in range(n_permutations):
                y_shuffled = np.random.permutation(y_true)
                perm_f1 = f1_score(y_shuffled, y_pred, zero_division=0)
                permuted_f1s.append(perm_f1)

            permuted_f1s = np.array(permuted_f1s)
            p_value_f1 = np.mean(permuted_f1s >= observed_f1)

            # 2. BOOTSTRAP CONFIDENCE INTERVALS
            n_samples = len(y_true)
            bootstrap_metrics = {
                'accuracy': [], 'precision': [], 'recall': [], 'f1': []
            }

            for _ in range(n_bootstrap):
                # Bootstrap resample with replacement
                indices = np.random.choice(n_samples, n_samples, replace=True)
                y_true_boot = y_true[indices]
                y_pred_boot = y_pred[indices]

                # Calculate metrics for this bootstrap sample
                bootstrap_metrics['accuracy'].append(accuracy_score(y_true_boot, y_pred_boot))
                bootstrap_metrics['precision'].append(precision_score(y_true_boot, y_pred_boot, zero_division=0))
                bootstrap_metrics['recall'].append(recall_score(y_true_boot, y_pred_boot, zero_division=0))
                bootstrap_metrics['f1'].append(f1_score(y_true_boot, y_pred_boot, zero_division=0))

            # Calculate 95% confidence intervals
            ci_accuracy = np.percentile(bootstrap_metrics['accuracy'], [2.5, 97.5])
            ci_precision = np.percentile(bootstrap_metrics['precision'], [2.5, 97.5])
            ci_recall = np.percentile(bootstrap_metrics['recall'], [2.5, 97.5])
            ci_f1 = np.percentile(bootstrap_metrics['f1'], [2.5, 97.5])

            # 3. CV STABILITY (from training phase)
            cv_scores = self.results.get(model_key, {}).get('cv_scores', [])
            cv_mean = np.mean(cv_scores) if len(cv_scores) > 0 else 0
            cv_std = np.std(cv_scores) if len(cv_scores) > 0 else 0

            # 4. DURBIN-WATSON TEST for autocorrelation in prediction errors
            prediction_errors = (y_true != y_pred).astype(int)
            dw_stat = durbin_watson(prediction_errors)
            # DW ~ 2 indicates no autocorrelation, <1 or >3 indicates significant autocorrelation
            dw_interpretation = "No autocorrelation" if 1.5 <= dw_stat <= 2.5 else "Possible autocorrelation"

            # 5. DIRECTIONAL ACCURACY BREAKDOWN
            # True positives (correctly predicted UP)
            tp = np.sum((y_true == 1) & (y_pred == 1))
            # True negatives (correctly predicted DOWN)
            tn = np.sum((y_true == 0) & (y_pred == 0))
            # False positives (predicted UP, was DOWN)
            fp = np.sum((y_true == 0) & (y_pred == 1))
            # False negatives (predicted DOWN, was UP)
            fn = np.sum((y_true == 1) & (y_pred == 0))

            # Calculate class-specific accuracies
            up_accuracy = tp / (tp + fn) if (tp + fn) > 0 else 0  # Recall for UP class
            down_accuracy = tn / (tn + fp) if (tn + fp) > 0 else 0  # Recall for DOWN class

            # Store results
            stat_result = {
                'model_key': model_key,
                'model_name': result.get('model_name', model_key.split('_')[0]),
                'price_type': result.get('price_type', ''),
                'horizon': result.get('horizon', ''),

                # Observed metrics
                'accuracy': observed_accuracy,
                'precision': observed_precision,
                'recall': observed_recall,
                'f1_score': observed_f1,

                # Directional accuracy breakdown
                'up_accuracy': up_accuracy,
                'down_accuracy': down_accuracy,
                'true_positives': tp,
                'true_negatives': tn,
                'false_positives': fp,
                'false_negatives': fn,

                # Permutation test p-values
                'p_value_accuracy': p_value_accuracy,
                'p_value_f1': p_value_f1,

                # Bootstrap 95% CIs
                'accuracy_ci_lower': ci_accuracy[0],
                'accuracy_ci_upper': ci_accuracy[1],
                'precision_ci_lower': ci_precision[0],
                'precision_ci_upper': ci_precision[1],
                'recall_ci_lower': ci_recall[0],
                'recall_ci_upper': ci_recall[1],
                'f1_ci_lower': ci_f1[0],
                'f1_ci_upper': ci_f1[1],

                # Durbin-Watson autocorrelation test
                'durbin_watson': dw_stat,
                'dw_interpretation': dw_interpretation,

                # CV stability
                'cv_mean': cv_mean,
                'cv_std': cv_std,

                # Sample info
                'n_test_samples': len(y_true),
                'test_positive_rate': np.mean(y_true)
            }

            statistical_results.append(stat_result)
            self.statistical_results[model_key] = stat_result

            # Print summary
            sig_acc = "***" if p_value_accuracy < 0.001 else "**" if p_value_accuracy < 0.01 else "*" if p_value_accuracy < 0.05 else ""
            sig_f1 = "***" if p_value_f1 < 0.001 else "**" if p_value_f1 < 0.01 else "*" if p_value_f1 < 0.05 else ""

            print(f"    Accuracy: {observed_accuracy:.3f} [{ci_accuracy[0]:.3f}, {ci_accuracy[1]:.3f}] p={p_value_accuracy:.4f}{sig_acc}")
            print(f"    F1:       {observed_f1:.3f} [{ci_f1[0]:.3f}, {ci_f1[1]:.3f}] p={p_value_f1:.4f}{sig_f1}")
            print(f"    Dir Acc:  UP={up_accuracy:.3f}, DOWN={down_accuracy:.3f}")
            print(f"    DW:       {dw_stat:.3f} ({dw_interpretation})")

        print(f"\n  Completed statistical testing for {len(statistical_results)} models")
        return pd.DataFrame(statistical_results)

    def generate_publication_graphs(self):
        """
        Generate publication-quality graphs for the thesis.

        Generates:
        - Confusion matrices (heatmap style)
        - ROC curves with AUC
        - Precision-Recall curves
        - Feature importance plot
        - Model comparison bar chart
        - Classification report visualization

        All graphs saved to Images-Results directory.
        """
        print("\nGenerating publication-quality graphs...")

        # Set publication style
        try:
            plt.style.use('seaborn-v0_8-whitegrid')
        except Exception:
            # Fallback for older matplotlib versions
            try:
                plt.style.use('seaborn-whitegrid')
            except Exception:
                pass  # Use default style

        plt.rcParams['font.size'] = 10
        plt.rcParams['axes.titlesize'] = 12
        plt.rcParams['axes.labelsize'] = 10
        plt.rcParams['figure.dpi'] = 150

        # Track successful graph generations
        graphs_generated = 0
        graphs_failed = 0

        # 1. CONFUSION MATRICES
        try:
            self._plot_confusion_matrices()
            graphs_generated += 1
        except Exception as e:
            print(f"    ❌ Failed to generate confusion matrices: {e}")
            graphs_failed += 1

        # 2. ROC CURVES
        try:
            self._plot_roc_curves()
            graphs_generated += 1
        except Exception as e:
            print(f"    ❌ Failed to generate ROC curves: {e}")
            graphs_failed += 1

        # 3. PRECISION-RECALL CURVES
        try:
            self._plot_precision_recall_curves()
            graphs_generated += 1
        except Exception as e:
            print(f"    ❌ Failed to generate Precision-Recall curves: {e}")
            graphs_failed += 1

        # 4. FEATURE IMPORTANCE
        try:
            self._plot_feature_importance()
            graphs_generated += 1
        except Exception as e:
            print(f"    ❌ Failed to generate feature importance plot: {e}")
            graphs_failed += 1

        # 5. MODEL COMPARISON
        try:
            self._plot_model_comparison()
            graphs_generated += 1
        except Exception as e:
            print(f"    ❌ Failed to generate model comparison plot: {e}")
            graphs_failed += 1

        # 6. STATISTICAL SIGNIFICANCE SUMMARY
        try:
            self._plot_statistical_summary()
            graphs_generated += 1
        except Exception as e:
            print(f"    ❌ Failed to generate statistical summary plot: {e}")
            graphs_failed += 1

        print(f"  Graph generation complete: {graphs_generated} succeeded, {graphs_failed} failed")
        print(f"  Graphs saved to {self.images_dir}")

    def _plot_confusion_matrices(self):
        """Plot confusion matrices for all models"""
        print("  Generating confusion matrices...")

        # Get unique combinations
        model_names = list(set([k.split('_')[0] for k in self.confusion_matrices.keys()]))

        for model_name in model_names:
            # Get all matrices for this model type
            model_keys = [k for k in self.confusion_matrices.keys() if k.startswith(model_name)]

            if len(model_keys) == 0:
                continue

            # Create subplot grid
            n_plots = len(model_keys)
            n_cols = min(3, n_plots)
            n_rows = (n_plots + n_cols - 1) // n_cols

            fig, axes = plt.subplots(n_rows, n_cols, figsize=(4*n_cols, 4*n_rows))
            if n_plots == 1:
                axes = np.array([axes])
            axes = axes.flatten()

            for idx, model_key in enumerate(sorted(model_keys)):
                cm_data = self.confusion_matrices[model_key]
                cm = cm_data['matrix']
                accuracy = cm_data['accuracy']

                # Extract price type and horizon
                parts = model_key.split('_')
                price_type = parts[1] if len(parts) > 1 else ''
                horizon = parts[2] if len(parts) > 2 else ''

                ax = axes[idx]

                # Plot heatmap
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                           xticklabels=['Predicted 0', 'Predicted 1'],
                           yticklabels=['Actual 0', 'Actual 1'],
                           ax=ax, cbar=False)
                ax.set_title(f'{price_type} {horizon}\nAcc: {accuracy:.3f}')
                ax.set_ylabel('True Label')
                ax.set_xlabel('Predicted Label')

            # Hide unused subplots
            for idx in range(len(model_keys), len(axes)):
                axes[idx].set_visible(False)

            plt.suptitle(f'{model_name} - Confusion Matrices', fontsize=14, fontweight='bold')
            plt.tight_layout()

            # Save
            filename = self.images_dir / f'news_confusion_matrix_{model_name.lower()}.png'
            plt.savefig(filename, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"    Saved: {filename.name}")

    def _plot_roc_curves(self):
        """Plot ROC curves with AUC for all models"""
        print("  Generating ROC curves...")

        if not hasattr(self, 'temporal_results') or self.temporal_results is None:
            print("    No temporal results available for ROC curves")
            return

        # Group by model type
        model_names = self.temporal_results['model_name'].unique()

        for model_name in model_names:
            model_data = self.temporal_results[self.temporal_results['model_name'] == model_name]

            fig, ax = plt.subplots(figsize=(8, 6))

            colors = plt.cm.tab10(np.linspace(0, 1, len(model_data)))

            for idx, (_, row) in enumerate(model_data.iterrows()):
                model_key = row['model_key']
                auc_score = row['auc']
                label = f"{row['price_type']} {row['horizon']}d (AUC={auc_score:.3f})"

                # Check if we have ROC data stored
                if model_key in self.roc_data:
                    fpr, tpr = self.roc_data[model_key]['fpr'], self.roc_data[model_key]['tpr']
                    ax.plot(fpr, tpr, color=colors[idx], lw=2, label=label)
                else:
                    # Plot point only
                    ax.scatter([1-row['precision']], [row['recall']],
                              color=colors[idx], s=100, label=label, marker='o')

            # Plot diagonal
            ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Random')

            ax.set_xlabel('False Positive Rate')
            ax.set_ylabel('True Positive Rate')
            ax.set_title(f'{model_name} - ROC Curves')
            ax.legend(loc='lower right', fontsize=8)
            ax.set_xlim([0, 1])
            ax.set_ylim([0, 1])

            plt.tight_layout()

            filename = self.images_dir / f'news_roc_curve_{model_name.lower()}.png'
            plt.savefig(filename, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"    Saved: {filename.name}")

    def _plot_precision_recall_curves(self):
        """Plot Precision-Recall curves"""
        print("  Generating Precision-Recall curves...")

        if not hasattr(self, 'temporal_results') or self.temporal_results is None:
            print("    No temporal results available")
            return

        # Group by model type
        model_names = self.temporal_results['model_name'].unique()

        for model_name in model_names:
            model_data = self.temporal_results[self.temporal_results['model_name'] == model_name]

            fig, ax = plt.subplots(figsize=(8, 6))

            colors = plt.cm.tab10(np.linspace(0, 1, len(model_data)))

            for idx, (_, row) in enumerate(model_data.iterrows()):
                model_key = row['model_key']
                prec = row['precision']
                rec = row['recall']
                f1 = row['f1_score']

                label = f"{row['price_type']} {row['horizon']}d (P={prec:.2f}, R={rec:.2f}, F1={f1:.2f})"

                # Plot point
                ax.scatter([rec], [prec], color=colors[idx], s=150, label=label, marker='o')

            ax.set_xlabel('Recall')
            ax.set_ylabel('Precision')
            ax.set_title(f'{model_name} - Precision vs Recall')
            ax.legend(loc='best', fontsize=8)
            ax.set_xlim([0, 1.05])
            ax.set_ylim([0, 1.05])

            plt.tight_layout()

            filename = self.images_dir / f'news_precision_recall_{model_name.lower()}.png'
            plt.savefig(filename, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"    Saved: {filename.name}")

    def _plot_feature_importance(self):
        """Plot feature importance from tree-based models"""
        print("  Generating feature importance plot...")

        # Collect feature importances from all GradientBoosting models
        all_importances = {}

        for model_key, model in self.models.items():
            if 'GradientBoosting' not in model_key:
                continue

            if model_key in self.selected_features:
                selected = self.selected_features[model_key]
                importances = model.feature_importances_

                for i, feature in enumerate(selected):
                    if feature not in all_importances:
                        all_importances[feature] = []
                    all_importances[feature].append(importances[i])

        if not all_importances:
            print("    No GradientBoosting models for feature importance")
            return

        # Calculate mean importance
        mean_importance = {f: np.mean(imps) for f, imps in all_importances.items()}
        importance_df = pd.DataFrame([
            {'feature': f, 'importance': imp}
            for f, imp in mean_importance.items()
        ]).sort_values('importance', ascending=True)

        # Plot top 20
        top_n = min(20, len(importance_df))
        plot_df = importance_df.tail(top_n)

        fig, ax = plt.subplots(figsize=(10, 8))

        colors = plt.cm.Blues(np.linspace(0.4, 0.9, top_n))
        bars = ax.barh(range(top_n), plot_df['importance'], color=colors)

        ax.set_yticks(range(top_n))
        ax.set_yticklabels(plot_df['feature'], fontsize=8)
        ax.set_xlabel('Mean Importance')
        ax.set_title('Top Feature Importances (Gradient Boosting)', fontweight='bold')

        # Add value labels
        for bar, val in zip(bars, plot_df['importance']):
            ax.text(val + 0.001, bar.get_y() + bar.get_height()/2,
                   f'{val:.3f}', va='center', fontsize=7)

        plt.tight_layout()

        filename = self.images_dir / 'news_feature_importance.png'
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"    Saved: {filename.name}")

    def _plot_model_comparison(self):
        """Plot model comparison bar chart - accuracy by horizon for normal price type only"""
        print("  Generating model comparison plot...")

        if not hasattr(self, 'temporal_results') or self.temporal_results is None:
            print("    No temporal results available")
            return

        # Filter to normal price type only
        df = self.temporal_results[self.temporal_results['price_type'] == 'normal'].copy()

        if df.empty:
            print("    No normal price type results available")
            return

        # Pivot: rows = horizon, cols = model_name, values = accuracy
        horizons = sorted(df['horizon'].unique())
        model_names = sorted(df['model_name'].unique())

        fig, ax = plt.subplots(figsize=(10, 6))

        x = np.arange(len(horizons))
        width = 0.18
        colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red']

        for i, model_name in enumerate(model_names):
            accs = []
            for h in horizons:
                row = df[(df['model_name'] == model_name) & (df['horizon'] == h)]
                accs.append(row['accuracy'].values[0] if len(row) > 0 else 0)
            offset = (i - (len(model_names) - 1) / 2) * width
            ax.bar(x + offset, accs, width, label=model_name,
                   color=colors[i % len(colors)], alpha=0.8)

        # Add 50% baseline reference line
        ax.axhline(y=0.5, color='black', linestyle='--', linewidth=1, label='Random baseline (50%)')

        ax.set_xlabel('Forecast Horizon (days)')
        ax.set_ylabel('Accuracy')
        ax.set_title('News Sentiment Model Accuracy by Forecast Horizon\n(Normal Price Type)', fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([f'{h}-day' for h in horizons])
        ax.legend(loc='upper left')
        ax.set_ylim([0.4, 0.75])

        ax.yaxis.grid(True, alpha=0.3)

        plt.tight_layout()

        filename = self.images_dir / 'news_model_comparison.png'
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"    Saved: {filename.name}")

    def _plot_statistical_summary(self):
        """Plot statistical significance summary"""
        print("  Generating statistical significance summary...")

        if not self.statistical_results:
            print("    No statistical results available")
            return

        # Convert to DataFrame
        stat_df = pd.DataFrame(list(self.statistical_results.values()))

        # Sort by accuracy
        stat_df = stat_df.sort_values('accuracy', ascending=False)

        # Create figure with confidence intervals
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 8))

        # Plot 1: Accuracy with confidence intervals
        y_pos = range(len(stat_df))
        colors = ['green' if p < 0.05 else 'gray' for p in stat_df['p_value_accuracy']]

        ax1.errorbar(stat_df['accuracy'], y_pos,
                    xerr=[stat_df['accuracy'] - stat_df['accuracy_ci_lower'],
                          stat_df['accuracy_ci_upper'] - stat_df['accuracy']],
                    fmt='o', color='blue', ecolor='lightblue', elinewidth=2, capsize=3)

        # Color by significance
        for i, (acc, p) in enumerate(zip(stat_df['accuracy'], stat_df['p_value_accuracy'])):
            color = 'green' if p < 0.05 else 'red'
            marker = '*' if p < 0.05 else 'o'
            ax1.scatter([acc], [i], c=color, s=100, marker=marker, zorder=5)

        ax1.set_yticks(y_pos)
        ax1.set_yticklabels([f"{r['model_name']} {r['price_type']} {r['horizon']}d"
                           for _, r in stat_df.iterrows()], fontsize=8)
        ax1.set_xlabel('Accuracy')
        ax1.set_title('Accuracy with 95% CI\n(Green * = p < 0.05)', fontweight='bold')
        ax1.axvline(x=0.5, color='red', linestyle='--', alpha=0.5, label='Random baseline')

        # Plot 2: P-values
        ax2.barh(y_pos, -np.log10(stat_df['p_value_accuracy'] + 1e-10), color='steelblue')
        ax2.axvline(x=-np.log10(0.05), color='red', linestyle='--', label='p=0.05')
        ax2.axvline(x=-np.log10(0.01), color='orange', linestyle='--', label='p=0.01')
        ax2.axvline(x=-np.log10(0.001), color='green', linestyle='--', label='p=0.001')

        ax2.set_yticks(y_pos)
        ax2.set_yticklabels([f"{r['model_name']} {r['price_type']} {r['horizon']}d"
                           for _, r in stat_df.iterrows()], fontsize=8)
        ax2.set_xlabel('-log10(p-value)')
        ax2.set_title('Statistical Significance\n(Permutation Test)', fontweight='bold')
        ax2.legend(loc='lower right', fontsize=8)

        plt.tight_layout()

        filename = self.images_dir / 'news_statistical_significance.png'
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"    Saved: {filename.name}")

    def save_comprehensive_results(self):
        """
        Save comprehensive results to Excel with multiple sheets.

        Saves to Results directory:
        - news_ml_results.xlsx with sheets for:
          - Model Performance (accuracy, precision, recall, F1, AUC)
          - Statistical Tests (p-values, confidence intervals)
          - Feature Importance
          - Per-class Metrics
        """
        print("\nSaving comprehensive results to Excel...")

        # Create workbook
        wb = Workbook()
        wb.remove(wb.active)

        # 1. MODEL PERFORMANCE SHEET
        if hasattr(self, 'temporal_results') and self.temporal_results is not None:
            ws_perf = wb.create_sheet("Model Performance")

            # Add headers
            headers = ['Model', 'Price Type', 'Horizon', 'Accuracy', 'Precision',
                      'Recall', 'F1 Score', 'AUC', 'N Features', 'Test Samples']

            ws_perf.append(headers)

            # Style headers
            for col in range(1, len(headers) + 1):
                cell = ws_perf.cell(1, col)
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")

            # Add data
            for _, row in self.temporal_results.sort_values('accuracy', ascending=False).iterrows():
                ws_perf.append([
                    row['model_name'],
                    row['price_type'],
                    f"{row['horizon']}d",
                    round(row['accuracy'], 4),
                    round(row['precision'], 4),
                    round(row['recall'], 4),
                    round(row['f1_score'], 4),
                    round(row['auc'], 4),
                    row['n_selected_features'],
                    row['test_samples']
                ])

            self._auto_adjust_columns(ws_perf)

        # 2. STATISTICAL TESTS SHEET
        if self.statistical_results:
            ws_stat = wb.create_sheet("Statistical Tests")

            headers = ['Model', 'Price Type', 'Horizon', 'Accuracy',
                      'p-value (Accuracy)', 'Acc CI Lower', 'Acc CI Upper',
                      'F1 Score', 'p-value (F1)', 'F1 CI Lower', 'F1 CI Upper',
                      'UP Acc', 'DOWN Acc', 'Durbin-Watson',
                      'CV Mean', 'CV Std', 'Significant']

            ws_stat.append(headers)

            # Style headers
            for col in range(1, len(headers) + 1):
                cell = ws_stat.cell(1, col)
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")

            # Add data
            for model_key, result in sorted(self.statistical_results.items(),
                                           key=lambda x: x[1]['accuracy'], reverse=True):
                significant = "Yes" if result['p_value_accuracy'] < 0.05 else "No"

                ws_stat.append([
                    result['model_name'],
                    result['price_type'],
                    f"{result['horizon']}d",
                    round(result['accuracy'], 4),
                    round(result['p_value_accuracy'], 4),
                    round(result['accuracy_ci_lower'], 4),
                    round(result['accuracy_ci_upper'], 4),
                    round(result['f1_score'], 4),
                    round(result['p_value_f1'], 4),
                    round(result['f1_ci_lower'], 4),
                    round(result['f1_ci_upper'], 4),
                    round(result['up_accuracy'], 4),
                    round(result['down_accuracy'], 4),
                    round(result['durbin_watson'], 4),
                    round(result['cv_mean'], 4),
                    round(result['cv_std'], 4),
                    significant
                ])

            self._auto_adjust_columns(ws_stat)

        # 3. FEATURE IMPORTANCE SHEET
        ws_feat = wb.create_sheet("Feature Importance")

        # Collect all feature importances
        all_importances = {}
        for model_key, model in self.models.items():
            if 'RandomForest' not in model_key:
                continue
            if model_key in self.selected_features:
                for i, feat in enumerate(self.selected_features[model_key]):
                    if feat not in all_importances:
                        all_importances[feat] = []
                    all_importances[feat].append(model.feature_importances_[i])

        if all_importances:
            headers = ['Rank', 'Feature', 'Mean Importance', 'Std', 'Times Selected']
            ws_feat.append(headers)

            for col in range(1, len(headers) + 1):
                cell = ws_feat.cell(1, col)
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")

            # Sort by mean importance
            sorted_features = sorted(all_importances.items(),
                                    key=lambda x: np.mean(x[1]), reverse=True)

            for rank, (feat, imps) in enumerate(sorted_features, 1):
                ws_feat.append([
                    rank,
                    feat,
                    round(np.mean(imps), 4),
                    round(np.std(imps), 4),
                    len(imps)
                ])

            self._auto_adjust_columns(ws_feat)

        # 4. PER-CLASS METRICS SHEET
        ws_class = wb.create_sheet("Per-Class Metrics")

        headers = ['Model', 'Price Type', 'Horizon', 'Class',
                  'True Neg', 'False Pos', 'False Neg', 'True Pos',
                  'Class 0 Acc', 'Class 1 Acc']
        ws_class.append(headers)

        for col in range(1, len(headers) + 1):
            cell = ws_class.cell(1, col)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")

        for model_key, cm_data in self.confusion_matrices.items():
            cm = cm_data['matrix']
            parts = model_key.split('_')

            if cm.size == 4:
                tn, fp, fn, tp = cm.ravel()
                class_0_acc = tn / (tn + fp) if (tn + fp) > 0 else 0
                class_1_acc = tp / (tp + fn) if (tp + fn) > 0 else 0

                ws_class.append([
                    parts[0],
                    parts[1] if len(parts) > 1 else '',
                    parts[2] if len(parts) > 2 else '',
                    'Binary',
                    tn, fp, fn, tp,
                    round(class_0_acc, 4),
                    round(class_1_acc, 4)
                ])

        self._auto_adjust_columns(ws_class)

        # 5. DATA SUMMARY SHEET
        ws_summary = wb.create_sheet("Summary")

        summary_info = [
            ['News Sentiment ML Prediction Results', ''],
            ['Generated', datetime.now().strftime('%Y-%m-%d %H:%M:%S')],
            ['', ''],
            ['Data Overview', ''],
            ['Total Samples', len(self.merged_df)],
            ['Training Samples', int(len(self.merged_df) * 0.8)],
            ['Test Samples', len(self.merged_df) - int(len(self.merged_df) * 0.8)],
            ['Date Range', f"{self.merged_df['date'].min().strftime('%Y-%m-%d')} to {self.merged_df['date'].max().strftime('%Y-%m-%d')}"],
            ['Total Features', len(self.feature_columns)],
            ['', ''],
            ['Statistical Testing', ''],
            ['Permutation Test', '1000 shuffles'],
            ['Bootstrap CI', '1000 resamples (95% CI)'],
            ['Significance Level', 'alpha = 0.05'],
            ['', ''],
            ['Model Configuration', ''],
            ['Algorithms', 'RandomForest, GradientBoosting, LogisticRegression, LinearRegression'],
            ['Time Horizons', '1, 3, 7 days'],
            ['Price Types', 'normal, log, pct'],
            ['Feature Selection', 'Greedy forward selection'],
            ['Validation', 'Purged Time Series CV with embargo'],
        ]

        for row_data in summary_info:
            ws_summary.append(row_data)

        ws_summary.column_dimensions['A'].width = 25
        ws_summary.column_dimensions['B'].width = 50

        # Style headers
        ws_summary.cell(1, 1).font = Font(bold=True, size=14)
        for row_num in [4, 11, 16]:
            ws_summary.cell(row_num, 1).font = Font(bold=True)
            ws_summary.cell(row_num, 1).fill = PatternFill(start_color="D9E2F3", end_color="D9E2F3", fill_type="solid")

        # Save workbook
        output_file = self.results_dir / 'news_ml_results.xlsx'
        wb.save(output_file)
        print(f"  Saved: {output_file}")

        return output_file

    def _auto_adjust_columns(self, ws):
        """Auto-adjust column widths for worksheet"""
        for column in ws.columns:
            max_length = 0
            column_letter = column[0].column_letter
            for cell in column:
                try:
                    if len(str(cell.value)) > max_length:
                        max_length = len(str(cell.value))
                except:
                    pass
            adjusted_width = min(max_length + 2, 50)
            ws.column_dimensions[column_letter].width = adjusted_width

    def print_results_summary(self):
        """
        Print a comprehensive summary of all results for the thesis.
        Includes statistical significance, confidence intervals, and key metrics.
        """
        print("\n" + "="*80)
        print("COMPREHENSIVE RESULTS SUMMARY FOR THESIS")
        print("="*80)

        if not self.statistical_results:
            print("No statistical results available")
            return

        # Convert to DataFrame for easier manipulation
        stat_df = pd.DataFrame(list(self.statistical_results.values()))

        # 1. OVERALL SUMMARY
        print("\n" + "-"*40)
        print("1. OVERALL MODEL PERFORMANCE")
        print("-"*40)
        print(f"Total models evaluated: {len(stat_df)}")
        print(f"Mean accuracy: {stat_df['accuracy'].mean():.3f} +/- {stat_df['accuracy'].std():.3f}")
        print(f"Mean F1 score: {stat_df['f1_score'].mean():.3f} +/- {stat_df['f1_score'].std():.3f}")
        print(f"Mean precision: {stat_df['precision'].mean():.3f} +/- {stat_df['precision'].std():.3f}")
        print(f"Mean recall: {stat_df['recall'].mean():.3f} +/- {stat_df['recall'].std():.3f}")

        # 2. STATISTICAL SIGNIFICANCE
        print("\n" + "-"*40)
        print("2. STATISTICAL SIGNIFICANCE (Permutation Test)")
        print("-"*40)
        sig_models = stat_df[stat_df['p_value_accuracy'] < 0.05]
        print(f"Models with p < 0.05: {len(sig_models)}/{len(stat_df)} ({len(sig_models)/len(stat_df)*100:.1f}%)")
        if len(sig_models) > 0:
            print("\nSignificant models (p < 0.05):")
            for _, row in sig_models.sort_values('accuracy', ascending=False).head(5).iterrows():
                stars = "***" if row['p_value_accuracy'] < 0.001 else "**" if row['p_value_accuracy'] < 0.01 else "*"
                print(f"  {row['model_name']} {row['price_type']} {row['horizon']}d: "
                      f"Acc={row['accuracy']:.3f} [{row['accuracy_ci_lower']:.3f}, {row['accuracy_ci_upper']:.3f}] "
                      f"p={row['p_value_accuracy']:.4f}{stars}")

        # 3. BEST MODELS BY METRIC
        print("\n" + "-"*40)
        print("3. TOP PERFORMING MODELS")
        print("-"*40)

        # Best by accuracy
        best_acc = stat_df.loc[stat_df['accuracy'].idxmax()]
        print(f"\nBest Accuracy: {best_acc['model_name']} {best_acc['price_type']} {best_acc['horizon']}d")
        print(f"  Accuracy: {best_acc['accuracy']:.3f} [{best_acc['accuracy_ci_lower']:.3f}, {best_acc['accuracy_ci_upper']:.3f}]")
        print(f"  p-value: {best_acc['p_value_accuracy']:.4f}")

        # Best by F1
        best_f1 = stat_df.loc[stat_df['f1_score'].idxmax()]
        print(f"\nBest F1 Score: {best_f1['model_name']} {best_f1['price_type']} {best_f1['horizon']}d")
        print(f"  F1: {best_f1['f1_score']:.3f} [{best_f1['f1_ci_lower']:.3f}, {best_f1['f1_ci_upper']:.3f}]")
        print(f"  p-value: {best_f1['p_value_f1']:.4f}")

        # 4. PERFORMANCE BY MODEL TYPE
        print("\n" + "-"*40)
        print("4. PERFORMANCE BY MODEL TYPE")
        print("-"*40)
        model_perf = stat_df.groupby('model_name').agg({
            'accuracy': ['mean', 'std'],
            'f1_score': ['mean', 'std'],
            'p_value_accuracy': lambda x: (x < 0.05).sum()
        })
        model_perf.columns = ['acc_mean', 'acc_std', 'f1_mean', 'f1_std', 'n_significant']
        model_perf = model_perf.sort_values('acc_mean', ascending=False)

        for model_name, row in model_perf.iterrows():
            print(f"{model_name:20} Acc: {row['acc_mean']:.3f} +/- {row['acc_std']:.3f}, "
                  f"F1: {row['f1_mean']:.3f} +/- {row['f1_std']:.3f}, "
                  f"Sig: {int(row['n_significant'])}")

        # 5. PERFORMANCE BY TIME HORIZON
        print("\n" + "-"*40)
        print("5. PERFORMANCE BY TIME HORIZON")
        print("-"*40)
        horizon_perf = stat_df.groupby('horizon').agg({
            'accuracy': ['mean', 'std'],
            'f1_score': ['mean', 'std']
        })
        horizon_perf.columns = ['acc_mean', 'acc_std', 'f1_mean', 'f1_std']

        for horizon, row in horizon_perf.iterrows():
            print(f"{horizon}-day horizon: Acc: {row['acc_mean']:.3f} +/- {row['acc_std']:.3f}, "
                  f"F1: {row['f1_mean']:.3f} +/- {row['f1_std']:.3f}")

        # 6. DIRECTIONAL ACCURACY ANALYSIS
        print("\n" + "-"*40)
        print("6. DIRECTIONAL ACCURACY ANALYSIS")
        print("-"*40)
        print(f"Mean UP prediction accuracy: {stat_df['up_accuracy'].mean():.3f} +/- {stat_df['up_accuracy'].std():.3f}")
        print(f"Mean DOWN prediction accuracy: {stat_df['down_accuracy'].mean():.3f} +/- {stat_df['down_accuracy'].std():.3f}")

        # Best directional models
        best_up = stat_df.loc[stat_df['up_accuracy'].idxmax()]
        best_down = stat_df.loc[stat_df['down_accuracy'].idxmax()]
        print(f"\nBest UP predictor: {best_up['model_name']} {best_up['price_type']} {best_up['horizon']}d ({best_up['up_accuracy']:.3f})")
        print(f"Best DOWN predictor: {best_down['model_name']} {best_down['price_type']} {best_down['horizon']}d ({best_down['down_accuracy']:.3f})")

        # 7. DURBIN-WATSON TEST RESULTS
        print("\n" + "-"*40)
        print("7. DURBIN-WATSON AUTOCORRELATION TEST")
        print("-"*40)
        no_autocorr = stat_df[stat_df['durbin_watson'].between(1.5, 2.5)]
        print(f"Models with no autocorrelation (DW 1.5-2.5): {len(no_autocorr)}/{len(stat_df)}")
        print(f"Mean DW statistic: {stat_df['durbin_watson'].mean():.3f}")

        # 8. OUTPUT FILES
        print("\n" + "-"*40)
        print("8. OUTPUT FILES GENERATED")
        print("-"*40)
        print(f"Results Excel: {self.results_dir / 'news_ml_results.xlsx'}")
        print(f"Graphs directory: {self.images_dir}")
        print("\nGraphs generated:")
        print("  - news_confusion_matrix_*.png (Confusion matrices by model)")
        print("  - news_roc_curve_*.png (ROC curves by model)")
        print("  - news_precision_recall_*.png (PR curves by model)")
        print("  - news_feature_importance.png (Top feature importances)")
        print("  - news_model_comparison.png (Model comparison bar chart)")
        print("  - news_statistical_significance.png (Significance summary)")

        # 9. KEY METRICS FOR THESIS
        print("\n" + "-"*40)
        print("9. KEY METRICS TO REPORT IN THESIS")
        print("-"*40)
        print("Report the following for your best model:")
        print(f"  - Accuracy: {best_acc['accuracy']:.3f} (95% CI: [{best_acc['accuracy_ci_lower']:.3f}, {best_acc['accuracy_ci_upper']:.3f}])")
        print(f"  - Precision: {best_acc['precision']:.3f}")
        print(f"  - Recall: {best_acc['recall']:.3f}")
        print(f"  - F1 Score: {best_acc['f1_score']:.3f}")
        print(f"  - p-value (permutation test): {best_acc['p_value_accuracy']:.4f}")
        print(f"  - Durbin-Watson: {best_acc['durbin_watson']:.3f}")
        print(f"  - Test samples: {int(best_acc['n_test_samples'])}")

        # Significance interpretation
        if best_acc['p_value_accuracy'] < 0.05:
            print("\n  Interpretation: The model shows statistically significant predictive")
            print("  ability (p < 0.05) compared to random chance.")
        else:
            print("\n  Interpretation: The model does not show statistically significant")
            print("  predictive ability at the 0.05 level.")

        print("\n" + "="*80)

    def run_full_pipeline(self, train_ratio=0.8):
        """Run the complete ML pipeline with temporal split"""
        print("🚀 Starting Bitcoin ML Prediction Pipeline...\n")
        print(f"📅 Split configuration: {int(train_ratio*100)}%/{int((1-train_ratio)*100)}% temporal split")
        print("🛡️  Using Purged Cross-Validation with Embargoing to prevent look-ahead bias")
        print("   - Purging: Removes training samples too close to test samples")
        print("   - Embargoing: Creates gaps between train/test periods")
        print("   - Prevents information leakage in financial time series")
        
        try:
            # Load and prepare data
            self.load_and_prepare_data()
            
            # Engineer features
            self.engineer_features()
            
            # Create targets
            self.create_targets()
            
            # Train models
            self.train_models()
            
            # Evaluate performance with time series CV (for training)
            results_df = self.evaluate_models()
            
            # Evaluate with temporal split (for final testing)
            self.temporal_results = self.evaluate_models_temporal_split(train_ratio=train_ratio)
            
            # Analyze feature importance
            self.analyze_feature_importance()
            
            # Analyze selected features
            self.feature_selection_df = self.analyze_selected_features()

            # Perform comprehensive statistical tests
            self.statistical_df = self.perform_statistical_tests(n_permutations=1000, n_bootstrap=1000)

            # IMPORTANT: Save all results BEFORE graph generation to prevent data loss
            # Save comprehensive results to Excel
            self.save_comprehensive_results()

            # Generate comprehensive report
            report_file = self.generate_comprehensive_report()

            # Save models
            self.save_models()

            # Generate publication-quality graphs (wrapped in try-except to prevent crashes)
            # This is done AFTER saving results to ensure data is preserved even if graphs fail
            try:
                self.generate_publication_graphs()
            except Exception as e:
                print(f"  ⚠️  Graph generation encountered errors: {e}")
                print("  Results have been saved successfully despite graph generation issues.")

            # Print comprehensive results summary
            self.print_results_summary()

            print(f"\n{'='*60}")
            print("ML PIPELINE COMPLETE")
            print(f"{'='*60}")
            print(f"Trained models: {len(self.time_horizons)} time horizons x {len(self.price_types)} price types")
            print(f"Results directory: {self.results_dir}")
            print(f"Graphs directory: {self.images_dir}")
            print(f"Report file: {report_file}")
            print(f"Best accuracy: {self.temporal_results['accuracy'].max():.3f}")
            print(f"Training method: {int(train_ratio*100)}%/{int((1-train_ratio)*100)}% chronological split")
            print(f"{'='*60}")

            return self.temporal_results
            
        except Exception as e:
            print(f"❌ Pipeline failed: {e}")
            raise


def main():
    """Main execution function"""
    
    # USER CONFIGURATION
    #analysis_file = "processed/crypto_forex_general_new_analysis.xlsx"  # Change this to your desired file
    analysis_file = "processed/crypto_news_api_fixed_attention.xlsx"
    
    train_ratio = 0.8  # 80% for training, 20% for testing (chronological split)
    
    print("🤖 Bitcoin ML Prediction Configuration:")
    print(f"  Analysis file: {analysis_file}")
    print(f"  Market data: processed/combined_data_cleaned.csv")
    print(f"  Time horizons: 1, 3, 7 days")
    print(f"  Price types: normal, log, pct")
    print(f"  Task: Classification (price direction prediction)")
    print(f"  Train/Test split: {int(train_ratio*100)}%/{int((1-train_ratio)*100)}% chronological")
    print()
    
    try:
        predictor = BitcoinMLPredictor(analysis_file)
        results = predictor.run_full_pipeline(train_ratio)
        
        return 0
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1

if __name__ == "__main__":
    exit(main())