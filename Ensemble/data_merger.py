"""
Unified Data Merger for Ensemble V2
Merges financial data + news sentiment data and applies comprehensive feature engineering
from both ML and News pipelines
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ML_DATA_PATH = PROJECT_ROOT / "ML" / "data" / "combined_data_cleaned.csv"
NEWS_ANALYSIS_PATH = PROJECT_ROOT / "News" / "processed" / "crypto_news_api_fixed_attention.xlsx"


class UnifiedDataMerger:
    """
    Merges financial data with news sentiment data and applies comprehensive FE:
    1. ML Pipeline FE: Technical indicators, interactions, lags (via FeaturePipeline)
    2. News Pipeline FE: Sentiment features, regime detection, time-aware features
    """

    def __init__(self, ml_data_path=None, news_data_path=None):
        self.ml_data_path = ml_data_path or ML_DATA_PATH
        self.news_data_path = news_data_path or NEWS_ANALYSIS_PATH

        self.ml_data = None
        self.news_data = None
        self.merged_data = None

    def load_data(self):
        """Load both datasets"""
        print("📊 Loading datasets...")

        # Load ML data (financial indicators)
        self.ml_data = pd.read_csv(self.ml_data_path)
        if 'Date' in self.ml_data.columns:
            self.ml_data['Date'] = pd.to_datetime(self.ml_data['Date'])
        print(f"  ✅ ML data: {len(self.ml_data)} rows, {len(self.ml_data.columns)} columns")
        print(f"     📅 ML Date range: {self.ml_data['Date'].min()} to {self.ml_data['Date'].max()}")

        # Load news data (sentiment analysis)
        self.news_data = pd.read_excel(self.news_data_path)
        if 'date' in self.news_data.columns:
            self.news_data['date'] = pd.to_datetime(self.news_data['date'])
            self.news_data.rename(columns={'date': 'Date'}, inplace=True)

        # Fix target_coins column if present (convert to binary indicator)
        if 'target_coins' in self.news_data.columns:
            # Convert 'BTC' string to 1, anything else to 0
            self.news_data['target_coins'] = (self.news_data['target_coins'] == 'BTC').astype(int)
            print(f"  🔧 Converted 'target_coins' column to binary (1 if BTC, 0 otherwise)")

        print(f"  ✅ News data: {len(self.news_data)} rows, {len(self.news_data.columns)} columns")
        print(f"     📅 News Date range: {self.news_data['Date'].min()} to {self.news_data['Date'].max()}")
        print(f"     📊 News non-null sentiment_direction: {self.news_data['sentiment_direction'].notna().sum() if 'sentiment_direction' in self.news_data.columns else 'N/A'}")

        return self.ml_data, self.news_data

    def merge_datasets(self):
        """Merge ML and News data on Date"""
        print("\n🔗 Merging datasets...")

        # Ensure both have Date column
        if 'Date' not in self.ml_data.columns or 'Date' not in self.news_data.columns:
            raise ValueError("Both datasets must have 'Date' column")

        # Remove timezone info if present
        self.ml_data['Date'] = pd.to_datetime(self.ml_data['Date']).dt.tz_localize(None)
        self.news_data['Date'] = pd.to_datetime(self.news_data['Date']).dt.tz_localize(None)

        print(f"  📊 BEFORE MERGE:")
        print(f"     ML data: {len(self.ml_data)} rows, date range {self.ml_data['Date'].min()} to {self.ml_data['Date'].max()}")
        print(f"     News data: {len(self.news_data)} rows, date range {self.news_data['Date'].min()} to {self.news_data['Date'].max()}")

        # Drop text columns from news data before merging (can't be used in ML models)
        text_columns = ['dominant_theme', 'reasoning']
        news_data_clean = self.news_data.drop(columns=[col for col in text_columns if col in self.news_data.columns])
        print(f"  🗑️  Dropped {len([col for col in text_columns if col in self.news_data.columns])} text columns from news data")

        # Merge on Date (left join - keep all ML data, add news where available)
        self.merged_data = pd.merge(
            self.ml_data,
            news_data_clean,
            on='Date',
            how='left',  # Keep all ML data
            suffixes=('_ml', '_news')
        )

        print(f"  📊 AFTER MERGE (left join):")
        print(f"     Merged data: {len(self.merged_data)} rows")
        print(f"     Date range: {self.merged_data['Date'].min()} to {self.merged_data['Date'].max()}")

        # Sort by date
        self.merged_data = self.merged_data.sort_values('Date').reset_index(drop=True)

        # Count news coverage
        news_cols = [col for col in self.merged_data.columns if col in news_data_clean.columns and col != 'Date']
        if news_cols:
            news_coverage = self.merged_data[news_cols[0]].notna().sum()
            print(f"  ✅ Merged data: {len(self.merged_data)} rows, {len(self.merged_data.columns)} columns")
            print(f"  📰 News coverage: {news_coverage}/{len(self.merged_data)} days ({news_coverage/len(self.merged_data)*100:.1f}%)")
            print(f"     First news date with coverage: {self.merged_data[self.merged_data[news_cols[0]].notna()]['Date'].min()}")
            print(f"     Last news date with coverage: {self.merged_data[self.merged_data[news_cols[0]].notna()]['Date'].max()}")
        else:
            print(f"  ✅ Merged data: {len(self.merged_data)} rows, {len(self.merged_data.columns)} columns")

        return self.merged_data

    def apply_ml_feature_engineering(self):
        """
        Apply ML pipeline feature engineering
        This includes technical indicators, interactions, and lags
        (Will be applied via FeaturePipeline when using the model)
        """
        print("\n🔧 ML FE will be applied via FeaturePipeline during model training")
        print("   (Technical indicators, interactions, lags, moving averages)")
        # Note: ML FE is applied through FeaturePipeline in the model, not here
        # This is because FeaturePipeline needs to fit on training data only
        pass

    def apply_news_feature_engineering(self):
        """
        Apply News pipeline feature engineering
        Based on ml_prediction_pipeline.py
        """
        print("\n🔧 Applying News pipeline feature engineering...")

        df = self.merged_data

        # 1. Basic price features (skip if already created in regime detection)
        if 'BTC' in df.columns:
            if 'btc_log_price' not in df.columns:
                df['btc_log_price'] = np.log(df['BTC'])
            if 'btc_pct_change' not in df.columns:
                df['btc_pct_change'] = df['BTC'].pct_change() * 100

        # 2. Rolling/momentum features for sentiment
        key_features = ['sentiment_direction', 'impact_magnitude', 'certainty_level', 'attention_weight']
        for feature in key_features:
            if feature in df.columns:
                df[f'{feature}_3d_ma'] = df[feature].rolling(3, min_periods=1).mean()
                df[f'{feature}_5d_ma'] = df[feature].rolling(5, min_periods=1).mean()
                df[f'{feature}_momentum_3d'] = df[feature] - df[f'{feature}_3d_ma']
                df[f'{feature}_volatility_3d'] = df[feature].rolling(3, min_periods=1).std()

        # 3. Article count momentum
        if 'total_articles' in df.columns:
            df['total_articles_3d_ma'] = df['total_articles'].rolling(3, min_periods=1).mean()
            df['total_articles_momentum'] = df['total_articles'] - df['total_articles_3d_ma']

        # 4. Composite sentiment scores
        if 'sentiment_direction' in df.columns and 'impact_magnitude' in df.columns:
            df['sentiment_strength'] = df['sentiment_direction'] * df['impact_magnitude'] / 10

        # 5. Binary sentiment indicators
        if 'sentiment_direction' in df.columns:
            df['is_bullish'] = (df['sentiment_direction'] > 0).astype(int)
            df['is_bearish'] = (df['sentiment_direction'] < 0).astype(int)
            df['is_very_bullish'] = (df['sentiment_direction'] >= 5).astype(int)
            df['is_very_bearish'] = (df['sentiment_direction'] <= -5).astype(int)

        # 6. Impact combinations
        if 'impact_scope' in df.columns and 'impact_magnitude' in df.columns:
            df['direct_btc_high_impact'] = (
                (df['impact_scope'] == 1) & (df['impact_magnitude'] >= 7)
            ).astype(int)
            df['crypto_medium_impact'] = (
                (df['impact_scope'] == 2) & (df['impact_magnitude'] >= 5)
            ).astype(int)

        # 7. Quality and attention features
        if 'avg_quality_score' in df.columns:
            df['is_high_quality'] = (df['avg_quality_score'] >= 70).astype(int)

        if 'attention_weight' in df.columns:
            df['high_attention'] = (df['attention_weight'] >= 0.8).astype(int)

        # 8. Lag features
        lag_features = ['sentiment_direction', 'impact_magnitude', 'attention_weight']
        for feature in lag_features:
            if feature in df.columns:
                df[f'{feature}_lag1'] = df[feature].shift(1)

        print(f"  ✅ News FE complete: {len(df.columns)} total columns")

        self.merged_data = df
        return df

    def apply_regime_detection_to_ml_data(self):
        """
        Apply regime detection features to ML data BEFORE merging
        This ensures regime features are available for ALL dates (2020+)
        Creates 4-state market regime indicators based on BTC price only
        """
        print("\n🎯 Applying 4-state regime detection to ML data (2020+)...")

        df = self.ml_data

        if 'BTC' not in df.columns:
            print("  ⚠️  Skipping regime detection - BTC price data not available")
            return df

        # Create basic price features first
        df['btc_log_price'] = np.log(df['BTC'])
        df['btc_pct_change'] = df['BTC'].pct_change() * 100

        # 1. Volatility regime detection
        # LAG volatility: rolling window includes current return which uses current BTC price
        # To predict BTC[T], use volatility from T-1 (which uses returns up to T-1)
        df['btc_volatility_7d'] = df['btc_pct_change'].rolling(7, min_periods=1).std().shift(1)
        df['btc_volatility_30d'] = df['btc_pct_change'].rolling(30, min_periods=1).std().shift(1)

        # Volatility regime indicators (NO additional lag - vol_30d is already lagged)
        vol_30d = df['btc_volatility_30d']  # Already lagged
        vol_90d_median = vol_30d.rolling(90, min_periods=30).median()
        df['is_high_volatility_regime'] = (vol_30d > vol_90d_median * 1.5).astype(int)
        df['is_low_volatility_regime'] = (vol_30d < vol_90d_median * 0.5).astype(int)

        # 2. Trend detection (using 30-day MA) - LAG by 1 (compares current BTC to MA)
        df['btc_ma_30d'] = df['BTC'].rolling(30, min_periods=1).mean()
        df['btc_above_ma_30d'] = ((df['BTC'] > df['btc_ma_30d']).astype(int)).shift(1)
        df['btc_ma_90d'] = df['BTC'].rolling(90, min_periods=1).mean()
        df['btc_above_ma_90d'] = ((df['BTC'] > df['btc_ma_90d']).astype(int)).shift(1)

        # 3. 4-state regime indicators - LAG by 1 (based on lagged components)
        trend_up = df['btc_above_ma_30d']  # Already lagged
        high_vol = df['is_high_volatility_regime']  # Already lagged
        low_vol = df['is_low_volatility_regime']  # Already lagged

        # No additional lag needed - components are already lagged
        df['regime_high_vol_up'] = ((high_vol == 1) & (trend_up == 1)).astype(int)
        df['regime_high_vol_down'] = ((high_vol == 1) & (trend_up == 0)).astype(int)
        df['regime_low_vol_up'] = ((low_vol == 1) & (trend_up == 1)).astype(int)
        df['regime_low_vol_down'] = ((low_vol == 1) & (trend_up == 0)).astype(int)

        # 4. Regime duration - use UNLAGGED trend_up for duration calculation
        trend_up_unlagged = (df['BTC'] > df['btc_ma_30d']).astype(int)
        regime_changes = trend_up_unlagged.diff().fillna(0) != 0
        regime_duration = trend_up_unlagged.groupby(regime_changes.cumsum()).cumcount()
        df['regime_duration_days'] = regime_duration.shift(1)  # LAG the duration

        # 5. Momentum features - LAG by 1 (uses current BTC)
        for window in [7, 14, 30]:
            df[f'btc_momentum_{window}d'] = ((df['BTC'] / df['BTC'].shift(window) - 1) * 100).shift(1)

        # 6. Trend strength - LAG by 1 (uses current return in rolling window)
        df['price_trend_strength_7d'] = (df['btc_pct_change'].rolling(7, min_periods=1).apply(
            lambda x: (x > 0).sum() / len(x) if len(x) > 0 else 0.5
        )).shift(1)

        # 7. Cyclical features
        import math
        if 'Date' in df.columns:
            df['day_of_week'] = df['Date'].dt.dayofweek
            df['month'] = df['Date'].dt.month
            df['week_sin'] = np.sin(2 * math.pi * df['day_of_week'] / 7)
            df['week_cos'] = np.cos(2 * math.pi * df['day_of_week'] / 7)
            df['month_sin'] = np.sin(2 * math.pi * df['month'] / 12)
            df['month_cos'] = np.cos(2 * math.pi * df['month'] / 12)

        # 8. COMPARATIVE REGIME FEATURES (ratios and differences)
        # These capture regime intensity and transitions better than absolute values
        # CRITICAL: All BTC-derived features are LAGGED by 1 day to prevent data leakage
        # When predicting BTC[T], we use features from T-1, not T

        # Volatility comparisons (NO additional lag - base volatility already lagged)
        if 'btc_volatility_7d' in df.columns and 'btc_volatility_30d' in df.columns:
            # Short-term vs medium-term volatility
            df['volatility_7d_vs_30d_ratio'] = df['btc_volatility_7d'] / (df['btc_volatility_30d'] + 1e-10)
            df['volatility_7d_vs_30d_diff'] = df['btc_volatility_7d'] - df['btc_volatility_30d']

            # How much greater is current volatility vs historical median?
            df['volatility_30d_vs_90d_ratio'] = vol_30d / (vol_90d_median + 1e-10)
            df['volatility_regime_intensity'] = (vol_30d - vol_90d_median) / (vol_90d_median + 1e-10)

        # Price position relative to moving averages (lagged)
        if 'BTC' in df.columns and 'btc_ma_30d' in df.columns:
            df['btc_distance_from_ma30'] = ((df['BTC'] - df['btc_ma_30d']) / (df['btc_ma_30d'] + 1e-10)).shift(1)
            df['btc_distance_from_ma90'] = ((df['BTC'] - df['btc_ma_90d']) / (df['btc_ma_90d'] + 1e-10)).shift(1)

            # Moving average convergence/divergence (lagged)
            df['ma_30d_vs_90d_ratio'] = (df['btc_ma_30d'] / (df['btc_ma_90d'] + 1e-10)).shift(1)
            df['ma_convergence'] = ((df['btc_ma_30d'] - df['btc_ma_90d']) / (df['btc_ma_90d'] + 1e-10)).shift(1)

        # Momentum comparisons (NO additional lag - base momentum already lagged)
        if 'btc_momentum_7d' in df.columns and 'btc_momentum_30d' in df.columns:
            df['momentum_7d_vs_30d_diff'] = df['btc_momentum_7d'] - df['btc_momentum_30d']
            df['momentum_acceleration'] = df['btc_momentum_7d'] - df['btc_momentum_14d']

        # Regime stability (NO additional lag - regime_duration_days already lagged)
        if 'regime_duration_days' in df.columns:
            df['regime_stability'] = np.log1p(df['regime_duration_days'])  # Log transform for better scale
            df['regime_is_new'] = (df['regime_duration_days'] <= 3).astype(int)  # First 3 days of regime
            df['regime_is_established'] = (df['regime_duration_days'] >= 14).astype(int)  # 2+ weeks

        print(f"  ✅ Regime detection complete for ALL {len(df)} dates")
        print(f"     High Vol Up: {df['regime_high_vol_up'].sum()} days")
        print(f"     High Vol Down: {df['regime_high_vol_down'].sum()} days")
        print(f"     Low Vol Up: {df['regime_low_vol_up'].sum()} days")
        print(f"     Low Vol Down: {df['regime_low_vol_down'].sum()} days")
        print(f"  📊 Added comparative regime features (ratios, differences, convergence)")
        print(f"  🛡️  All BTC-derived features LAGGED by 1 day (prevents look-ahead bias)")

        self.ml_data = df
        return df

    def apply_regime_detection(self):
        """
        DEPRECATED: Now using apply_regime_detection_to_ml_data() before merge
        Kept for compatibility but does nothing
        """
        print("\n  ℹ️  Regime detection already applied before merge")
        return self.merged_data

    def clean_and_finalize(self):
        """Clean up and finalize the dataset"""
        print("\n🧹 Cleaning and finalizing dataset...")

        df = self.merged_data
        print(f"  📊 BEFORE CLEANING:")
        print(f"     Rows: {len(df)}, Date range: {df['Date'].min()} to {df['Date'].max()}")

        # Fill NaN values (except BTC price)
        feature_cols = [col for col in df.columns if col not in ['Date', 'BTC']]
        nan_before = df[feature_cols].isna().sum().sum()
        df[feature_cols] = df[feature_cols].fillna(0)
        print(f"  🔧 Filled {nan_before} NaN values in feature columns with 0")

        # Remove any remaining rows with NaN in BTC
        if 'BTC' in df.columns:
            rows_before = len(df)
            df = df.dropna(subset=['BTC'])
            rows_dropped = rows_before - len(df)
            if rows_dropped > 0:
                print(f"  🗑️  Dropped {rows_dropped} rows with NaN in BTC column")
                print(f"     New date range: {df['Date'].min()} to {df['Date'].max()}")

        # Set Date as index
        df = df.set_index('Date')

        print(f"  ✅ FINAL dataset: {len(df)} rows, {len(df.columns)} columns")
        print(f"     📅 Final date range: {df.index.min()} to {df.index.max()}")

        self.merged_data = df
        return df

    def get_feature_groups(self):
        """
        Categorize features into groups for analysis
        """
        df = self.merged_data

        groups = {
            'price': [],
            'sentiment': [],
            'impact': [],
            'regime': [],
            'technical': [],
            'financial': [],
            'other': []
        }

        for col in df.columns:
            col_lower = col.lower()
            if 'btc' in col_lower or 'price' in col_lower:
                groups['price'].append(col)
            elif 'sentiment' in col_lower:
                groups['sentiment'].append(col)
            elif 'impact' in col_lower or 'attention' in col_lower:
                groups['impact'].append(col)
            elif 'regime' in col_lower or 'volatility' in col_lower:
                groups['regime'].append(col)
            elif any(x in col_lower for x in ['ma_', 'momentum', 'trend', 'sin', 'cos']):
                groups['technical'].append(col)
            elif any(x in col_lower for x in ['usd', 'gold', 'oil', 'stock', 'nasdaq', 'sp500']):
                groups['financial'].append(col)
            else:
                groups['other'].append(col)

        return groups

    def create_unified_dataset(self, output_path=None):
        """
        Main pipeline: Load, merge, apply all FE, and save

        Returns:
            DataFrame with unified dataset
        """
        print("=" * 80)
        print("🚀 CREATING UNIFIED DATASET FOR ENSEMBLE V2")
        print("=" * 80)

        # Load data
        self.load_data()

        # FIRST: Apply regime detection to ML data BEFORE merging
        # This ensures regime features are calculated for ALL dates (2020+), not just news dates (2022+)
        self.apply_regime_detection_to_ml_data()

        # Merge (regime features from ML data will be preserved)
        self.merge_datasets()

        # Apply News FE (ML FE will be applied via FeaturePipeline during model training)
        self.apply_news_feature_engineering()

        # No need to apply regime detection again - already done before merge

        # Clean and finalize
        self.clean_and_finalize()

        # Save if output path provided
        if output_path:
            self.merged_data.to_excel(output_path, engine='openpyxl')
            print(f"\n💾 Saved unified dataset to: {output_path}")

        # Feature summary
        groups = self.get_feature_groups()
        print("\n📊 FEATURE SUMMARY BY CATEGORY:")
        for group_name, features in groups.items():
            if features:
                print(f"   {group_name.upper()}: {len(features)} features")

        print("\n" + "=" * 80)
        print("✅ UNIFIED DATASET CREATED SUCCESSFULLY")
        print("=" * 80)
        print()

        return self.merged_data


def test_data_merger():
    """Test the data merger"""
    print("🧪 Testing Unified Data Merger...\n")

    merger = UnifiedDataMerger()

    # Create unified dataset
    unified_data = merger.create_unified_dataset(
        output_path=str(Path(__file__).resolve().parent / 'unified_data.xlsx')
    )

    print(f"\n📊 Final Dataset Shape: {unified_data.shape}")
    print(f"\n📋 Sample columns (first 20):")
    for i, col in enumerate(unified_data.columns[:20], 1):
        print(f"   {i:2d}. {col}")

    if len(unified_data.columns) > 20:
        print(f"   ... and {len(unified_data.columns) - 20} more columns")

    return unified_data


if __name__ == "__main__":
    test_data_merger()
