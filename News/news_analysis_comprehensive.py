"""
Comprehensive News Analysis Script
Analyzes sentiment fields against BTC prices with appropriate visualizations and statistical analysis
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to reduce warnings
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import warnings
import os
import sys
from scipy import stats as scipy_stats
from datetime import datetime

# All relative paths below (processed/, plots/, Results/, ml_results/) resolve against this folder
BASE_DIR = Path(__file__).resolve().parent
os.chdir(BASE_DIR)

# Comprehensive warning suppression
warnings.filterwarnings('ignore')
warnings.filterwarnings('ignore', category=RuntimeWarning)
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', message='.*DLASCLS.*')
warnings.filterwarnings('ignore', message='.*posx and posy.*')
warnings.filterwarnings('ignore', message='.*invalid value.*')

# Suppress BLAS/LAPACK warnings at system level
os.environ['PYTHONWARNINGS'] = 'ignore'
if hasattr(sys, '_getframe'):
    import logging
    logging.getLogger('matplotlib').setLevel(logging.ERROR)

class NewsAnalyzer:
    """Comprehensive news sentiment analysis against BTC prices"""
    
    def __init__(self, analysis_file: str, market_data_file: str = "processed/combined_data_cleaned.csv", 
                 enable_time_series_features: bool = True, enable_interaction_features: bool = True,
                 max_interactions: int = 20, create_relevance_analysis: bool = True):
        """
        Initialize analyzer with data files and configuration options
        
        Args:
            analysis_file: Path to _analysis Excel file 
            market_data_file: Path to combined market data CSV
            enable_time_series_features: Whether to create moving averages, momentum, volatility features
            enable_interaction_features: Whether to create binary field interactions
            max_interactions: Maximum number of binary interactions to create
            create_relevance_analysis: Whether to create specialized relevance analysis plots
        """
        self.analysis_file = analysis_file
        self.market_data_file = market_data_file
        
        # Configuration options
        self.config = {
            'enable_time_series_features': enable_time_series_features,
            'enable_interaction_features': enable_interaction_features,
            'max_interactions': max_interactions,
            'create_relevance_analysis': create_relevance_analysis
        }
        self.analysis_df = None
        self.market_df = None
        self.merged_df = None
        
        # Field categorization
        self.binary_fields = []
        self.ordinal_fields = []
        self.continuous_fields = []
        
        # Semantic field categorization
        self.continuous_sentiment_fields = []
        self.relevance_fields = []
        self.quality_fields = []
        self.count_fields = []
        self.binary_flag_fields = []
        self.categorical_fields = []
        self.threshold_fields = []
        
        # Results storage
        self.correlations = {}
        
        # Create output directories
        self.setup_directories()
        
    def setup_directories(self):
        """Create organized directory structure for plots"""
        base_dir = Path("plots")
        
        subdirs = [
            "normal/scatter", "normal/boxplot",
            "log/scatter", "log/boxplot", 
            "pct/scatter", "pct/boxplot"
        ]
        
        for subdir in subdirs:
            (base_dir / subdir).mkdir(parents=True, exist_ok=True)
            
        print("📁 Created plot directories")
    
    def clean_data_for_analysis(self, df):
        """Comprehensive data cleaning to prevent numerical warnings"""
        df_clean = df.copy()
        
        # Replace infinities and extreme values
        for col in df_clean.select_dtypes(include=[np.number]).columns:
            # Replace infinities with NaN
            df_clean[col] = df_clean[col].replace([np.inf, -np.inf], np.nan)
            
            # Skip clipping for price columns to preserve transformations
            if col in ['btc_price', 'btc_log_price', 'btc_pct_change']:
                continue
                
            # Replace extremely large values that might cause numerical issues
            if df_clean[col].dtype in ['float64', 'float32']:
                # Cap at reasonable limits to prevent overflow
                max_val = np.finfo(df_clean[col].dtype).max / 1e10
                min_val = np.finfo(df_clean[col].dtype).min / 1e10
                df_clean[col] = df_clean[col].clip(lower=min_val, upper=max_val)
        
        return df_clean
    
    def get_field_patterns(self):
        """Define patterns for semantic field detection"""
        return {
            'continuous_sentiment': [
                'sentiment_direction', 'sentiment_strength', 'sentiment_direction_btc',
                'impact_magnitude', 'certainty_level', 'attention_weight'
            ],
            'relevance': ['_relevance'],  # Pattern for fields ending with _relevance
            'quality': ['quality_score', 'quality', 'avg_quality'],
            'count': ['total_articles', 'total_word_count', 'article_count', '_count'],
            'binary_flags': ['is_', 'has_', 'requires_', 'breakthrough_', 'dominant_', 'impact_scope_'],
            'categorical': ['news_category', 'impact_scope', 'time_horizon', '_news', '_adoption', '_regulatory'],
            'threshold': ['_magnitude', '_level', '_weight', '_score', '_strength']
        }
    
    def detect_field_type_semantic(self, field_name, field_data):
        """
        Detect field type based on semantic meaning and data characteristics
        
        Args:
            field_name: Name of the field
            field_data: Pandas Series with field data
            
        Returns:
            field_type: String indicating the semantic field type
        """
        patterns = self.get_field_patterns()
        
        # Get unique values for analysis
        unique_vals = set(field_data.dropna().unique())
        
        # 1. Check for continuous sentiment fields (exact matches or contains sentiment patterns)
        if (field_name in patterns['continuous_sentiment'] or 
            any(pattern in field_name for pattern in ['sentiment_direction', 'sentiment_strength', 'attention_weight'])):
            return 'continuous_sentiment'
        
        # 2. Check for relevance fields (pattern matching)
        if any(pattern in field_name for pattern in patterns['relevance']):
            return 'relevance'
        
        # 3. Check for quality fields
        if any(pattern in field_name.lower() for pattern in patterns['quality']):
            return 'quality'
        
        # 4. Check for count fields
        if any(pattern in field_name.lower() for pattern in patterns['count']):
            return 'count'
        
        # 5. Check for binary flag fields (starts with or contains common patterns)
        if any(pattern in field_name for pattern in patterns['binary_flags']):
            return 'binary_flag'
        
        # 6. Check for categorical fields (exact match or contains pattern)
        if field_name in patterns['categorical'] or any(pattern in field_name for pattern in patterns['categorical']):
            return 'categorical'
        
        # 7. Check for threshold fields (fields that can have high/low variants)
        if any(pattern in field_name for pattern in patterns['threshold']):
            return 'threshold'
        
        # 8. Fallback to data-based detection
        if unique_vals.issubset({0, 1}):
            return 'binary'
        elif field_data.dtype in ['int64', 'float64']:
            if all(isinstance(x, (int, np.integer)) for x in field_data.dropna()):
                val_range = max(unique_vals) - min(unique_vals) if unique_vals else 0
                if val_range <= 20:
                    return 'ordinal'
                else:
                    return 'continuous'
            else:
                return 'continuous'
        else:
            return 'text'
    
    def categorize_fields_semantic(self):
        """Categorize fields using semantic understanding"""
        print("🏷️  Categorizing fields with semantic understanding...")
        
        # Skip non-analysis columns
        skip_cols = ['date', 'btc_price', 'btc_log_price', 'btc_pct_change', 'dominant_relevance_category', 'sentiment_change', 'dominant_theme', 'reasoning']
        
        # Graceful handling if merged_df doesn't exist yet
        if self.merged_df is None or self.merged_df.empty:
            print("  ⚠️  No data available for field categorization")
            return
        
        # Clear all field lists
        self.binary_fields = []
        self.ordinal_fields = []
        self.continuous_fields = []
        self.continuous_sentiment_fields = []
        self.relevance_fields = []
        self.quality_fields = []
        self.count_fields = []
        self.binary_flag_fields = []
        self.categorical_fields = []
        self.threshold_fields = []
        
        # Analyze each field
        for col in self.merged_df.columns:
            if col in skip_cols or self.merged_df[col].dtype == 'object':
                continue
            
            field_type = self.detect_field_type_semantic(col, self.merged_df[col])
            
            # Add to appropriate semantic category
            if field_type == 'continuous_sentiment':
                self.continuous_sentiment_fields.append(col)
                self.continuous_fields.append(col)  # Also add to general continuous
            elif field_type == 'relevance':
                self.relevance_fields.append(col)
                self.continuous_fields.append(col)
            elif field_type == 'quality':
                self.quality_fields.append(col)
                self.continuous_fields.append(col)
            elif field_type == 'count':
                self.count_fields.append(col)
                self.continuous_fields.append(col)
            elif field_type == 'binary_flag':
                self.binary_flag_fields.append(col)
                self.binary_fields.append(col)
            elif field_type == 'categorical':
                self.categorical_fields.append(col)
                self.ordinal_fields.append(col)
            elif field_type == 'threshold':
                self.threshold_fields.append(col)
                self.continuous_fields.append(col)
            elif field_type == 'binary':
                self.binary_fields.append(col)
            elif field_type == 'ordinal':
                self.ordinal_fields.append(col)
            elif field_type == 'continuous':
                self.continuous_fields.append(col)
        
        # Print categorization results
        print(f"  📊 Continuous sentiment fields ({len(self.continuous_sentiment_fields)}): {self.continuous_sentiment_fields[:3]}...")
        print(f"  🎯 Relevance fields ({len(self.relevance_fields)}): {self.relevance_fields[:3]}...")
        print(f"  ⭐ Quality fields ({len(self.quality_fields)}): {self.quality_fields[:3]}...")
        print(f"  📈 Count fields ({len(self.count_fields)}): {self.count_fields[:3]}...")
        print(f"  🏷️  Binary flag fields ({len(self.binary_flag_fields)}): {self.binary_flag_fields[:3]}...")
        print(f"  📂 Categorical fields ({len(self.categorical_fields)}): {self.categorical_fields[:3]}...")
        print(f"  🌡️  Threshold fields ({len(self.threshold_fields)}): {self.threshold_fields[:3]}...")
        print(f"  📊 Total binary fields ({len(self.binary_fields)}): {self.binary_fields[:3]}...")
        print(f"  📈 Total ordinal fields ({len(self.ordinal_fields)}): {self.ordinal_fields[:3]}...")
        print(f"  🌊 Total continuous fields ({len(self.continuous_fields)}): {self.continuous_fields[:3]}...")
    
    def load_data(self):
        """Load and prepare analysis and market data"""
        print("📊 Loading data...")
        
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
        
        # Convert date columns and remove timezone info for consistent merging
        if 'Date' in self.market_df.columns:
            self.market_df['Date'] = pd.to_datetime(self.market_df['Date']).dt.tz_localize(None)
        if 'date' in self.analysis_df.columns:
            self.analysis_df['date'] = pd.to_datetime(self.analysis_df['date']).dt.tz_localize(None)
            
    def merge_data(self):
        """Merge analysis and market data on date"""
        print("🔗 Merging datasets...")
        
        # Prepare market data - extract only BTC column
        btc_data = self.market_df[['Date', 'BTC']].copy()
        btc_data.columns = ['date', 'btc_price']
        
        # Merge datasets
        self.merged_df = pd.merge(
            self.analysis_df, 
            btc_data, 
            on='date', 
            how='inner'
        )
        
        print(f"  ✅ Merged data: {len(self.merged_df)} rows")
        
        if len(self.merged_df) == 0:
            raise Exception("No matching dates found between datasets")
    
    def categorize_fields(self):
        """Automatically categorize fields by type"""
        print("🏷️  Categorizing fields...")
        
        # Skip non-analysis columns (including string columns that can't be analyzed)
        skip_cols = ['date', 'btc_price', 'btc_log_price', 'btc_pct_change', 'dominant_relevance_category', 'sentiment_change', 'dominant_theme', 'reasoning']
        
        # Also skip any string/object columns
        for col in self.merged_df.columns:
            if self.merged_df[col].dtype == 'object' and col not in skip_cols:
                skip_cols.append(col)
        
        # Clear field lists before re-categorizing
        self.binary_fields = []
        self.ordinal_fields = []
        self.continuous_fields = []
        
        for col in self.merged_df.columns:
            if col in skip_cols:
                continue
                
            # Get unique values to determine type
            unique_vals = set(self.merged_df[col].dropna().unique())
            
            # Binary fields (only 0 and 1)
            if unique_vals.issubset({0, 1}):
                self.binary_fields.append(col)
            
            # Check if it's numeric
            elif self.merged_df[col].dtype in ['int64', 'float64']:
                # Ordinal fields (limited range of integers)
                if all(isinstance(x, (int, np.integer)) for x in self.merged_df[col].dropna()):
                    val_range = max(unique_vals) - min(unique_vals)
                    if val_range <= 20:  # Reasonable range for ordinal
                        self.ordinal_fields.append(col)
                    else:
                        self.continuous_fields.append(col)
                else:
                    # Continuous numeric fields
                    self.continuous_fields.append(col)
        
        print(f"  📊 Binary fields ({len(self.binary_fields)}): {self.binary_fields[:5]}...")
        print(f"  📈 Ordinal fields ({len(self.ordinal_fields)}): {self.ordinal_fields[:5]}...")
        print(f"  🌊 Continuous fields ({len(self.continuous_fields)}): {self.continuous_fields[:5]}...")
    
    def create_price_transformations(self):
        """Create BTC price transformations"""
        print("🔄 Creating BTC price transformations...")
        
        # Log transformation
        self.merged_df['btc_log_price'] = np.log(self.merged_df['btc_price'])
        
        # Percentage change
        self.merged_df = self.merged_df.sort_values('date')
        self.merged_df['btc_pct_change'] = self.merged_df['btc_price'].pct_change() * 100
        
        # Remove NaN values from pct_change
        self.merged_df = self.merged_df.dropna(subset=['btc_pct_change'])
        
        # Diagnostic: Check price transformations
        print(f"  🔍 Price transformation diagnostics:")
        print(f"     Normal price range: {self.merged_df['btc_price'].min():.2f} to {self.merged_df['btc_price'].max():.2f}")
        print(f"     Log price range: {self.merged_df['btc_log_price'].min():.4f} to {self.merged_df['btc_log_price'].max():.4f}")
        print(f"     Pct change range: {self.merged_df['btc_pct_change'].min():.2f}% to {self.merged_df['btc_pct_change'].max():.2f}%")
        print(f"     Sample normal prices: {list(self.merged_df['btc_price'].head(3))}")
        print(f"     Sample log prices: {list(self.merged_df['btc_log_price'].head(3))}")
        print(f"     Sample pct changes: {list(self.merged_df['btc_pct_change'].head(3))}")
        
        print(f"  ✅ Price transformations created. Final dataset: {len(self.merged_df)} rows")
    
    def create_engineered_features(self):
        """Create flexible feature engineering based on available fields"""
        print("🔧 Creating flexible engineered features...")
        
        # Ensure data is sorted by date for time series features
        self.merged_df = self.merged_df.sort_values('date').reset_index(drop=True)
        
        # Clean data to prevent numerical issues
        self.merged_df = self.clean_data_for_analysis(self.merged_df)
        
        new_features = []
        
        # Apply field-type-specific engineering based on configuration
        if self.config['enable_time_series_features']:
            new_features.extend(self.create_time_series_features())
            new_features.extend(self.create_lag_features())
        
        new_features.extend(self.create_threshold_features())  
        new_features.extend(self.create_categorical_features())
        new_features.extend(self.create_relevance_features())
        
        if self.config['enable_interaction_features']:
            new_features.extend(self.create_interaction_features())
        
        # Add comprehensive time-aware features
        new_features.extend(self.create_time_aware_features())
        
        # Clean up NaN values from lag/rolling features
        feature_cols = [col for col in self.merged_df.columns 
                       if col not in ['date', 'btc_price', 'btc_log_price', 'btc_pct_change']]
        self.merged_df[feature_cols] = self.merged_df[feature_cols].fillna(0)
        
        print(f"  ✅ Created {len(new_features)} total engineered features")
        print(f"  📊 Total features now: {len(self.merged_df.columns) - 4} (excluding date/price columns)")
        
        return new_features
    
    def create_time_series_features(self):
        """Create time series features for continuous sentiment and count fields"""
        print("  📈 Creating time series features...")
        new_features = []
        
        # Graceful handling if no fields are categorized yet
        all_time_series_fields = []
        try:
            all_time_series_fields = self.continuous_sentiment_fields + self.count_fields + self.threshold_fields
        except (AttributeError, TypeError):
            print("    ⚠️  No time series fields categorized yet, skipping...")
            return new_features
        
        # Process continuous sentiment fields
        for field in all_time_series_fields:
            if field in self.merged_df.columns:
                # 3-day and 5-day rolling averages
                self.merged_df[f'{field}_3d_ma'] = self.merged_df[field].rolling(3, min_periods=1).mean()
                self.merged_df[f'{field}_5d_ma'] = self.merged_df[field].rolling(5, min_periods=1).mean()
                new_features.extend([f'{field}_3d_ma', f'{field}_5d_ma'])
                
                # Momentum indicators (current vs moving average)
                self.merged_df[f'{field}_momentum_3d'] = (
                    self.merged_df[field] - self.merged_df[f'{field}_3d_ma']
                )
                self.merged_df[f'{field}_momentum_5d'] = (
                    self.merged_df[field] - self.merged_df[f'{field}_5d_ma']
                )
                new_features.extend([f'{field}_momentum_3d', f'{field}_momentum_5d'])
                
                # Rolling standard deviation (volatility)
                self.merged_df[f'{field}_volatility_3d'] = self.merged_df[field].rolling(3, min_periods=1).std()
                new_features.append(f'{field}_volatility_3d')
        
        print(f"    ✅ Created {len(new_features)} time series features")
        return new_features
    
    def create_threshold_features(self):
        """Create threshold-based binary features"""
        print("  🎯 Creating threshold features...")
        new_features = []
        
        # Sentiment direction thresholds
        if 'sentiment_direction' in self.merged_df.columns:
            self.merged_df['is_bullish'] = (self.merged_df['sentiment_direction'] > 0).astype(int)
            self.merged_df['is_bearish'] = (self.merged_df['sentiment_direction'] < 0).astype(int)
            self.merged_df['is_neutral_sentiment'] = (self.merged_df['sentiment_direction'] == 0).astype(int)
            self.merged_df['is_very_bullish'] = (self.merged_df['sentiment_direction'] >= 5).astype(int)
            self.merged_df['is_very_bearish'] = (self.merged_df['sentiment_direction'] <= -5).astype(int)
            new_features.extend(['is_bullish', 'is_bearish', 'is_neutral_sentiment', 'is_very_bullish', 'is_very_bearish'])
        
        # Quality score thresholds
        for field in self.quality_fields:
            if field in self.merged_df.columns:
                self.merged_df[f'is_high_{field}'] = (self.merged_df[field] >= 70).astype(int)
                self.merged_df[f'is_low_{field}'] = (self.merged_df[field] <= 30).astype(int)
                new_features.extend([f'is_high_{field}', f'is_low_{field}'])
        
        # Threshold fields (magnitude, level, weight, score)
        for field in self.threshold_fields:
            if field in self.merged_df.columns:
                # Create high/medium/low thresholds based on field values
                field_75th = self.merged_df[field].quantile(0.75)
                field_25th = self.merged_df[field].quantile(0.25)
                
                self.merged_df[f'high_{field}'] = (self.merged_df[field] >= field_75th).astype(int)
                self.merged_df[f'low_{field}'] = (self.merged_df[field] <= field_25th).astype(int)
                new_features.extend([f'high_{field}', f'low_{field}'])
        
        # Composite sentiment strength
        if 'sentiment_direction' in self.merged_df.columns and 'impact_magnitude' in self.merged_df.columns:
            self.merged_df['sentiment_strength'] = (
                self.merged_df['sentiment_direction'] * self.merged_df['impact_magnitude'] / 10
            )
            new_features.append('sentiment_strength')
        
        # High certainty sentiment combinations
        if 'certainty_level' in self.merged_df.columns and 'sentiment_direction' in self.merged_df.columns:
            self.merged_df['high_certainty_bullish'] = (
                (self.merged_df['certainty_level'] >= 7) & (self.merged_df['sentiment_direction'] > 0)
            ).astype(int)
            self.merged_df['high_certainty_bearish'] = (
                (self.merged_df['certainty_level'] >= 7) & (self.merged_df['sentiment_direction'] < 0)
            ).astype(int)
            new_features.extend(['high_certainty_bullish', 'high_certainty_bearish'])
        
        print(f"    ✅ Created {len(new_features)} threshold features")
        return new_features
    
    def create_categorical_features(self):
        """Create features from categorical fields"""
        print("  📂 Creating categorical features...")
        new_features = []
        
        # News category features
        if 'news_category' in self.merged_df.columns:
            # Get unique categories dynamically
            unique_categories = self.merged_df['news_category'].dropna().unique()
            for category in unique_categories:
                if pd.notna(category):
                    # Create safe feature name
                    safe_name = f"is_category_{int(category)}"
                    self.merged_df[safe_name] = (self.merged_df['news_category'] == category).astype(int)
                    new_features.append(safe_name)
        
        # Impact scope features
        if 'impact_scope' in self.merged_df.columns:
            unique_scopes = self.merged_df['impact_scope'].dropna().unique()
            for scope in unique_scopes:
                if pd.notna(scope):
                    safe_name = f"is_scope_{int(scope)}"
                    self.merged_df[safe_name] = (self.merged_df['impact_scope'] == scope).astype(int)
                    new_features.append(safe_name)
        
        # Time horizon features
        if 'time_horizon' in self.merged_df.columns:
            unique_horizons = self.merged_df['time_horizon'].dropna().unique()
            for horizon in unique_horizons:
                if pd.notna(horizon):
                    safe_name = f"is_horizon_{int(horizon)}"
                    self.merged_df[safe_name] = (self.merged_df['time_horizon'] == horizon).astype(int)
                    new_features.append(safe_name)
        
        # Impact & scope combinations (if both exist)
        if 'impact_scope' in self.merged_df.columns and 'impact_magnitude' in self.merged_df.columns:
            # High impact combinations per scope
            unique_scopes = self.merged_df['impact_scope'].dropna().unique()
            for scope in unique_scopes:
                if pd.notna(scope):
                    feature_name = f'high_impact_scope_{int(scope)}'
                    self.merged_df[feature_name] = (
                        (self.merged_df['impact_scope'] == scope) & (self.merged_df['impact_magnitude'] >= 7)
                    ).astype(int)
                    new_features.append(feature_name)
        
        print(f"    ✅ Created {len(new_features)} categorical features")
        return new_features
    
    def create_relevance_features(self):
        """Create features from relevance fields"""
        print("  🎯 Creating relevance features...")
        new_features = []
        
        if not self.relevance_fields:
            print("    No relevance fields found")
            return new_features
        
        # High relevance thresholds
        for field in self.relevance_fields:
            if field in self.merged_df.columns:
                self.merged_df[f'high_{field}'] = (self.merged_df[field] >= 50).astype(int)
                new_features.append(f'high_{field}')
        
        # Dominant relevance analysis (if multiple relevance fields)
        if len(self.relevance_fields) >= 2:
            relevance_matrix = self.merged_df[self.relevance_fields]
            self.merged_df['dominant_relevance_category'] = relevance_matrix.idxmax(axis=1)
            
            # Binary indicators for dominant category
            for field in self.relevance_fields:
                self.merged_df[f'dominant_{field}'] = (
                    self.merged_df['dominant_relevance_category'] == field
                ).astype(int)
                new_features.append(f'dominant_{field}')
        
        print(f"    ✅ Created {len(new_features)} relevance features")
        return new_features
    
    def create_interaction_features(self):
        """Create interaction features between binary fields"""
        print("  🤝 Creating interaction features...")
        new_features = []
        
        # Get current binary fields (excluding engineered ones to avoid recursion)
        original_binary_fields = [col for col in self.binary_flag_fields 
                                if col in self.merged_df.columns and 
                                not any(suffix in col for suffix in ['_lag', '_volatility', '_momentum', '_ma', '_X_'])]
        
        # Crisis/opportunity composite indicators
        crisis_patterns = ['breaking_news', 'urgent', 'immediate_attention']
        crisis_fields = [field for field in original_binary_fields 
                        if any(pattern in field.lower() for pattern in crisis_patterns)]
        
        if crisis_fields:
            self.merged_df['crisis_indicator'] = self.merged_df[crisis_fields].sum(axis=1)
            self.merged_df['is_crisis_day'] = (self.merged_df['crisis_indicator'] >= 2).astype(int)
            new_features.extend(['crisis_indicator', 'is_crisis_day'])
        
        opportunity_patterns = ['breakthrough', 'headline', 'high_impact']
        opportunity_fields = [field for field in original_binary_fields 
                             if any(pattern in field.lower() for pattern in opportunity_patterns)]
        
        if opportunity_fields:
            self.merged_df['opportunity_indicator'] = self.merged_df[opportunity_fields].sum(axis=1)
            self.merged_df['is_opportunity_day'] = (self.merged_df['opportunity_indicator'] >= 2).astype(int)
            new_features.extend(['opportunity_indicator', 'is_opportunity_day'])
        
        # Create selective pairwise interactions (limit to most meaningful)
        if len(original_binary_fields) >= 2:
            # Limit interactions to avoid feature explosion (use configuration)
            max_interactions = min(self.config['max_interactions'], len(original_binary_fields))
            interaction_count = 0
            
            for i, field1 in enumerate(original_binary_fields[:max_interactions]):
                for field2 in original_binary_fields[i+1:max_interactions]:
                    if interaction_count >= self.config['max_interactions']:  # Cap total interactions
                        break
                    
                    # Create meaningful interaction name
                    name1 = field1.replace('is_', '').replace('has_', '')[:10]
                    name2 = field2.replace('is_', '').replace('has_', '')[:10]
                    interaction_name = f"{name1}_X_{name2}"
                    
                    self.merged_df[interaction_name] = (
                        self.merged_df[field1] * self.merged_df[field2]
                    ).astype(int)
                    new_features.append(interaction_name)
                    interaction_count += 1
        
        print(f"    ✅ Created {len(new_features)} interaction features")
        return new_features
    
    def create_lag_features(self):
        """Create lag features for time-dependent analysis"""
        print("  ⏮️  Creating lag features...")
        new_features = []
        
        # Create lag features for key continuous sentiment fields
        lag_fields = self.continuous_sentiment_fields + self.threshold_fields
        
        for field in lag_fields:
            if field in self.merged_df.columns:
                self.merged_df[f'{field}_lag1'] = self.merged_df[field].shift(1)
                self.merged_df[f'{field}_lag2'] = self.merged_df[field].shift(2)
                new_features.extend([f'{field}_lag1', f'{field}_lag2'])
        
        # Sentiment change analysis
        if 'sentiment_direction' in self.merged_df.columns:
            self.merged_df['sentiment_change'] = self.merged_df['sentiment_direction'].diff().abs()
            self.merged_df['sentiment_volatility_3d'] = self.merged_df['sentiment_change'].rolling(3, min_periods=1).mean()
            new_features.extend(['sentiment_change', 'sentiment_volatility_3d'])
        
        print(f"    ✅ Created {len(new_features)} lag features")
        return new_features
    
    def create_time_aware_features(self):
        """Create comprehensive time-aware features for ML to discover temporal patterns"""
        print("  ⏰ Creating time-aware features...")
        new_features = []
        
        # Ensure we have a proper datetime index
        self.merged_df = self.merged_df.sort_values('date').reset_index(drop=True)
        
        # 1. BASIC TEMPORAL FEATURES
        print("    📅 Creating basic temporal features...")
        self.merged_df['day_of_week'] = self.merged_df['date'].dt.dayofweek  # 0=Monday, 6=Sunday
        self.merged_df['month'] = self.merged_df['date'].dt.month
        self.merged_df['quarter'] = self.merged_df['date'].dt.quarter
        self.merged_df['day_of_month'] = self.merged_df['date'].dt.day
        self.merged_df['week_of_year'] = self.merged_df['date'].dt.isocalendar().week
        self.merged_df['days_since_start'] = (self.merged_df['date'] - self.merged_df['date'].min()).dt.days
        new_features.extend(['day_of_week', 'month', 'quarter', 'day_of_month', 'week_of_year', 'days_since_start'])
        
        # 2. ROLLING PRICE RELATIONSHIPS (Let ML learn when correlations change)
        print("    📈 Creating rolling correlation features...")
        key_sentiment_fields = [field for field in self.continuous_sentiment_fields[:5]]  # Limit to top 5
        
        for field in key_sentiment_fields:
            if field in self.merged_df.columns:
                # Rolling correlations (30, 60, 90 day windows)
                for window in [30, 60, 90]:
                    if len(self.merged_df) > window:
                        # Calculate rolling correlation
                        rolling_corr = self.merged_df[field].rolling(window, min_periods=window//2).corr(
                            self.merged_df['btc_price']
                        )
                        self.merged_df[f'{field}_btc_corr_{window}d'] = rolling_corr
                        new_features.append(f'{field}_btc_corr_{window}d')
                        
                        # Correlation change (how correlation is evolving)
                        if window == 30:  # Only for shortest window to avoid too many features
                            corr_change = rolling_corr.diff(7)  # Change over past week
                            self.merged_df[f'{field}_corr_change_7d'] = corr_change
                            new_features.append(f'{field}_corr_change_7d')
        
        # 3. VOLATILITY REGIME DETECTION (Auto-detected, not manual)
        print("    📊 Creating volatility regime features...")
        # Price volatility indicators
        self.merged_df['btc_volatility_7d'] = self.merged_df['btc_pct_change'].rolling(7, min_periods=1).std()
        self.merged_df['btc_volatility_30d'] = self.merged_df['btc_pct_change'].rolling(30, min_periods=1).std()
        new_features.extend(['btc_volatility_7d', 'btc_volatility_30d'])
        
        # Volatility regime indicators (relative to recent history)
        vol_30d = self.merged_df['btc_volatility_30d']
        vol_90d_median = vol_30d.rolling(90, min_periods=30).median()
        self.merged_df['is_high_volatility_regime'] = (vol_30d > vol_90d_median * 1.5).astype(int)
        self.merged_df['is_low_volatility_regime'] = (vol_30d < vol_90d_median * 0.5).astype(int)
        new_features.extend(['is_high_volatility_regime', 'is_low_volatility_regime'])
        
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
        
        # Add regime features to the list
        regime_features = ['regime_high_vol_up', 'regime_high_vol_down', 'regime_low_vol_up', 'regime_low_vol_down']
        new_features.extend(regime_features)
        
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
        print("    🚀 Creating momentum features...")
        # Price momentum over different windows
        for window in [7, 14, 30]:
            self.merged_df[f'btc_momentum_{window}d'] = (
                self.merged_df['btc_price'] / self.merged_df['btc_price'].shift(window) - 1
            ) * 100
            new_features.append(f'btc_momentum_{window}d')
        
        # Trend strength (how consistently prices move in one direction)
        self.merged_df['price_trend_strength_7d'] = (
            self.merged_df['btc_pct_change'].rolling(7).apply(
                lambda x: (x > 0).sum() / len(x) if len(x) > 0 else 0.5
            )
        )
        new_features.append('price_trend_strength_7d')
        
        # 5. SENTIMENT-PRICE RELATIONSHIP EVOLUTION
        print("    💭 Creating sentiment relationship features...")
        if 'sentiment_direction_btc' in self.merged_df.columns:
            # Rolling average sentiment
            self.merged_df['sentiment_ma_30d'] = self.merged_df['sentiment_direction_btc'].rolling(30, min_periods=1).mean()
            self.merged_df['sentiment_ma_90d'] = self.merged_df['sentiment_direction_btc'].rolling(90, min_periods=1).mean()
            new_features.extend(['sentiment_ma_30d', 'sentiment_ma_90d'])
            
            # Sentiment momentum
            self.merged_df['sentiment_momentum_7d'] = (
                self.merged_df['sentiment_ma_30d'] - self.merged_df['sentiment_ma_30d'].shift(7)
            )
            new_features.append('sentiment_momentum_7d')
            
            # Sentiment vs price direction alignment
            price_direction = (self.merged_df['btc_pct_change'] > 0).astype(int)
            sentiment_direction = (self.merged_df['sentiment_direction_btc'] > 0).astype(int)
            self.merged_df['sentiment_price_alignment'] = (price_direction == sentiment_direction).astype(int)
            new_features.append('sentiment_price_alignment')
            
            # Rolling alignment rate (how often sentiment and price agree)
            self.merged_df['sentiment_price_alignment_30d'] = (
                self.merged_df['sentiment_price_alignment'].rolling(30, min_periods=1).mean()
            )
            new_features.append('sentiment_price_alignment_30d')
        
        # 6. NEWS FLOW INTENSITY FEATURES
        print("    📰 Creating news flow features...")
        if 'total_articles' in self.merged_df.columns:
            # News flow momentum
            self.merged_df['news_flow_7d'] = self.merged_df['total_articles'].rolling(7, min_periods=1).sum()
            self.merged_df['news_flow_30d'] = self.merged_df['total_articles'].rolling(30, min_periods=1).sum()
            new_features.extend(['news_flow_7d', 'news_flow_30d'])
            
            # News intensity spikes
            news_30d_median = self.merged_df['news_flow_30d'].rolling(90, min_periods=30).median()
            self.merged_df['news_intensity_spike'] = (
                self.merged_df['news_flow_7d'] > news_30d_median * 2
            ).astype(int)
            new_features.append('news_intensity_spike')
        
        # 7. CYCLICAL FEATURES (Let ML discover weekly/monthly patterns)
        print("    🔄 Creating cyclical features...")
        # Sine/cosine encoding for cyclical time features
        import math
        
        # Weekly cycle
        self.merged_df['week_sin'] = np.sin(2 * math.pi * self.merged_df['day_of_week'] / 7)
        self.merged_df['week_cos'] = np.cos(2 * math.pi * self.merged_df['day_of_week'] / 7)
        new_features.extend(['week_sin', 'week_cos'])
        
        # Monthly cycle
        self.merged_df['month_sin'] = np.sin(2 * math.pi * self.merged_df['month'] / 12)
        self.merged_df['month_cos'] = np.cos(2 * math.pi * self.merged_df['month'] / 12)
        new_features.extend(['month_sin', 'month_cos'])
        
        # 8. MARKET REGIME PROXIES (Data-driven, not manual)
        print("    🎯 Creating market regime proxies...")
        # Trend regime (based on moving averages)
        self.merged_df['btc_above_ma_30d'] = (
            self.merged_df['btc_price'] > self.merged_df['btc_price'].rolling(30).mean()
        ).astype(int)
        self.merged_df['btc_above_ma_90d'] = (
            self.merged_df['btc_price'] > self.merged_df['btc_price'].rolling(90).mean()
        ).astype(int)
        new_features.extend(['btc_above_ma_30d', 'btc_above_ma_90d'])
        
        # Regime stability (how long in current regime)
        trend_regime = self.merged_df['btc_above_ma_30d']
        regime_changes = trend_regime.diff().fillna(0) != 0
        regime_duration = trend_regime.groupby(regime_changes.cumsum()).cumcount()
        self.merged_df['regime_duration_days'] = regime_duration
        new_features.append('regime_duration_days')
        
        print(f"    ✅ Created {len(new_features)} time-aware features")
        return new_features
    
    def create_scatter_plots(self, fields: List[str], price_col: str, price_type: str):
        """Create enhanced scatter plots for given fields with field-type-specific features"""
        print(f"📈 Creating enhanced scatter plots for {price_type} prices...")
        
        n_fields = len(fields)
        if n_fields == 0:
            return
        
        # Clean data for plotting
        plot_df = self.clean_data_for_analysis(self.merged_df)
        
        # Diagnostic: Check price data being used for plotting
        print(f"  🔍 Price data diagnostics for {price_type} ({price_col}):")
        if price_col in plot_df.columns:
            price_data = plot_df[price_col].dropna()
            print(f"     Range: {price_data.min():.4f} to {price_data.max():.4f}")
            print(f"     Sample values: {list(price_data.head(3))}")
        else:
            print(f"     ⚠️  Column {price_col} not found in plot data!")
            return
        
        # Debug: Check for problematic data
        print(f"  🔍 Debugging scatter plot data for {len(fields)} fields...")
        problem_fields = []
        for field in fields:
            if field in plot_df.columns:
                field_data = plot_df[field]
                price_data = plot_df[price_col]
                
                # Check for various issues
                field_issues = []
                if field_data.isna().all():
                    field_issues.append("all_nan")
                if (field_data == 0).all():
                    field_issues.append("all_zero")
                if field_data.var() == 0:
                    field_issues.append("no_variance")
                if len(field_data.unique()) == 1:
                    field_issues.append("constant")
                
                if field_issues:
                    problem_fields.append(f"{field} ({', '.join(field_issues)})")
        
        if problem_fields:
            print(f"  ⚠️  Found {len(problem_fields)} problematic fields:")
            for pf in problem_fields[:5]:  # Show first 5
                print(f"     - {pf}")
            if len(problem_fields) > 5:
                print(f"     ... and {len(problem_fields) - 5} more")
        
        # Filter out problematic fields
        valid_fields = [field for field in fields 
                       if field in plot_df.columns and 
                       not plot_df[field].isna().all() and
                       plot_df[field].var() > 0 and
                       len(plot_df[field].unique()) > 1]
        
        print(f"  📊 Plotting {len(valid_fields)} valid fields (filtered {len(fields) - len(valid_fields)} problematic ones)")
        
        if len(valid_fields) == 0:
            print("  ⚠️  No valid fields to plot")
            return
        
        fields = valid_fields  # Use only valid fields
        n_fields = len(fields)  # Update count
            
        # Calculate grid size
        n_cols = min(4, n_fields)
        n_rows = (n_fields + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
        if n_fields == 1:
            axes = [axes]
        elif n_rows == 1:
            axes = axes.reshape(1, -1)
        
        for i, field in enumerate(fields):
            row, col = i // n_cols, i % n_cols
            ax = axes[row, col] if n_rows > 1 else axes[col]
            
            # Determine field type for enhanced visualization
            field_type = self.get_field_semantic_type(field)
            
            # Create scatter plot with field-type-specific enhancements
            # Prepare clean data for this specific field
            field_clean = plot_df[field].dropna()
            price_clean = plot_df[price_col].dropna()
            common_idx = field_clean.index.intersection(price_clean.index)
            
            if len(common_idx) < 3:
                # Skip this field if insufficient data
                ax.text(0.5, 0.5, f'Insufficient data\nfor {field}', 
                       ha='center', va='center', transform=ax.transAxes)
                ax.set_xlabel(field)
                ax.set_ylabel(f'BTC {price_type.title()} Price')
                ax.set_title(f'{field}\n(No data)')
                continue
                
            field_plot = field_clean.loc[common_idx]
            price_plot = price_clean.loc[common_idx]
            
            # Time-based color mapping using viridis (oldest to newest)
            # Create color mapping based on date
            dates = plot_df['date'].loc[common_idx]
            # Convert dates to numeric values for color mapping
            date_numeric = (dates - dates.min()).dt.days  # Days since earliest date
            
            # Create scatter plot with viridis colors (purple=old, yellow=new)
            scatter = ax.scatter(field_plot, price_plot, c=date_numeric, 
                               cmap='viridis', alpha=0.7, s=30)
            
            # Add colorbar to show time progression
            cbar = plt.colorbar(scatter, ax=ax, shrink=0.8)
            cbar.set_label('Days since start', fontsize=8)
            
            # Add date range info to the first plot only
            if i == 0:  # Only for first subplot
                earliest_date = dates.min().strftime('%Y-%m-%d')
                latest_date = dates.max().strftime('%Y-%m-%d')
                print(f"    🎨 Viridis coloring applied: {earliest_date} (purple) → {latest_date} (yellow)")
                print(f"    🔬 Sample data for {field} vs {price_col}:")
                print(f"       Field values: {list(field_plot.head(3))}")
                print(f"       Price values: {list(price_plot.head(3))}")
                print(f"       Price column being used: {price_col}")
                
                # Add date range as subtitle to the first plot
                ax.text(0.5, -0.15, f'Data range: {earliest_date} to {latest_date}', 
                       ha='center', va='top', transform=ax.transAxes, 
                       fontsize=8, style='italic', color='gray')
            
            # Add trend line
            try:
                # Use the same cleaned data we used for scatter plot
                if len(field_plot) > 2 and field_plot.var() > 0 and price_plot.var() > 0:
                    z = np.polyfit(field_plot, price_plot, 1)
                    p = np.poly1d(z)
                    x_trend = np.linspace(field_plot.min(), field_plot.max(), 100)
                    ax.plot(x_trend, p(x_trend), "white", linestyle="--", alpha=0.9, linewidth=2)
            except Exception as e:
                pass  # Skip if trend line calculation fails
            
            # Calculate correlation with the same cleaned data
            try:
                if len(field_plot) >= 3 and field_plot.var() > 0 and price_plot.var() > 0:
                    corr = field_plot.corr(price_plot)
                    if np.isnan(corr) or np.isinf(corr):
                        corr = 0.0
                else:
                    corr = 0.0
            except Exception as e:
                print(f"    ⚠️  Correlation calculation failed for {field}: {e}")
                corr = 0.0
            
            # Create field type indicator for title
            type_indicator = {
                'continuous_sentiment': '📊',
                'relevance': '🎯',
                'quality': '⭐',
                'count': '📈',
                'threshold': '🌡️'
            }.get(field_type, '📋')
            
            ax.set_xlabel(field)
            ax.set_ylabel(f'BTC {price_type.title()} Price')
            ax.set_title(f'{type_indicator} {field}\n(r = {corr:.3f})')
            ax.grid(True, alpha=0.3)
        
        # Hide empty subplots
        for i in range(n_fields, n_rows * n_cols):
            row, col = i // n_cols, i % n_cols
            ax = axes[row, col] if n_rows > 1 else axes[col]
            ax.set_visible(False)
        
        plt.tight_layout()
        plt.savefig(f'plots/{price_type}/scatter/scatter_plots.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # BONUS: Create alternative scatter plots - Days since Start vs field with viridis colors for Price
        self.create_alternative_scatter_plots(fields, price_col, price_type)
    
    def create_alternative_scatter_plots(self, fields: List[str], price_col: str, price_type: str):
        """Create alternative scatter plots: Days since Start vs field with viridis colors for Price"""
        print(f"🔄 Creating alternative scatter plots (Days vs Field, colored by Price) for {price_type} prices...")
        
        n_fields = len(fields)
        if n_fields == 0:
            return
        
        # Clean data for plotting
        plot_df = self.clean_data_for_analysis(self.merged_df)
        
        # Check if days_since_start exists
        if 'days_since_start' not in plot_df.columns:
            print("  ⚠️  days_since_start column not found, skipping alternative plots")
            return
        
        # Diagnostic: Check price data being used for coloring
        print(f"  🔍 Alternative plot diagnostics for {price_type} ({price_col}):")
        if price_col in plot_df.columns:
            price_data = plot_df[price_col].dropna()
            print(f"     Price range for coloring: {price_data.min():.4f} to {price_data.max():.4f}")
            print(f"     Sample price values: {list(price_data.head(3))}")
        else:
            print(f"     ⚠️  Column {price_col} not found in plot data!")
            return
        
        # Filter out problematic fields (same logic as original plots)
        valid_fields = [field for field in fields 
                       if field in plot_df.columns and 
                       not plot_df[field].isna().all() and
                       plot_df[field].var() > 0 and
                       len(plot_df[field].unique()) > 1]
        
        print(f"  📊 Creating alternative plots for {len(valid_fields)} valid fields")
        
        if len(valid_fields) == 0:
            print("  ⚠️  No valid fields to plot in alternative format")
            return
        
        fields = valid_fields
        n_fields = len(fields)
            
        # Calculate grid size
        n_cols = min(4, n_fields)
        n_rows = (n_fields + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
        if n_fields == 1:
            axes = [axes]
        elif n_rows == 1:
            axes = axes.reshape(1, -1)
        
        for i, field in enumerate(fields):
            row, col = i // n_cols, i % n_cols
            ax = axes[row, col] if n_rows > 1 else axes[col]
            
            # Determine field type for enhanced visualization
            field_type = self.get_field_semantic_type(field)
            
            # Prepare clean data for this specific field
            field_clean = plot_df[field].dropna()
            price_clean = plot_df[price_col].dropna()
            days_clean = plot_df['days_since_start'].dropna()
            common_idx = field_clean.index.intersection(price_clean.index).intersection(days_clean.index)
            
            if len(common_idx) < 3:
                # Skip this field if insufficient data
                ax.text(0.5, 0.5, f'Insufficient data\nfor {field}', 
                       ha='center', va='center', transform=ax.transAxes)
                ax.set_xlabel('Days since start')
                ax.set_ylabel(field)
                ax.set_title(f'{field}\n(No data)')
                continue
                
            field_plot = field_clean.loc[common_idx]
            price_plot = price_clean.loc[common_idx]
            days_plot = days_clean.loc[common_idx]
            
            # Create scatter plot: Days since Start (X) vs field (Y), colored by Price using viridis
            scatter = ax.scatter(days_plot, field_plot, c=price_plot, 
                               cmap='viridis', alpha=0.7, s=30)
            
            # Add colorbar to show price values
            cbar = plt.colorbar(scatter, ax=ax, shrink=0.8)
            cbar.set_label(f'BTC {price_type.title()} Price', fontsize=8)
            
            # Add price range info to the first plot only
            if i == 0:  # Only for first subplot
                price_min = price_plot.min()
                price_max = price_plot.max()
                print(f"    🎨 Alternative viridis coloring applied: ${price_min:.0f} (purple) → ${price_max:.0f} (yellow)")
                print(f"    🔬 Sample alternative data for Days vs {field}:")
                print(f"       Days values: {list(days_plot.head(3))}")
                print(f"       Field values: {list(field_plot.head(3))}")
                print(f"       Price values for coloring: {list(price_plot.head(3))}")
                
                # Add price range as subtitle to the first plot
                ax.text(0.5, -0.15, f'Price range: ${price_min:.0f} to ${price_max:.0f}', 
                       ha='center', va='top', transform=ax.transAxes, 
                       fontsize=8, style='italic', color='gray')
            
            # Add trend line for Days vs field relationship
            try:
                if len(days_plot) > 2 and days_plot.var() > 0 and field_plot.var() > 0:
                    z = np.polyfit(days_plot, field_plot, 1)
                    p = np.poly1d(z)
                    x_trend = np.linspace(days_plot.min(), days_plot.max(), 100)
                    ax.plot(x_trend, p(x_trend), "white", linestyle="--", alpha=0.9, linewidth=2)
            except Exception as e:
                pass  # Skip if trend line calculation fails
            
            # Calculate correlation between days and field (not days vs price)
            try:
                if len(days_plot) >= 3 and days_plot.var() > 0 and field_plot.var() > 0:
                    corr = days_plot.corr(field_plot)
                    if np.isnan(corr) or np.isinf(corr):
                        corr = 0.0
                else:
                    corr = 0.0
            except Exception as e:
                print(f"    ⚠️  Alternative correlation calculation failed for {field}: {e}")
                corr = 0.0
            
            # Create field type indicator for title
            type_indicator = {
                'continuous_sentiment': '📊',
                'relevance': '🎯',
                'quality': '⭐',
                'count': '📈',
                'threshold': '🌡️'
            }.get(field_type, '📋')
            
            ax.set_xlabel('Days since start')
            ax.set_ylabel(field)
            ax.set_title(f'{type_indicator} Days vs {field}\n(r = {corr:.3f})')
            ax.grid(True, alpha=0.3)
        
        # Hide empty subplots
        for i in range(n_fields, n_rows * n_cols):
            row, col = i // n_cols, i % n_cols
            ax = axes[row, col] if n_rows > 1 else axes[col]
            ax.set_visible(False)
        
        plt.tight_layout()
        plt.savefig(f'plots/{price_type}/scatter/alternative_scatter_plots.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def create_3d_scatter_plots(self, fields: List[str], price_col: str, price_type: str):
        """Create 3D scatter plots with field vs BTC price vs time"""
        print(f"🌐 Creating 3D scatter plots for {price_type} prices...")
        
        n_fields = len(fields)
        if n_fields == 0:
            return
        
        # Clean data for plotting
        plot_df = self.clean_data_for_analysis(self.merged_df)
        
        # Diagnostic: Check price data being used for plotting
        print(f"  🔍 3D Price data diagnostics for {price_type} ({price_col}):")
        if price_col in plot_df.columns:
            price_data = plot_df[price_col].dropna()
            print(f"     Range: {price_data.min():.4f} to {price_data.max():.4f}")
            print(f"     Sample values: {list(price_data.head(3))}")
        else:
            print(f"     ⚠️  Column {price_col} not found in plot data!")
            return
        
        # Filter out problematic fields (same logic as 2D plots)
        valid_fields = [field for field in fields 
                       if field in plot_df.columns and 
                       not plot_df[field].isna().all() and
                       plot_df[field].var() > 0 and
                       len(plot_df[field].unique()) > 1]
        
        print(f"  📊 Creating 3D plots for {len(valid_fields)} valid fields")
        
        if len(valid_fields) == 0:
            print("  ⚠️  No valid fields to plot in 3D")
            return
        
        fields = valid_fields
        n_fields = len(fields)
        
        # Calculate grid size for 3D plots
        n_cols = min(3, n_fields)  # Fewer columns for 3D as they need more space
        n_rows = (n_fields + n_cols - 1) // n_cols
        
        fig = plt.figure(figsize=(8*n_cols, 6*n_rows))
        
        for i, field in enumerate(fields):
            # Create 3D subplot
            ax = fig.add_subplot(n_rows, n_cols, i+1, projection='3d')
            
            # Determine field type for enhanced visualization
            field_type = self.get_field_semantic_type(field)
            
            # Prepare clean data for this specific field
            field_clean = plot_df[field].dropna()
            price_clean = plot_df[price_col].dropna()
            date_clean = plot_df['date'].dropna()
            common_idx = field_clean.index.intersection(price_clean.index).intersection(date_clean.index)
            
            if len(common_idx) < 3:
                # Skip this field if insufficient data
                ax.text(0.5, 0.5, 0.5, f'Insufficient data\nfor {field}', 
                       ha='center', va='center', transform=ax.transAxes)
                ax.set_xlabel(field)
                ax.set_ylabel(f'BTC {price_type.title()} Price')
                ax.set_zlabel('Time')
                ax.set_title(f'{field}\n(No data)')
                continue
                
            field_plot = field_clean.loc[common_idx]
            price_plot = price_clean.loc[common_idx]
            dates_plot = date_clean.loc[common_idx]
            
            # Convert dates to numeric values for Z-axis (days since start)
            date_numeric = (dates_plot - dates_plot.min()).dt.days
            
            # Create 3D scatter plot with viridis colors (same as 2D version)
            scatter = ax.scatter(field_plot, price_plot, date_numeric, 
                               c=date_numeric, cmap='viridis', alpha=0.7, s=30)
            
            # Add colorbar
            cbar = plt.colorbar(scatter, ax=ax, shrink=0.6, pad=0.1)
            cbar.set_label('Days since start', fontsize=8)
            
            # Calculate correlation (same as 2D version)
            try:
                if len(field_plot) >= 3 and field_plot.var() > 0 and price_plot.var() > 0:
                    corr = field_plot.corr(price_plot)
                    if np.isnan(corr) or np.isinf(corr):
                        corr = 0.0
                else:
                    corr = 0.0
            except Exception as e:
                print(f"    ⚠️  3D Correlation calculation failed for {field}: {e}")
                corr = 0.0
            
            # Create field type indicator for title
            type_indicator = {
                'continuous_sentiment': '📊',
                'relevance': '🎯',
                'quality': '⭐',
                'count': '📈',
                'threshold': '🌡️'
            }.get(field_type, '📋')
            
            # Set labels and title
            ax.set_xlabel(field, fontsize=10)
            ax.set_ylabel(f'BTC {price_type.title()} Price', fontsize=10)
            ax.set_zlabel('Days since start', fontsize=10)
            ax.set_title(f'{type_indicator} {field}\n(r = {corr:.3f})', fontsize=11)
            
            # Add date range info to the first plot only
            if i == 0:
                earliest_date = dates_plot.min().strftime('%Y-%m-%d')
                latest_date = dates_plot.max().strftime('%Y-%m-%d')
                print(f"    🎨 3D Viridis coloring applied: {earliest_date} (purple) → {latest_date} (yellow)")
                
                # Add date range as text annotation in 3D space
                ax.text2D(0.5, -0.1, f'Data range: {earliest_date} to {latest_date}', 
                         ha='center', va='top', transform=ax.transAxes,
                         fontsize=8, style='italic', color='gray')
            
            # Adjust viewing angle for better visualization
            ax.view_init(elev=20, azim=45)
            
            # Add grid for better depth perception
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'plots/{price_type}/scatter/3d_scatter_plots.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def get_field_semantic_type(self, field_name):
        """Get the semantic type of a field"""
        if field_name in self.continuous_sentiment_fields:
            return 'continuous_sentiment'
        elif field_name in self.relevance_fields:
            return 'relevance'
        elif field_name in self.quality_fields:
            return 'quality'
        elif field_name in self.count_fields:
            return 'count'
        elif field_name in self.threshold_fields:
            return 'threshold'
        elif field_name in self.binary_flag_fields:
            return 'binary_flag'
        elif field_name in self.categorical_fields:
            return 'categorical'
        else:
            return 'other'
    
    def create_box_plots(self, fields: List[str], price_col: str, price_type: str):
        """Create enhanced box plots for binary fields with field-type-specific information"""
        print(f"📦 Creating enhanced box plots for {price_type} prices...")
        
        n_fields = len(fields)
        if n_fields == 0:
            return
            
        # Calculate grid size
        n_cols = min(3, n_fields)
        n_rows = (n_fields + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(6*n_cols, 4*n_rows))
        if n_fields == 1:
            axes = [axes]
        elif n_rows == 1:
            axes = axes.reshape(1, -1)
        
        for i, field in enumerate(fields):
            row, col = i // n_cols, i % n_cols
            ax = axes[row, col] if n_rows > 1 else axes[col]
            
            # Determine field type for enhanced labeling
            field_type = self.get_field_semantic_type(field)
            
            # Create box plot
            data_0 = self.merged_df[self.merged_df[field] == 0][price_col]
            data_1 = self.merged_df[self.merged_df[field] == 1][price_col]
            
            # Get better labels based on field type
            if field_type == 'binary_flag':
                if field.startswith('is_'):
                    labels = ['No', 'Yes']
                elif field.startswith('has_'):
                    labels = ['Absent', 'Present']
                else:
                    labels = ['False', 'True']
            else:
                labels = ['0', '1']
            
            box_data = [data_0.dropna(), data_1.dropna()]
            bp = ax.boxplot(box_data, labels=labels, patch_artist=True)
            
            # Color the boxes based on field type
            if field_type == 'binary_flag':
                bp['boxes'][0].set_facecolor('lightcoral')
                bp['boxes'][1].set_facecolor('lightgreen')
            else:
                bp['boxes'][0].set_facecolor('lightblue')
                bp['boxes'][1].set_facecolor('lightcyan')
            
            # Calculate statistics
            mean_diff = data_1.mean() - data_0.mean() if len(data_1) > 0 and len(data_0) > 0 else 0
            median_diff = data_1.median() - data_0.median() if len(data_1) > 0 and len(data_0) > 0 else 0
            
            # Count occurrences
            count_0, count_1 = len(data_0), len(data_1)
            total_count = count_0 + count_1
            pct_1 = (count_1 / total_count * 100) if total_count > 0 else 0
            
            # T-test if enough data
            try:
                from scipy import stats
                if len(data_0) > 1 and len(data_1) > 1:
                    t_stat, p_val = stats.ttest_ind(data_0, data_1)
                    significance = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else ""
                else:
                    significance = ""
            except:
                significance = ""
            
            # Create field type indicator for title
            type_indicator = {
                'binary_flag': '🏷️',
                'categorical': '📂',
                'threshold': '🌡️'
            }.get(field_type, '📋')
            
            ax.set_xlabel(field)
            ax.set_ylabel(f'BTC {price_type.title()} Price')
            
            # Enhanced title with more information
            title_parts = [
                f'{type_indicator} {field}',
                f'Δμ = {mean_diff:.0f} {significance}',
                f'{count_1}/{total_count} ({pct_1:.1f}%)'
            ]
            ax.set_title('\n'.join(title_parts), fontsize=10)
            ax.grid(True, alpha=0.3)
            
            # Add sample size annotations
            ax.text(1, ax.get_ylim()[0] + (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.05,
                   f'n₀={count_0}\nn₁={count_1}', ha='center', va='bottom', fontsize=8)
        
        # Hide empty subplots
        for i in range(n_fields, n_rows * n_cols):
            row, col = i // n_cols, i % n_cols
            ax = axes[row, col] if n_rows > 1 else axes[col]
            ax.set_visible(False)
        
        plt.tight_layout()
        plt.savefig(f'plots/{price_type}/boxplot/box_plots.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def create_relevance_analysis(self, price_col: str, price_type: str):
        """Create specialized analysis for relevance fields"""
        if not self.relevance_fields:
            return
        
        print(f"🎯 Creating relevance analysis for {price_type} prices...")
        
        # Create dominant relevance distribution plot
        if len(self.relevance_fields) >= 2 and 'dominant_relevance_category' in self.merged_df.columns:
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            
            # 1. Dominant relevance distribution
            dominant_counts = self.merged_df['dominant_relevance_category'].value_counts()
            axes[0, 0].pie(dominant_counts.values, labels=dominant_counts.index, autopct='%1.1f%%')
            axes[0, 0].set_title('🎯 Dominant Relevance Category Distribution')
            
            # 2. Price impact by dominant relevance
            dominant_price_data = []
            dominant_labels = []
            for category in dominant_counts.index:
                category_data = self.merged_df[self.merged_df['dominant_relevance_category'] == category][price_col]
                if len(category_data) > 0:
                    dominant_price_data.append(category_data.dropna())
                    # Shorten label for display
                    short_label = category.replace('avg_', '').replace('_relevance', '').replace('_', ' ').title()
                    dominant_labels.append(f"{short_label}\n(n={len(category_data)})")
            
            if dominant_price_data:
                bp = axes[0, 1].boxplot(dominant_price_data, labels=dominant_labels, patch_artist=True)
                # Color boxes with different colors
                colors = ['lightblue', 'lightgreen', 'lightcoral', 'lightyellow', 'lightpink', 'lightgray']
                for i, box in enumerate(bp['boxes']):
                    box.set_facecolor(colors[i % len(colors)])
                axes[0, 1].set_title(f'🎯 {price_type.title()} Price by Dominant Relevance')
                axes[0, 1].tick_params(axis='x', rotation=45)
            
            # 3. Relevance scores heatmap correlation
            relevance_corr_data = []
            relevance_labels = []
            for field in self.relevance_fields:
                if field in self.merged_df.columns:
                    corr = self.merged_df[field].corr(self.merged_df[price_col])
                    relevance_corr_data.append(corr)
                    short_label = field.replace('avg_', '').replace('_relevance', '').replace('_', ' ').title()
                    relevance_labels.append(short_label)
            
            if relevance_corr_data:
                bars = axes[1, 0].bar(range(len(relevance_corr_data)), relevance_corr_data, 
                                     color=['green' if x > 0 else 'red' for x in relevance_corr_data])
                axes[1, 0].set_xticks(range(len(relevance_labels)))
                axes[1, 0].set_xticklabels(relevance_labels, rotation=45, ha='right')
                axes[1, 0].set_title(f'🎯 Relevance Fields vs {price_type.title()} Price Correlation')
                axes[1, 0].axhline(y=0, color='black', linestyle='-', alpha=0.3)
                axes[1, 0].grid(True, alpha=0.3)
                
                # Add correlation values on bars
                for i, (bar, corr) in enumerate(zip(bars, relevance_corr_data)):
                    height = bar.get_height()
                    axes[1, 0].text(bar.get_x() + bar.get_width()/2., height + (0.01 if height >= 0 else -0.01),
                                   f'{corr:.3f}', ha='center', va='bottom' if height >= 0 else 'top', fontsize=8)
            
            # 4. High relevance impact analysis
            high_relevance_effects = []
            high_relevance_labels = []
            for field in self.relevance_fields:
                high_field = f'high_{field}'
                if high_field in self.merged_df.columns:
                    high_data = self.merged_df[self.merged_df[high_field] == 1][price_col]
                    low_data = self.merged_df[self.merged_df[high_field] == 0][price_col]
                    if len(high_data) > 0 and len(low_data) > 0:
                        effect = high_data.mean() - low_data.mean()
                        high_relevance_effects.append(effect)
                        short_label = field.replace('avg_', '').replace('_relevance', '').replace('_', ' ').title()
                        high_relevance_labels.append(f"{short_label}\n(n={len(high_data)})")
            
            if high_relevance_effects:
                bars = axes[1, 1].bar(range(len(high_relevance_effects)), high_relevance_effects,
                                     color=['green' if x > 0 else 'red' for x in high_relevance_effects])
                axes[1, 1].set_xticks(range(len(high_relevance_labels)))
                axes[1, 1].set_xticklabels(high_relevance_labels, rotation=45, ha='right')
                axes[1, 1].set_title(f'🎯 High Relevance (≥50) Effect on {price_type.title()} Price')
                axes[1, 1].axhline(y=0, color='black', linestyle='-', alpha=0.3)
                axes[1, 1].grid(True, alpha=0.3)
                
                # Add effect values on bars
                for i, (bar, effect) in enumerate(zip(bars, high_relevance_effects)):
                    height = bar.get_height()
                    axes[1, 1].text(bar.get_x() + bar.get_width()/2., height + (height*0.1 if height != 0 else 50),
                                   f'{effect:.0f}', ha='center', va='bottom' if height >= 0 else 'top', fontsize=8)
            
            plt.tight_layout()
            plt.savefig(f'plots/{price_type}/relevance_analysis_{price_type}.png', dpi=300, bbox_inches='tight')
            plt.close()
    
    def calculate_correlations(self):
        """Calculate correlations for all field types and price transformations"""
        print("📊 Calculating correlations...")
        
        price_columns = {
            'normal': 'btc_price',
            'log': 'btc_log_price', 
            'pct': 'btc_pct_change'
        }
        
        all_analysis_fields = self.binary_fields + self.ordinal_fields + self.continuous_fields
        
        for price_type, price_col in price_columns.items():
            self.correlations[price_type] = {}
            
            for field in all_analysis_fields:
                # Clean data before correlation calculation
                field_clean = self.merged_df[field].replace([np.inf, -np.inf], np.nan)
                price_clean = self.merged_df[price_col].replace([np.inf, -np.inf], np.nan)
                corr = field_clean.corr(price_clean)
                self.correlations[price_type][field] = corr if not np.isnan(corr) else 0.0
        
        print("  ✅ Correlations calculated")
    
    def save_correlation_summary(self):
        """Save correlation analysis to Excel file"""
        print("💾 Saving correlation summary...")
        
        # Create correlation DataFrame
        corr_data = []
        for field in self.binary_fields + self.ordinal_fields + self.continuous_fields:
            row = {
                'field': field,
                'field_type': 'binary' if field in self.binary_fields else 
                             'ordinal' if field in self.ordinal_fields else 'continuous',
                'corr_normal': self.correlations['normal'].get(field, np.nan),
                'corr_log': self.correlations['log'].get(field, np.nan),
                'corr_pct': self.correlations['pct'].get(field, np.nan)
            }
            corr_data.append(row)
        
        corr_df = pd.DataFrame(corr_data)
        
        # Sort by absolute correlation with normal price
        corr_df['abs_corr_normal'] = abs(corr_df['corr_normal'])
        corr_df = corr_df.sort_values('abs_corr_normal', ascending=False)
        corr_df = corr_df.drop('abs_corr_normal', axis=1)
        
        # Save to Excel
        corr_df.to_excel('correlation_analysis_summary.xlsx', index=False)
        
        print("  ✅ Saved correlation_analysis_summary.xlsx")
        
        # Print top correlations
        print("\n🏆 Top 10 Strongest Correlations (Normal Price):")
        for _, row in corr_df.head(10).iterrows():
            print(f"  {row['field']:30} ({row['field_type']:10}): {row['corr_normal']:6.3f}")
    
    def run_analysis(self):
        """Run complete analysis pipeline"""
        print("🚀 Starting comprehensive news analysis...\n")
        
        # Load and prepare data
        self.load_data()
        self.merge_data()
        self.create_price_transformations()
        
        # First categorize fields semantically
        self.categorize_fields_semantic()
        
        # Then create engineered features based on categorization
        new_features = self.create_engineered_features()
        
        # Re-categorize fields after feature engineering to include new features
        self.categorize_fields_semantic()
        
        # Calculate correlations
        self.calculate_correlations()
        
        # Create visualizations
        price_types = ['normal', 'log', 'pct']
        price_columns = {
            'normal': 'btc_price',
            'log': 'btc_log_price',
            'pct': 'btc_pct_change'
        }
        
        for price_type in price_types:
            price_col = price_columns[price_type]
            
            # Scatter plots for ordinal and continuous fields
            scatter_fields = self.ordinal_fields + self.continuous_fields
            if scatter_fields:
                self.create_scatter_plots(scatter_fields, price_col, price_type)
            
            # 3D scatter plots for ordinal and continuous fields
            if scatter_fields:
                self.create_3d_scatter_plots(scatter_fields, price_col, price_type)
            
            # Box plots for binary fields  
            if self.binary_fields:
                self.create_box_plots(self.binary_fields, price_col, price_type)
            
            # Relevance analysis (new specialized visualization)
            if self.relevance_fields and self.config['create_relevance_analysis']:
                self.create_relevance_analysis(price_col, price_type)
        
        # Save correlation summary
        self.save_correlation_summary()

        # Generate engineered features summary
        self.analyze_engineered_features()

        # Generate data quality diagnostics
        self.generate_data_quality_diagnostics()
        self.create_data_quality_visualizations()

        # Generate thesis-specific visualizations
        self.generate_thesis_visualizations()

        print(f"\n✅ Flexible News Analysis Complete!")
        print(f"📊 Semantic Field Analysis:")
        print(f"   📊 Continuous sentiment fields: {len(self.continuous_sentiment_fields)}")
        print(f"   🎯 Relevance fields: {len(self.relevance_fields)}")
        print(f"   ⭐ Quality fields: {len(self.quality_fields)}")
        print(f"   📈 Count fields: {len(self.count_fields)}")
        print(f"   🏷️  Binary flag fields: {len(self.binary_flag_fields)}")
        print(f"   📂 Categorical fields: {len(self.categorical_fields)}")
        print(f"   🌡️  Threshold fields: {len(self.threshold_fields)}")
        print(f"📊 Total fields analyzed: {len(self.binary_fields)} binary, {len(self.ordinal_fields)} ordinal, {len(self.continuous_fields)} continuous")
        print(f"🔧 Configuration used:")
        print(f"   Time series features: {'✅' if self.config['enable_time_series_features'] else '❌'}")
        print(f"   Interaction features: {'✅' if self.config['enable_interaction_features'] else '❌'} (max: {self.config['max_interactions']})")
        print(f"   Relevance analysis: {'✅' if self.config['create_relevance_analysis'] else '❌'}")
        print(f"📁 Outputs:")
        print(f"   📈 Enhanced scatter plots with field-type-specific features")
        print(f"   📦 Enhanced box plots with semantic labeling")
        if self.relevance_fields and self.config['create_relevance_analysis']:
            print(f"   🎯 Specialized relevance analysis plots")
        print(f"   📋 correlation_analysis_summary.xlsx - statistical summary")
        print(f"   🔧 engineered_features_analysis.xlsx - feature engineering results")
        print(f"   📊 data_quality_diagnostics.xlsx - data quality report")
        print(f"   📈 news_analysis_summary.xlsx - thesis summary statistics")
        print(f"📂 Check the plots/ directory for all visualizations")
        print(f"📂 Check Results/ for summary files")
        print(f"📂 Check Results/figures/ for thesis figures")
    
    def generate_thesis_visualizations(self):
        """Generate all visualizations required for thesis News Sentiment Analysis section"""
        print("\n" + "="*60)
        print("THESIS VISUALIZATIONS - News Sentiment Analysis")
        print("="*60 + "\n")

        # Define output directory for thesis images
        thesis_img_dir = BASE_DIR / "Results" / "figures"
        thesis_img_dir.mkdir(parents=True, exist_ok=True)

        # Set consistent style for all thesis figures
        plt.style.use('seaborn-v0_8-whitegrid')
        plt.rcParams['font.size'] = 11
        plt.rcParams['axes.titlesize'] = 14
        plt.rcParams['axes.labelsize'] = 12
        plt.rcParams['figure.facecolor'] = 'white'

        # 1. Sentiment Distribution
        self.create_sentiment_distribution_plot(thesis_img_dir)

        # 2. Sentiment Over Time
        self.create_sentiment_timeseries_plot(thesis_img_dir)

        # 3. News Volume Over Time
        self.create_news_volume_plot(thesis_img_dir)

        # 4. Sentiment-Price Correlation
        self.create_sentiment_price_correlation_plot(thesis_img_dir)

        # 5. Daily/Weekly Aggregated Sentiment Patterns
        self.create_aggregated_sentiment_patterns(thesis_img_dir)

        # 6. Generate summary statistics
        self.generate_summary_statistics()

        print(f"\nThesis visualizations saved to: {thesis_img_dir}")

    def create_sentiment_distribution_plot(self, output_dir):
        """Create sentiment distribution histogram/bar chart"""
        print("Creating sentiment distribution plot...")

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Plot 1: Sentiment Direction Distribution
        if 'sentiment_direction' in self.merged_df.columns:
            ax = axes[0, 0]
            sentiment_data = self.merged_df['sentiment_direction'].dropna()

            # Cap sentiment_direction to range [-10, 10]
            sentiment_data = sentiment_data.clip(lower=-10, upper=10)

            # Create histogram
            ax.hist(sentiment_data, bins=30, color='steelblue', edgecolor='black', alpha=0.7)
            ax.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Neutral')
            ax.axvline(x=sentiment_data.mean(), color='green', linestyle='-', linewidth=2,
                      label=f'Mean: {sentiment_data.mean():.2f}')
            ax.set_xlabel('Sentiment Direction Score')
            ax.set_ylabel('Frequency (Days)')
            ax.set_title('Distribution of Daily Sentiment Direction')
            ax.legend()
            ax.grid(True, alpha=0.3)

        # Plot 2: Article-Level Pre-Labeled Sentiment Distribution
        ax = axes[0, 1]
        sentiment_cols = ['daily_positive_score', 'daily_negative_score', 'daily_neutral_score']
        available_cols = [col for col in sentiment_cols if col in self.merged_df.columns]

        if available_cols:
            sentiment_means = [self.merged_df[col].mean() for col in available_cols]
            labels = [col.replace('daily_', '').replace('_score', '').title() for col in available_cols]
            colors = ['green', 'red', 'gray'][:len(available_cols)]

            bars = ax.bar(labels, sentiment_means, color=colors, edgecolor='black', alpha=0.7)
            ax.set_ylabel('Percentage of Articles (%)')
            ax.set_title('Article-Level Sentiment Distribution\n(Pre-Labeled from Source Data)')
            ax.grid(True, alpha=0.3, axis='y')

            # Add value labels on bars
            for bar, val in zip(bars, sentiment_means):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                       f'{val:.1f}%', ha='center', va='bottom', fontweight='bold')

        # Plot 3: Sentiment Strength Distribution
        if 'sentiment_strength' in self.merged_df.columns:
            ax = axes[1, 0]
            strength_data = self.merged_df['sentiment_strength'].dropna()
            ax.hist(strength_data, bins=30, color='purple', edgecolor='black', alpha=0.7)
            ax.axvline(x=strength_data.mean(), color='orange', linestyle='-', linewidth=2,
                      label=f'Mean: {strength_data.mean():.2f}')
            ax.set_xlabel('Sentiment Strength')
            ax.set_ylabel('Frequency (Days)')
            ax.set_title('Distribution of Sentiment Strength')
            ax.legend()
            ax.grid(True, alpha=0.3)

        # Plot 4: LLM-Based Daily Sentiment Classification (Bar Chart)
        ax = axes[1, 1]
        if 'sentiment_direction' in self.merged_df.columns:
            # Cap sentiment_direction to range [-10, 10] for classification
            sentiment_clipped = self.merged_df['sentiment_direction'].clip(lower=-10, upper=10)

            bullish = (sentiment_clipped > 0).sum()
            bearish = (sentiment_clipped < 0).sum()
            neutral = (sentiment_clipped == 0).sum()
            total_days = bullish + bearish + neutral

            labels = ['Bullish\n(>0)', 'Bearish\n(<0)', 'Neutral\n(=0)']
            counts = [bullish, bearish, neutral]
            percentages = [(count/total_days)*100 for count in counts]
            colors_bar = ['green', 'red', 'gray']

            bars = ax.bar(labels, percentages, color=colors_bar, edgecolor='black', alpha=0.7)
            ax.set_ylabel('Percentage of Days (%)')
            ax.set_title('LLM-Based Daily Sentiment Classification\n(Aggregated by Day)')
            ax.grid(True, alpha=0.3, axis='y')

            # Add percentage and count labels on bars
            for bar, pct, count in zip(bars, percentages, counts):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2, height + 1,
                       f'{pct:.2f}%\n(n={count})', ha='center', va='bottom', fontweight='bold')

        plt.tight_layout()
        plt.savefig(output_dir / 'news_sentiment_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  Saved: news_sentiment_distribution.png")

    def create_sentiment_timeseries_plot(self, output_dir):
        """Create sentiment time series plot"""
        print("Creating sentiment time series plot...")

        fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=True)

        dates = self.merged_df['date']

        # Plot 1: Sentiment Direction over time
        if 'sentiment_direction' in self.merged_df.columns:
            ax = axes[0]
            sentiment = self.merged_df['sentiment_direction']

            # Plot raw sentiment
            ax.plot(dates, sentiment, alpha=0.3, color='gray', linewidth=0.5, label='Daily')

            # Add rolling average
            if len(sentiment) > 30:
                rolling_30 = sentiment.rolling(30, min_periods=1).mean()
                ax.plot(dates, rolling_30, color='blue', linewidth=2, label='30-day MA')

            ax.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.7)
            ax.fill_between(dates, sentiment, 0, where=(sentiment >= 0),
                           color='green', alpha=0.3, interpolate=True)
            ax.fill_between(dates, sentiment, 0, where=(sentiment < 0),
                           color='red', alpha=0.3, interpolate=True)
            ax.set_ylabel('Sentiment Direction')
            ax.set_title('News Sentiment Direction Over Time')
            ax.legend(loc='upper left')
            ax.grid(True, alpha=0.3)

        # Plot 2: BTC Price for comparison
        ax = axes[1]
        ax.plot(dates, self.merged_df['btc_price'], color='orange', linewidth=1.5)
        ax.set_ylabel('BTC Price (USD)')
        ax.set_title('Bitcoin Price')
        ax.grid(True, alpha=0.3)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))

        # Plot 3: Positive and Negative scores
        ax = axes[2]
        if 'daily_positive_score' in self.merged_df.columns:
            ax.plot(dates, self.merged_df['daily_positive_score'].rolling(7).mean(),
                   color='green', linewidth=1.5, label='Positive (7d MA)', alpha=0.8)
        if 'daily_negative_score' in self.merged_df.columns:
            ax.plot(dates, self.merged_df['daily_negative_score'].rolling(7).mean(),
                   color='red', linewidth=1.5, label='Negative (7d MA)', alpha=0.8)
        ax.set_xlabel('Date')
        ax.set_ylabel('Sentiment Score')
        ax.set_title('Positive vs Negative Sentiment Scores (7-day Moving Average)')
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_dir / 'news_sentiment_timeseries.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  Saved: news_sentiment_timeseries.png")

    def create_news_volume_plot(self, output_dir):
        """Create news volume over time plot"""
        print("Creating news volume over time plot...")

        fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharex=True)

        dates = self.merged_df['date']

        # Plot 1: Daily article count
        if 'total_articles' in self.merged_df.columns:
            ax = axes[0]
            articles = self.merged_df['total_articles']

            ax.bar(dates, articles, color='steelblue', alpha=0.6, width=1)

            # Add rolling average
            if len(articles) > 30:
                rolling_30 = articles.rolling(30, min_periods=1).mean()
                ax.plot(dates, rolling_30, color='red', linewidth=2, label='30-day MA')

            ax.set_ylabel('Number of Articles')
            ax.set_title('Daily News Article Volume')
            ax.legend(loc='upper left')
            ax.grid(True, alpha=0.3)

            # Add statistics annotation
            ax.text(0.02, 0.95, f'Mean: {articles.mean():.1f}\nMax: {articles.max():.0f}\nTotal: {articles.sum():,.0f}',
                   transform=ax.transAxes, fontsize=10, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        # Plot 2: Weekly aggregated volume
        ax = axes[1]
        if 'total_articles' in self.merged_df.columns:
            # Resample to weekly
            weekly_df = self.merged_df.set_index('date').resample('W')['total_articles'].sum().reset_index()
            ax.bar(weekly_df['date'], weekly_df['total_articles'], color='darkgreen', alpha=0.7, width=5)
            ax.set_xlabel('Date')
            ax.set_ylabel('Weekly Article Count')
            ax.set_title('Weekly News Article Volume')
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_dir / 'news_volume_over_time.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  Saved: news_volume_over_time.png")

    def create_sentiment_price_correlation_plot(self, output_dir):
        """Create sentiment vs BTC price correlation analysis"""
        print("Creating sentiment-price correlation plot...")

        fig = plt.figure(figsize=(16, 12))

        # Plot 1: Scatter plot - Sentiment vs Price
        ax1 = fig.add_subplot(2, 2, 1)
        if 'sentiment_direction' in self.merged_df.columns:
            x = self.merged_df['sentiment_direction']
            y = self.merged_df['btc_price']

            # Color by date
            dates = self.merged_df['date']
            date_numeric = (dates - dates.min()).dt.days

            scatter = ax1.scatter(x, y, c=date_numeric, cmap='viridis', alpha=0.6, s=30)

            # Add trend line
            z = np.polyfit(x.dropna(), y.loc[x.dropna().index], 1)
            p = np.poly1d(z)
            x_trend = np.linspace(x.min(), x.max(), 100)
            ax1.plot(x_trend, p(x_trend), 'r--', linewidth=2, label=f'Trend line')

            # Calculate correlation
            corr = x.corr(y)
            ax1.set_xlabel('Sentiment Direction')
            ax1.set_ylabel('BTC Price (USD)')
            ax1.set_title(f'Sentiment vs BTC Price\n(Correlation: {corr:.3f})')
            cbar = plt.colorbar(scatter, ax=ax1)
            cbar.set_label('Days since start')
            ax1.grid(True, alpha=0.3)

        # Plot 2: Scatter - Sentiment vs Next-day Price Change
        ax2 = fig.add_subplot(2, 2, 2)
        if 'sentiment_direction' in self.merged_df.columns:
            x = self.merged_df['sentiment_direction'][:-1]  # Lag by 1
            y = self.merged_df['btc_pct_change'].shift(-1)[:-1]  # Next day change

            valid_idx = ~(x.isna() | y.isna())
            x = x[valid_idx]
            y = y[valid_idx]

            ax2.scatter(x, y, alpha=0.5, s=30, color='purple')
            ax2.axhline(y=0, color='black', linestyle='-', alpha=0.3)
            ax2.axvline(x=0, color='black', linestyle='-', alpha=0.3)

            corr = x.corr(y)
            ax2.set_xlabel('Sentiment Direction (t)')
            ax2.set_ylabel('Next-day Price Change (%)')
            ax2.set_title(f'Sentiment vs Next-day Returns\n(Correlation: {corr:.3f})')
            ax2.grid(True, alpha=0.3)

        # Plot 3: Rolling correlation over time
        ax3 = fig.add_subplot(2, 2, 3)
        if 'sentiment_direction' in self.merged_df.columns:
            # Calculate rolling 30-day correlation
            rolling_corr = self.merged_df['sentiment_direction'].rolling(30).corr(
                self.merged_df['btc_price']
            )

            ax3.plot(self.merged_df['date'], rolling_corr, color='blue', linewidth=1.5)
            ax3.axhline(y=0, color='red', linestyle='--', alpha=0.7)
            ax3.fill_between(self.merged_df['date'], rolling_corr, 0,
                            where=(rolling_corr >= 0), color='green', alpha=0.3)
            ax3.fill_between(self.merged_df['date'], rolling_corr, 0,
                            where=(rolling_corr < 0), color='red', alpha=0.3)
            ax3.set_xlabel('Date')
            ax3.set_ylabel('Correlation')
            ax3.set_title('Rolling 30-day Sentiment-Price Correlation')
            ax3.grid(True, alpha=0.3)

        # Plot 4: Correlation heatmap of key variables
        ax4 = fig.add_subplot(2, 2, 4)
        corr_cols = ['sentiment_direction', 'sentiment_strength', 'total_articles',
                    'daily_positive_score', 'daily_negative_score', 'btc_price', 'btc_pct_change']
        corr_cols = [col for col in corr_cols if col in self.merged_df.columns]

        if len(corr_cols) > 2:
            corr_matrix = self.merged_df[corr_cols].corr()

            # Shorten labels for display
            short_labels = [col.replace('sentiment_', 'sent_').replace('daily_', '').replace('_score', '')
                          .replace('_change', '_chg').replace('total_', '') for col in corr_cols]

            im = ax4.imshow(corr_matrix, cmap='RdBu_r', aspect='auto', vmin=-1, vmax=1)
            ax4.set_xticks(range(len(short_labels)))
            ax4.set_yticks(range(len(short_labels)))
            ax4.set_xticklabels(short_labels, rotation=45, ha='right')
            ax4.set_yticklabels(short_labels)
            ax4.set_title('Correlation Heatmap')

            # Add correlation values
            for i in range(len(corr_cols)):
                for j in range(len(corr_cols)):
                    text = ax4.text(j, i, f'{corr_matrix.iloc[i, j]:.2f}',
                                   ha='center', va='center', fontsize=8,
                                   color='white' if abs(corr_matrix.iloc[i, j]) > 0.5 else 'black')

            cbar = plt.colorbar(im, ax=ax4)
            cbar.set_label('Correlation')

        plt.tight_layout()
        plt.savefig(output_dir / 'news_sentiment_price_correlation.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  Saved: news_sentiment_price_correlation.png")

    def create_aggregated_sentiment_patterns(self, output_dir):
        """Create daily/weekly aggregated sentiment pattern visualizations"""
        print("Creating aggregated sentiment patterns plot...")

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Plot 1: Day of week patterns
        ax = axes[0, 0]
        if 'day_of_week' in self.merged_df.columns and 'sentiment_direction' in self.merged_df.columns:
            dow_sentiment = self.merged_df.groupby('day_of_week')['sentiment_direction'].mean()
            days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
            colors = ['green' if x > 0 else 'red' for x in dow_sentiment.values]

            bars = ax.bar(days, dow_sentiment.values, color=colors, edgecolor='black', alpha=0.7)
            ax.axhline(y=0, color='black', linestyle='-', alpha=0.3)
            ax.set_xlabel('Day of Week')
            ax.set_ylabel('Average Sentiment Direction')
            ax.set_title('Average Sentiment by Day of Week')
            ax.grid(True, alpha=0.3, axis='y')

        # Plot 2: Monthly patterns
        ax = axes[0, 1]
        if 'month' in self.merged_df.columns and 'sentiment_direction' in self.merged_df.columns:
            monthly_sentiment = self.merged_df.groupby('month')['sentiment_direction'].mean()
            months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                     'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
            colors = ['green' if x > 0 else 'red' for x in monthly_sentiment.values]

            bars = ax.bar(months, monthly_sentiment.values, color=colors, edgecolor='black', alpha=0.7)
            ax.axhline(y=0, color='black', linestyle='-', alpha=0.3)
            ax.set_xlabel('Month')
            ax.set_ylabel('Average Sentiment Direction')
            ax.set_title('Average Sentiment by Month')
            ax.tick_params(axis='x', rotation=45)
            ax.grid(True, alpha=0.3, axis='y')

        # Plot 3: Weekly sentiment aggregation
        ax = axes[1, 0]
        if 'sentiment_direction' in self.merged_df.columns:
            weekly_df = self.merged_df.set_index('date').resample('W')['sentiment_direction'].agg(['mean', 'std']).reset_index()

            ax.plot(weekly_df['date'], weekly_df['mean'], color='blue', linewidth=1.5, label='Weekly Mean')
            ax.fill_between(weekly_df['date'],
                           weekly_df['mean'] - weekly_df['std'],
                           weekly_df['mean'] + weekly_df['std'],
                           alpha=0.3, color='blue', label='Std Dev')
            ax.axhline(y=0, color='red', linestyle='--', alpha=0.7)
            ax.set_xlabel('Date')
            ax.set_ylabel('Weekly Sentiment')
            ax.set_title('Weekly Aggregated Sentiment with Confidence Band')
            ax.legend(loc='upper left')
            ax.grid(True, alpha=0.3)

        # Plot 4: Sentiment by news volume quintile
        ax = axes[1, 1]
        if 'total_articles' in self.merged_df.columns and 'sentiment_direction' in self.merged_df.columns:
            # Create quintiles based on article volume
            self.merged_df['volume_quintile'] = pd.qcut(self.merged_df['total_articles'],
                                                        q=5, labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'])
            quintile_sentiment = self.merged_df.groupby('volume_quintile')['sentiment_direction'].mean()

            colors = ['green' if x > 0 else 'red' for x in quintile_sentiment.values]
            bars = ax.bar(quintile_sentiment.index, quintile_sentiment.values,
                         color=colors, edgecolor='black', alpha=0.7)
            ax.axhline(y=0, color='black', linestyle='-', alpha=0.3)
            ax.set_xlabel('News Volume (Quintile)')
            ax.set_ylabel('Average Sentiment Direction')
            ax.set_title('Sentiment by News Volume Level')
            ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.savefig(output_dir / 'news_sentiment_patterns.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  Saved: news_sentiment_patterns.png")

    def generate_summary_statistics(self):
        """Generate comprehensive summary statistics and save to files"""
        print("\nGenerating summary statistics...")

        results_dir = BASE_DIR / "Results"
        results_dir.mkdir(parents=True, exist_ok=True)

        # 1. Basic summary statistics
        summary_data = {
            'Metric': [],
            'Value': []
        }

        # Date range
        date_min = self.merged_df['date'].min()
        date_max = self.merged_df['date'].max()
        total_days = len(self.merged_df)

        summary_data['Metric'].extend(['Start Date', 'End Date', 'Total Days Analyzed', 'Date Range (Days)'])
        summary_data['Value'].extend([
            date_min.strftime('%Y-%m-%d'),
            date_max.strftime('%Y-%m-%d'),
            total_days,
            (date_max - date_min).days
        ])

        # Article statistics
        if 'total_articles' in self.merged_df.columns:
            total_articles = self.merged_df['total_articles'].sum()
            avg_articles = self.merged_df['total_articles'].mean()
            max_articles = self.merged_df['total_articles'].max()
            min_articles = self.merged_df['total_articles'].min()

            summary_data['Metric'].extend(['Total Articles Analyzed', 'Average Articles/Day',
                                          'Max Articles/Day', 'Min Articles/Day'])
            summary_data['Value'].extend([f'{total_articles:,.0f}', f'{avg_articles:.1f}',
                                         f'{max_articles:.0f}', f'{min_articles:.0f}'])

        # Sentiment breakdown
        if 'sentiment_direction' in self.merged_df.columns:
            bullish = (self.merged_df['sentiment_direction'] > 0).sum()
            bearish = (self.merged_df['sentiment_direction'] < 0).sum()
            neutral = (self.merged_df['sentiment_direction'] == 0).sum()
            avg_sentiment = self.merged_df['sentiment_direction'].mean()

            summary_data['Metric'].extend([
                'Bullish Days', 'Bullish Days (%)',
                'Bearish Days', 'Bearish Days (%)',
                'Neutral Days', 'Neutral Days (%)',
                'Average Sentiment Score'
            ])
            summary_data['Value'].extend([
                bullish, f'{bullish/total_days*100:.1f}%',
                bearish, f'{bearish/total_days*100:.1f}%',
                neutral, f'{neutral/total_days*100:.1f}%',
                f'{avg_sentiment:.3f}'
            ])

        # Correlation with price
        if 'sentiment_direction' in self.merged_df.columns:
            corr_price = self.merged_df['sentiment_direction'].corr(self.merged_df['btc_price'])
            corr_pct = self.merged_df['sentiment_direction'].corr(self.merged_df['btc_pct_change'])

            # Next-day correlation
            corr_next_day = self.merged_df['sentiment_direction'][:-1].corr(
                self.merged_df['btc_pct_change'].shift(-1)[:-1]
            )

            summary_data['Metric'].extend([
                'Correlation: Sentiment vs Price',
                'Correlation: Sentiment vs Same-day Returns',
                'Correlation: Sentiment vs Next-day Returns'
            ])
            summary_data['Value'].extend([
                f'{corr_price:.4f}',
                f'{corr_pct:.4f}',
                f'{corr_next_day:.4f}'
            ])

        # Create summary DataFrame
        summary_df = pd.DataFrame(summary_data)

        # 2. Daily aggregated sentiment scores
        daily_sentiment = self.merged_df[['date', 'btc_price']].copy()

        sentiment_cols = ['sentiment_direction', 'sentiment_strength', 'total_articles',
                         'daily_positive_score', 'daily_negative_score', 'daily_neutral_score']
        for col in sentiment_cols:
            if col in self.merged_df.columns:
                daily_sentiment[col] = self.merged_df[col]

        # Add derived metrics
        if 'sentiment_direction' in self.merged_df.columns:
            daily_sentiment['sentiment_ma_7d'] = self.merged_df['sentiment_direction'].rolling(7).mean()
            daily_sentiment['sentiment_ma_30d'] = self.merged_df['sentiment_direction'].rolling(30).mean()

        # 3. Save to files
        # Excel file with multiple sheets
        with pd.ExcelWriter(results_dir / 'news_analysis_summary.xlsx', engine='openpyxl') as writer:
            summary_df.to_excel(writer, sheet_name='Summary Statistics', index=False)
            daily_sentiment.to_excel(writer, sheet_name='Daily Sentiment', index=False)

            # Add correlation matrix
            corr_cols = [col for col in ['sentiment_direction', 'sentiment_strength', 'total_articles',
                                        'daily_positive_score', 'daily_negative_score', 'btc_price', 'btc_pct_change']
                        if col in self.merged_df.columns]
            if corr_cols:
                corr_matrix = self.merged_df[corr_cols].corr()
                corr_matrix.to_excel(writer, sheet_name='Correlation Matrix')

        # CSV file for daily sentiment
        daily_sentiment.to_csv(results_dir / 'daily_sentiment_scores.csv', index=False)

        print(f"  Saved: news_analysis_summary.xlsx")
        print(f"  Saved: daily_sentiment_scores.csv")

        # Print summary to console
        print("\n" + "="*50)
        print("NEWS SENTIMENT ANALYSIS - SUMMARY STATISTICS")
        print("="*50)
        for metric, value in zip(summary_data['Metric'], summary_data['Value']):
            print(f"  {metric}: {value}")
        print("="*50)

        return summary_df

    def generate_data_quality_diagnostics(self):
        """Generate comprehensive data quality diagnostics for thesis appendix"""
        print("\nGenerating data quality diagnostics...")

        results_dir = BASE_DIR / "Results"
        results_dir.mkdir(parents=True, exist_ok=True)

        # 1. Missing Data Analysis
        missing_data = []
        for col in self.merged_df.columns:
            missing_count = self.merged_df[col].isna().sum()
            missing_pct = (missing_count / len(self.merged_df)) * 100
            total_count = len(self.merged_df)
            valid_count = total_count - missing_count

            missing_data.append({
                'Column': col,
                'Total_Observations': total_count,
                'Valid_Count': valid_count,
                'Missing_Count': missing_count,
                'Missing_Percentage': f'{missing_pct:.2f}%',
                'Data_Type': str(self.merged_df[col].dtype)
            })

        missing_df = pd.DataFrame(missing_data)
        missing_df = missing_df.sort_values('Missing_Count', ascending=False)

        # 2. Date Coverage Analysis
        date_coverage = {
            'Metric': [],
            'Value': []
        }

        dates = self.merged_df['date']
        date_min = dates.min()
        date_max = dates.max()
        expected_days = (date_max - date_min).days + 1
        actual_days = len(dates)

        # Check for gaps
        date_range = pd.date_range(start=date_min, end=date_max, freq='D')
        missing_dates = set(date_range) - set(dates)

        date_coverage['Metric'].extend([
            'Start Date', 'End Date', 'Expected Days (continuous)',
            'Actual Days in Dataset', 'Missing Days', 'Coverage Percentage',
            'Weekdays Only', 'Days per Week Average'
        ])

        date_coverage['Value'].extend([
            date_min.strftime('%Y-%m-%d'),
            date_max.strftime('%Y-%m-%d'),
            expected_days,
            actual_days,
            len(missing_dates),
            f'{(actual_days/expected_days)*100:.1f}%',
            'No' if len(missing_dates) < expected_days * 0.2 else 'Yes (approx)',
            f'{actual_days / ((date_max - date_min).days / 7):.1f}'
        ])

        date_coverage_df = pd.DataFrame(date_coverage)

        # 3. Sentiment Score Distribution Statistics
        sentiment_stats = []
        sentiment_cols = ['sentiment_direction', 'sentiment_strength', 'impact_magnitude',
                        'certainty_level', 'attention_weight', 'daily_positive_score',
                        'daily_negative_score', 'daily_neutral_score', 'total_articles']

        for col in sentiment_cols:
            if col in self.merged_df.columns:
                data = self.merged_df[col].dropna()
                if len(data) > 0:
                    stats_row = {
                        'Variable': col,
                        'N': len(data),
                        'Mean': data.mean(),
                        'Std': data.std(),
                        'Min': data.min(),
                        'Q1': data.quantile(0.25),
                        'Median': data.median(),
                        'Q3': data.quantile(0.75),
                        'Max': data.max(),
                        'Skewness': scipy_stats.skew(data),
                        'Kurtosis': scipy_stats.kurtosis(data),
                        'IQR': data.quantile(0.75) - data.quantile(0.25)
                    }

                    # Normality test (Shapiro-Wilk for smaller samples)
                    if len(data) <= 5000:
                        try:
                            _, p_value = scipy_stats.shapiro(data.sample(min(len(data), 5000)))
                            stats_row['Shapiro_p'] = p_value
                            stats_row['Normal_Distribution'] = 'Yes' if p_value > 0.05 else 'No'
                        except:
                            stats_row['Shapiro_p'] = None
                            stats_row['Normal_Distribution'] = 'N/A'
                    else:
                        stats_row['Shapiro_p'] = None
                        stats_row['Normal_Distribution'] = 'N/A (too large)'

                    sentiment_stats.append(stats_row)

        sentiment_stats_df = pd.DataFrame(sentiment_stats)

        # 4. Outlier Detection
        outlier_data = []
        for col in sentiment_cols:
            if col in self.merged_df.columns:
                data = self.merged_df[col].dropna()
                if len(data) > 0:
                    # IQR method
                    Q1 = data.quantile(0.25)
                    Q3 = data.quantile(0.75)
                    IQR = Q3 - Q1
                    lower_bound = Q1 - 1.5 * IQR
                    upper_bound = Q3 + 1.5 * IQR
                    outliers_iqr = ((data < lower_bound) | (data > upper_bound)).sum()

                    # Z-score method
                    z_scores = np.abs(scipy_stats.zscore(data))
                    outliers_zscore = (z_scores > 3).sum()

                    outlier_data.append({
                        'Variable': col,
                        'Outliers_IQR': outliers_iqr,
                        'Outliers_IQR_Pct': f'{(outliers_iqr/len(data))*100:.2f}%',
                        'Outliers_ZScore': outliers_zscore,
                        'Outliers_ZScore_Pct': f'{(outliers_zscore/len(data))*100:.2f}%',
                        'Lower_Bound_IQR': lower_bound,
                        'Upper_Bound_IQR': upper_bound
                    })

        outlier_df = pd.DataFrame(outlier_data)

        # 5. Constant/Near-Constant Column Detection
        constant_cols = []
        for col in self.merged_df.select_dtypes(include=[np.number]).columns:
            unique_count = self.merged_df[col].nunique()
            if unique_count <= 1:
                constant_cols.append({
                    'Column': col,
                    'Unique_Values': unique_count,
                    'Issue': 'Constant - provides no information'
                })
            elif unique_count <= 3 and col not in ['is_bullish', 'is_bearish']:
                constant_cols.append({
                    'Column': col,
                    'Unique_Values': unique_count,
                    'Issue': 'Near-constant - limited variance'
                })

        constant_df = pd.DataFrame(constant_cols) if constant_cols else pd.DataFrame({'Message': ['No constant columns detected']})

        # Save all diagnostics to Excel
        with pd.ExcelWriter(results_dir / 'data_quality_diagnostics.xlsx', engine='openpyxl') as writer:
            missing_df.to_excel(writer, sheet_name='Missing Data', index=False)
            date_coverage_df.to_excel(writer, sheet_name='Date Coverage', index=False)
            sentiment_stats_df.to_excel(writer, sheet_name='Sentiment Statistics', index=False)
            outlier_df.to_excel(writer, sheet_name='Outlier Analysis', index=False)
            constant_df.to_excel(writer, sheet_name='Constant Columns', index=False)

        print(f"  Saved: data_quality_diagnostics.xlsx")

        # Print key findings
        print("\n" + "="*60)
        print("DATA QUALITY DIAGNOSTICS SUMMARY")
        print("="*60)

        # Missing data summary
        high_missing = missing_df[missing_df['Missing_Count'] > 0]
        if len(high_missing) > 0:
            print(f"\n  Columns with missing data: {len(high_missing)}")
            for _, row in high_missing.head(5).iterrows():
                print(f"    - {row['Column']}: {row['Missing_Percentage']}")
        else:
            print("\n  No missing data detected")

        # Date coverage
        print(f"\n  Date coverage: {date_coverage['Value'][5]}")
        print(f"  Missing dates: {date_coverage['Value'][4]}")

        # Sentiment distribution highlights
        if len(sentiment_stats_df) > 0:
            print("\n  Sentiment Statistics Highlights:")
            for _, row in sentiment_stats_df.iterrows():
                if row['Variable'] == 'sentiment_direction':
                    print(f"    Sentiment Direction: mean={row['Mean']:.3f}, std={row['Std']:.3f}")
                    print(f"      Skewness={row['Skewness']:.3f}, Kurtosis={row['Kurtosis']:.3f}")

        print("="*60)

        return {
            'missing': missing_df,
            'date_coverage': date_coverage_df,
            'sentiment_stats': sentiment_stats_df,
            'outliers': outlier_df
        }

    def create_data_quality_visualizations(self):
        """Create visualizations for data quality diagnostics"""
        print("\nCreating data quality visualizations...")

        results_dir = BASE_DIR / "Results"
        thesis_img_dir = BASE_DIR / "Results" / "figures"

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Plot 1: Missing data heatmap (top variables)
        ax = axes[0, 0]
        missing_pct = (self.merged_df.isna().sum() / len(self.merged_df) * 100)
        missing_pct = missing_pct[missing_pct > 0].sort_values(ascending=False).head(15)

        if len(missing_pct) > 0:
            bars = ax.barh(range(len(missing_pct)), missing_pct.values, color='coral')
            ax.set_yticks(range(len(missing_pct)))
            ax.set_yticklabels(missing_pct.index, fontsize=8)
            ax.set_xlabel('Missing Percentage (%)')
            ax.set_title('Top Variables with Missing Data')
            ax.grid(True, alpha=0.3, axis='x')
        else:
            ax.text(0.5, 0.5, 'No missing data detected', ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Missing Data Analysis')

        # Plot 2: Sentiment distribution with QQ plot
        ax = axes[0, 1]
        if 'sentiment_direction' in self.merged_df.columns:
            data = self.merged_df['sentiment_direction'].dropna()
            scipy_stats.probplot(data, dist="norm", plot=ax)
            ax.set_title('Q-Q Plot: Sentiment Direction vs Normal')
            ax.grid(True, alpha=0.3)

        # Plot 3: Sentiment skewness visualization
        ax = axes[1, 0]
        sentiment_cols = ['sentiment_direction', 'impact_magnitude', 'certainty_level', 'attention_weight']
        available_cols = [col for col in sentiment_cols if col in self.merged_df.columns]

        if available_cols:
            skewness_values = []
            for col in available_cols:
                data = self.merged_df[col].dropna()
                if len(data) > 0:
                    skewness_values.append(scipy_stats.skew(data))
                else:
                    skewness_values.append(0)

            colors = ['green' if abs(s) < 0.5 else 'orange' if abs(s) < 1 else 'red' for s in skewness_values]
            bars = ax.bar(available_cols, skewness_values, color=colors, edgecolor='black', alpha=0.7)
            ax.axhline(y=0, color='black', linestyle='-', alpha=0.3)
            ax.axhline(y=0.5, color='green', linestyle='--', alpha=0.5, label='Low skew threshold')
            ax.axhline(y=-0.5, color='green', linestyle='--', alpha=0.5)
            ax.set_xlabel('Variable')
            ax.set_ylabel('Skewness')
            ax.set_title('Skewness of Key Sentiment Variables')
            ax.tick_params(axis='x', rotation=45)
            ax.grid(True, alpha=0.3, axis='y')

        # Plot 4: Data coverage timeline
        ax = axes[1, 1]
        dates = self.merged_df['date']

        # Create a simple coverage visualization
        date_counts = self.merged_df.groupby(self.merged_df['date'].dt.to_period('M')).size()
        ax.bar(range(len(date_counts)), date_counts.values, color='steelblue', alpha=0.7)
        ax.set_xlabel('Month Index')
        ax.set_ylabel('Number of Observations')
        ax.set_title(f'Monthly Data Coverage\n({dates.min().strftime("%Y-%m")} to {dates.max().strftime("%Y-%m")})')
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.savefig(results_dir / 'data_quality_visualizations.png', dpi=300, bbox_inches='tight')
        plt.savefig(thesis_img_dir / 'news_data_quality.png', dpi=300, bbox_inches='tight')
        plt.close()

        print(f"  Saved: data_quality_visualizations.png")
        print(f"  Saved: news_data_quality.png (thesis)")

    def analyze_engineered_features(self):
        """Analyze the performance of engineered features"""
        print("🔍 Analyzing engineered features...")
        
        # Identify engineered features
        engineered_features = [col for col in self.merged_df.columns 
                             if any(suffix in col for suffix in ['_ma', '_momentum', '_volatility', '_lag', 'is_', 'high_', 'dominant_', 'crisis_', 'opportunity_', 'sentiment_strength'])]
        
        if not engineered_features:
            print("  ⚠️  No engineered features found")
            return
        
        # Calculate correlations for engineered features
        engineered_analysis = []
        
        price_columns = {
            'normal': 'btc_price',
            'log': 'btc_log_price', 
            'pct': 'btc_pct_change'
        }
        
        for feature in engineered_features:
            # Skip non-numeric columns
            if self.merged_df[feature].dtype == 'object':
                continue
                
            row = {'feature': feature}
            
            # Determine feature type
            if feature.startswith('is_') or feature.startswith('high_') or feature.startswith('dominant_') or 'crisis' in feature or 'opportunity' in feature:
                row['feature_type'] = 'engineered_binary'
            elif any(suffix in feature for suffix in ['_ma', '_momentum', '_volatility', '_lag']):
                row['feature_type'] = 'time_series'
            else:
                row['feature_type'] = 'composite'
            
            # Calculate correlations
            for price_type, price_col in price_columns.items():
                try:
                    corr = self.merged_df[feature].corr(self.merged_df[price_col])
                    row[f'corr_{price_type}'] = corr
                except:
                    row[f'corr_{price_type}'] = 0
            
            # For binary features, calculate effect size
            if row['feature_type'] == 'engineered_binary':
                try:
                    data_0 = self.merged_df[self.merged_df[feature] == 0]['btc_price']
                    data_1 = self.merged_df[self.merged_df[feature] == 1]['btc_price']
                    if len(data_0) > 0 and len(data_1) > 0:
                        row['effect_size'] = data_1.mean() - data_0.mean()
                        row['pct_positive'] = (len(data_1) / len(self.merged_df)) * 100
                    else:
                        row['effect_size'] = 0
                        row['pct_positive'] = 0
                except:
                    row['effect_size'] = 0
                    row['pct_positive'] = 0
            else:
                row['effect_size'] = np.nan
                row['pct_positive'] = np.nan
            
            engineered_analysis.append(row)
        
        # Create DataFrame and sort by strongest correlation
        eng_df = pd.DataFrame(engineered_analysis)
        eng_df['abs_corr_normal'] = abs(eng_df['corr_normal'])
        eng_df = eng_df.sort_values('abs_corr_normal', ascending=False)
        
        # Save to Excel
        eng_df.drop('abs_corr_normal', axis=1).to_excel('engineered_features_analysis.xlsx', index=False)
        
        print(f"  ✅ Analyzed {len(engineered_features)} engineered features")
        
        # Print top performing engineered features
        print("\n🏆 Top 10 Engineered Features (Normal Price Correlation):")
        for _, row in eng_df.head(10).iterrows():
            feature_name = row['feature'][:35] + "..." if len(row['feature']) > 35 else row['feature']
            print(f"  {feature_name:38} ({row['feature_type']:15}): {row['corr_normal']:6.3f}")
        
        # Separate analysis by feature type
        print("\n📊 Best Features by Type:")
        
        for feature_type in ['engineered_binary', 'time_series', 'composite']:
            type_features = eng_df[eng_df['feature_type'] == feature_type].head(3)
            if len(type_features) > 0:
                print(f"\n  {feature_type.upper()}:")
                for _, row in type_features.iterrows():
                    feature_name = row['feature'][:30] + "..." if len(row['feature']) > 30 else row['feature']
                    if feature_type == 'engineered_binary' and not pd.isna(row['effect_size']):
                        print(f"    {feature_name:33} (r={row['corr_normal']:5.3f}, Δ=${row['effect_size']:8.0f}, {row['pct_positive']:4.1f}%)")
                    else:
                        print(f"    {feature_name:33} (r={row['corr_normal']:5.3f})")

def main():
    """Main execution function"""
    
    # USER CONFIGURATION - Easily customizable for different analysis files
    #crypto_forex_general_new_analysis
    analysis_file = "processed/crypto_news_api_fixed_attention.xlsx"
    
    # FLEXIBLE CONFIGURATION OPTIONS
    config = {
        'enable_time_series_features': True,    # Moving averages, momentum, volatility for continuous fields
        'enable_interaction_features': True,    # Binary field combinations
        'max_interactions': 20,                 # Limit interactions to prevent feature explosion
        'create_relevance_analysis': True       # Specialized relevance field analysis
    }
    
    print("📈 Flexible News Analysis Configuration:")
    print(f"  📁 Analysis file: {analysis_file}")
    print(f"  📊 Market data: processed/combined_data_cleaned.csv")
    print(f"  🔧 Features enabled:")
    print(f"     Time series features: {'✅' if config['enable_time_series_features'] else '❌'}")
    print(f"     Interaction features: {'✅' if config['enable_interaction_features'] else '❌'} (max: {config['max_interactions']})")
    print(f"     Relevance analysis: {'✅' if config['create_relevance_analysis'] else '❌'}")
    print(f"  🎯 This script automatically adapts to different field structures!")
    print()
    
    try:
        analyzer = NewsAnalyzer(
            analysis_file,
            enable_time_series_features=config['enable_time_series_features'],
            enable_interaction_features=config['enable_interaction_features'],
            max_interactions=config['max_interactions'],
            create_relevance_analysis=config['create_relevance_analysis']
        )
        analyzer.run_analysis()
        
    except FileNotFoundError:
        print(f"❌ Error: Could not find analysis file '{analysis_file}'")
        print(f"   Please check the file path and ensure the file exists.")
        return 1
    except Exception as e:
        print(f"❌ Error during analysis: {e}")
        print(f"   The script attempted to analyze the file structure but encountered an issue.")
        print(f"   This might indicate an incompatible file format or missing required columns.")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())