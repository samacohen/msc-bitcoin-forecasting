"""
Leak-Free Feature Engineering Pipeline

This module provides a complete feature engineering pipeline that prevents
data leakage by ensuring all transformations are fitted only on training data.
"""

import pandas as pd
import numpy as np
from itertools import combinations
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import warnings
warnings.filterwarnings('ignore')

class FeaturePipeline:
    """
    Comprehensive feature engineering pipeline with data leakage prevention
    """
    
    def __init__(self, 
                 scaler_type='standard',
                 create_interactions=True,
                 max_interaction_features=20,
                 correlation_threshold=0.95,
                 max_features=50,
                 feature_selection_method='correlation',
                 add_technical_indicators=True,
                 add_lagged_features=True,
                 lag_periods=[1, 7, 30],
                 use_greedy_selection=False,
                 condition_number_threshold=30,
                 min_r2_improvement=0.001,
                 forecast_horizons=[1, 3, 7],
                 horizon_tolerance=0.05,
                 horizon_aggregation='min',
                 optimize_condition_number_usage=True):
        """
        Initialize Feature Pipeline
        
        Parameters:
        - scaler_type: 'standard', 'robust', or 'minmax'
        - create_interactions: Whether to create interaction terms
        - max_interaction_features: Limit base features for interaction creation
        - correlation_threshold: Threshold for removing correlated features
        - max_features: Maximum number of features to select
        - feature_selection_method: 'correlation', 'f_stat', 'mutual_info', 'greedy'
        - add_technical_indicators: Add financial technical indicators
        - add_lagged_features: Add lagged versions of features
        - lag_periods: List of lag periods to create
        - use_greedy_selection: Use greedy forward selection with condition number check
        - condition_number_threshold: Stop greedy selection if condition number >= threshold
        - min_r2_improvement: Minimum R² improvement required to add a feature (default: 0.001)
        - forecast_horizons: List of forecast horizons to test (default: [1, 3, 7] days)
        - horizon_tolerance: Maximum acceptable R² drop on any horizon (default: 0.05)
        - horizon_aggregation: How to combine horizon scores ('min' or 'avg')
        - optimize_condition_number_usage: Maximize condition number utilization within threshold (default: True)
        """
        self.scaler_type = scaler_type
        self.create_interactions = create_interactions
        self.max_interaction_features = max_interaction_features
        self.correlation_threshold = correlation_threshold
        self.max_features = max_features
        self.feature_selection_method = feature_selection_method
        self.add_technical_indicators = add_technical_indicators
        self.add_lagged_features = add_lagged_features
        self.lag_periods = lag_periods
        self.use_greedy_selection = use_greedy_selection
        self.condition_number_threshold = condition_number_threshold
        self.min_r2_improvement = min_r2_improvement
        self.forecast_horizons = forecast_horizons
        self.horizon_tolerance = horizon_tolerance
        self.horizon_aggregation = horizon_aggregation
        self.optimize_condition_number_usage = optimize_condition_number_usage
        
        # Initialize components
        self.scaler = None
        self.selected_features = []
        self.feature_stats = {}
        self.is_fitted = False
        
    def _initialize_scaler(self):
        """Initialize scaler based on type"""
        if self.scaler_type == 'standard':
            return StandardScaler()
        elif self.scaler_type == 'robust':
            return RobustScaler()
        elif self.scaler_type == 'minmax':
            return MinMaxScaler()
        else:
            raise ValueError(f"Unknown scaler type: {self.scaler_type}")

    def _clean_extreme_values(self, df):
        """Clean infinity and extreme values that would break the scaler"""
        import numpy as np

        # Check for problematic values
        n_inf = np.isinf(df.values).sum()
        n_large = (np.abs(df.values) > 1e100).sum()

        if n_inf > 0 or n_large > 0:
            print(f"   ⚠️  Cleaning extreme values: {n_inf} infinities, {n_large} extremely large values")

            # Replace infinity with NaN
            df = df.replace([np.inf, -np.inf], np.nan)

            # Cap extremely large values at 1e10
            df = df.clip(lower=-1e10, upper=1e10)

            # Fill any remaining NaNs with column median
            for col in df.columns:
                if df[col].isna().any():
                    median_val = df[col].median()
                    if np.isnan(median_val):
                        # If median is NaN (all values were inf), use 0
                        df[col].fillna(0, inplace=True)
                    else:
                        df[col].fillna(median_val, inplace=True)

        return df

    def _create_technical_indicators(self, df, price_column='BTC'):
        """Create technical indicators"""
        if price_column not in df.columns:
            return df
            
        indicators = {}
        price = df[price_column]
        
        # Moving averages
        for window in [7, 14, 30, 60]:
            indicators[f'MA_{window}'] = price.rolling(window=window).mean()
            indicators[f'MA_ratio_{window}'] = price / indicators[f'MA_{window}']
            
        # Volatility measures
        for window in [7, 14, 30]:
            indicators[f'volatility_{window}'] = price.rolling(window=window).std()
            indicators[f'volatility_ratio_{window}'] = indicators[f'volatility_{window}'] / price
            
        # Price momentum
        for period in [1, 7, 14, 30]:
            indicators[f'return_{period}d'] = price.pct_change(periods=period)
            indicators[f'momentum_{period}d'] = price / price.shift(period) - 1
            
        # Bollinger Bands
        ma20 = price.rolling(window=20).mean()
        std20 = price.rolling(window=20).std()
        indicators['bb_upper'] = ma20 + (2 * std20)
        indicators['bb_lower'] = ma20 - (2 * std20)
        indicators['bb_position'] = (price - indicators['bb_lower']) / (indicators['bb_upper'] - indicators['bb_lower'])
        
        # RSI-like indicator
        delta = price.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        indicators['rsi'] = 100 - (100 / (1 + rs))
        
        # Add to dataframe
        for name, values in indicators.items():
            df[f'tech_{name}'] = values
            
        return df
        
    def _create_lagged_features(self, df, exclude_columns=None):
        """Create lagged features"""
        if not self.add_lagged_features:
            return df
            
        if exclude_columns is None:
            exclude_columns = ['Date']
            
        lagged_features = {}
        
        for col in df.columns:
            if col in exclude_columns or col.startswith('lag_'):
                continue
                
            for lag in self.lag_periods:
                lagged_features[f'lag_{lag}_{col}'] = df[col].shift(lag)
                
        # Add lagged features
        for name, values in lagged_features.items():
            df[name] = values
            
        return df
        
    def _create_interaction_terms(self, df, base_features):
        """Create interaction terms between features"""
        if not self.create_interactions:
            return df
            
        # Limit base features to prevent explosion
        selected_base = base_features[:self.max_interaction_features]
        
        interaction_features = {}
        for f1, f2 in combinations(selected_base, 2):
            if f1 in df.columns and f2 in df.columns:
                interaction_features[f"{f1}_x_{f2}"] = df[f1] * df[f2]
                
        # Add interaction features
        for name, values in interaction_features.items():
            df[name] = values
            
        return df
        
    def _remove_correlated_features(self, X_train, y_train):
        """Remove highly correlated features based on training data only"""
        corr_matrix = X_train.corr().abs()
        corr_with_target = X_train.corrwith(y_train).abs()
        
        # Sort features by target correlation
        features_sorted = corr_with_target.sort_values(ascending=False).index.tolist()
        
        remaining = set(features_sorted)
        selected = []
        
        for feat in features_sorted:
            if feat not in remaining:
                continue
                
            selected.append(feat)
            
            # Remove highly correlated peers
            to_drop = {
                f for f in remaining 
                if f != feat and corr_matrix.at[feat, f] > self.correlation_threshold
            }
            remaining -= to_drop
            remaining.discard(feat)
            
            if len(selected) >= self.max_features:
                break
                
        return selected
        
    def _calculate_condition_number(self, X):
        """Calculate condition number of feature matrix"""
        try:
            # Add constant term for condition number calculation
            X_with_const = np.column_stack([np.ones(X.shape[0]), X])

            # Calculate condition number
            cond_num = np.linalg.cond(X_with_const.T @ X_with_const)

            return cond_num
        except:
            return np.inf

    def _calculate_adjusted_r2(self, r2, n_observations, n_features):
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
            Number of observations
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
    
    def _create_multi_horizon_targets(self, df, target_column, forecast_horizons):
        """
        Create target variables for multiple forecast horizons
        
        Parameters:
        - df: DataFrame with target column
        - target_column: Name of target column
        - forecast_horizons: List of forecast horizons (e.g., [1, 3, 7])
        
        Returns:
        - Dictionary of {horizon: target_series}
        """
        targets = {}
        
        for horizon in forecast_horizons:
            # Create future target (shift backwards to align with current features)
            future_target = df[target_column].shift(-horizon)
            targets[horizon] = future_target.dropna()
            
        return targets
    
    def _evaluate_feature_multi_horizon(self, X_test, targets, model, selected_features, candidate):
        """
        Evaluate a candidate feature across multiple forecast horizons

        Returns:
        - horizon_scores: Dictionary of Adjusted R² scores for each horizon
        - aggregate_score: Combined score based on aggregation method
        - passes_tolerance: Boolean indicating if all horizons meet tolerance
        """
        test_features = selected_features + [candidate]
        horizon_scores = {}

        # Calculate baseline scores (current features only) if this is not the first feature
        baseline_scores = {}
        if len(selected_features) > 0:
            for horizon, y_target in targets.items():
                # Align data
                common_idx = X_test.index.intersection(y_target.index)
                if len(common_idx) < 10:  # Need minimum samples
                    continue

                X_baseline = X_test.loc[common_idx, selected_features]
                y_baseline = y_target.loc[common_idx]

                try:
                    model_copy = type(model)(**model.get_params())
                    model_copy.fit(X_baseline, y_baseline)
                    r2 = r2_score(y_baseline, model_copy.predict(X_baseline))
                    # Calculate Adjusted R²
                    n_obs = len(y_baseline)
                    n_feat = len(selected_features)
                    baseline_scores[horizon] = self._calculate_adjusted_r2(r2, n_obs, n_feat)
                except:
                    baseline_scores[horizon] = 0.0

        # Test candidate across all horizons
        for horizon, y_target in targets.items():
            # Align data
            common_idx = X_test.index.intersection(y_target.index)
            if len(common_idx) < 10:  # Need minimum samples
                horizon_scores[horizon] = 0.0
                continue

            X_horizon = X_test.loc[common_idx, test_features]
            y_horizon = y_target.loc[common_idx]

            try:
                model_copy = type(model)(**model.get_params())
                model_copy.fit(X_horizon, y_horizon)
                r2 = r2_score(y_horizon, model_copy.predict(X_horizon))
                # Calculate Adjusted R²
                n_obs = len(y_horizon)
                n_feat = len(test_features)
                horizon_scores[horizon] = self._calculate_adjusted_r2(r2, n_obs, n_feat)
            except:
                horizon_scores[horizon] = 0.0
        
        # Calculate aggregate score
        if self.horizon_aggregation == 'min':
            aggregate_score = min(horizon_scores.values()) if horizon_scores else 0.0
        else:  # 'avg'
            aggregate_score = np.mean(list(horizon_scores.values())) if horizon_scores else 0.0
        
        # Check tolerance (only if we have baseline scores)
        passes_tolerance = True
        tolerance_failures = []
        if baseline_scores:
            for horizon in horizon_scores:
                if horizon in baseline_scores:
                    improvement = horizon_scores[horizon] - baseline_scores[horizon]
                    if improvement < -self.horizon_tolerance:
                        passes_tolerance = False
                        tolerance_failures.append(f"{horizon}d: {improvement:.4f}")
        
        # Store tolerance info for debugging
        self._last_tolerance_failures = tolerance_failures
        
        return horizon_scores, aggregate_score, passes_tolerance
    
    def _find_optimal_condition_number_candidate(self, valid_candidates):
        """
        Find the candidate that maximizes condition number utilization while meeting requirements
        
        Parameters:
        - valid_candidates: List of tuples (candidate_name, r2_improvement, condition_number, aggregate_score, passes_tolerance)
        
        Returns:
        - Best candidate tuple or None
        """
        if not valid_candidates:
            return None
        
        if not self.optimize_condition_number_usage:
            # Use original logic - just return first valid candidate with best R² improvement
            return max(valid_candidates, key=lambda x: x[3])  # x[3] is aggregate_score
        
        # Calculate condition number utilization for each candidate
        candidates_with_utilization = []
        for candidate_name, r2_improvement, condition_number, aggregate_score, passes_tolerance in valid_candidates:
            utilization = condition_number / self.condition_number_threshold
            candidates_with_utilization.append((
                candidate_name, r2_improvement, condition_number, aggregate_score, 
                passes_tolerance, utilization
            ))
        
        # Sort by: (1) R² improvement [primary], (2) condition number utilization [secondary]
        # We want candidates that both improve R² and use more of our condition number budget
        best_candidate = max(candidates_with_utilization, 
                           key=lambda x: (x[3], x[5]))  # aggregate_score, then utilization
        
        return best_candidate[:5]  # Return without utilization for compatibility
            
    def _greedy_forward_selection(self, X_train, y_train, model=None, original_df=None, target_column='BTC'):
        """
        Enhanced greedy forward selection with multi-horizon support
        
        Parameters:
        - X_train: Scaled feature matrix
        - y_train: Target values (can be Series or dict of Series for multi-horizon)
        - model: Model to use for evaluation (default: LinearRegression)
        - original_df: Original DataFrame with target column for multi-horizon targets
        - target_column: Name of target column for multi-horizon evaluation
        """
        if model is None:
            model = LinearRegression()
            model_name = "LinearRegression"
        else:
            model_name = model.__class__.__name__
        
        # Determine if we're using multi-horizon mode
        use_multi_horizon = (original_df is not None and 
                           target_column in original_df.columns and 
                           len(self.forecast_horizons) > 1)
        
        if use_multi_horizon:
            print(f"   Starting multi-horizon greedy selection ({model_name}) for horizons: {self.forecast_horizons}")
            print(f"   Min Adjusted R² improvement: {self.min_r2_improvement:.4f}, Horizon aggregation: {self.horizon_aggregation}")
        else:
            print(f"   Starting single-horizon greedy selection ({model_name})")
            print(f"   Min Adjusted R² improvement: {self.min_r2_improvement:.4f}")
        
        print("   Step 1: Pre-filtering with correlation analysis")
        
        # Step 1: First do correlation-based feature filtering
        if use_multi_horizon:
            # For multi-horizon, use first horizon for correlation filtering
            targets = self._create_multi_horizon_targets(original_df, target_column, self.forecast_horizons)
            primary_target = targets[self.forecast_horizons[0]]
            # Align with features for correlation calculation
            common_idx = X_train.index.intersection(primary_target.index)
            X_for_correlation = X_train.loc[common_idx]
            y_for_correlation = primary_target.loc[common_idx]
            pre_filtered_features = self._remove_correlated_features(X_for_correlation, y_for_correlation)
        else:
            pre_filtered_features = self._remove_correlated_features(X_train, y_train)
            targets = {1: y_train}  # Single horizon mode
        
        X_filtered = X_train[pre_filtered_features]
        print(f"   Pre-filtered to {len(pre_filtered_features)} features (from {X_train.shape[1]})")
        
        # Step 2: Greedy forward selection
        optimization_mode = "with condition number optimization" if self.optimize_condition_number_usage else "standard"
        print(f"   Step 2: Enhanced greedy selection {optimization_mode} (threshold ≤{self.condition_number_threshold})")
        
        available_features = list(X_filtered.columns)
        selected_features = []
        
        # Get correlations with primary target for initial ranking
        if use_multi_horizon:
            correlations = X_for_correlation[pre_filtered_features].corrwith(y_for_correlation).abs().sort_values(ascending=False)
        else:
            correlations = X_filtered.corrwith(y_train).abs().sort_values(ascending=False)
        
        # Start with the feature most correlated with target
        best_feature = correlations.index[0]
        selected_features.append(best_feature)
        available_features.remove(best_feature)
        
        # Calculate baseline performance with first feature
        if use_multi_horizon:
            horizon_scores, current_aggregate_score, _ = self._evaluate_feature_multi_horizon(
                X_filtered, targets, model, [], best_feature
            )
            print(f"   Starting with: {best_feature} (corr: {correlations[best_feature]:.4f})")
            for horizon, score in horizon_scores.items():
                print(f"     {horizon}d Adj.R²: {score:.4f}")
            print(f"     Aggregate ({self.horizon_aggregation}): {current_aggregate_score:.4f}")
            current_score = current_aggregate_score
        else:
            try:
                model_copy = type(model)(**model.get_params())
                model_copy.fit(X_filtered[[best_feature]], y_train)
                r2 = r2_score(y_train, model_copy.predict(X_filtered[[best_feature]]))
                # Calculate Adjusted R²
                n_obs = len(y_train)
                n_feat = 1
                current_score = self._calculate_adjusted_r2(r2, n_obs, n_feat)
            except:
                lr_model = LinearRegression()
                lr_model.fit(X_filtered[[best_feature]], y_train)
                r2 = r2_score(y_train, lr_model.predict(X_filtered[[best_feature]]))
                # Calculate Adjusted R²
                n_obs = len(y_train)
                n_feat = 1
                current_score = self._calculate_adjusted_r2(r2, n_obs, n_feat)
            print(f"   Starting with: {best_feature} (corr: {correlations[best_feature]:.4f}, Adj.R²: {current_score:.4f})")
        
        iteration = 0
        while available_features and iteration < 100:  # Safety limit
            iteration += 1
            best_score = current_score
            best_candidate = None
            best_condition_number = np.inf
            best_horizon_scores = {}
            
            # Collect ALL valid candidates before selection
            candidates_tested = 0
            candidates_skipped_condition = 0
            valid_candidates = []
            
            for candidate in available_features:
                test_features = selected_features + [candidate]
                X_test = X_filtered[test_features]
                
                # Calculate condition number first (cheap check)
                condition_number = self._calculate_condition_number(X_test.values)
                candidates_tested += 1
                
                # Skip if condition number is too high
                if condition_number > self.condition_number_threshold:
                    candidates_skipped_condition += 1
                    continue
                
                # Evaluate candidate feature
                if use_multi_horizon:
                    horizon_scores, aggregate_score, passes_tolerance = self._evaluate_feature_multi_horizon(
                        X_filtered, targets, model, selected_features, candidate
                    )
                    
                    # Check for substantial improvement and tolerance
                    improvement = aggregate_score - current_score
                    if improvement >= self.min_r2_improvement and passes_tolerance:
                        valid_candidates.append((
                            candidate, improvement, condition_number, aggregate_score, passes_tolerance
                        ))
                else:
                    # Single horizon evaluation
                    try:
                        model_copy = type(model)(**model.get_params())
                        model_copy.fit(X_test, y_train)
                        r2 = r2_score(y_train, model_copy.predict(X_test))
                        # Calculate Adjusted R²
                        n_obs = len(y_train)
                        n_feat = len(test_features)
                        score = self._calculate_adjusted_r2(r2, n_obs, n_feat)

                        # Check for substantial improvement
                        improvement = score - current_score
                        if improvement >= self.min_r2_improvement:
                            valid_candidates.append((
                                candidate, improvement, condition_number, score, True
                            ))
                    except:
                        continue
            
            # Find optimal candidate using condition number optimization
            optimal_candidate = self._find_optimal_condition_number_candidate(valid_candidates)
            
            if optimal_candidate:
                best_candidate, r2_improvement, best_condition_number, best_score, passes_tolerance = optimal_candidate
                if use_multi_horizon:
                    # Re-evaluate to get horizon scores for display
                    best_horizon_scores, _, _ = self._evaluate_feature_multi_horizon(
                        X_filtered, targets, model, selected_features, best_candidate
                    )
            else:
                best_candidate = None
            
            # Enhanced debug output with condition number optimization info
            candidates_skipped_tolerance = candidates_tested - candidates_skipped_condition - len(valid_candidates)
            current_condition_number = self._calculate_condition_number(X_filtered[selected_features].values) if selected_features else 0
            condition_budget_remaining = self.condition_number_threshold - current_condition_number
            
            print(f"   Tested {candidates_tested} candidates:")
            print(f"     {candidates_skipped_condition} skipped (condition number > {self.condition_number_threshold})")
            print(f"     {candidates_skipped_tolerance} skipped (tolerance/improvement failures)")
            print(f"     {len(valid_candidates)} valid candidates available")
            print(f"   Current condition number: {current_condition_number:.1f}/{self.condition_number_threshold} (budget remaining: {condition_budget_remaining:.1f})")
            
            if best_candidate and best_condition_number != np.inf:
                utilization = (best_condition_number / self.condition_number_threshold) * 100
                budget_used = best_condition_number - current_condition_number
                print(f"   Selected candidate condition number: {best_condition_number:.1f} (utilization: {utilization:.1f}%, uses {budget_used:.1f} of budget)")
                
                if self.optimize_condition_number_usage and len(valid_candidates) > 1:
                    print(f"   Condition number optimization: selected best utilization from {len(valid_candidates)} valid options")
            
            # Check stopping criteria
            if best_candidate is None:
                if candidates_skipped_condition == candidates_tested:
                    print(f"   Stopping: No valid candidates (condition number ≤ {self.condition_number_threshold})")
                else:
                    print(f"   Stopping: No valid candidates (tolerance failures: horizon_tolerance={self.horizon_tolerance})")
                    print(f"   Most features failed tolerance check - consider increasing horizon_tolerance")
                break
            
            # Calculate improvement for this candidate
            improvement = best_score - current_score
            if improvement < self.min_r2_improvement:
                print(f"   Stopping: Insufficient Adjusted R² improvement ({improvement:.6f} < {self.min_r2_improvement:.6f})")
                break

            # Add best candidate
            selected_features.append(best_candidate)
            available_features.remove(best_candidate)
            current_score = best_score

            if use_multi_horizon:
                print(f"   Added: {best_candidate} (Cond: {best_condition_number:.1f})")
                for horizon, score in best_horizon_scores.items():
                    print(f"     {horizon}d Adj.R²: {score:.4f}")
                print(f"     Aggregate ({self.horizon_aggregation}): {best_score:.4f} (Δ={improvement:.4f})")
            else:
                print(f"   Added: {best_candidate} (Adj.R²: {best_score:.4f}, Cond: {best_condition_number:.1f}, Δ={improvement:.4f})")
        
        print(f"   Enhanced greedy selection complete: {len(selected_features)} features selected")
        
        # Store enhanced statistics
        final_condition_number = self._calculate_condition_number(X_filtered[selected_features].values)
        self.feature_stats['final_condition_number'] = final_condition_number
        self.feature_stats['condition_number_threshold'] = self.condition_number_threshold
        self.feature_stats['greedy_iterations'] = iteration
        self.feature_stats['greedy_model_used'] = model_name
        self.feature_stats['min_r2_improvement'] = self.min_r2_improvement
        self.feature_stats['multi_horizon_mode'] = use_multi_horizon
        if use_multi_horizon:
            self.feature_stats['forecast_horizons'] = self.forecast_horizons
            self.feature_stats['horizon_aggregation'] = self.horizon_aggregation
            self.feature_stats['horizon_tolerance'] = self.horizon_tolerance
            self.feature_stats['final_aggregate_score'] = current_score
        else:
            self.feature_stats['final_r2_score'] = current_score
        
        return selected_features
        
    def _select_features_statistical(self, X_train, y_train):
        """Feature selection using statistical methods"""
        if self.feature_selection_method == 'f_stat':
            selector = SelectKBest(score_func=f_regression, k=min(self.max_features, X_train.shape[1]))
        elif self.feature_selection_method == 'mutual_info':
            selector = SelectKBest(score_func=mutual_info_regression, k=min(self.max_features, X_train.shape[1]))
        else:
            raise ValueError(f"Unknown feature selection method: {self.feature_selection_method}")
            
        selector.fit(X_train, y_train)
        selected_features = X_train.columns[selector.get_support()].tolist()
        
        # Store feature scores
        scores = selector.scores_
        self.feature_stats['selection_scores'] = dict(zip(X_train.columns, scores))
        
        return selected_features
        
    def fit(self, X_train, y_train, target_column='BTC'):
        """
        Fit the feature pipeline on training data only
        
        CRITICAL: This method must only see training data to prevent leakage
        """
        print("Fitting feature pipeline on training data...")
        
        # Make a copy to avoid modifying original
        df_train = X_train.copy()
        if target_column in df_train.columns:
            df_train = df_train.drop(columns=[target_column])
            
        # 1. Add technical indicators (if target is available)
        if target_column in X_train.columns:
            df_train[target_column] = X_train[target_column]
            df_train = self._create_technical_indicators(df_train, target_column)
            df_train = df_train.drop(columns=[target_column])
            
        # 2. Add lagged features
        df_train = self._create_lagged_features(df_train)
        
        # 3. Get base numeric features
        numeric_cols = df_train.select_dtypes(include='number').columns.tolist()
        base_features = [c for c in numeric_cols if not c.startswith(('lag_', 'tech_'))]
        
        # 4. Create interaction terms
        df_train = self._create_interaction_terms(df_train, base_features)
        
        # 5. Remove rows with NaN (from lagged features, technical indicators)
        df_train = df_train.dropna()
        y_train_aligned = y_train.loc[df_train.index]

        print(f"   After feature engineering: {df_train.shape[1]} features, {len(df_train)} samples")

        # 5.5. Clean infinity and extreme values before scaling
        df_train = self._clean_extreme_values(df_train)

        # 6. Initialize and fit scaler
        self.scaler = self._initialize_scaler()
        df_train_scaled = pd.DataFrame(
            self.scaler.fit_transform(df_train),
            index=df_train.index,
            columns=df_train.columns
        )

        # 7. Feature selection
        if self.feature_selection_method == 'correlation':
            self.selected_features = self._remove_correlated_features(df_train_scaled, y_train_aligned)
        elif self.feature_selection_method == 'greedy' or self.use_greedy_selection:
            self.selected_features = self._greedy_forward_selection(df_train_scaled, y_train_aligned, 
                                                                   original_df=X_train, target_column=target_column)
        else:
            self.selected_features = self._select_features_statistical(df_train_scaled, y_train_aligned)
            
        # 8. Store feature statistics
        self.feature_stats['n_original_features'] = X_train.shape[1]
        self.feature_stats['n_engineered_features'] = df_train.shape[1]
        self.feature_stats['n_selected_features'] = len(self.selected_features)
        self.feature_stats['selected_features'] = self.selected_features.copy()
        
        # Store feature correlations with target
        correlations = df_train_scaled[self.selected_features].corrwith(y_train_aligned).abs()
        self.feature_stats['feature_correlations'] = correlations.to_dict()
        
        self.is_fitted = True
        
        print(f"   Selected {len(self.selected_features)} features")
        print("   Top 10 selected features:")
        for i, feat in enumerate(self.selected_features[:10]):
            corr = self.feature_stats['feature_correlations'].get(feat, 0)
            print(f"      {i+1:2d}. {feat:<30} (corr: {corr:.4f})")
            
        return self
        
    def transform(self, X):
        """
        Transform new data using fitted pipeline
        
        This can be applied to both training and test data
        """
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted before transform")
            
        # Make a copy
        df = X.copy()
        target_column = 'BTC'
        has_target = target_column in df.columns
        
        if has_target:
            target_data = df[target_column].copy()
            df = df.drop(columns=[target_column])
            
        # Apply same transformations as in fit
        if has_target:
            df[target_column] = target_data
            df = self._create_technical_indicators(df, target_column)
            df = df.drop(columns=[target_column])
            
        df = self._create_lagged_features(df)
        
        # Get base features (same logic as fit)
        numeric_cols = df.select_dtypes(include='number').columns.tolist()
        base_features = [c for c in numeric_cols if not c.startswith(('lag_', 'tech_'))]
        
        df = self._create_interaction_terms(df, base_features)
        
        # Handle missing features (features that were in training but not in test)
        for feat in self.scaler.feature_names_in_:
            if feat not in df.columns:
                df[feat] = 0  # Fill with zero for missing features
                
        # Handle extra features (features in test but not in training)
        df = df[self.scaler.feature_names_in_]
        
        # Remove NaN rows
        df = df.dropna()

        # Clean infinity and extreme values before scaling
        df = self._clean_extreme_values(df)

        # Scale using fitted scaler
        df_scaled = pd.DataFrame(
            self.scaler.transform(df),
            index=df.index,
            columns=df.columns
        )

        # Select only the features chosen during fit
        df_final = df_scaled[self.selected_features]

        return df_final

    def fit_transform(self, X_train, y_train, target_column='BTC'):
        """Fit pipeline and transform training data"""
        self.fit(X_train, y_train, target_column)
        return self.transform(X_train)
        
    def get_feature_names(self):
        """Get names of selected features"""
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted first")
        return self.selected_features.copy()
        
    def get_feature_stats(self):
        """Get feature engineering statistics"""
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted first")
        return self.feature_stats.copy()
        
    def fit_transform_for_model(self, X_train, y_train, model, target_column='BTC'):
        """
        Fit pipeline with model-specific greedy selection and transform training data
        This enables different feature selection for different models
        """
        if self.feature_selection_method != 'greedy' and not self.use_greedy_selection:
            # If not using greedy selection, use regular fit_transform
            return self.fit_transform(X_train, y_train, target_column)
            
        print(f"Fitting feature pipeline for {model.__class__.__name__}...")
        
        # Make a copy to avoid modifying original
        df_train = X_train.copy()
        if target_column in df_train.columns:
            df_train = df_train.drop(columns=[target_column])
            
        # 1. Add technical indicators (if target is available)
        if target_column in X_train.columns:
            df_train[target_column] = X_train[target_column]
            df_train = self._create_technical_indicators(df_train, target_column)
            df_train = df_train.drop(columns=[target_column])
            
        # 2. Add lagged features
        df_train = self._create_lagged_features(df_train)
        
        # 3. Get base numeric features
        numeric_cols = df_train.select_dtypes(include='number').columns.tolist()
        base_features = [c for c in numeric_cols if not c.startswith(('lag_', 'tech_'))]
        
        # 4. Create interaction terms
        df_train = self._create_interaction_terms(df_train, base_features)
        
        # 5. Remove rows with NaN (from lagged features, technical indicators)
        df_train = df_train.dropna()
        y_train_aligned = y_train.loc[df_train.index]

        print(f"   After feature engineering: {df_train.shape[1]} features, {len(df_train)} samples")

        # 5.5. Clean infinity and extreme values before scaling
        df_train = self._clean_extreme_values(df_train)

        # 6. Initialize and fit scaler
        self.scaler = self._initialize_scaler()
        df_train_scaled = pd.DataFrame(
            self.scaler.fit_transform(df_train),
            index=df_train.index,
            columns=df_train.columns
        )

        # 7. Model-specific greedy feature selection
        self.selected_features = self._greedy_forward_selection(df_train_scaled, y_train_aligned, model, X_train, target_column)
            
        # 8. Store feature statistics
        self.feature_stats['n_original_features'] = X_train.shape[1]
        self.feature_stats['n_engineered_features'] = df_train.shape[1]
        self.feature_stats['n_selected_features'] = len(self.selected_features)
        self.feature_stats['selected_features'] = self.selected_features.copy()
        
        # Store feature correlations with target
        correlations = df_train_scaled[self.selected_features].corrwith(y_train_aligned).abs()
        self.feature_stats['feature_correlations'] = correlations.to_dict()
        
        self.is_fitted = True
        
        print(f"   Selected {len(self.selected_features)} features for {model.__class__.__name__}")
        print("   Top 5 selected features:")
        for i, feat in enumerate(self.selected_features[:5]):
            corr = self.feature_stats['feature_correlations'].get(feat, 0)
            print(f"      {i+1:2d}. {feat:<30} (corr: {corr:.4f})")
            
        # Return transformed training data
        df_final = df_train_scaled[self.selected_features]
        return df_final
        
    def plot_feature_importance(self):
        """Plot feature importance based on target correlation"""
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted first")
            
        import matplotlib.pyplot as plt
        
        correlations = self.feature_stats['feature_correlations']
        features = list(correlations.keys())[:20]  # Top 20
        values = [correlations[f] for f in features]
        
        plt.figure(figsize=(12, 8))
        plt.barh(range(len(features)), values)
        plt.yticks(range(len(features)), [f[:30] for f in features])  # Truncate names
        plt.xlabel('Absolute Correlation with Target')
        plt.title('Top 20 Feature Importance (by Target Correlation)')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        plot_file = "feature_importance.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        return plot_file


class AdvancedFeaturePipeline(FeaturePipeline):
    """
    Advanced feature pipeline with additional transformations
    """
    
    def __init__(self, use_pca=False, pca_components=0.95, **kwargs):
        super().__init__(**kwargs)
        self.use_pca = use_pca
        self.pca_components = pca_components
        self.pca = None
        
    def _apply_pca(self, X_train, X_test=None):
        """Apply PCA dimensionality reduction"""
        if not self.use_pca:
            return X_train, X_test
            
        self.pca = PCA(n_components=self.pca_components)
        X_train_pca = self.pca.fit_transform(X_train)
        
        # Create feature names for PCA components
        pca_features = [f'PC_{i+1}' for i in range(X_train_pca.shape[1])]
        X_train_pca = pd.DataFrame(X_train_pca, index=X_train.index, columns=pca_features)
        
        if X_test is not None:
            X_test_pca = self.pca.transform(X_test)
            X_test_pca = pd.DataFrame(X_test_pca, index=X_test.index, columns=pca_features)
            return X_train_pca, X_test_pca
            
        return X_train_pca, None
        
    def fit_transform(self, X_train, y_train, target_column='BTC'):
        """Fit pipeline with PCA and transform training data"""
        # First apply base pipeline
        X_transformed = super().fit_transform(X_train, y_train, target_column)
        
        # Store original selected features before PCA
        self.original_selected_features = self.selected_features.copy()
        
        # Then apply PCA if requested
        if self.use_pca:
            X_transformed, _ = self._apply_pca(X_transformed)
            self.selected_features = X_transformed.columns.tolist()
            
        return X_transformed
        
    def transform(self, X):
        """Transform with PCA if fitted"""
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted before transform")
            
        # Make a copy
        df = X.copy()
        target_column = 'BTC'
        has_target = target_column in df.columns
        
        if has_target:
            target_data = df[target_column].copy()
            df = df.drop(columns=[target_column])
            
        # Apply same transformations as in fit
        if has_target:
            df[target_column] = target_data
            df = self._create_technical_indicators(df, target_column)
            df = df.drop(columns=[target_column])
            
        df = self._create_lagged_features(df)
        
        # Get base features (same logic as fit)
        numeric_cols = df.select_dtypes(include='number').columns.tolist()
        base_features = [c for c in numeric_cols if not c.startswith(('lag_', 'tech_'))]
        
        df = self._create_interaction_terms(df, base_features)
        
        # Handle missing features (features that were in training but not in test)
        for feat in self.scaler.feature_names_in_:
            if feat not in df.columns:
                df[feat] = 0  # Fill with zero for missing features
                
        # Handle extra features (features in test but not in training)
        df = df[self.scaler.feature_names_in_]

        # Remove NaN rows
        df = df.dropna()

        # Clean infinity and extreme values before scaling
        df = self._clean_extreme_values(df)

        # Scale using fitted scaler
        df_scaled = pd.DataFrame(
            self.scaler.transform(df),
            index=df.index,
            columns=df.columns
        )

        # Select original features if not using PCA, or apply PCA
        if self.use_pca and self.pca is not None:
            # Select original features first, then apply PCA
            df_selected = df_scaled[self.original_selected_features]
            X_pca = self.pca.transform(df_selected)
            pca_features = [f'PC_{i+1}' for i in range(X_pca.shape[1])]
            df_final = pd.DataFrame(X_pca, index=df_selected.index, columns=pca_features)
        else:
            # Select only the features chosen during fit
            df_final = df_scaled[self.selected_features]
        
        return df_final


if __name__ == "__main__":
    # Example usage
    from config import COMBINED_DATA
    
    # Load data
    print("Loading data...")
    df = pd.read_csv(COMBINED_DATA).dropna()
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
        df.set_index("Date", inplace=True)
    
    # Sort by date
    df = df.sort_index()
    
    # Temporal split
    split_idx = int(0.8 * len(df))
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]
    
    target_col = 'BTC'
    y_train = train_df[target_col]
    y_test = test_df[target_col]
    
    print(f"Data shape: {df.shape}")
    print(f"Train: {len(train_df)} samples")
    print(f"Test: {len(test_df)} samples")
    
    # Test basic pipeline
    print("\n" + "="*50)
    print("TESTING BASIC FEATURE PIPELINE")
    print("="*50)
    
    pipeline = FeaturePipeline(
        create_interactions=True,
        max_interaction_features=10,
        max_features=30,
        add_technical_indicators=True,
        add_lagged_features=True
    )
    
    # Fit on training data only
    X_train_transformed = pipeline.fit_transform(train_df, y_train)
    print(f"Training features after pipeline: {X_train_transformed.shape}")
    
    # Transform test data
    X_test_transformed = pipeline.transform(test_df)
    print(f"Test features after pipeline: {X_test_transformed.shape}")
    
    # Show statistics
    stats = pipeline.get_feature_stats()
    print("\nPipeline Statistics:")
    for key, value in stats.items():
        if key != 'selected_features' and key != 'feature_correlations':
            print(f"  {key}: {value}")
    
    # Test advanced pipeline
    print("\n" + "="*50)
    print("TESTING ADVANCED FEATURE PIPELINE (with PCA)")
    print("="*50)
    
    advanced_pipeline = AdvancedFeaturePipeline(
        use_pca=True,
        pca_components=0.95,
        create_interactions=True,
        max_features=50
    )
    
    X_train_advanced = advanced_pipeline.fit_transform(train_df, y_train)
    X_test_advanced = advanced_pipeline.transform(test_df)
    
    print(f"Advanced pipeline - Train: {X_train_advanced.shape}")
    print(f"Advanced pipeline - Test: {X_test_advanced.shape}")
    
    print("\nFeature pipeline testing complete!")