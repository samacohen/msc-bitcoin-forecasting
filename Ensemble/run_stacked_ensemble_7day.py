#!/usr/bin/env python3
"""
Stacked Ensemble for Bitcoin Price Prediction - 7-DAY FORECAST
Uses ML predictions as additional features for ARIMAX

This script:
1. Trains ML (Greedy Lasso) on training data for 7-day forecasting
2. Generates ML predictions on both train and test sets
3. Adds ML predictions as features to ARIMAX external features
4. Trains ARIMAX with enhanced feature set (original + ML predictions) for 7-day forecasting
5. Compares stacked ensemble with standalone models
"""

import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_absolute_error
import os

# Import our standalone predictors
from ml_standalone import GreedyLassoAnalyzer, calculate_adjusted_r2
from arimax_standalone import DATA_PATH, RESULTS_DIR
from arimax_standalone import (
    load_and_prepare_data as load_arimax_data,
    prepare_feature,
    evaluate_arimax_full_walkforward,
    calculate_statistical_tests,
    calculate_condition_number
)
from statsmodels.tsa.arima.model import ARIMA


def generate_ml_walk_forward_predictions(train_df, test_df, window_size=200, step_size=100):
    """
    Generate ML predictions using walk-forward validation

    Args:
        train_df: Training dataframe
        test_df: Test dataframe
        window_size: Size of training window (default 200)
        step_size: Number of predictions to make before retraining (default 100)

    Returns:
        Series of ML predictions aligned with test data
    """
    print("\n🔄 GENERATING ML WALK-FORWARD PREDICTIONS")
    print("="*90)
    print(f"   Strategy: Train on {window_size} samples, predict next {step_size}")
    print(f"   This creates predictions for the entire test period")
    print("="*90)

    # Combine train and test for walk-forward
    combined_df = pd.concat([train_df, test_df])

    # Store predictions
    all_predictions = []
    prediction_dates = []

    # Start walk-forward from end of training data
    start_idx = len(train_df)
    total_test_samples = len(test_df)
    predictions_made = 0

    from ml_standalone import GreedyLassoAnalyzer

    iteration = 0
    while predictions_made < total_test_samples:
        iteration += 1

        # Define training window
        train_start = max(0, start_idx + predictions_made - window_size)
        train_end = start_idx + predictions_made

        # Define prediction window
        pred_start = start_idx + predictions_made
        pred_end = min(start_idx + predictions_made + step_size, len(combined_df))
        actual_step = pred_end - pred_start

        if actual_step == 0:
            break

        print(f"\n   Iteration {iteration}: Train[{train_start}:{train_end}] → Predict[{pred_start}:{pred_end}] ({actual_step} samples)")

        # Get training and prediction windows
        train_window = combined_df.iloc[train_start:train_end]
        pred_window = combined_df.iloc[pred_start:pred_end]

        print(f"      📊 Window sizes: train={len(train_window)}, pred={len(pred_window)}")

        # Create temporary analyzer
        analyzer = GreedyLassoAnalyzer(data_path=str(DATA_PATH))

        # Create pipeline and train
        from feature_pipeline import FeaturePipeline
        from sklearn.linear_model import Lasso

        pipeline = FeaturePipeline(
            create_interactions=True,
            max_interaction_features=15,
            add_technical_indicators=True,
            add_lagged_features=True,
            max_features=999,
            feature_selection_method='greedy',
            condition_number_threshold=30,
            correlation_threshold=0.90,
            min_r2_improvement=0.001,
            forecast_horizons=[1, 3, 7],
            horizon_tolerance=0.15,
            horizon_aggregation='min',
            optimize_condition_number_usage=True
        )

        # Fit on training window
        y_train = train_window['BTC']
        X_train_transformed = pipeline.fit_transform(train_window, y_train, target_column='BTC')
        print(f"      📊 After fit_transform: {len(X_train_transformed)} train samples")

        # Train model
        model = Lasso(alpha=0.1, max_iter=2000)
        y_train_aligned = y_train.loc[X_train_transformed.index]
        model.fit(X_train_transformed, y_train_aligned)

        # Transform prediction window with context for lagged features
        # IMPORTANT: Need to provide history for 30-day lags
        # So we'll transform a larger window and extract only the prediction part
        context_start = max(0, pred_start - 60)  # Provide 60 days of context for lags
        context_window = combined_df.iloc[context_start:pred_end]

        print(f"      📊 Before transform: context_window has {len(context_window)} samples (includes {pred_start - context_start} days context)")
        X_context_transformed = pipeline.transform(context_window)
        print(f"      📊 After transform: X_context_transformed has {len(X_context_transformed)} samples")

        # Extract only the predictions we need (from pred_start onwards)
        pred_window_dates = pred_window.index
        X_pred_transformed = X_context_transformed[X_context_transformed.index.isin(pred_window_dates)]
        print(f"      📊 Extracted predictions: {len(X_pred_transformed)} samples for target window")

        if len(X_pred_transformed) == 0:
            print(f"      ⚠️  WARNING: Prediction window transformed to 0 samples!")
            print(f"         This is likely due to insufficient overlap after feature engineering")
            print(f"         pred_window dates: {pred_window.index[0]} to {pred_window.index[-1]}")
            print(f"         Skipping this iteration...")
            continue

        predictions = model.predict(X_pred_transformed)

        # Store predictions
        all_predictions.extend(predictions.tolist())
        prediction_dates.extend(X_pred_transformed.index.tolist())

        predictions_made += actual_step

        print(f"      ✅ Generated {actual_step} predictions (Total: {predictions_made}/{total_test_samples})")

    # Create Series of predictions
    ml_predictions = pd.Series(all_predictions, index=prediction_dates)

    print(f"\n✅ Walk-forward ML predictions complete: {len(ml_predictions)} predictions")

    return ml_predictions


def run_stacked_ensemble():
    """
    Run stacked ensemble: ML walk-forward predictions → ARIMAX feature

    Returns:
        Dictionary containing all results
    """
    print("\n" + "="*90)
    print("🚀 STACKED ENSEMBLE: ML Walk-Forward → ARIMAX Feature Selection")
    print("="*90)
    print("📊 Strategy:")
    print("   1. Generate ML walk-forward predictions (train 200, predict 100, repeat)")
    print("   2. Add ML predictions as feature to ARIMAX external features")
    print("   3. Run ARIMAX greedy feature selection (may select ML predictions)")
    print("   4. Compare with baseline ARIMAX and standalone ML")
    print("   Data Source: unified_data.xlsx (financial + news features)")
    print("="*90)

    # ====================
    # STEP 1: Load Data
    # ====================
    print("\n" + "-"*90)
    print("STEP 1: Loading Data")
    print("-"*90)

    # Load for ML
    ml_analyzer = GreedyLassoAnalyzer(data_path=str(DATA_PATH))
    train_df, test_df = ml_analyzer.load_and_prepare_data()

    print(f"✅ Data loaded:")
    print(f"   Training: {len(train_df)} samples")
    print(f"   Testing: {len(test_df)} samples")

    # Load for ARIMAX
    btc_log_returns, btc_prices, external_features = load_arimax_data()

    print(f"   BTC log returns: {len(btc_log_returns)} observations")
    print(f"   External features: {len(external_features.columns)} variables")

    # ====================
    # STEP 2: Generate ML Walk-Forward Predictions
    # ====================
    print("\n" + "-"*90)
    print("STEP 2: Generating ML Walk-Forward Predictions")
    print("-"*90)

    ml_predictions = generate_ml_walk_forward_predictions(train_df, test_df, window_size=200, step_size=100)

    # ====================
    # STEP 3: Add ML Predictions to External Features (Convert to Returns)
    # ====================
    print("\n" + "-"*90)
    print("STEP 3: Adding ML Predictions to External Features")
    print("-"*90)

    # IMPORTANT: ML predicts PRICES but ARIMAX models LOG RETURNS
    # We need to convert ML predictions to returns to match ARIMAX scale

    print("   🔧 Converting ML predictions to log returns (to match ARIMAX scale)...")

    # Add ML predictions as a column to external features
    # Need to align with BTC prices index
    ml_pred_prices = pd.Series(index=btc_prices.index, dtype=float, name='ML_WalkForward_Prices')

    # Fill in ML predictions where available
    for date, pred in ml_predictions.items():
        if date in ml_pred_prices.index:
            ml_pred_prices.loc[date] = pred

    # Forward fill any gaps
    ml_pred_prices = ml_pred_prices.fillna(method='ffill').fillna(method='bfill')

    # Convert to log returns (percentage change in log space)
    # This matches what ARIMAX is modeling
    ml_pred_returns = np.log(ml_pred_prices).diff()

    # Also create a version as percentage returns for comparison
    ml_pred_pct_returns = ml_pred_prices.pct_change()

    print(f"   ✅ ML predictions converted to log returns")
    print(f"      Original ML predictions: mean=${ml_pred_prices.mean():,.2f}, std=${ml_pred_prices.std():,.2f}")
    print(f"      As log returns: mean={ml_pred_returns.mean():.6f}, std={ml_pred_returns.std():.6f}")
    print(f"      As pct returns: mean={ml_pred_pct_returns.mean():.6f}, std={ml_pred_pct_returns.std():.6f}")

    # Add to external features (use log returns to match ARIMAX)
    external_features_enhanced = external_features.copy()
    external_features_enhanced['ML_WalkForward_LogReturns'] = ml_pred_returns

    print(f"\n   ✅ Enhanced features: {len(external_features_enhanced.columns)} variables")
    print(f"   ✅ Added 'ML_WalkForward_LogReturns' as feature (converted from price predictions)")
    print(f"   ✅ ML predictions available for {ml_predictions.notna().sum()} dates")

    # ====================
    # STEP 4: Run ARIMAX Greedy Selection with Enhanced Features
    # ====================
    print("\n" + "-"*90)
    print("STEP 4: Running ARIMAX Greedy Feature Selection (Including ML Predictions)")
    print("-"*90)

    from arimax_standalone import greedy_forward_selection

    baseline_results, selection_history = greedy_forward_selection(
        btc_log_returns, btc_prices, external_features_enhanced, max_features=15, forecast_horizon=7
    )

    if not selection_history:
        print("\n⚠️  No features selected - using baseline ARIMAX")
        return None

    # ====================
    # STEP 5: Analyze Feature Selection Results
    # ====================
    print("\n" + "-"*90)
    print("STEP 5: Analyzing Feature Selection Results")
    print("-"*90)

    best_combination = selection_history[-1]
    selected_features = best_combination['selected_features']

    # Check if ML predictions were selected
    ml_pred_selected = any('ML_WalkForward' in feat for feat in selected_features)

    print(f"\n📊 ARIMAX GREEDY SELECTION RESULTS:")
    print(f"   Features selected: {len(selected_features)}")
    print(f"   ML Walk-Forward Predictions selected: {'✅ YES' if ml_pred_selected else '❌ NO'}")

    if ml_pred_selected:
        ml_feat_index = next(i for i, f in enumerate(selected_features) if 'ML_WalkForward' in f)
        print(f"   ML predictions selected at step: {ml_feat_index + 1}")

    print(f"\n   Selected features:")
    for i, feat in enumerate(selected_features, 1):
        marker = "🤖" if 'ML_WalkForward' in feat else "📊"
        print(f"      {i}. {marker} {feat}")

    # Get best ARIMAX results
    arimax_best = selection_history[-1]
    arimax_r2 = arimax_best['r2']
    arimax_adj_r2 = arimax_best['adjusted_r2']
    arimax_mae = arimax_best['mae']
    arimax_features = len(arimax_best['selected_features'])

    print(f"\n   Best ARIMAX Performance:")
    print(f"   R²: {arimax_r2:.4f} (Adj. R²: {arimax_adj_r2:.4f})")
    print(f"   MAE: ${arimax_mae:,.2f}")

    # ====================
    # STEP 6: Compare with Baseline and Standalone ML
    # ====================
    print("\n" + "-"*90)
    print("STEP 6: Comparing All Models")
    print("-"*90)

    # Run standalone ML for comparison (7-day forecast)
    print("   Running standalone ML for comparison (7-day forecast)...")
    ml_results = ml_analyzer.run_single_model_analysis(
        train_df, test_df,
        model_type='lasso',
        forecast_days=7,
        target_column='BTC'
    )

    ml_r2 = ml_results['test_r2']
    ml_adj_r2 = ml_results['test_adj_r2']
    ml_mae = ml_results['test_mae']
    ml_features = ml_results['n_features']

    # Statistical tests
    print("\n   🔬 Running statistical significance tests...")

    arimax_actual = arimax_best['results']['actual_prices']
    arimax_pred = arimax_best['results']['predicted_prices']
    arimax_stat_tests = calculate_statistical_tests(arimax_actual, arimax_pred)

    ml_test_actual = ml_analyzer.predictions['BTC_lasso_7d']['y_test_actual']
    ml_test_pred = ml_analyzer.predictions['BTC_lasso_7d']['y_test_pred']
    ml_stat_tests = calculate_statistical_tests(ml_test_actual, ml_test_pred)

    baseline_actual = baseline_results['actual_prices']
    baseline_pred = baseline_results['predicted_prices']
    baseline_stat_tests = calculate_statistical_tests(baseline_actual, baseline_pred)

    print(f"\n📊 PERFORMANCE METRICS COMPARISON:")
    print("-" * 95)
    print(f"{'Model':<35} {'R²':>10} {'Adj. R²':>10} {'MAE':>12} {'Features':>10}")
    print("-" * 95)
    print(f"{'Baseline ARIMAX':<35} {baseline_results['price_r2']:>10.4f} {baseline_results['adjusted_r2']:>10.4f} "
          f"${baseline_results['price_mae']:>11,.0f} {0:>10}")
    print(f"{'ML (Greedy Lasso)':<35} {ml_r2:>10.4f} {ml_adj_r2:>10.4f} "
          f"${ml_mae:>11,.0f} {ml_features:>10}")
    print(f"{'ARIMAX + ML Predictions (Stacked)':<35} {arimax_r2:>10.4f} {arimax_adj_r2:>10.4f} "
          f"${arimax_mae:>11,.0f} {arimax_features:>10}")
    print("-" * 95)

    print(f"\n📊 STATISTICAL SIGNIFICANCE TESTS:")
    print("-" * 115)
    print(f"{'Model':<35} {'Dir.Acc':>10} {'R² p-val':>10} {'MAE 95% CI':>25} {'Norm p':>10} {'DW Stat':>10}")
    print("-" * 115)
    print(f"{'Baseline ARIMAX':<35} "
          f"{baseline_stat_tests['directional_accuracy']*100:>9.1f}% "
          f"{baseline_stat_tests['permutation_pvalue']:>10.4f} "
          f"[${baseline_stat_tests['mae_ci_lower']:>7,.0f}, ${baseline_stat_tests['mae_ci_upper']:>7,.0f}] "
          f"{baseline_stat_tests['normality_pvalue']:>10.4f} "
          f"{baseline_stat_tests['durbin_watson']:>10.3f}")
    print(f"{'ML (Greedy Lasso)':<35} "
          f"{ml_stat_tests['directional_accuracy']*100:>9.1f}% "
          f"{ml_stat_tests['permutation_pvalue']:>10.4f} "
          f"[${ml_stat_tests['mae_ci_lower']:>7,.0f}, ${ml_stat_tests['mae_ci_upper']:>7,.0f}] "
          f"{ml_stat_tests['normality_pvalue']:>10.4f} "
          f"{ml_stat_tests['durbin_watson']:>10.3f}")
    print(f"{'ARIMAX + ML Predictions (Stacked)':<35} "
          f"{arimax_stat_tests['directional_accuracy']*100:>9.1f}% "
          f"{arimax_stat_tests['permutation_pvalue']:>10.4f} "
          f"[${arimax_stat_tests['mae_ci_lower']:>7,.0f}, ${arimax_stat_tests['mae_ci_upper']:>7,.0f}] "
          f"{arimax_stat_tests['normality_pvalue']:>10.4f} "
          f"{arimax_stat_tests['durbin_watson']:>10.3f}")
    print("-" * 115)
    print("Notes:")
    print("  Dir.Acc = Directional Accuracy (% correct up/down predictions)")
    print("  R² p-val = Permutation test p-value (significance of R²)")
    print("  MAE 95% CI = Bootstrap confidence interval for MAE")
    print("  Norm p = Shapiro-Wilk test for residual normality")
    print("  DW Stat = Durbin-Watson statistic (2 = no autocorrelation)")

    # Calculate improvements
    baseline_improvement = ((baseline_results['price_mae'] - arimax_mae) / baseline_results['price_mae']) * 100
    ml_improvement = ((ml_mae - arimax_mae) / ml_mae) * 100

    print(f"\n📈 STACKED ENSEMBLE IMPROVEMENTS:")
    print(f"   vs Baseline ARIMAX: {baseline_improvement:+.2f}% MAE reduction")
    print(f"   vs Standalone ML:   {ml_improvement:+.2f}% MAE reduction")

    if ml_pred_selected:
        print(f"\n   ✅ ML predictions were selected as a useful feature!")
        if ml_improvement > 0:
            print(f"   ✅ Stacked ensemble improves upon standalone ML")
        else:
            print(f"   ⚠️  Standalone ML still performs better despite being selected")
    else:
        print(f"\n   ❌ ML predictions were NOT selected by greedy algorithm")
        print(f"   → ARIMAX found other features more predictive")

    # ====================
    # STEP 7: Create Visualization
    # ====================
    print("\n" + "-"*90)
    print("STEP 7: Creating Visualization")
    print("-"*90)

    # Align all predictions to common test period
    # Use ARIMAX dates as reference (they have the test period we care about)
    n_predictions = len(arimax_actual)
    dates = pd.date_range(start='2024-08-16', periods=n_predictions, freq='D')

    # Get ML predictions aligned
    ml_pred_aligned = ml_test_pred[:n_predictions] if len(ml_test_pred) >= n_predictions else ml_test_pred
    ml_actual_aligned = ml_test_actual.values[:n_predictions] if len(ml_test_actual) >= n_predictions else ml_test_actual.values

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Stacked Ensemble Results - 7-Day Forecast (ML Walk-Forward → ARIMAX Feature)', fontsize=16, fontweight='bold')

    # Plot 1: Predictions comparison
    axes[0, 0].plot(dates, arimax_actual, 'o-', label='Actual', color='black', linewidth=2, markersize=3)
    axes[0, 0].plot(dates, baseline_pred, ':', label='Baseline ARIMAX', color='gray', alpha=0.5, linewidth=1.5)
    axes[0, 0].plot(dates[:len(ml_pred_aligned)], ml_pred_aligned, '--', label='ML', color='blue', alpha=0.7, linewidth=1.5)
    axes[0, 0].plot(dates, arimax_pred, '-', label='Stacked (ARIMAX + ML)', color='purple', linewidth=2)
    axes[0, 0].set_title('Actual vs Predicted Prices')
    axes[0, 0].set_xlabel('Date')
    axes[0, 0].set_ylabel('BTC Price ($)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].tick_params(axis='x', rotation=45)

    # Plot 2: Residuals comparison
    baseline_residuals = np.array(arimax_actual) - np.array(baseline_pred)
    ml_residuals = ml_actual_aligned[:len(ml_pred_aligned)] - ml_pred_aligned
    stacked_residuals = np.array(arimax_actual) - np.array(arimax_pred)

    axes[0, 1].plot(dates, baseline_residuals, ':', label='Baseline', color='gray', alpha=0.5, markersize=2)
    axes[0, 1].plot(dates[:len(ml_residuals)], ml_residuals, 'o-', label='ML', color='blue', alpha=0.6, markersize=2)
    axes[0, 1].plot(dates, stacked_residuals, '^-', label='Stacked', color='purple', alpha=0.8, markersize=3)
    axes[0, 1].axhline(y=0, color='black', linestyle='--', linewidth=1)
    axes[0, 1].set_title('Prediction Residuals Over Time')
    axes[0, 1].set_xlabel('Date')
    axes[0, 1].set_ylabel('Residual ($)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].tick_params(axis='x', rotation=45)

    # Plot 3: Metrics comparison (bar chart)
    models = ['Baseline', 'ML', 'Stacked']
    r2_values = [baseline_results['price_r2'], ml_r2, arimax_r2]
    mae_values = [baseline_results['price_mae'], ml_mae, arimax_mae]

    x = np.arange(len(models))
    width = 0.35

    ax3 = axes[1, 0]
    ax3_twin = ax3.twinx()

    bars1 = ax3.bar(x - width/2, r2_values, width, label='R²', color='steelblue', alpha=0.8)
    bars2 = ax3_twin.bar(x + width/2, mae_values, width, label='MAE', color='coral', alpha=0.8)

    ax3.set_xlabel('Model')
    ax3.set_ylabel('R² Score', color='steelblue')
    ax3_twin.set_ylabel('MAE ($)', color='coral')
    ax3.set_title('Performance Metrics Comparison')
    ax3.set_xticks(x)
    ax3.set_xticklabels(models)
    ax3.tick_params(axis='y', labelcolor='steelblue')
    ax3_twin.tick_params(axis='y', labelcolor='coral')
    ax3.grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=9)

    for bar in bars2:
        height = bar.get_height()
        ax3_twin.text(bar.get_x() + bar.get_width()/2., height,
                     f'${height:,.0f}', ha='center', va='bottom', fontsize=9)

    # Plot 4: Feature selection visualization
    feature_names_short = [f[:25] + '...' if len(f) > 25 else f for f in selected_features]
    feature_colors = ['green' if 'ML_WalkForward' in f else 'steelblue' for f in selected_features]

    axes[1, 1].barh(range(len(feature_names_short)), range(len(feature_names_short), 0, -1),
                    color=feature_colors, alpha=0.7)
    axes[1, 1].set_yticks(range(len(feature_names_short)))
    axes[1, 1].set_yticklabels(feature_names_short, fontsize=8)
    axes[1, 1].set_xlabel('Selection Order (Higher = Earlier)')
    axes[1, 1].set_title(f'Features Selected by ARIMAX\n(🟢 ML Prediction {"Selected" if ml_pred_selected else "Not Selected"})')
    axes[1, 1].grid(True, alpha=0.3, axis='x')
    axes[1, 1].invert_yaxis()

    plt.tight_layout()

    # Save plot
    os.makedirs(RESULTS_DIR, exist_ok=True)
    plot_filename = f'{RESULTS_DIR}/stacked_ensemble_7day_ml_walkforward_to_arimax.png'
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"   ✅ Visualization saved: {plot_filename}")

    # ====================
    # STEP 8: Save Results
    # ====================
    print("\n" + "-"*90)
    print("STEP 8: Saving Results")
    print("-"*90)

    # Save predictions to CSV
    results_df = pd.DataFrame({
        'Date': dates,
        'Actual': arimax_actual,
        'Baseline_Pred': baseline_pred,
        'ML_Pred': list(ml_pred_aligned) + [None]*(len(dates)-len(ml_pred_aligned)),
        'Stacked_Pred': arimax_pred,
        'Baseline_Error': baseline_residuals,
        'ML_Error': list(ml_residuals) + [None]*(len(dates)-len(ml_residuals)),
        'Stacked_Error': stacked_residuals
    })

    csv_filename = f'{RESULTS_DIR}/predictions_7day_stacked_ensemble.csv'
    results_df.to_csv(csv_filename, index=False)
    print(f"   ✅ Predictions saved: {csv_filename}")

    # Save comprehensive metrics summary (including statistical tests)
    metrics_summary = pd.DataFrame({
        'Model': ['Baseline_ARIMAX', 'ML', 'Stacked_ARIMAX+ML'],
        'R2': [baseline_results['price_r2'], ml_r2, arimax_r2],
        'Adj_R2': [baseline_results['adjusted_r2'], ml_adj_r2, arimax_adj_r2],
        'MAE': [baseline_results['price_mae'], ml_mae, arimax_mae],
        'Features': [0, ml_features, arimax_features],
        # Statistical tests
        'Directional_Accuracy': [baseline_stat_tests['directional_accuracy'],
                                ml_stat_tests['directional_accuracy'],
                                arimax_stat_tests['directional_accuracy']],
        'R2_Permutation_PValue': [baseline_stat_tests['permutation_pvalue'],
                                 ml_stat_tests['permutation_pvalue'],
                                 arimax_stat_tests['permutation_pvalue']],
        'MAE_CI_Lower': [baseline_stat_tests['mae_ci_lower'],
                        ml_stat_tests['mae_ci_lower'],
                        arimax_stat_tests['mae_ci_lower']],
        'MAE_CI_Upper': [baseline_stat_tests['mae_ci_upper'],
                        ml_stat_tests['mae_ci_upper'],
                        arimax_stat_tests['mae_ci_upper']],
        'Normality_PValue': [baseline_stat_tests['normality_pvalue'],
                            ml_stat_tests['normality_pvalue'],
                            arimax_stat_tests['normality_pvalue']],
        'Durbin_Watson': [baseline_stat_tests['durbin_watson'],
                         ml_stat_tests['durbin_watson'],
                         arimax_stat_tests['durbin_watson']],
        'ML_Pred_Selected': [False, False, ml_pred_selected]
    })

    metrics_filename = f'{RESULTS_DIR}/metrics_summary_7day_stacked_ensemble.csv'
    metrics_summary.to_csv(metrics_filename, index=False)
    print(f"   ✅ Metrics saved: {metrics_filename}")

    # Save feature list for stacked model
    features_df = pd.DataFrame({
        'Feature': selected_features,
        'Is_ML_Prediction': ['ML_WalkForward' in f for f in selected_features]
    })
    features_filename = f'{RESULTS_DIR}/stacked_features_7day.csv'
    features_df.to_csv(features_filename, index=False)
    print(f"   ✅ Feature list saved: {features_filename}")

    return {
        'baseline_results': baseline_results,
        'baseline_stat_tests': baseline_stat_tests,
        'ml_r2': ml_r2,
        'ml_mae': ml_mae,
        'ml_stat_tests': ml_stat_tests,
        'arimax_r2': arimax_r2,
        'arimax_mae': arimax_mae,
        'arimax_stat_tests': arimax_stat_tests,
        'ml_pred_selected': ml_pred_selected,
        'selected_features': selected_features,
        'predictions': results_df,
        'plot_file': plot_filename
    }


def main():
    """Main execution"""
    print(f"\n{'='*90}")
    print(f"🚀 ENSEMBLE V2: Stacked Approach - 7-DAY FORECAST (ML Walk-Forward → ARIMAX Feature)")
    print(f"{'='*90}")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"\nThis script tests if 7-day ML predictions are useful ARIMAX features:")
    print(f"1. Generate 7-day ML walk-forward predictions (train 200, predict 100, repeat)")
    print(f"2. Add ML predictions as feature to ARIMAX external features")
    print(f"3. Run ARIMAX greedy feature selection with 7-day forecast horizon (may select ML predictions)")
    print(f"4. Compare: Baseline ARIMAX vs ML vs Stacked ARIMAX+ML")
    print(f"\nKey Question: Will greedy selection choose 7-day ML predictions as a feature?")

    try:
        results = run_stacked_ensemble()

        if results is not None:
            print(f"\n✅ Stacked ensemble completed successfully!")
            print(f"\n📊 FINAL SUMMARY:")
            print(f"   Baseline ARIMAX: R²={results['baseline_results']['price_r2']:.4f}, MAE=${results['baseline_results']['price_mae']:,.0f}")
            print(f"   ML (Standalone): R²={results['ml_r2']:.4f}, MAE=${results['ml_mae']:,.0f}")
            print(f"   Stacked ARIMAX+ML: R²={results['arimax_r2']:.4f}, MAE=${results['arimax_mae']:,.0f}")

            if results['ml_pred_selected']:
                print(f"\n   ✅ ML predictions WERE selected by greedy algorithm!")
                print(f"   → ARIMAX found ML predictions to be a useful feature")
            else:
                print(f"\n   ❌ ML predictions were NOT selected by greedy algorithm")
                print(f"   → ARIMAX found other features more predictive")

            baseline_improvement = ((results['baseline_results']['price_mae'] - results['arimax_mae']) / results['baseline_results']['price_mae']) * 100
            ml_improvement = ((results['ml_mae'] - results['arimax_mae']) / results['ml_mae']) * 100
            print(f"\n   Improvements:")
            print(f"   vs Baseline: {baseline_improvement:+.2f}% MAE reduction")
            print(f"   vs ML:       {ml_improvement:+.2f}% MAE reduction")

    except Exception as e:
        print(f"\n❌ Stacked ensemble failed: {e}")
        import traceback
        traceback.print_exc()

    print(f"\n{'='*90}")
    print(f"✅ STACKED ENSEMBLE COMPLETED")
    print(f"{'='*90}")
    print(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"\n📊 Results saved in: results/")
    print(f"\nNext: Discuss train/test split with supervisor before finalizing")


if __name__ == "__main__":
    main()
