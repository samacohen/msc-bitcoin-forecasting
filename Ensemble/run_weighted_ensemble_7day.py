#!/usr/bin/env python3
"""
Weighted Ensemble for Bitcoin Price Prediction - 7-DAY FORECAST
Combines ML (Greedy Lasso) and ARIMAX predictions using weighted averaging

This script:
1. Runs ML standalone predictor (7-day BTC price target)
2. Runs ARIMAX standalone predictor (7-day forecast)
3. Combines predictions using weighted average
4. Tests multiple weight combinations
5. Generates comprehensive comparison report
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
    greedy_forward_selection as arimax_greedy_selection,
    calculate_statistical_tests
)

def calculate_ensemble_metrics(y_true, y_pred, n_features):
    """
    Calculate comprehensive metrics for ensemble predictions
    INCLUDING statistical significance tests

    Args:
        y_true: Actual values
        y_pred: Predicted values
        n_features: Number of features used (for Adjusted R²)

    Returns:
        Dictionary of metrics including statistical tests
    """
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))

    # Adjusted R²
    n_observations = len(y_true)
    adj_r2 = calculate_adjusted_r2(r2, n_observations, n_features)

    # Percentage errors
    pct_errors = (y_true - y_pred) / y_true * 100
    mean_pct_error = np.mean(pct_errors)
    std_pct_error = np.std(pct_errors)

    # Statistical significance tests
    stat_tests = calculate_statistical_tests(y_true, y_pred, n_permutations=1000, n_bootstrap=1000)

    return {
        'r2': r2,
        'adj_r2': adj_r2,
        'mae': mae,
        'rmse': rmse,
        'mean_pct_error': mean_pct_error,
        'std_pct_error': std_pct_error,
        # Statistical tests
        'directional_accuracy': stat_tests['directional_accuracy'],
        'permutation_pvalue': stat_tests['permutation_pvalue'],
        'mae_ci_lower': stat_tests['mae_ci_lower'],
        'mae_ci_upper': stat_tests['mae_ci_upper'],
        'normality_pvalue': stat_tests['normality_pvalue'],
        'durbin_watson': stat_tests['durbin_watson']
    }


def run_weighted_ensemble(ml_weight=0.7, arimax_weight=0.3):
    """
    Run weighted ensemble combining ML and ARIMAX predictions

    Args:
        ml_weight: Weight for ML predictions (default 0.7)
        arimax_weight: Weight for ARIMAX predictions (default 0.3)

    Returns:
        Dictionary containing all results
    """
    print("\n" + "="*90)
    print("🚀 WEIGHTED ENSEMBLE: ML (Greedy Lasso) + ARIMAX")
    print("="*90)
    print(f"📊 Configuration:")
    print(f"   ML Weight: {ml_weight:.1%}")
    print(f"   ARIMAX Weight: {arimax_weight:.1%}")
    print(f"   Data Source: unified_data.xlsx (financial + news features)")
    print("="*90)

    # ====================
    # STEP 1: Run ML Model
    # ====================
    print("\n" + "-"*90)
    print("STEP 1: Running ML (Greedy Lasso) Predictor")
    print("-"*90)

    ml_analyzer = GreedyLassoAnalyzer(data_path=str(DATA_PATH))
    train_df, test_df = ml_analyzer.load_and_prepare_data()

    # Run ML for 7-day BTC price forecast
    ml_results = ml_analyzer.run_single_model_analysis(
        train_df, test_df,
        model_type='lasso',
        forecast_days=7,
        target_column='BTC'
    )

    ml_test_dates = ml_analyzer.predictions['BTC_lasso_7d']['test_dates']
    ml_test_actual = ml_analyzer.predictions['BTC_lasso_7d']['y_test_actual']
    ml_test_pred = ml_analyzer.predictions['BTC_lasso_7d']['y_test_pred']

    print(f"\n✅ ML Model Complete:")
    print(f"   Test R²: {ml_results['test_r2']:.4f} (Adj. R²: {ml_results['test_adj_r2']:.4f})")
    print(f"   Test MAE: ${ml_results['test_mae']:.2f}")
    print(f"   Features: {ml_results['n_features']}")

    # ====================
    # STEP 2: Run ARIMAX Model
    # ====================
    print("\n" + "-"*90)
    print("STEP 2: Running ARIMAX Predictor with Feature Engineering")
    print("-"*90)

    btc_log_returns, btc_prices, external_features = load_arimax_data()
    baseline_results, selection_history = arimax_greedy_selection(
        btc_log_returns, btc_prices, external_features, max_features=15, forecast_horizon=7
    )

    if selection_history:
        arimax_best = selection_history[-1]
        arimax_test_actual = arimax_best['results']['actual_prices']
        arimax_test_pred = arimax_best['results']['predicted_prices']
        arimax_r2 = arimax_best['results']['price_r2']
        arimax_adj_r2 = arimax_best['adjusted_r2']
        arimax_mae = arimax_best['mae']
        arimax_features = len(arimax_best['selected_features'])

        print(f"\n✅ ARIMAX Model Complete:")
        print(f"   Test R²: {arimax_r2:.4f} (Adj. R²: {arimax_adj_r2:.4f})")
        print(f"   Test MAE: ${arimax_mae:.2f}")
        print(f"   Features: {arimax_features}")
    else:
        print("\n⚠️  ARIMAX model failed - using baseline")
        arimax_test_actual = baseline_results['actual_prices']
        arimax_test_pred = baseline_results['predicted_prices']
        arimax_r2 = baseline_results['price_r2']
        arimax_adj_r2 = baseline_results['adjusted_r2']
        arimax_mae = baseline_results['price_mae']
        arimax_features = 0

    # ====================
    # STEP 3: Align and Combine Predictions
    # ====================
    print("\n" + "-"*90)
    print("STEP 3: Aligning and Combining Predictions")
    print("-"*90)

    # Convert to numpy arrays
    ml_actual = ml_test_actual.values if hasattr(ml_test_actual, 'values') else np.array(ml_test_actual)
    ml_pred = ml_test_pred if isinstance(ml_test_pred, np.ndarray) else np.array(ml_test_pred)
    arimax_actual = np.array(arimax_test_actual)
    arimax_pred = np.array(arimax_test_pred)

    # Find common length (use minimum to ensure alignment)
    min_len = min(len(ml_actual), len(arimax_actual))

    # Truncate to common length
    ml_actual = ml_actual[-min_len:]
    ml_pred = ml_pred[-min_len:]
    arimax_actual = arimax_actual[-min_len:]
    arimax_pred = arimax_pred[-min_len:]

    print(f"   Aligned predictions: {min_len} test samples")

    # Verify actuals match (should be same BTC prices)
    actual_diff = np.abs(ml_actual - arimax_actual)
    max_diff = np.max(actual_diff)
    print(f"   Actual values alignment: max diff = ${max_diff:.2f}")

    # Use ML actual as ground truth (more precise)
    y_true = ml_actual

    # Create weighted ensemble
    y_pred_ensemble = (ml_weight * ml_pred) + (arimax_weight * arimax_pred)

    print(f"   ✅ Ensemble predictions created")

    # ====================
    # STEP 4: Calculate Ensemble Metrics
    # ====================
    print("\n" + "-"*90)
    print("STEP 4: Calculating Ensemble Metrics")
    print("-"*90)

    # Total features = ML features + ARIMAX features
    total_features = ml_results['n_features'] + arimax_features

    ensemble_metrics = calculate_ensemble_metrics(y_true, y_pred_ensemble, total_features)
    ml_metrics = calculate_ensemble_metrics(y_true, ml_pred, ml_results['n_features'])
    arimax_metrics = calculate_ensemble_metrics(y_true, arimax_pred, arimax_features)

    print(f"\n📊 PERFORMANCE METRICS COMPARISON:")
    print("-" * 90)
    print(f"{'Model':<25} {'R²':>10} {'Adj. R²':>10} {'MAE':>12} {'Features':>10}")
    print("-" * 90)
    print(f"{'ML (Greedy Lasso)':<25} {ml_metrics['r2']:>10.4f} {ml_metrics['adj_r2']:>10.4f} "
          f"${ml_metrics['mae']:>11,.0f} {ml_results['n_features']:>10}")
    print(f"{'ARIMAX + FE':<25} {arimax_metrics['r2']:>10.4f} {arimax_metrics['adj_r2']:>10.4f} "
          f"${arimax_metrics['mae']:>11,.0f} {arimax_features:>10}")
    print(f"{'Weighted Ensemble':<25} {ensemble_metrics['r2']:>10.4f} {ensemble_metrics['adj_r2']:>10.4f} "
          f"${ensemble_metrics['mae']:>11,.0f} {total_features:>10}")
    print("-" * 90)

    print(f"\n📊 STATISTICAL SIGNIFICANCE TESTS:")
    print("-" * 110)
    print(f"{'Model':<25} {'Dir.Acc':>10} {'R² p-val':>10} {'MAE 95% CI':>25} {'Norm p':>10} {'DW Stat':>10}")
    print("-" * 110)
    print(f"{'ML (Greedy Lasso)':<25} "
          f"{ml_metrics['directional_accuracy']*100:>9.1f}% "
          f"{ml_metrics['permutation_pvalue']:>10.4f} "
          f"[${ml_metrics['mae_ci_lower']:>7,.0f}, ${ml_metrics['mae_ci_upper']:>7,.0f}] "
          f"{ml_metrics['normality_pvalue']:>10.4f} "
          f"{ml_metrics['durbin_watson']:>10.3f}")
    print(f"{'ARIMAX + FE':<25} "
          f"{arimax_metrics['directional_accuracy']*100:>9.1f}% "
          f"{arimax_metrics['permutation_pvalue']:>10.4f} "
          f"[${arimax_metrics['mae_ci_lower']:>7,.0f}, ${arimax_metrics['mae_ci_upper']:>7,.0f}] "
          f"{arimax_metrics['normality_pvalue']:>10.4f} "
          f"{arimax_metrics['durbin_watson']:>10.3f}")
    print(f"{'Weighted Ensemble':<25} "
          f"{ensemble_metrics['directional_accuracy']*100:>9.1f}% "
          f"{ensemble_metrics['permutation_pvalue']:>10.4f} "
          f"[${ensemble_metrics['mae_ci_lower']:>7,.0f}, ${ensemble_metrics['mae_ci_upper']:>7,.0f}] "
          f"{ensemble_metrics['normality_pvalue']:>10.4f} "
          f"{ensemble_metrics['durbin_watson']:>10.3f}")
    print("-" * 110)
    print("Notes:")
    print("  Dir.Acc = Directional Accuracy (% correct up/down predictions)")
    print("  R² p-val = Permutation test p-value (significance of R²)")
    print("  MAE 95% CI = Bootstrap confidence interval for MAE")
    print("  Norm p = Shapiro-Wilk test for residual normality")
    print("  DW Stat = Durbin-Watson statistic (2 = no autocorrelation)")

    # Calculate improvement
    ml_improvement = ((ml_metrics['mae'] - ensemble_metrics['mae']) / ml_metrics['mae']) * 100
    arimax_improvement = ((arimax_metrics['mae'] - ensemble_metrics['mae']) / arimax_metrics['mae']) * 100

    print(f"\n📈 ENSEMBLE IMPROVEMENTS:")
    print(f"   vs ML:      {ml_improvement:+.2f}% MAE reduction")
    print(f"   vs ARIMAX:  {arimax_improvement:+.2f}% MAE reduction")

    # ====================
    # STEP 5: Create Visualization
    # ====================
    print("\n" + "-"*90)
    print("STEP 5: Creating Visualization")
    print("-"*90)

    # Create date range for plotting (use last min_len days)
    dates = ml_test_dates[-min_len:]

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f'Weighted Ensemble Results - 7-Day Forecast (ML: {ml_weight:.0%}, ARIMAX: {arimax_weight:.0%})',
                 fontsize=16, fontweight='bold')

    # Plot 1: Predictions comparison
    axes[0, 0].plot(dates, y_true, 'o-', label='Actual', color='black', linewidth=2, markersize=3)
    axes[0, 0].plot(dates, ml_pred, '--', label='ML', color='blue', alpha=0.7, linewidth=1.5)
    axes[0, 0].plot(dates, arimax_pred, '--', label='ARIMAX', color='green', alpha=0.7, linewidth=1.5)
    axes[0, 0].plot(dates, y_pred_ensemble, '-', label='Ensemble', color='red', linewidth=2)
    axes[0, 0].set_title('Actual vs Predicted Prices')
    axes[0, 0].set_xlabel('Date')
    axes[0, 0].set_ylabel('BTC Price ($)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].tick_params(axis='x', rotation=45)

    # Plot 2: Residuals comparison
    ml_residuals = y_true - ml_pred
    arimax_residuals = y_true - arimax_pred
    ensemble_residuals = y_true - y_pred_ensemble

    axes[0, 1].plot(dates, ml_residuals, 'o-', label='ML', color='blue', alpha=0.6, markersize=2)
    axes[0, 1].plot(dates, arimax_residuals, 's-', label='ARIMAX', color='green', alpha=0.6, markersize=2)
    axes[0, 1].plot(dates, ensemble_residuals, '^-', label='Ensemble', color='red', alpha=0.8, markersize=3)
    axes[0, 1].axhline(y=0, color='black', linestyle='--', linewidth=1)
    axes[0, 1].set_title('Prediction Residuals Over Time')
    axes[0, 1].set_xlabel('Date')
    axes[0, 1].set_ylabel('Residual ($)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].tick_params(axis='x', rotation=45)

    # Plot 3: Metrics comparison (bar chart)
    models = ['ML', 'ARIMAX', 'Ensemble']
    r2_values = [ml_metrics['r2'], arimax_metrics['r2'], ensemble_metrics['r2']]
    mae_values = [ml_metrics['mae'], arimax_metrics['mae'], ensemble_metrics['mae']]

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

    # Plot 4: Statistical tests comparison (bar chart)
    models_stat = ['ML', 'ARIMAX', 'Ensemble']
    dir_acc = [ml_metrics['directional_accuracy']*100,
               arimax_metrics['directional_accuracy']*100,
               ensemble_metrics['directional_accuracy']*100]

    axes[1, 1].bar(models_stat, dir_acc, color=['blue', 'green', 'red'], alpha=0.7)
    axes[1, 1].set_title('Statistical Significance: Directional Accuracy')
    axes[1, 1].set_ylabel('Directional Accuracy (%)')
    axes[1, 1].axhline(y=50, color='black', linestyle='--', linewidth=1, alpha=0.5, label='Random (50%)')
    axes[1, 1].set_ylim([0, 100])
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    for i, (model, acc) in enumerate(zip(models_stat, dir_acc)):
        axes[1, 1].text(i, acc + 2, f'{acc:.1f}%', ha='center', va='bottom', fontweight='bold')
        # Add p-value annotation
        pval = [ml_metrics['permutation_pvalue'], arimax_metrics['permutation_pvalue'],
                ensemble_metrics['permutation_pvalue']][i]
        significance = '***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else 'ns'
        axes[1, 1].text(i, acc - 5, f'p={pval:.3f}\n{significance}',
                       ha='center', va='top', fontsize=8)

    plt.tight_layout()

    # Save plot
    os.makedirs(RESULTS_DIR, exist_ok=True)
    plot_filename = f'{RESULTS_DIR}/weighted_ensemble_7day_ml{int(ml_weight*100)}_arimax{int(arimax_weight*100)}.png'
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"   ✅ Visualization saved: {plot_filename}")

    # ====================
    # STEP 6: Save Results
    # ====================
    print("\n" + "-"*90)
    print("STEP 6: Saving Results")
    print("-"*90)

    # Save predictions to CSV
    results_df = pd.DataFrame({
        'Date': dates,
        'Actual': y_true,
        'ML_Pred': ml_pred,
        'ARIMAX_Pred': arimax_pred,
        'Ensemble_Pred': y_pred_ensemble,
        'ML_Error': ml_residuals,
        'ARIMAX_Error': arimax_residuals,
        'Ensemble_Error': ensemble_residuals
    })

    csv_filename = f'{RESULTS_DIR}/predictions_7day_ml{int(ml_weight*100)}_arimax{int(arimax_weight*100)}.csv'
    results_df.to_csv(csv_filename, index=False)
    print(f"   ✅ Predictions saved: {csv_filename}")

    # Save comprehensive metrics summary (including statistical tests)
    metrics_summary = pd.DataFrame({
        'Model': ['ML', 'ARIMAX', 'Ensemble'],
        'R2': [ml_metrics['r2'], arimax_metrics['r2'], ensemble_metrics['r2']],
        'Adj_R2': [ml_metrics['adj_r2'], arimax_metrics['adj_r2'], ensemble_metrics['adj_r2']],
        'MAE': [ml_metrics['mae'], arimax_metrics['mae'], ensemble_metrics['mae']],
        'RMSE': [ml_metrics['rmse'], arimax_metrics['rmse'], ensemble_metrics['rmse']],
        'Mean_Pct_Error': [ml_metrics['mean_pct_error'], arimax_metrics['mean_pct_error'],
                          ensemble_metrics['mean_pct_error']],
        'Features': [ml_results['n_features'], arimax_features, total_features],
        # Statistical tests
        'Directional_Accuracy': [ml_metrics['directional_accuracy'],
                                arimax_metrics['directional_accuracy'],
                                ensemble_metrics['directional_accuracy']],
        'R2_Permutation_PValue': [ml_metrics['permutation_pvalue'],
                                 arimax_metrics['permutation_pvalue'],
                                 ensemble_metrics['permutation_pvalue']],
        'MAE_CI_Lower': [ml_metrics['mae_ci_lower'], arimax_metrics['mae_ci_lower'],
                        ensemble_metrics['mae_ci_lower']],
        'MAE_CI_Upper': [ml_metrics['mae_ci_upper'], arimax_metrics['mae_ci_upper'],
                        ensemble_metrics['mae_ci_upper']],
        'Normality_PValue': [ml_metrics['normality_pvalue'], arimax_metrics['normality_pvalue'],
                            ensemble_metrics['normality_pvalue']],
        'Durbin_Watson': [ml_metrics['durbin_watson'], arimax_metrics['durbin_watson'],
                         ensemble_metrics['durbin_watson']]
    })

    metrics_filename = f'{RESULTS_DIR}/metrics_summary_7day_ml{int(ml_weight*100)}_arimax{int(arimax_weight*100)}.csv'
    metrics_summary.to_csv(metrics_filename, index=False)
    print(f"   ✅ Metrics saved: {metrics_filename}")

    return {
        'ml_metrics': ml_metrics,
        'arimax_metrics': arimax_metrics,
        'ensemble_metrics': ensemble_metrics,
        'ml_results': ml_results,
        'arimax_features': arimax_features,
        'predictions': results_df,
        'plot_file': plot_filename
    }


def test_multiple_weights(ml_results, arimax_best, arimax_features, train_df_info):
    """
    Test multiple weight combinations to find optimal ensemble
    Uses cached model results to avoid re-running expensive computations
    """
    print("\n" + "="*90)
    print("🔬 TESTING MULTIPLE WEIGHT COMBINATIONS (ML: 5%-95%, ARIMAX: 95%-5%)")
    print("="*90)

    # Test weights from 5/95 to 95/5 in 5% increments
    weight_combinations = [
        (0.05, 0.95),
        (0.10, 0.90),
        (0.15, 0.85),
        (0.20, 0.80),
        (0.25, 0.75),
        (0.30, 0.70),
        (0.35, 0.65),
        (0.40, 0.60),
        (0.45, 0.55),
        (0.50, 0.50),
        (0.55, 0.45),
        (0.60, 0.40),
        (0.65, 0.35),
        (0.70, 0.30),
        (0.75, 0.25),
        (0.80, 0.20),
        (0.85, 0.15),
        (0.90, 0.10),
        (0.95, 0.05),
    ]

    all_results = []

    # Extract predictions from cached results
    ml_test_actual = train_df_info['ml_test_actual']
    ml_test_pred = train_df_info['ml_test_pred']
    arimax_test_actual = arimax_best['results']['actual_prices']
    arimax_test_pred = arimax_best['results']['predicted_prices']

    # Convert and align
    ml_actual = ml_test_actual.values if hasattr(ml_test_actual, 'values') else np.array(ml_test_actual)
    ml_pred = ml_test_pred if isinstance(ml_test_pred, np.ndarray) else np.array(ml_test_pred)
    arimax_actual = np.array(arimax_test_actual)
    arimax_pred = np.array(arimax_test_pred)

    min_len = min(len(ml_actual), len(arimax_actual))
    ml_actual = ml_actual[-min_len:]
    ml_pred = ml_pred[-min_len:]
    arimax_actual = arimax_actual[-min_len:]
    arimax_pred = arimax_pred[-min_len:]
    y_true = ml_actual

    total_features = ml_results['n_features'] + arimax_features

    for ml_w, arimax_w in weight_combinations:
        # Create weighted ensemble
        y_pred_ensemble = (ml_w * ml_pred) + (arimax_w * arimax_pred)

        # Calculate metrics (without printing)
        ensemble_metrics = calculate_ensemble_metrics(y_true, y_pred_ensemble, total_features)

        all_results.append({
            'ml_weight': ml_w,
            'arimax_weight': arimax_w,
            'ensemble_r2': ensemble_metrics['r2'],
            'ensemble_adj_r2': ensemble_metrics['adj_r2'],
            'ensemble_mae': ensemble_metrics['mae'],
            'directional_accuracy': ensemble_metrics['directional_accuracy'],
            'permutation_pvalue': ensemble_metrics['permutation_pvalue']
        })

    # Find best combination
    if all_results:
        results_df = pd.DataFrame(all_results)

        # Best by MAE (most important for trading)
        best_mae = results_df.loc[results_df['ensemble_mae'].idxmin()]

        # Best by R²
        best_r2 = results_df.loc[results_df['ensemble_r2'].idxmax()]

        # Best by Directional Accuracy
        best_dir = results_df.loc[results_df['directional_accuracy'].idxmax()]

        print("\n" + "="*90)
        print("🏆 OPTIMAL WEIGHT COMBINATIONS")
        print("="*90)

        print(f"\n🥇 BEST BY MAE (Trading Performance):")
        print(f"   Weights: ML={best_mae['ml_weight']:.0%}, ARIMAX={best_mae['arimax_weight']:.0%}")
        print(f"   MAE: ${best_mae['ensemble_mae']:,.0f}")
        print(f"   R²: {best_mae['ensemble_r2']:.4f} (Adj. R²: {best_mae['ensemble_adj_r2']:.4f})")
        print(f"   Directional Accuracy: {best_mae['directional_accuracy']*100:.1f}%")
        print(f"   Permutation p-value: {best_mae['permutation_pvalue']:.4f}")

        print(f"\n🥈 BEST BY R² (Statistical Fit):")
        print(f"   Weights: ML={best_r2['ml_weight']:.0%}, ARIMAX={best_r2['arimax_weight']:.0%}")
        print(f"   R²: {best_r2['ensemble_r2']:.4f} (Adj. R²: {best_r2['ensemble_adj_r2']:.4f})")
        print(f"   MAE: ${best_r2['ensemble_mae']:,.0f}")
        print(f"   Directional Accuracy: {best_r2['directional_accuracy']*100:.1f}%")

        print(f"\n🥉 BEST BY DIRECTIONAL ACCURACY (Direction Prediction):")
        print(f"   Weights: ML={best_dir['ml_weight']:.0%}, ARIMAX={best_dir['arimax_weight']:.0%}")
        print(f"   Directional Accuracy: {best_dir['directional_accuracy']*100:.1f}%")
        print(f"   MAE: ${best_dir['ensemble_mae']:,.0f}")
        print(f"   R²: {best_dir['ensemble_r2']:.4f}")

        # Save detailed comparison
        results_df.to_csv(f'{RESULTS_DIR}/weight_optimization_results_7day.csv', index=False)
        print(f"\n✅ Full optimization results saved: results/weight_optimization_results_7day.csv")

        return best_mae, results_df

    return None, None


def main():
    """Main execution - Now with weight optimization"""
    print(f"\n{'='*90}")
    print(f"🚀 ENSEMBLE V2: Weighted Combination with Optimization")
    print(f"{'='*90}")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"\nThis script combines standalone ML and ARIMAX models using weighted averaging.")
    print(f"Both models read from unified_data.xlsx (financial + news features).")
    print(f"\nRunning ML and ARIMAX once, then testing 19 weight combinations (5%-95%)...")

    try:
        # ====================
        # STEP 1: Run ML Model
        # ====================
        print("\n" + "-"*90)
        print("STEP 1: Running ML (Greedy Lasso) Predictor")
        print("-"*90)

        ml_analyzer = GreedyLassoAnalyzer(data_path=str(DATA_PATH))
        train_df, test_df = ml_analyzer.load_and_prepare_data()

        # Run ML for 7-day BTC price forecast
        ml_results = ml_analyzer.run_single_model_analysis(
            train_df, test_df,
            model_type='lasso',
            forecast_days=7,
            target_column='BTC'
        )

        ml_test_dates = ml_analyzer.predictions['BTC_lasso_7d']['test_dates']
        ml_test_actual = ml_analyzer.predictions['BTC_lasso_7d']['y_test_actual']
        ml_test_pred = ml_analyzer.predictions['BTC_lasso_7d']['y_test_pred']

        print(f"\n✅ ML Model Complete:")
        print(f"   Test R²: {ml_results['test_r2']:.4f} (Adj. R²: {ml_results['test_adj_r2']:.4f})")
        print(f"   Test MAE: ${ml_results['test_mae']:.2f}")
        print(f"   Features: {ml_results['n_features']}")

        # ====================
        # STEP 2: Run ARIMAX Model
        # ====================
        print("\n" + "-"*90)
        print("STEP 2: Running ARIMAX Predictor with Feature Engineering (max 15 features)")
        print("-"*90)

        btc_log_returns, btc_prices, external_features = load_arimax_data()
        baseline_results, selection_history = arimax_greedy_selection(
            btc_log_returns, btc_prices, external_features, max_features=15, forecast_horizon=7
        )

        if selection_history:
            arimax_best = selection_history[-1]
            arimax_features = len(arimax_best['selected_features'])
            print(f"\n✅ ARIMAX Model Complete:")
            print(f"   Test R²: {arimax_best['results']['price_r2']:.4f} (Adj. R²: {arimax_best['adjusted_r2']:.4f})")
            print(f"   Test MAE: ${arimax_best['mae']:.2f}")
            print(f"   Features: {arimax_features}")
        else:
            print("\n⚠️  ARIMAX model failed - cannot optimize weights")
            return

        # ====================
        # STEP 3: Test All Weight Combinations
        # ====================
        train_df_info = {
            'ml_test_actual': ml_test_actual,
            'ml_test_pred': ml_test_pred
        }

        best_config, all_configs = test_multiple_weights(ml_results, arimax_best, arimax_features, train_df_info)

        if best_config is not None:
            # ====================
            # STEP 4: Run Best Configuration and Save Full Results
            # ====================
            print("\n" + "="*90)
            print("📊 RUNNING BEST CONFIGURATION WITH FULL ANALYSIS")
            print("="*90)

            best_results = run_weighted_ensemble(
                ml_weight=best_config['ml_weight'],
                arimax_weight=best_config['arimax_weight']
            )

            print(f"\n✅ Ensemble optimization completed successfully!")

    except Exception as e:
        print(f"\n❌ Ensemble failed: {e}")
        import traceback
        traceback.print_exc()

    print(f"\n{'='*90}")
    print(f"✅ ENSEMBLE V2 COMPLETED")
    print(f"{'='*90}")
    print(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"\n📊 Results saved in: results/")


if __name__ == "__main__":
    main()
