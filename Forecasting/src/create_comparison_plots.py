#!/usr/bin/env python3
"""
Create Comprehensive Comparison Plots for Thesis

This script generates publication-quality comparison plots showing:
1. All 1-day forecasts (ARIMA, LSTM Simple, LSTM Greedy, ARIMAX FE) vs Actual
2. All 3-day forecasts vs Actual
3. All 7-day forecasts vs Actual
4. Performance metric comparisons across models and horizons
5. Error distribution comparisons

All plots use consistent styling and are saved to figures/comparison.
"""

import pandas as pd
from pathlib import Path

# Paths are resolved relative to this file so the project runs from any location
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / 'data'
PRED_DIR = BASE_DIR / 'results' / 'predictions'
METRICS_DIR = BASE_DIR / 'results' / 'metrics'
FIG_DIR = BASE_DIR / 'figures' / 'comparison'
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set publication-quality plotting style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['legend.fontsize'] = 9

# Color scheme for models (consistent across all plots)
MODEL_COLORS = {
    'Actual': 'black',
    'ARIMA': '#1f77b4',      # Blue
    'LSTM_Simple': '#ff7f0e', # Orange
    'LSTM_Greedy': '#2ca02c', # Green
    'ARIMAX_FE': '#d62728'    # Red
}

def load_all_predictions(horizon):
    """Load all prediction files for a given horizon"""
    print(f"\n{'='*80}")
    print(f"Loading {horizon} predictions...")
    print(f"{'='*80}")

    predictions = {}

    # File paths
    files = {
        'ARIMA': f'{PRED_DIR}/predictions_arima_{horizon}.csv',
        'LSTM_Simple': f'{PRED_DIR}/predictions_lstm_simple_{horizon}.csv',
        'LSTM_Greedy': f'{PRED_DIR}/predictions_lstm_greedy_{horizon}.csv',
        'ARIMAX_FE': f'{PRED_DIR}/predictions_arimax_fe_{horizon}.csv'
    }

    # Load each file
    for model_name, file_path in files.items():
        try:
            df = pd.read_csv(file_path)
            df['Date'] = pd.to_datetime(df['Date'])
            predictions[model_name] = df
            print(f"✅ Loaded {model_name}: {len(df)} predictions")
        except FileNotFoundError:
            print(f"⚠️  {model_name} not found: {file_path}")
            predictions[model_name] = None

    return predictions

def create_horizon_comparison_plot(horizon, predictions):
    """Create comprehensive comparison plot for a single horizon"""
    print(f"\n📈 Creating {horizon} comparison plot...")

    # Filter out None values
    valid_predictions = {k: v for k, v in predictions.items() if v is not None}

    if len(valid_predictions) == 0:
        print(f"❌ No predictions available for {horizon}")
        return

    # Get actual prices (should be same across all models)
    actual_df = list(valid_predictions.values())[0]
    dates = actual_df['Date']
    actual_prices = actual_df['Actual_Price']

    # Calculate date range for zoomed plots (last 4 months ≈ 120 days)
    latest_date = dates.max()
    zoom_start_date = latest_date - pd.Timedelta(days=120)
    zoom_mask = dates >= zoom_start_date

    # Create zoomed data for plots 1-3
    dates_zoom = dates[zoom_mask]
    actual_prices_zoom = actual_prices[zoom_mask]

    # Create figure with 2 rows, 2 columns
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    fig.suptitle(f'{horizon.upper()} Forecast Comparison: All Models vs Actual Bitcoin Price',
                 fontsize=16, fontweight='bold')

    # Plot 1: All predictions vs actual (ZOOMED to last 4 months)
    ax1 = axes[0, 0]
    ax1.plot(dates_zoom, actual_prices_zoom, '-', color=MODEL_COLORS['Actual'],
             linewidth=2.5, label='Actual Price', zorder=10)

    for model_name, df in valid_predictions.items():
        df_zoom = df[df['Date'] >= zoom_start_date]
        ax1.plot(df_zoom['Date'], df_zoom['Predicted_Price'], '--',
                color=MODEL_COLORS[model_name], linewidth=1.5,
                label=model_name.replace('_', ' '), alpha=0.8)

    ax1.set_title('Price Predictions Comparison (Last 4 Months)', fontweight='bold')
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Price (USD)')
    ax1.legend(loc='best')
    ax1.grid(True, alpha=0.3)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))

    # Plot 2: Prediction errors over time (ZOOMED to last 4 months)
    ax2 = axes[0, 1]
    for model_name, df in valid_predictions.items():
        df_zoom = df[df['Date'] >= zoom_start_date]
        errors = df_zoom['Predicted_Price'] - df_zoom['Actual_Price']
        ax2.plot(df_zoom['Date'], errors, '-', color=MODEL_COLORS[model_name],
                linewidth=1.5, label=model_name.replace('_', ' '), alpha=0.7)

    ax2.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax2.set_title('Prediction Errors Over Time (Last 4 Months)', fontweight='bold')
    ax2.set_xlabel('Date')
    ax2.set_ylabel('Error (USD)')
    ax2.legend(loc='best')
    ax2.grid(True, alpha=0.3)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))

    # Plot 3: Absolute errors comparison (ZOOMED to last 4 months)
    ax3 = axes[1, 0]
    for model_name, df in valid_predictions.items():
        df_zoom = df[df['Date'] >= zoom_start_date]
        abs_errors = np.abs(df_zoom['Predicted_Price'] - df_zoom['Actual_Price'])
        ax3.plot(df_zoom['Date'], abs_errors, '-', color=MODEL_COLORS[model_name],
                linewidth=1.5, label=model_name.replace('_', ' '), alpha=0.7)

    ax3.set_title('Absolute Prediction Errors (Last 4 Months)', fontweight='bold')
    ax3.set_xlabel('Date')
    ax3.set_ylabel('Absolute Error (USD)')
    ax3.legend(loc='best')
    ax3.grid(True, alpha=0.3)
    ax3.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))

    # Plot 4: Error distribution (box plot)
    ax4 = axes[1, 1]
    error_data = []
    labels = []
    colors = []

    for model_name, df in valid_predictions.items():
        errors = df['Predicted_Price'] - df['Actual_Price']
        error_data.append(errors)
        labels.append(model_name.replace('_', ' '))
        colors.append(MODEL_COLORS[model_name])

    bp = ax4.boxplot(error_data, labels=labels, patch_artist=True,
                     showmeans=True, meanline=True)

    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    ax4.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax4.set_title('Error Distribution Comparison', fontweight='bold')
    ax4.set_ylabel('Prediction Error (USD)')
    ax4.grid(True, alpha=0.3, axis='y')
    ax4.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
    plt.setp(ax4.xaxis.get_majorticklabels(), rotation=15, ha='right')

    plt.tight_layout()
    save_path = f'{FIG_DIR}/comparison_all_models_{horizon}.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"   ✅ Saved: {save_path}")
    plt.close()

def create_performance_metrics_comparison():
    """Create bar chart comparing performance metrics across all models and horizons"""
    print(f"\n📊 Creating performance metrics comparison...")

    # Data from your results (updated to match thesis tables)
    metrics_data = {
        '1-day': {
            'ARIMA': {'MAE': 1612.10, 'R2': 0.971, 'Dir_Acc': 48.6},
            'LSTM_Simple': {'MAE': 1562.38, 'R2': 0.971, 'Dir_Acc': 47.0},
            'LSTM_Greedy': {'MAE': 1572.51, 'R2': 0.971, 'Dir_Acc': 47.0},
            'ARIMAX_FE': {'MAE': 582.60, 'R2': 0.9966, 'Dir_Acc': 91.2}
        },
        '3-day': {
            'ARIMA': {'MAE': 1661.73, 'R2': 0.970, 'Dir_Acc': 48.2},
            'LSTM_Simple': {'MAE': 2727.17, 'R2': 0.788, 'Dir_Acc': 54.9},
            'LSTM_Greedy': {'MAE': 2690.03, 'R2': 0.798, 'Dir_Acc': 52.7},
            'ARIMAX_FE': {'MAE': 1578.85, 'R2': 0.9806, 'Dir_Acc': 49.3}
        },
        '7-day': {
            'ARIMA': {'MAE': 1788.15, 'R2': 0.967, 'Dir_Acc': 48.1},
            'LSTM_Simple': {'MAE': 4158.04, 'R2': 0.572, 'Dir_Acc': 52.2},
            'LSTM_Greedy': {'MAE': 4514.34, 'R2': 0.508, 'Dir_Acc': 50.6},
            'ARIMAX_FE': {'MAE': 1597.64, 'R2': 0.9795, 'Dir_Acc': 46.8}
        }
    }

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle('Performance Metrics Comparison Across Models and Horizons',
                 fontsize=16, fontweight='bold')

    horizons = ['1-day', '3-day', '7-day']
    models = ['ARIMA', 'LSTM_Simple', 'LSTM_Greedy', 'ARIMAX_FE']

    # Plot 1: MAE comparison
    ax1 = axes[0]
    x = np.arange(len(horizons))
    width = 0.2

    for i, model in enumerate(models):
        mae_values = [metrics_data[h][model]['MAE'] for h in horizons]
        ax1.bar(x + i*width, mae_values, width, label=model.replace('_', ' '),
               color=MODEL_COLORS[model], alpha=0.8)

    ax1.set_title('Mean Absolute Error (MAE)', fontweight='bold')
    ax1.set_xlabel('Forecast Horizon')
    ax1.set_ylabel('MAE (USD)')
    ax1.set_xticks(x + width * 1.5)
    ax1.set_xticklabels(horizons)
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))

    # Plot 2: R² comparison
    ax2 = axes[1]
    for i, model in enumerate(models):
        r2_values = [metrics_data[h][model]['R2'] for h in horizons]
        ax2.bar(x + i*width, r2_values, width, label=model.replace('_', ' '),
               color=MODEL_COLORS[model], alpha=0.8)

    ax2.set_title('R² Score', fontweight='bold')
    ax2.set_xlabel('Forecast Horizon')
    ax2.set_ylabel('R²')
    ax2.set_xticks(x + width * 1.5)
    ax2.set_xticklabels(horizons)
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.set_ylim([0.45, 1.0])  # Show full range including LSTM values (~0.5)

    # Plot 3: Directional Accuracy comparison
    ax3 = axes[2]
    for i, model in enumerate(models):
        dir_acc_values = [metrics_data[h][model]['Dir_Acc'] for h in horizons]
        ax3.bar(x + i*width, dir_acc_values, width, label=model.replace('_', ' '),
               color=MODEL_COLORS[model], alpha=0.8)

    ax3.set_title('Directional Accuracy', fontweight='bold')
    ax3.set_xlabel('Forecast Horizon')
    ax3.set_ylabel('Accuracy (%)')
    ax3.set_xticks(x + width * 1.5)
    ax3.set_xticklabels(horizons)
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')
    ax3.axhline(y=50, color='red', linestyle='--', linewidth=1, alpha=0.5, label='Random Chance')

    plt.tight_layout()
    save_path = f'{FIG_DIR}/performance_metrics_comparison_all.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"   ✅ Saved: {save_path}")
    plt.close()

def create_improvement_heatmap():
    """Create heatmap showing % improvement of ARIMAX over other models"""
    print(f"\n🔥 Creating improvement heatmap...")

    # Calculate improvements (updated to match thesis tables)
    improvements = {
        '1-day': {
            'vs ARIMA': ((1612.10 - 582.60) / 1612.10) * 100,
            'vs LSTM Simple': ((1562.38 - 582.60) / 1562.38) * 100,
            'vs LSTM Greedy': ((1572.51 - 582.60) / 1572.51) * 100
        },
        '3-day': {
            'vs ARIMA': ((1661.73 - 1578.85) / 1661.73) * 100,
            'vs LSTM Simple': ((2727.17 - 1578.85) / 2727.17) * 100,
            'vs LSTM Greedy': ((2690.03 - 1578.85) / 2690.03) * 100
        },
        '7-day': {
            'vs ARIMA': ((1788.15 - 1597.64) / 1788.15) * 100,
            'vs LSTM Simple': ((4158.04 - 1597.64) / 4158.04) * 100,
            'vs LSTM Greedy': ((4514.34 - 1597.64) / 4514.34) * 100
        }
    }

    # Convert to DataFrame for heatmap
    df_improvements = pd.DataFrame(improvements).T

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(df_improvements, annot=True, fmt='.1f', cmap='RdYlGn',
                cbar_kws={'label': 'MAE Improvement (%)'}, ax=ax,
                vmin=0, vmax=100, linewidths=0.5)

    ax.set_title('ARIMAX Feature Engineering: % MAE Improvement Over Baseline Models',
                fontweight='bold', fontsize=14)
    ax.set_xlabel('Forecast Horizon', fontweight='bold')
    ax.set_ylabel('Comparison', fontweight='bold')

    plt.tight_layout()
    save_path = f'{FIG_DIR}/arimax_improvement_heatmap.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"   ✅ Saved: {save_path}")
    plt.close()

def calculate_rolling_mae(df, window=30):
    """
    Calculate rolling MAE over time

    Parameters:
    -----------
    df : DataFrame
        Must contain 'Date', 'Actual_Price', 'Predicted_Price'
    window : int
        Rolling window size in days (default: 30)

    Returns:
    --------
    DataFrame with Date and Rolling_MAE columns
    """
    df = df.copy()
    df = df.sort_values('Date').reset_index(drop=True)

    # Calculate absolute errors
    df['Absolute_Error'] = np.abs(df['Predicted_Price'] - df['Actual_Price'])

    # Calculate rolling MAE
    df['Rolling_MAE'] = df['Absolute_Error'].rolling(window=window, min_periods=1).mean()

    return df[['Date', 'Rolling_MAE', 'Absolute_Error']]

def create_mae_trajectory_plot():
    """
    Create MAE trajectory plot showing how prediction error evolves over test period

    This addresses the supervisor's hypothesis that MAE increases over time as the
    model gets further from the training data (model "staleness" effect).
    """
    print(f"\n{'='*80}")
    print(f"ANALYZING ARIMAX MODEL STALENESS (MAE TRAJECTORY OVER TIME)")
    print(f"{'='*80}")

    horizons = ['1day', '3day', '7day']
    rolling_window = 30  # 30-day rolling average for smoothing

    # Create figure with 2 subplots
    fig, axes = plt.subplots(2, 1, figsize=(16, 12))
    fig.suptitle('ARIMAX Model Staleness Analysis: MAE Trajectory Over Test Period',
                 fontsize=16, fontweight='bold')

    # Colors for each horizon
    horizon_colors = {
        '1day': '#d62728',  # Red (ARIMAX color from MODEL_COLORS)
        '3day': '#ff7f0e',  # Orange
        '7day': '#2ca02c'   # Green
    }

    results_summary = {}

    # Plot 1: Rolling MAE over time
    ax1 = axes[0]

    for horizon in horizons:
        try:
            # Load predictions
            file_path = f'{PRED_DIR}/predictions_arimax_fe_{horizon}.csv'
            df = pd.read_csv(file_path)
            df['Date'] = pd.to_datetime(df['Date'])

            # Calculate rolling MAE
            mae_df = calculate_rolling_mae(df, window=rolling_window)

            # Store statistics for reporting
            total_days = len(mae_df)
            first_30_days = mae_df.iloc[:30]
            last_30_days = mae_df.iloc[-30:]

            start_mae = first_30_days['Rolling_MAE'].mean()
            end_mae = last_30_days['Rolling_MAE'].mean()
            overall_mae = mae_df['Absolute_Error'].mean()
            mae_change_pct = ((end_mae - start_mae) / start_mae) * 100

            results_summary[horizon] = {
                'total_days': total_days,
                'start_mae': start_mae,
                'end_mae': end_mae,
                'overall_mae': overall_mae,
                'mae_change_pct': mae_change_pct,
                'start_date': mae_df['Date'].min(),
                'end_date': mae_df['Date'].max()
            }

            # Plot rolling MAE
            ax1.plot(mae_df['Date'], mae_df['Rolling_MAE'],
                    linewidth=2.5, label=f'{horizon.upper()} Horizon',
                    color=horizon_colors[horizon], alpha=0.9)

            print(f"\n{horizon.upper()} Horizon Statistics:")
            print(f"  Test Period: {mae_df['Date'].min().date()} to {mae_df['Date'].max().date()}")
            print(f"  Total Days: {total_days}")
            print(f"  Overall MAE: ${overall_mae:,.2f}")
            print(f"  First 30-day avg MAE: ${start_mae:,.2f}")
            print(f"  Last 30-day avg MAE: ${end_mae:,.2f}")
            print(f"  MAE Change: {mae_change_pct:+.2f}%")

        except FileNotFoundError:
            print(f"  File not found: {file_path}")
            continue

    ax1.set_title(f'Rolling {rolling_window}-Day MAE Trajectory Over Test Period',
                 fontweight='bold', fontsize=12)
    ax1.set_xlabel('Date', fontweight='bold')
    ax1.set_ylabel(f'{rolling_window}-Day Rolling MAE (USD)', fontweight='bold')
    ax1.legend(loc='best', fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))

    # Add annotation box with key finding
    if results_summary:
        annotation_text = "Model Staleness Analysis:\n"
        for horizon in horizons:
            if horizon in results_summary:
                change = results_summary[horizon]['mae_change_pct']
                annotation_text += f"{horizon.upper()}: {change:+.1f}% change\n"

        ax1.text(0.02, 0.98, annotation_text.strip(),
                transform=ax1.transAxes, fontsize=9,
                verticalalignment='top', bbox=dict(boxstyle='round',
                facecolor='wheat', alpha=0.5))

    # Plot 2: Daily absolute errors (scatter plot for pattern detection)
    ax2 = axes[1]

    for horizon in horizons:
        try:
            file_path = f'{PRED_DIR}/predictions_arimax_fe_{horizon}.csv'
            df = pd.read_csv(file_path)
            df['Date'] = pd.to_datetime(df['Date'])
            df['Absolute_Error'] = np.abs(df['Predicted_Price'] - df['Actual_Price'])

            # Plot scatter with small markers
            ax2.scatter(df['Date'], df['Absolute_Error'],
                       alpha=0.4, s=15, label=f'{horizon.upper()} Horizon',
                       color=horizon_colors[horizon])

            # Add trend line
            x_numeric = np.arange(len(df))
            z = np.polyfit(x_numeric, df['Absolute_Error'], 1)
            p = np.poly1d(z)
            ax2.plot(df['Date'], p(x_numeric), '--',
                    linewidth=2, color=horizon_colors[horizon], alpha=0.7)

        except FileNotFoundError:
            continue

    ax2.set_title('Daily Absolute Errors with Linear Trend',
                 fontweight='bold', fontsize=12)
    ax2.set_xlabel('Date', fontweight='bold')
    ax2.set_ylabel('Absolute Error (USD)', fontweight='bold')
    ax2.legend(loc='best', fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))

    plt.tight_layout()
    save_path = f'{FIG_DIR}/arimax_mae_trajectory_over_time.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n   Saved: {save_path}")
    plt.close()

    return results_summary

def main():
    """Main execution"""
    print("="*80)
    print("CREATING COMPREHENSIVE COMPARISON PLOTS FOR THESIS")
    print("="*80)

    horizons = ['1day', '3day', '7day']

    # Create comparison plots for each horizon
    for horizon in horizons:
        predictions = load_all_predictions(horizon)
        create_horizon_comparison_plot(horizon, predictions)

    # Create overall performance comparisons
    create_performance_metrics_comparison()
    create_improvement_heatmap()

    # Create MAE trajectory analysis (model staleness)
    mae_results = create_mae_trajectory_plot()

    print(f"\n{'='*80}")
    print(f"✅ ALL PLOTS CREATED SUCCESSFULLY!")
    print(f"{'='*80}")
    print(f"\nPlots saved to: {FIG_DIR}/")
    print(f"\nGenerated plots:")
    print(f"   1. comparison_all_models_1day.png")
    print(f"   2. comparison_all_models_3day.png")
    print(f"   3. comparison_all_models_7day.png")
    print(f"   4. performance_metrics_comparison_all.png")
    print(f"   5. arimax_improvement_heatmap.png")
    print(f"   6. arimax_mae_trajectory_over_time.png  [NEW - Model Staleness Analysis]")
    print(f"{'='*80}")

    # Print summary of MAE trajectory findings
    if mae_results:
        print(f"\n{'='*80}")
        print(f"MAE TRAJECTORY ANALYSIS SUMMARY")
        print(f"{'='*80}")
        for horizon, stats in mae_results.items():
            print(f"\n{horizon.upper()} Horizon:")
            print(f"  MAE Change: {stats['mae_change_pct']:+.2f}%")
            if stats['mae_change_pct'] > 10:
                print(f"  Interpretation: Significant deterioration (staleness effect present)")
            elif stats['mae_change_pct'] < -10:
                print(f"  Interpretation: Improvement over time (adaptive behavior)")
            else:
                print(f"  Interpretation: Stable performance (no staleness effect)")
        print(f"{'='*80}")

if __name__ == "__main__":
    main()
