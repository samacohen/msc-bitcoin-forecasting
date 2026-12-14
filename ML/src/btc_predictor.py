"""
Bitcoin Price Predictor - Clean and Optimized
Leverages existing feature_pipeline.py for comprehensive feature engineering.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
from openpyxl.drawing.image import Image as ExcelImage
from openpyxl import load_workbook
import warnings
warnings.filterwarnings('ignore')

from config import COMBINED_DATA
from feature_pipeline import FeaturePipeline

class BTCPredictor:
    """Bitcoin price predictor using optimized feature engineering pipeline."""
    
    def __init__(self, csv_path=COMBINED_DATA, target_column="BTC"):
        self.csv_path = csv_path
        self.target_column = target_column
        self.pipeline = FeaturePipeline()
        self.model = None
        self.results = {}
        
    def load_and_split_data(self, train_ratio=0.8):
        """Load data and create temporal split."""
        print("📊 Loading and splitting data...")
        df = pd.read_csv(self.csv_path).dropna()
        
        if "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"])
            df.set_index("Date", inplace=True)
        
        df = df.sort_index()
        split_idx = int(len(df) * train_ratio)
        
        train_df = df.iloc[:split_idx].copy()
        test_df = df.iloc[split_idx:].copy()
        
        print(f"   Train: {len(train_df)} rows | Test: {len(test_df)} rows")
        return train_df, test_df
        
    def prepare_data(self, train_df, test_df, forecast_days=1):
        """Prepare features and target using feature pipeline."""
        print(f"🔧 Preparing features for {forecast_days}-day forecast...")
        
        # Fit pipeline on training data only
        X_train, y_train = self.pipeline.fit_transform(train_df, self.target_column, forecast_days)
        X_test, y_test = self.pipeline.transform(test_df, self.target_column, forecast_days)
        
        print(f"   Features: {X_train.shape[1]} | Train samples: {len(X_train)} | Test samples: {len(X_test)}")
        return X_train, y_train, X_test, y_test
        
    def train_model(self, X_train, y_train, model_type='lasso'):
        """Train specified model."""
        print(f"🎯 Training {model_type.upper()} model...")
        
        models = {
            'ridge': Ridge(alpha=1.0),
            'lasso': Lasso(alpha=0.1),
            'rf': RandomForestRegressor(n_estimators=100, random_state=42)
        }
        
        self.model = models[model_type]
        self.model.fit(X_train, y_train)
        print(f"   Model trained on {len(X_train)} samples")
        
    def evaluate(self, X_train, y_train, X_test, y_test):
        """Evaluate model performance."""
        print("📈 Evaluating model...")
        
        y_train_pred = self.model.predict(X_train)
        y_test_pred = self.model.predict(X_test)
        
        metrics = {
            'train_r2': r2_score(y_train, y_train_pred),
            'test_r2': r2_score(y_test, y_test_pred),
            'train_mae': mean_absolute_error(y_train, y_train_pred),
            'test_mae': mean_absolute_error(y_test, y_test_pred),
            'generalization_gap': r2_score(y_train, y_train_pred) - r2_score(y_test, y_test_pred),
            'y_train_pred': y_train_pred,
            'y_test_pred': y_test_pred
        }
        
        print(f"   Train R²: {metrics['train_r2']:.4f} | Test R²: {metrics['test_r2']:.4f}")
        print(f"   Test MAE: ${metrics['test_mae']:.2f} | Gap: {metrics['generalization_gap']:.4f}")
        
        self.results = metrics
        return metrics
        
    def create_plot(self, train_dates, test_dates, y_train, y_test, model_type, forecast_days):
        """Create prediction visualization."""
        print("📊 Creating visualization...")
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))
        
        # Full timeline
        ax1.plot(train_dates, y_train, label="Train Actual", alpha=0.7)
        ax1.plot(train_dates, self.results['y_train_pred'], label="Train Predicted", alpha=0.7)
        ax1.plot(test_dates, y_test, label="Test Actual", linewidth=2, color="green")
        ax1.plot(test_dates, self.results['y_test_pred'], label="Test Predicted", linewidth=2, color="red")
        ax1.axvline(train_dates[-1], color="black", linestyle="--", alpha=0.5, label="Train/Test Split")
        
        ax1.set_title(f"Bitcoin Price Prediction - {model_type.upper()} ({forecast_days}-day forecast)")
        ax1.set_ylabel("BTC Price ($)")
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Test period detail
        ax2.plot(test_dates, y_test, label="Actual", linewidth=2, color="green")
        ax2.plot(test_dates, self.results['y_test_pred'], label="Predicted", linewidth=2, color="red")
        ax2.set_title("Test Period Detail")
        ax2.set_xlabel("Date")
        ax2.set_ylabel("BTC Price ($)")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_file = f"btc_prediction_{model_type}_day{forecast_days}.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        return plot_file
        
    def save_results(self, test_dates, y_test, model_type, forecast_days, plot_file):
        """Save comprehensive results to Excel."""
        print("💾 Saving results...")
        
        output_file = f"btc_results_{model_type}_day{forecast_days}.xlsx"
        
        with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
            # Performance metrics
            metrics_df = pd.DataFrame([
                {'Metric': 'Train R²', 'Value': self.results['train_r2']},
                {'Metric': 'Test R²', 'Value': self.results['test_r2']},
                {'Metric': 'Test MAE', 'Value': self.results['test_mae']},
                {'Metric': 'Generalization Gap', 'Value': self.results['generalization_gap']},
                {'Metric': 'Features Used', 'Value': len(self.pipeline.selected_features)},
                {'Metric': 'Forecast Days', 'Value': forecast_days}
            ])
            metrics_df.to_excel(writer, sheet_name="Performance", index=False)
            
            # Feature importance
            if hasattr(self.pipeline, 'feature_importance_'):
                feature_df = pd.DataFrame([
                    {'Feature': feat, 'Importance': self.pipeline.feature_importance_[feat]} 
                    for feat in self.pipeline.selected_features
                ]).sort_values('Importance', ascending=False)
                feature_df.to_excel(writer, sheet_name="Features", index=False)
            
            # Predictions
            pred_df = pd.DataFrame({
                'Date': test_dates,
                'Actual': y_test.values,
                'Predicted': self.results['y_test_pred'],
                'Error': y_test.values - self.results['y_test_pred'],
                'Abs_Error': np.abs(y_test.values - self.results['y_test_pred'])
            })
            pred_df.to_excel(writer, sheet_name="Predictions", index=False)
            
        # Add plot to Excel
        try:
            wb = load_workbook(output_file)
            ws = wb["Performance"]
            img = ExcelImage(plot_file)
            img.anchor = "D2"
            ws.add_image(img)
            wb.save(output_file)
        except Exception as e:
            print(f"   Warning: Could not embed plot in Excel: {e}")
            
        print(f"   Results saved to {output_file}")
        return output_file
        
    def run_prediction(self, forecast_days=1, model_type='lasso', train_ratio=0.8):
        """Run complete prediction pipeline."""
        print(f"\n🚀 Running Bitcoin Prediction Pipeline")
        print(f"   Model: {model_type.upper()} | Forecast: {forecast_days} days")
        print("="*60)
        
        # Load and split data
        train_df, test_df = self.load_and_split_data(train_ratio)
        
        # Prepare features
        X_train, y_train, X_test, y_test = self.prepare_data(train_df, test_df, forecast_days)
        
        # Train model
        self.train_model(X_train, y_train, model_type)
        
        # Evaluate
        self.evaluate(X_train, y_train, X_test, y_test)
        
        # Create visualization
        train_dates = train_df.index[:len(X_train)]
        test_dates = test_df.index[:len(X_test)]
        plot_file = self.create_plot(train_dates, test_dates, y_train, y_test, model_type, forecast_days)
        
        # Save results
        output_file = self.save_results(test_dates, y_test, model_type, forecast_days, plot_file)
        
        print("="*60)
        print(f"✅ Pipeline complete! Results: {output_file}")
        
        return self.results, output_file


def main():
    """Run prediction analysis for multiple configurations."""
    print("🎯 Bitcoin Price Prediction Analysis")
    print("="*60)
    
    predictor = BTCPredictor()
    
    # Test configurations
    configs = [
        {'model': 'lasso', 'days': 1},
        {'model': 'lasso', 'days': 2},
        {'model': 'ridge', 'days': 1},
        {'model': 'ridge', 'days': 2}
    ]
    
    results_summary = []
    
    for config in configs:
        try:
            predictor_instance = BTCPredictor()
            results, output_file = predictor_instance.run_prediction(
                forecast_days=config['days'],
                model_type=config['model']
            )
            
            results_summary.append({
                'Model': config['model'].upper(),
                'Days': config['days'],
                'Test_R2': results['test_r2'],
                'Test_MAE': results['test_mae'],
                'Gap': results['generalization_gap'],
                'File': output_file
            })
            
        except Exception as e:
            print(f"❌ Error with {config['model']} {config['days']}-day: {e}")
    
    # Print summary
    print("\n📋 RESULTS SUMMARY")
    print("="*60)
    for result in results_summary:
        print(f"{result['Model']} {result['Days']}-day: R²={result['Test_R2']:.4f}, "
              f"MAE=${result['Test_MAE']:.0f}, Gap={result['Gap']:.4f}")
    
    print(f"\n✅ Analysis complete! Generated {len(results_summary)} result files.")


if __name__ == "__main__":
    main()