# -*- coding: utf-8 -*-
"""
Model Evaluation Module for Real Estate Price Prediction ML Pipeline

Handles comprehensive model evaluation including:
- Performance metrics calculation
- SHAP analysis for model interpretability
- Visualization of results
- Model comparison and analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, List, Optional, Tuple
import logging
from pathlib import Path
import joblib

from config import (
    SHAP_SAMPLE_SIZE,
    SHAP_MAX_FEATURES,
    TARGET_COLUMN,
    GENERATE_PLOTS,
    EXPORT_FEATURE_IMPORTANCE
)
from utils import setup_logging, calculate_regression_metrics

# ============================================================================
# MODEL EVALUATOR CLASS
# ============================================================================

class ModelEvaluator:
    """
    Comprehensive model evaluator for real estate price prediction models.
    
    Provides detailed evaluation metrics, SHAP analysis, and visualization
    capabilities for understanding model performance and interpretability.
    """
    
    def __init__(self):
        """Initialize the model evaluator."""
        self.logger = setup_logging("model_evaluator")
        self.evaluation_results = {}
        self.shap_results = {}
        
        # Set up plotting style
        if GENERATE_PLOTS:
            plt.style.use('default')
            sns.set_palette("husl")
        
        self.logger.info("Model evaluator initialized")
    
    def evaluate_model(self, model: Any, X_test: pd.DataFrame, y_test: pd.Series,
                      model_name: str = "model") -> Dict[str, float]:
        """
        Evaluate a single model and calculate comprehensive metrics.
        
        Args:
            model: Trained model to evaluate
            X_test: Test features
            y_test: Test target
            model_name: Name of the model for identification
            
        Returns:
            Dictionary containing evaluation metrics
        """
        self.logger.info(f"Evaluating model: {model_name}")
        
        try:
            # Make predictions
            y_pred = model.predict(X_test)
            
            # Calculate metrics
            metrics = calculate_regression_metrics(y_test.values, y_pred)
            
            # Additional metrics
            metrics['predictions'] = y_pred
            metrics['actual'] = y_test.values
            metrics['residuals'] = y_test.values - y_pred
            
            # Store results
            self.evaluation_results[model_name] = metrics
            
            self.logger.info(f"{model_name} - RMSE: {metrics['RMSE']:.2f}, R²: {metrics['R²']:.4f}")
            
            return metrics
            
        except Exception as e:
            self.logger.error(f"Error evaluating {model_name}: {e}")
            raise
    
    def evaluate_multiple_models(self, models: Dict[str, Any], X_test: pd.DataFrame,
                               y_test: pd.Series) -> pd.DataFrame:
        """
        Evaluate multiple models and compare their performance.
        
        Args:
            models: Dictionary of {model_name: model} pairs
            X_test: Test features
            y_test: Test target
            
        Returns:
            DataFrame with comparison of all models
        """
        self.logger.info(f"Evaluating {len(models)} models")
        
        evaluation_results = []
        
        for model_name, model in models.items():
            try:
                metrics = self.evaluate_model(model, X_test, y_test, model_name)
                
                evaluation_results.append({
                    'Model': model_name,
                    'RMSE': metrics['RMSE'],
                    'MAE': metrics['MAE'],
                    'R²': metrics['R²'],
                    'MAPE': metrics['MAPE']
                })
                
            except Exception as e:
                self.logger.error(f"Failed to evaluate {model_name}: {e}")
                evaluation_results.append({
                    'Model': model_name,
                    'RMSE': np.nan,
                    'MAE': np.nan,
                    'R²': np.nan,
                    'MAPE': np.nan
                })
        
        # Create comparison DataFrame
        comparison_df = pd.DataFrame(evaluation_results)
        
        # Sort by R² score (descending)
        if not comparison_df.empty:
            comparison_df = comparison_df.sort_values('R²', ascending=False)
        
        return comparison_df
    
    def perform_shap_analysis(self, model: Any, X_sample: pd.DataFrame,
                            model_name: str = "model", max_features: Optional[int] = None) -> Dict[str, Any]:
        """
        Perform SHAP analysis for model interpretability.
        
        Args:
            model: Trained model to analyze
            X_sample: Sample data for SHAP analysis
            model_name: Name of the model
            max_features: Maximum number of features to analyze
            
        Returns:
            Dictionary containing SHAP analysis results
        """
        try:
            import shap
        except ImportError:
            self.logger.warning("SHAP not available. Install with: pip install shap")
            return {}
        
        self.logger.info(f"Performing SHAP analysis for {model_name}")
        
        try:
            # Limit sample size for performance
            sample_size = min(SHAP_SAMPLE_SIZE, X_sample.shape[0])
            if X_sample.shape[0] > sample_size:
                indices = np.random.choice(X_sample.index, size=sample_size, replace=False)
                X_sample = X_sample.loc[indices]
            
            # Initialize SHAP explainer
            if hasattr(model, 'feature_importances_'):
                # Tree-based models
                explainer = shap.TreeExplainer(model)
            else:
                # Other models
                explainer = shap.KernelExplainer(model.predict, X_sample.sample(min(100, len(X_sample))))
            
            # Calculate SHAP values
            shap_values = explainer(X_sample)
            
            # Calculate feature importance
            if hasattr(shap_values, 'values'):
                mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
            else:
                mean_abs_shap = np.abs(shap_values).mean(axis=0)
            
            feature_importance = pd.DataFrame({
                'Feature': X_sample.columns,
                'Mean_Abs_SHAP': mean_abs_shap
            }).sort_values('Mean_Abs_SHAP', ascending=False)
            
            # Limit features if specified
            if max_features:
                feature_importance = feature_importance.head(max_features)
            
            # Store results
            self.shap_results[model_name] = {
                'shap_values': shap_values,
                'feature_importance': feature_importance,
                'explainer': explainer,
                'X_sample': X_sample
            }
            
            self.logger.info(f"SHAP analysis completed for {model_name}")
            self.logger.info(f"Top features: {feature_importance.head(5)['Feature'].tolist()}")
            
            return self.shap_results[model_name]
            
        except Exception as e:
            self.logger.error(f"Error in SHAP analysis for {model_name}: {e}")
            return {}
    
    def create_performance_plots(self, model_name: str, save_path: Optional[str] = None) -> None:
        """
        Create comprehensive performance visualization plots.
        
        Args:
            model_name: Name of the model to plot
            save_path: Path to save plots (optional)
        """
        if not GENERATE_PLOTS:
            return
        
        if model_name not in self.evaluation_results:
            self.logger.warning(f"No evaluation results for {model_name}")
            return
        
        metrics = self.evaluation_results[model_name]
        
        try:
            # Create figure with subplots
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            fig.suptitle(f'Performance Analysis: {model_name}', fontsize=16)
            
            # 1. Actual vs Predicted
            axes[0, 0].scatter(metrics['actual'], metrics['predictions'], alpha=0.6)
            axes[0, 0].plot([metrics['actual'].min(), metrics['actual'].max()], 
                           [metrics['actual'].min(), metrics['actual'].max()], 'r--', lw=2)
            axes[0, 0].set_xlabel('Actual Values')
            axes[0, 0].set_ylabel('Predicted Values')
            axes[0, 0].set_title('Actual vs Predicted')
            axes[0, 0].grid(True, alpha=0.3)
            
            # 2. Residuals Plot
            axes[0, 1].scatter(metrics['predictions'], metrics['residuals'], alpha=0.6)
            axes[0, 1].axhline(y=0, color='r', linestyle='--')
            axes[0, 1].set_xlabel('Predicted Values')
            axes[0, 1].set_ylabel('Residuals')
            axes[0, 1].set_title('Residuals Plot')
            axes[0, 1].grid(True, alpha=0.3)
            
            # 3. Residuals Distribution
            axes[1, 0].hist(metrics['residuals'], bins=30, alpha=0.7, edgecolor='black')
            axes[1, 0].set_xlabel('Residuals')
            axes[1, 0].set_ylabel('Frequency')
            axes[1, 0].set_title('Residuals Distribution')
            axes[1, 0].grid(True, alpha=0.3)
            
            # 4. Metrics Summary
            metrics_text = f"""
            RMSE: {metrics['RMSE']:.2f}
            MAE: {metrics['MAE']:.2f}
            R²: {metrics['R²']:.4f}
            MAPE: {metrics['MAPE']:.2f}%
            """
            axes[1, 1].text(0.1, 0.5, metrics_text, transform=axes[1, 1].transAxes,
                           fontsize=12, verticalalignment='center',
                           bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))
            axes[1, 1].set_title('Performance Metrics')
            axes[1, 1].axis('off')
            
            plt.tight_layout()
            
            # Save plot if path provided
            if save_path:
                plot_path = Path(save_path).parent / f"{model_name}_performance_plots.png"
                plt.savefig(plot_path, dpi=300, bbox_inches='tight')
                self.logger.info(f"Performance plots saved to: {plot_path}")
            
            plt.show()
            
        except Exception as e:
            self.logger.error(f"Error creating performance plots for {model_name}: {e}")
    
    def create_shap_plots(self, model_name: str, save_path: Optional[str] = None) -> None:
        """
        Create SHAP visualization plots.
        
        Args:
            model_name: Name of the model to plot
            save_path: Path to save plots (optional)
        """
        if not GENERATE_PLOTS:
            return
        
        if model_name not in self.shap_results:
            self.logger.warning(f"No SHAP results for {model_name}")
            return
        
        try:
            import shap
            
            shap_data = self.shap_results[model_name]
            shap_values = shap_data['shap_values']
            X_sample = shap_data['X_sample']
            
            # Create SHAP summary plot
            plt.figure(figsize=(12, 8))
            if hasattr(shap_values, 'values'):
                shap.summary_plot(shap_values, X_sample, max_display=SHAP_MAX_FEATURES)
            else:
                shap.summary_plot(shap_values, X_sample, max_display=SHAP_MAX_FEATURES)
            
            plt.title(f'SHAP Summary Plot: {model_name}')
            plt.tight_layout()
            
            # Save plot if path provided
            if save_path:
                plot_path = Path(save_path).parent / f"{model_name}_shap_summary.png"
                plt.savefig(plot_path, dpi=300, bbox_inches='tight')
                self.logger.info(f"SHAP summary plot saved to: {plot_path}")
            
            plt.show()
            
            # Create feature importance plot
            feature_importance = shap_data['feature_importance']
            plt.figure(figsize=(10, 8))
            plt.barh(range(len(feature_importance)), feature_importance['Mean_Abs_SHAP'])
            plt.yticks(range(len(feature_importance)), feature_importance['Feature'])
            plt.xlabel('Mean |SHAP value|')
            plt.title(f'Feature Importance (SHAP): {model_name}')
            plt.gca().invert_yaxis()
            plt.tight_layout()
            
            # Save plot if path provided
            if save_path:
                plot_path = Path(save_path).parent / f"{model_name}_shap_importance.png"
                plt.savefig(plot_path, dpi=300, bbox_inches='tight')
                self.logger.info(f"SHAP importance plot saved to: {plot_path}")
            
            plt.show()
            
        except Exception as e:
            self.logger.error(f"Error creating SHAP plots for {model_name}: {e}")
    
    def create_model_comparison_plot(self, save_path: Optional[str] = None) -> None:
        """
        Create comparison plot for multiple models.
        
        Args:
            save_path: Path to save plot (optional)
        """
        if not GENERATE_PLOTS or not self.evaluation_results:
            return
        
        try:
            # Prepare data for plotting
            models = list(self.evaluation_results.keys())
            metrics = ['RMSE', 'MAE', 'R²', 'MAPE']
            
            # Create comparison DataFrame
            comparison_data = []
            for model_name in models:
                model_metrics = self.evaluation_results[model_name]
                comparison_data.append({
                    'Model': model_name,
                    'RMSE': model_metrics['RMSE'],
                    'MAE': model_metrics['MAE'],
                    'R²': model_metrics['R²'],
                    'MAPE': model_metrics['MAPE']
                })
            
            comparison_df = pd.DataFrame(comparison_data)
            
            # Create comparison plots
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            fig.suptitle('Model Performance Comparison', fontsize=16)
            
            # Plot each metric
            for i, metric in enumerate(metrics):
                row, col = i // 2, i % 2
                
                if metric == 'R²':
                    # Higher is better for R²
                    comparison_df_sorted = comparison_df.sort_values(metric, ascending=False)
                    color = 'green'
                else:
                    # Lower is better for RMSE, MAE, MAPE
                    comparison_df_sorted = comparison_df.sort_values(metric, ascending=True)
                    color = 'red'
                
                bars = axes[row, col].bar(range(len(comparison_df_sorted)), 
                                        comparison_df_sorted[metric], color=color, alpha=0.7)
                axes[row, col].set_xlabel('Models')
                axes[row, col].set_ylabel(metric)
                axes[row, col].set_title(f'{metric} Comparison')
                axes[row, col].set_xticks(range(len(comparison_df_sorted)))
                axes[row, col].set_xticklabels(comparison_df_sorted['Model'], rotation=45)
                axes[row, col].grid(True, alpha=0.3)
                
                # Add value labels on bars
                for bar, value in zip(bars, comparison_df_sorted[metric]):
                    height = bar.get_height()
                    axes[row, col].text(bar.get_x() + bar.get_width()/2., height,
                                      f'{value:.3f}', ha='center', va='bottom')
            
            plt.tight_layout()
            
            # Save plot if path provided
            if save_path:
                plot_path = Path(save_path).parent / "model_comparison_plots.png"
                plt.savefig(plot_path, dpi=300, bbox_inches='tight')
                self.logger.info(f"Model comparison plots saved to: {plot_path}")
            
            plt.show()
            
        except Exception as e:
            self.logger.error(f"Error creating model comparison plot: {e}")
    
    def export_feature_importance(self, model_name: str, output_path: str) -> bool:
        """
        Export feature importance results to CSV.
        
        Args:
            model_name: Name of the model
            output_path: Path to save the CSV file
            
        Returns:
            True if successful, False otherwise
        """
        if not EXPORT_FEATURE_IMPORTANCE:
            return True
        
        if model_name not in self.shap_results:
            self.logger.warning(f"No SHAP results for {model_name}")
            return False
        
        try:
            feature_importance = self.shap_results[model_name]['feature_importance']
            feature_importance.to_csv(output_path, index=False)
            self.logger.info(f"Feature importance exported to: {output_path}")
            return True
        except Exception as e:
            self.logger.error(f"Error exporting feature importance: {e}")
            return False
    
    def generate_evaluation_report(self, output_dir: str) -> bool:
        """
        Generate comprehensive evaluation report with all plots and data.
        
        Args:
            output_dir: Directory to save the evaluation report
            
        Returns:
            True if successful, False otherwise
        """
        try:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            self.logger.info(f"Generating evaluation report in: {output_dir}")
            
            # Generate plots for each model
            for model_name in self.evaluation_results.keys():
                # Performance plots
                self.create_performance_plots(model_name, str(output_path))
                
                # SHAP plots
                if model_name in self.shap_results:
                    self.create_shap_plots(model_name, str(output_path))
                    
                    # Export feature importance
                    if EXPORT_FEATURE_IMPORTANCE:
                        importance_path = output_path / f"{model_name}_feature_importance.csv"
                        self.export_feature_importance(model_name, str(importance_path))
            
            # Model comparison plot
            if len(self.evaluation_results) > 1:
                self.create_model_comparison_plot(str(output_path))
            
            # Export evaluation summary
            summary_data = []
            for model_name, metrics in self.evaluation_results.items():
                summary_data.append({
                    'Model': model_name,
                    'RMSE': metrics['RMSE'],
                    'MAE': metrics['MAE'],
                    'R²': metrics['R²'],
                    'MAPE': metrics['MAPE']
                })
            
            summary_df = pd.DataFrame(summary_data)
            summary_path = output_path / "evaluation_summary.csv"
            summary_df.to_csv(summary_path, index=False)
            
            self.logger.info(f"Evaluation report generated successfully in: {output_dir}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error generating evaluation report: {e}")
            return False
