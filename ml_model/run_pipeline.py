#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Real Estate Price Prediction Pipeline - Main Execution Script

A comprehensive, production-ready script that automates the entire ML workflow
for real estate price prediction. This script integrates all modular components
and provides a clean CLI interface for end-to-end execution.

Usage:
    python run_pipeline.py --input new_data.csv --output predicted_prices.csv --model xgboost --train

Features:
    - Automated data loading and preprocessing
    - Feature engineering and model training
    - Prediction generation with SHAP analysis
    - Comprehensive logging and error handling
    - Production-ready output generation
"""

import argparse
import sys
import logging
import warnings
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import pandas as pd
import numpy as np
import joblib
from datetime import datetime

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Import local modules
from config import (
    MODEL_SAVE_PATH, 
    METADATA_SAVE_PATH, 
    LOGS_DIR, 
    OUTPUTS_DIR,
    RANDOM_STATE,
    TARGET_COLUMN
)
from utils import setup_logging
from data_loader import RealEstateDataLoader
from features import FeatureEngineer
from model import ModelRegistry, ModelTrainer
from train import TrainingPipeline
from evaluate import ModelEvaluator

# ============================================================================
# GLOBAL CONFIGURATION
# ============================================================================

# Create necessary directories
LOGS_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)

# ============================================================================
# MAIN PIPELINE CLASS
# ============================================================================

class RealEstatePipeline:
    """
    Main pipeline class that orchestrates the complete real estate price prediction workflow.
    
    This class integrates all modular components and provides a unified interface
    for data processing, model training, prediction, and evaluation.
    """
    
    def __init__(self, input_path: str, output_path: str, model_type: str = 'xgboost'):
        """
        Initialize the pipeline.
        
        Args:
            input_path: Path to input CSV file
            output_path: Path to output CSV file
            model_type: Type of model to use (default: xgboost)
        """
        self.input_path = Path(input_path)
        self.output_path = Path(output_path)
        self.model_type = model_type
        
        # Set up logging
        self.logger = setup_logging("real_estate_pipeline")
        self.logger.info("=" * 60)
        self.logger.info("Real Estate Price Prediction Pipeline Started")
        self.logger.info("=" * 60)
        self.logger.info(f"Input file: {self.input_path}")
        self.logger.info(f"Output file: {self.output_path}")
        self.logger.info(f"Model type: {self.model_type}")
        
        # Initialize components
        self.data_loader = RealEstateDataLoader(str(self.input_path))
        self.feature_engineer = FeatureEngineer()
        self.model_registry = ModelRegistry()
        self.model_trainer = ModelTrainer(self.model_registry)
        self.evaluator = ModelEvaluator()
        
        # Pipeline state
        self.processed_data = None
        self.trained_model = None
        self.model_metadata = None
        self.predictions = None
        self.shap_values = None
        
    def validate_inputs(self) -> bool:
        """
        Validate input parameters and file existence.
        
        Returns:
            True if validation passes, False otherwise
        """
        try:
            # Check input file exists
            if not self.input_path.exists():
                self.logger.error(f"Input file not found: {self.input_path}")
                return False
            
            # Check input file is CSV
            if self.input_path.suffix.lower() != '.csv':
                self.logger.error(f"Input file must be CSV: {self.input_path}")
                return False
            
            # Check model type is valid
            if self.model_type not in self.model_registry.models:
                self.logger.error(f"Invalid model type: {self.model_type}")
                self.logger.info(f"Available models: {list(self.model_registry.models.keys())}")
                return False
            
            # Create output directory if needed
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            
            self.logger.info("Input validation passed successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Input validation failed: {e}")
            return False
    
    def load_and_preprocess_data(self) -> pd.DataFrame:
        """
        Load and preprocess the input dataset.
        
        Returns:
            Preprocessed DataFrame
        """
        try:
            self.logger.info("Step 1: Loading and preprocessing data...")
            
            # Load data
            df = self.data_loader.load_data()
            self.logger.info(f"Data loaded successfully. Shape: {df.shape}")
            
            # Validate data quality
            is_valid, validation_report = self.data_loader.validate_data()
            if not is_valid:
                self.logger.warning(f"Data validation warnings: {validation_report}")
            
            # Handle missing values
            df = self.data_loader.handle_missing_values()
            self.logger.info("Missing values handled")
            
            # Remove duplicates
            df = self.data_loader.remove_duplicates()
            self.logger.info("Duplicates removed")
            
            # Store processed data
            self.processed_data = df
            self.logger.info(f"Data preprocessing completed. Final shape: {df.shape}")
            
            return df
            
        except Exception as e:
            self.logger.error(f"Data loading and preprocessing failed: {e}")
            raise
    
    def apply_feature_engineering(self) -> pd.DataFrame:
        """
        Apply feature engineering to the dataset.
        
        Returns:
            DataFrame with engineered features
        """
        try:
            self.logger.info("Step 2: Applying feature engineering...")
            
            if self.processed_data is None:
                raise ValueError("No processed data available. Run load_and_preprocess_data first.")
            
            # Apply feature engineering
            df_engineered = self.feature_engineer.engineer_features(self.processed_data)
            self.logger.info("Feature engineering completed")
            
            # Store engineered data
            self.processed_data = df_engineered
            
            return df_engineered
            
        except Exception as e:
            self.logger.error(f"Feature engineering failed: {e}")
            raise
    
    def check_model_exists(self) -> bool:
        """
        Check if a pre-trained model exists.
        
        Returns:
            True if model exists, False otherwise
        """
        return MODEL_SAVE_PATH.exists() and METADATA_SAVE_PATH.exists()
    
    def load_existing_model(self) -> bool:
        """
        Load existing pre-trained model.
        
        Returns:
            True if model loaded successfully, False otherwise
        """
        try:
            self.logger.info("Loading existing pre-trained model...")
            
            # Load model
            self.trained_model = joblib.load(MODEL_SAVE_PATH)
            self.logger.info("Model loaded successfully")
            
            # Load metadata
            self.model_metadata = joblib.load(METADATA_SAVE_PATH)
            self.logger.info("Model metadata loaded")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to load existing model: {e}")
            return False
    
    def train_new_model(self) -> bool:
        """
        Train a new model using the training pipeline.
        
        Returns:
            True if training successful, False otherwise
        """
        try:
            self.logger.info("Step 3: Training new model...")
            
            # Initialize training pipeline
            training_pipeline = TrainingPipeline(str(self.input_path))
            
            # Run complete training pipeline
            training_results = training_pipeline.run_complete_pipeline(
                model_names=[self.model_type],
                validation_split=True,
                save_results=True
            )
            
            # Load the trained model
            if not self.load_existing_model():
                raise RuntimeError("Failed to load trained model after training")
            
            self.logger.info("Model training completed successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Model training failed: {e}")
            return False
    
    def generate_predictions(self) -> np.ndarray:
        """
        Generate predictions using the trained model.
        
        Returns:
            Array of predictions
        """
        try:
            self.logger.info("Step 4: Generating predictions...")
            
            if self.trained_model is None:
                raise ValueError("No trained model available")
            
            if self.processed_data is None:
                raise ValueError("No processed data available")
            
            # Prepare features for prediction
            # Remove target column if it exists
            if TARGET_COLUMN in self.processed_data.columns:
                X_pred = self.processed_data.drop(columns=[TARGET_COLUMN])
            else:
                X_pred = self.processed_data
            
            # Generate predictions
            self.predictions = self.trained_model.predict(X_pred)
            self.logger.info(f"Predictions generated successfully. Shape: {self.predictions.shape}")
            
            return self.predictions
            
        except Exception as e:
            self.logger.error(f"Prediction generation failed: {e}")
            raise
    
    def perform_shap_analysis(self) -> bool:
        """
        Perform SHAP analysis on the predictions.
        
        Returns:
            True if SHAP analysis successful, False otherwise
        """
        try:
            self.logger.info("Step 5: Performing SHAP analysis...")
            
            if self.trained_model is None or self.processed_data is None:
                raise ValueError("Model or data not available for SHAP analysis")
            
            # Prepare features for SHAP
            if TARGET_COLUMN in self.processed_data.columns:
                X_shap = self.processed_data.drop(columns=[TARGET_COLUMN])
            else:
                X_shap = self.processed_data
            
            # Perform SHAP analysis
            shap_results = self.evaluator.perform_shap_analysis(
                model=self.trained_model,
                X=X_shap,
                sample_size=min(200, len(X_shap))  # Limit sample size for performance
            )
            
            # Store SHAP values
            self.shap_values = shap_results
            
            # Generate SHAP summary plot
            shap_plot_path = OUTPUTS_DIR / "shap_summary.png"
            self.evaluator.plot_shap_summary(
                shap_values=shap_results['shap_values'],
                X=X_shap,
                save_path=str(shap_plot_path)
            )
            
            self.logger.info(f"SHAP analysis completed. Plot saved to: {shap_plot_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"SHAP analysis failed: {e}")
            return False
    
    def export_results(self) -> bool:
        """
        Export results to the specified output file.
        
        Returns:
            True if export successful, False otherwise
        """
        try:
            self.logger.info("Step 6: Exporting results...")
            
            if self.predictions is None:
                raise ValueError("No predictions available for export")
            
            # Create output DataFrame
            output_df = self.processed_data.copy()
            
            # Add predictions
            output_df['predicted_price'] = self.predictions
            
            # Add prediction confidence (if available)
            if hasattr(self.trained_model, 'predict_proba'):
                try:
                    confidence = np.max(self.trained_model.predict_proba(self.processed_data), axis=1)
                    output_df['prediction_confidence'] = confidence
                except:
                    pass
            
            # Add SHAP values for top features (if available)
            if self.shap_values is not None:
                feature_names = self.shap_values.get('feature_names', [])
                if feature_names:
                    # Add top feature importance
                    for i, feature in enumerate(feature_names[:5]):  # Top 5 features
                        if feature in output_df.columns:
                            output_df[f'{feature}_importance'] = self.shap_values['shap_values'][:, i]
            
            # Save to CSV
            output_df.to_csv(self.output_path, index=False)
            self.logger.info(f"Results exported successfully to: {self.output_path}")
            
            # Save summary statistics
            summary_path = self.output_path.parent / f"{self.output_path.stem}_summary.txt"
            with open(summary_path, 'w') as f:
                f.write("Real Estate Price Prediction Results Summary\n")
                f.write("=" * 50 + "\n\n")
                f.write(f"Model: {self.model_type}\n")
                f.write(f"Input records: {len(self.processed_data)}\n")
                f.write(f"Predictions generated: {len(self.predictions)}\n")
                f.write(f"Mean predicted price: {np.mean(self.predictions):,.2f}\n")
                f.write(f"Min predicted price: {np.min(self.predictions):,.2f}\n")
                f.write(f"Max predicted price: {np.max(self.predictions):,.2f}\n")
                f.write(f"Execution time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            
            self.logger.info(f"Summary saved to: {summary_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Results export failed: {e}")
            return False
    
    def run_pipeline(self, force_train: bool = False) -> bool:
        """
        Run the complete pipeline.
        
        Args:
            force_train: Force training even if model exists
            
        Returns:
            True if pipeline successful, False otherwise
        """
        try:
            self.logger.info("Starting pipeline execution...")
            
            # Step 1: Validate inputs
            if not self.validate_inputs():
                return False
            
            # Step 2: Load and preprocess data
            self.load_and_preprocess_data()
            
            # Step 3: Apply feature engineering
            self.apply_feature_engineering()
            
            # Step 4: Handle model (load existing or train new)
            if force_train or not self.check_model_exists():
                if not self.train_new_model():
                    return False
            else:
                if not self.load_existing_model():
                    self.logger.warning("Failed to load existing model, training new one...")
                    if not self.train_new_model():
                        return False
            
            # Step 5: Generate predictions
            self.generate_predictions()
            
            # Step 6: Perform SHAP analysis
            self.perform_shap_analysis()
            
            # Step 7: Export results
            if not self.export_results():
                return False
            
            self.logger.info("=" * 60)
            self.logger.info("Pipeline completed successfully!")
            self.logger.info("=" * 60)
            
            return True
            
        except Exception as e:
            self.logger.error(f"Pipeline execution failed: {e}")
            return False

# ============================================================================
# COMMAND LINE INTERFACE
# ============================================================================

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Real Estate Price Prediction Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic usage with default model
    python run_pipeline.py --input data.csv --output predictions.csv
    
    # Use specific model and force training
    python run_pipeline.py --input data.csv --output predictions.csv --model random_forest --train
    
    # Use XGBoost model (default)
    python run_pipeline.py --input data.csv --output predictions.csv --model xgboost
        """
    )
    
    parser.add_argument(
        '--input', '-i',
        required=True,
        help='Path to input CSV file'
    )
    
    parser.add_argument(
        '--output', '-o',
        required=True,
        help='Path to output CSV file'
    )
    
    parser.add_argument(
        '--model', '-m',
        default='xgboost',
        choices=['xgboost', 'random_forest', 'linear_regression', 'ridge', 'lasso', 'gradient_boosting'],
        help='Model type to use (default: xgboost)'
    )
    
    parser.add_argument(
        '--train', '-t',
        action='store_true',
        help='Force training of new model even if pre-trained model exists'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose logging'
    )
    
    return parser.parse_args()

def main():
    """Main execution function."""
    try:
        # Parse arguments
        args = parse_arguments()
        
        # Set up logging level
        if args.verbose:
            logging.getLogger().setLevel(logging.DEBUG)
        
        # Initialize pipeline
        pipeline = RealEstatePipeline(
            input_path=args.input,
            output_path=args.output,
            model_type=args.model
        )
        
        # Run pipeline
        success = pipeline.run_pipeline(force_train=args.train)
        
        if success:
            print(f"\n✅ Pipeline completed successfully!")
            print(f"📊 Predictions saved to: {args.output}")
            print(f"📈 SHAP analysis plot saved to: {OUTPUTS_DIR}/shap_summary.png")
            print(f"📋 Summary saved to: {args.output.replace('.csv', '_summary.txt')}")
            sys.exit(0)
        else:
            print(f"\n❌ Pipeline failed. Check logs for details.")
            sys.exit(1)
            
    except KeyboardInterrupt:
        print("\n\n⚠️  Pipeline interrupted by user")
        sys.exit(130)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
