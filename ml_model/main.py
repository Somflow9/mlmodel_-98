# -*- coding: utf-8 -*-
"""
Main Pipeline Script for Real Estate Price Prediction ML Pipeline

This script orchestrates the complete machine learning pipeline including:
- Data loading and preprocessing
- Feature engineering
- Model training
- Model evaluation
- Results export

Usage:
    python main.py [--data_path DATA_PATH] [--models MODELS] [--output_dir OUTPUT_DIR]
"""

import argparse
import sys
import logging
from pathlib import Path
from typing import List, Optional

from config import (
    MODEL_SAVE_PATH,
    METADATA_SAVE_PATH,
    OUTPUTS_DIR,
    LOGS_DIR
)
from utils import setup_logging
from training import TrainingPipeline
from evaluate import ModelEvaluator

# ============================================================================
# MAIN PIPELINE CLASS
# ============================================================================

class RealEstateMLPipeline:
    """
    Main pipeline class that orchestrates the complete ML workflow.
    
    Provides a high-level interface for running the entire pipeline
    from data loading to model export with comprehensive logging
    and error handling.
    """
    
    def __init__(self, data_path: Optional[str] = None, output_dir: Optional[str] = None):
        """
        Initialize the main pipeline.
        
        Args:
            data_path: Path to the data file
            output_dir: Directory to save outputs
        """
        # Set up logging
        self.logger = setup_logging("main_pipeline")
        
        # Initialize paths
        self.data_path = data_path
        self.output_dir = Path(output_dir) if output_dir else OUTPUTS_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.training_pipeline = TrainingPipeline(data_path)
        self.evaluator = ModelEvaluator()
        
        self.logger.info("Main pipeline initialized")
        self.logger.info(f"Data path: {self.data_path}")
        self.logger.info(f"Output directory: {self.output_dir}")
    
    def run_training_pipeline(self, model_names: Optional[List[str]] = None,
                            validation_split: bool = True) -> dict:
        """
        Run the complete training pipeline.
        
        Args:
            model_names: List of model names to train
            validation_split: Whether to create a validation set
            
        Returns:
            Dictionary containing training results
        """
        self.logger.info("Starting training pipeline...")
        
        try:
            # Run the complete training pipeline
            results = self.training_pipeline.run_complete_pipeline(
                model_names=model_names,
                validation_split=validation_split,
                save_results=True
            )
            
            self.logger.info("Training pipeline completed successfully")
            return results
            
        except Exception as e:
            self.logger.error(f"Training pipeline failed: {e}")
            raise
    
    def run_evaluation_pipeline(self, models: dict, X_test, y_test) -> dict:
        """
        Run the complete evaluation pipeline.
        
        Args:
            models: Dictionary of trained models
            X_test: Test features
            y_test: Test target
            
        Returns:
            Dictionary containing evaluation results
        """
        self.logger.info("Starting evaluation pipeline...")
        
        try:
            # Evaluate all models
            evaluation_results = self.evaluator.evaluate_multiple_models(
                models, X_test, y_test
            )
            
            # Perform SHAP analysis for each model
            for model_name, model_info in models.items():
                if 'error' in model_info:
                    continue
                
                model = model_info['model']
                
                # SHAP analysis
                self.evaluator.perform_shap_analysis(
                    model, X_test, model_name, max_features=10
                )
            
            # Generate evaluation report
            report_dir = self.output_dir / "evaluation_report"
            self.evaluator.generate_evaluation_report(str(report_dir))
            
            self.logger.info("Evaluation pipeline completed successfully")
            return {
                'evaluation_results': evaluation_results,
                'shap_results': self.evaluator.shap_results
            }
            
        except Exception as e:
            self.logger.error(f"Evaluation pipeline failed: {e}")
            raise
    
    def run_complete_pipeline(self, model_names: Optional[List[str]] = None,
                            validation_split: bool = True) -> dict:
        """
        Run the complete ML pipeline from start to finish.
        
        Args:
            model_names: List of model names to train
            validation_split: Whether to create a validation set
            
        Returns:
            Dictionary containing all pipeline results
        """
        self.logger.info("Starting complete ML pipeline...")
        
        try:
            # Step 1: Training pipeline
            training_results = self.run_training_pipeline(model_names, validation_split)
            
            # Step 2: Evaluation pipeline
            if self.training_pipeline.X_test is not None and self.training_pipeline.y_test is not None:
                # Extract models from training results
                models = {}
                for model_name, result in training_results['training_results'].items():
                    if 'error' not in result:
                        models[model_name] = result
                
                evaluation_results = self.run_evaluation_pipeline(
                    models,
                    self.training_pipeline.X_test,
                    self.training_pipeline.y_test
                )
            else:
                evaluation_results = {}
            
            # Compile final results
            pipeline_results = {
                'training': training_results,
                'evaluation': evaluation_results,
                'best_model': {
                    'name': training_results.get('best_model_name'),
                    'path': str(MODEL_SAVE_PATH),
                    'metadata_path': str(METADATA_SAVE_PATH)
                },
                'output_directory': str(self.output_dir)
            }
            
            self.logger.info("Complete ML pipeline finished successfully")
            self.logger.info(f"Best model: {pipeline_results['best_model']['name']}")
            self.logger.info(f"Results saved to: {self.output_dir}")
            
            return pipeline_results
            
        except Exception as e:
            self.logger.error(f"Complete pipeline failed: {e}")
            raise
    
    def print_summary(self, results: dict) -> None:
        """
        Print a summary of the pipeline results.
        
        Args:
            results: Pipeline results dictionary
        """
        print("\n" + "="*60)
        print("REAL ESTATE PRICE PREDICTION ML PIPELINE - RESULTS SUMMARY")
        print("="*60)
        
        # Training summary
        if 'training' in results:
            training = results['training']
            print(f"\n📊 TRAINING RESULTS:")
            print(f"   • Best Model: {training.get('best_model_name', 'N/A')}")
            print(f"   • Data Shapes:")
            if 'data_info' in training:
                data_info = training['data_info']
                print(f"     - Train: {data_info.get('train_shape', 'N/A')}")
                print(f"     - Validation: {data_info.get('val_shape', 'N/A')}")
                print(f"     - Test: {data_info.get('test_shape', 'N/A')}")
                print(f"     - Processed: {data_info.get('processed_shape', 'N/A')}")
        
        # Evaluation summary
        if 'evaluation' in results and 'evaluation_results' in results['evaluation']:
            eval_results = results['evaluation']['evaluation_results']
            if not eval_results.empty:
                print(f"\n📈 EVALUATION RESULTS:")
                print(f"   • Top performing models:")
                for _, row in eval_results.head(3).iterrows():
                    print(f"     - {row['Model']}: R² = {row['R²']:.4f}, RMSE = {row['RMSE']:.2f}")
        
        # Output information
        print(f"\n💾 OUTPUTS:")
        print(f"   • Best Model: {results.get('best_model', {}).get('path', 'N/A')}")
        print(f"   • Metadata: {results.get('best_model', {}).get('metadata_path', 'N/A')}")
        print(f"   • Output Directory: {results.get('output_directory', 'N/A')}")
        
        print("\n" + "="*60)

# ============================================================================
# COMMAND LINE INTERFACE
# ============================================================================

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Real Estate Price Prediction ML Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with default settings
  python main.py
  
  # Run with custom data path
  python main.py --data_path /path/to/data.csv
  
  # Run specific models only
  python main.py --models random_forest xgboost
  
  # Run with custom output directory
  python main.py --output_dir /path/to/outputs
        """
    )
    
    parser.add_argument(
        '--data_path',
        type=str,
        help='Path to the input data file (CSV format)'
    )
    
    parser.add_argument(
        '--models',
        nargs='+',
        help='List of models to train (default: all available models)'
    )
    
    parser.add_argument(
        '--output_dir',
        type=str,
        help='Directory to save outputs (default: ./outputs)'
    )
    
    parser.add_argument(
        '--no_validation',
        action='store_true',
        help='Skip validation set creation'
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )
    
    return parser.parse_args()

def main():
    """Main function to run the pipeline."""
    # Parse arguments
    args = parse_arguments()
    
    # Set up logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    try:
        # Initialize pipeline
        pipeline = RealEstateMLPipeline(
            data_path=args.data_path,
            output_dir=args.output_dir
        )
        
        # Run complete pipeline
        results = pipeline.run_complete_pipeline(
            model_names=args.models,
            validation_split=not args.no_validation
        )
        
        # Print summary
        pipeline.print_summary(results)
        
        print("\n✅ Pipeline completed successfully!")
        return 0
        
    except KeyboardInterrupt:
        print("\n❌ Pipeline interrupted by user")
        return 1
    except Exception as e:
        print(f"\n❌ Pipeline failed with error: {e}")
        logging.error(f"Pipeline failed: {e}", exc_info=True)
        return 1

if __name__ == "__main__":
    sys.exit(main())
