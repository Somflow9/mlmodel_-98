# -*- coding: utf-8 -*-
"""
Training Module for Real Estate Price Prediction ML Pipeline

Handles the complete training pipeline including:
- Data splitting and preparation
- Model training and validation
- Hyperparameter tuning
- Model saving and export
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
import logging
from pathlib import Path
import joblib
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

from config import (
    TEST_SIZE,
    VALIDATION_SIZE,
    RANDOM_STATE,
    TARGET_COLUMN,
    MODEL_SAVE_PATH,
    METADATA_SAVE_PATH,
    CLEANED_DATA_PATH,
    SELECTED_DATA_PATH
)
from utils import setup_logging, safe_save_dataframe, calculate_regression_metrics
from data_loader import RealEstateDataLoader
from features import FeatureEngineer
from model import ModelRegistry, ModelTrainer

# ============================================================================
# TRAINING PIPELINE CLASS
# ============================================================================

class TrainingPipeline:
    """
    Complete training pipeline for real estate price prediction.
    
    Orchestrates the entire training process from data loading to model export,
    including data preprocessing, feature engineering, model training, and evaluation.
    """
    
    def __init__(self, data_path: Optional[str] = None):
        """
        Initialize the training pipeline.
        
        Args:
            data_path: Path to the data file. If None, uses default path.
        """
        self.logger = setup_logging("training_pipeline")
        self.data_path = data_path
        
        # Initialize components
        self.data_loader = RealEstateDataLoader(data_path)
        self.feature_engineer = FeatureEngineer()
        self.model_registry = ModelRegistry()
        self.model_trainer = ModelTrainer(self.model_registry)
        
        # Training state
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.X_val = None
        self.y_val = None
        self.processed_data = None
        self.training_results = {}
        self.best_model = None
        self.best_model_name = None
        
        self.logger.info("Training pipeline initialized")
    
    def load_and_preprocess_data(self) -> pd.DataFrame:
        """
        Load and preprocess the dataset.
        
        Returns:
            Preprocessed DataFrame
        """
        self.logger.info("Starting data loading and preprocessing...")
        
        try:
            # Load data
            df = self.data_loader.load_data()
            
            # Validate data
            is_valid, validation_report = self.data_loader.validate_data()
            if not is_valid:
                raise ValueError(f"Data validation failed: {validation_report}")
            
            # Handle missing values and remove duplicates
            df = self.data_loader.handle_missing_values()
            df = self.data_loader.remove_duplicates()
            
            # Feature engineering
            df_processed = self.feature_engineer.fit_transform(df)
            
            # Store processed data
            self.processed_data = df_processed
            
            self.logger.info("Data loading and preprocessing completed successfully")
            return df_processed
            
        except Exception as e:
            self.logger.error(f"Error in data loading and preprocessing: {e}")
            raise
    
    def prepare_training_data(self, validation_split: bool = True) -> None:
        """
        Prepare training, validation, and test datasets.
        
        Args:
            validation_split: Whether to create a validation set
        """
        if self.processed_data is None:
            raise ValueError("No processed data available. Run load_and_preprocess_data() first.")
        
        self.logger.info("Preparing training data...")
        
        # Separate features and target
        X = self.processed_data.drop(TARGET_COLUMN, axis=1)
        y = self.processed_data[TARGET_COLUMN]
        
        if validation_split:
            # Split into train+val and test
            X_temp, self.X_test, y_temp, self.y_test = train_test_split(
                X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
            )
            
            # Split train+val into train and val
            val_size_adjusted = VALIDATION_SIZE / (1 - TEST_SIZE)
            self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
                X_temp, y_temp, test_size=val_size_adjusted, random_state=RANDOM_STATE
            )
            
            self.logger.info(f"Data split - Train: {self.X_train.shape}, Val: {self.X_val.shape}, Test: {self.X_test.shape}")
        else:
            # Split into train and test only
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
            )
            self.X_val, self.y_val = None, None
            
            self.logger.info(f"Data split - Train: {self.X_train.shape}, Test: {self.X_test.shape}")
    
    def train_models(self, model_names: Optional[List[str]] = None, 
                    custom_params: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
        """
        Train multiple models and evaluate their performance.
        
        Args:
            model_names: List of model names to train. If None, trains all available models.
            custom_params: Dictionary of custom parameters for specific models
            
        Returns:
            Dictionary containing training results
        """
        if self.X_train is None or self.y_train is None:
            raise ValueError("Training data not prepared. Run prepare_training_data() first.")
        
        # Use all available models if none specified
        if model_names is None:
            model_names = self.model_registry.get_available_models()
        
        self.logger.info(f"Training {len(model_names)} models: {model_names}")
        
        # Train models
        training_results = self.model_trainer.train_multiple_models(
            model_names, self.X_train, self.y_train, self.X_val, self.y_val
        )
        
        # Store results
        self.training_results = training_results
        
        self.logger.info("Model training completed")
        return training_results
    
    def evaluate_models(self) -> pd.DataFrame:
        """
        Evaluate all trained models on the test set.
        
        Returns:
            DataFrame with evaluation metrics
        """
        if self.X_test is None or self.y_test is None:
            raise ValueError("Test data not available. Run prepare_training_data() first.")
        
        if not self.training_results:
            raise ValueError("No trained models available. Run train_models() first.")
        
        self.logger.info("Evaluating models on test set...")
        
        evaluation_results = []
        
        for model_name, result in self.training_results.items():
            if 'error' in result:
                continue
            
            model = result['model']
            
            # Make predictions
            y_pred = model.predict(self.X_test)
            
            # Calculate metrics
            metrics = calculate_regression_metrics(self.y_test.values, y_pred)
            
            # Store results
            evaluation_results.append({
                'Model': model_name,
                'RMSE': metrics['RMSE'],
                'MAE': metrics['MAE'],
                'R²': metrics['R²'],
                'MAPE': metrics['MAPE'],
                'Train_R²': result['results']['train_score'],
                'Val_R²': result['results']['val_score'] if result['results']['val_score'] else None
            })
            
            self.logger.info(f"{model_name} - Test RMSE: {metrics['RMSE']:.2f}, R²: {metrics['R²']:.4f}")
        
        # Create DataFrame
        evaluation_df = pd.DataFrame(evaluation_results)
        
        # Find best model by test R²
        if not evaluation_df.empty:
            best_idx = evaluation_df['R²'].idxmax()
            self.best_model_name = evaluation_df.loc[best_idx, 'Model']
            self.best_model = self.training_results[self.best_model_name]['model']
            
            self.logger.info(f"Best model by test R²: {self.best_model_name}")
        
        return evaluation_df
    
    def perform_cross_validation(self, model_name: str, cv_folds: int = 5) -> Dict[str, float]:
        """
        Perform cross-validation for a specific model.
        
        Args:
            model_name: Name of the model to evaluate
            cv_folds: Number of cross-validation folds
            
        Returns:
            Dictionary containing CV results
        """
        if model_name not in self.training_results:
            raise ValueError(f"Model {model_name} not found in training results")
        
        model = self.training_results[model_name]['model']
        
        self.logger.info(f"Performing {cv_folds}-fold cross-validation for {model_name}")
        
        # Perform cross-validation
        cv_scores = cross_val_score(model, self.X_train, self.y_train, cv=cv_folds, scoring='r2')
        
        cv_results = {
            'mean_r2': cv_scores.mean(),
            'std_r2': cv_scores.std(),
            'min_r2': cv_scores.min(),
            'max_r2': cv_scores.max(),
            'cv_folds': cv_folds
        }
        
        self.logger.info(f"{model_name} CV - Mean R²: {cv_results['mean_r2']:.4f} ± {cv_results['std_r2']:.4f}")
        
        return cv_results
    
    def hyperparameter_tuning(self, model_name: str, param_grid: Dict[str, List[Any]], 
                            cv_folds: int = 3) -> Dict[str, Any]:
        """
        Perform hyperparameter tuning using GridSearchCV.
        
        Args:
            model_name: Name of the model to tune
            param_grid: Parameter grid for tuning
            cv_folds: Number of cross-validation folds
            
        Returns:
            Dictionary containing tuning results
        """
        if model_name not in self.training_results:
            raise ValueError(f"Model {model_name} not found in training results")
        
        self.logger.info(f"Performing hyperparameter tuning for {model_name}")
        
        # Get model class and base parameters
        model_class, base_params = self.model_registry.get_model(model_name)
        
        # Initialize base model
        base_model = model_class(**base_params)
        
        # Perform grid search
        grid_search = GridSearchCV(
            base_model, param_grid, cv=cv_folds, scoring='r2', n_jobs=-1, verbose=1
        )
        
        grid_search.fit(self.X_train, self.y_train)
        
        # Get best parameters and score
        best_params = grid_search.best_params_
        best_score = grid_search.best_score_
        
        # Train model with best parameters
        best_model = model_class(**best_params)
        best_model.fit(self.X_train, self.y_train)
        
        # Update training results
        self.training_results[model_name]['model'] = best_model
        self.training_results[model_name]['best_params'] = best_params
        self.training_results[model_name]['cv_score'] = best_score
        
        self.logger.info(f"{model_name} tuning complete - Best CV R²: {best_score:.4f}")
        self.logger.info(f"Best parameters: {best_params}")
        
        return {
            'best_params': best_params,
            'best_score': best_score,
            'cv_results': grid_search.cv_results_
        }
    
    def save_training_results(self, output_dir: Optional[str] = None) -> bool:
        """
        Save all training results and models.
        
        Args:
            output_dir: Directory to save results. If None, uses default paths.
            
        Returns:
            True if successful, False otherwise
        """
        if not self.training_results:
            self.logger.warning("No training results to save")
            return False
        
        try:
            # Save best model
            if self.best_model is not None:
                model_path = output_dir or str(MODEL_SAVE_PATH)
                joblib.dump(self.best_model, model_path)
                self.logger.info(f"Best model saved to: {model_path}")
                
                # Save metadata
                metadata = {
                    'best_model_name': self.best_model_name,
                    'feature_names': self.feature_engineer.get_feature_names(),
                    'training_date': pd.Timestamp.now().isoformat(),
                    'data_shape': self.processed_data.shape if self.processed_data is not None else None,
                    'test_metrics': self.evaluate_models().to_dict('records') if self.X_test is not None else None
                }
                
                metadata_path = output_dir or str(METADATA_SAVE_PATH)
                joblib.dump(metadata, metadata_path)
                self.logger.info(f"Metadata saved to: {metadata_path}")
            
            # Save preprocessing components
            if self.feature_engineer.is_fitted:
                preprocess_path = output_dir or str(MODEL_SAVE_PATH)
                self.feature_engineer.save_preprocessing_components(preprocess_path)
            
            # Save processed data
            if self.processed_data is not None:
                cleaned_path = output_dir or str(CLEANED_DATA_PATH)
                safe_save_dataframe(self.processed_data, cleaned_path)
                
                # Save selected features data
                if self.feature_engineer.is_fitted:
                    selected_features = self.feature_engineer.get_feature_names() + [TARGET_COLUMN]
                    selected_data = self.processed_data[selected_features]
                    selected_path = output_dir or str(SELECTED_DATA_PATH)
                    safe_save_dataframe(selected_data, selected_path)
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error saving training results: {e}")
            return False
    
    def run_complete_pipeline(self, model_names: Optional[List[str]] = None,
                            validation_split: bool = True,
                            save_results: bool = True) -> Dict[str, Any]:
        """
        Run the complete training pipeline from start to finish.
        
        Args:
            model_names: List of model names to train
            validation_split: Whether to create a validation set
            save_results: Whether to save results to disk
            
        Returns:
            Dictionary containing all pipeline results
        """
        self.logger.info("Starting complete training pipeline...")
        
        try:
            # Step 1: Load and preprocess data
            self.load_and_preprocess_data()
            
            # Step 2: Prepare training data
            self.prepare_training_data(validation_split)
            
            # Step 3: Train models
            training_results = self.train_models(model_names)
            
            # Step 4: Evaluate models
            evaluation_results = self.evaluate_models()
            
            # Step 5: Save results if requested
            if save_results:
                self.save_training_results()
            
            # Compile results
            pipeline_results = {
                'training_results': training_results,
                'evaluation_results': evaluation_results,
                'best_model_name': self.best_model_name,
                'data_info': {
                    'train_shape': self.X_train.shape if self.X_train is not None else None,
                    'val_shape': self.X_val.shape if self.X_val is not None else None,
                    'test_shape': self.X_test.shape if self.X_test is not None else None,
                    'processed_shape': self.processed_data.shape if self.processed_data is not None else None
                }
            }
            
            self.logger.info("Training pipeline completed successfully")
            return pipeline_results
            
        except Exception as e:
            self.logger.error(f"Training pipeline failed: {e}")
            raise
    
    def get_model_summary(self) -> pd.DataFrame:
        """
        Get a comprehensive summary of all models and their performance.
        
        Returns:
            DataFrame with model performance summary
        """
        if not self.training_results:
            return pd.DataFrame()
        
        # Get training summary
        training_summary = self.model_trainer.get_model_summary()
        
        # Get evaluation summary if available
        if self.X_test is not None:
            evaluation_summary = self.evaluate_models()
            
            # Merge training and evaluation results
            if not training_summary.empty and not evaluation_summary.empty:
                summary = training_summary.merge(
                    evaluation_summary[['Model', 'RMSE', 'MAE', 'R²', 'MAPE']], 
                    on='Model', how='left'
                )
                return summary
        
        return training_summary
