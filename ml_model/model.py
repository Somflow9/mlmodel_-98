# -*- coding: utf-8 -*-
"""
Model Definition Module for Real Estate Price Prediction ML Pipeline

Defines all regression models used in the pipeline including:
- Random Forest
- XGBoost
- Linear Regression
- Support Vector Regression
- Gradient Boosting
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple
import logging
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from config import (
    RANDOM_FOREST_PARAMS,
    XGBOOST_PARAMS,
    RANDOM_STATE
)
from utils import setup_logging

# ============================================================================
# MODEL DEFINITIONS
# ============================================================================

class ModelRegistry:
    """
    Registry of all available models for the real estate price prediction pipeline.
    
    Provides a centralized way to access and configure different regression models
    with their default hyperparameters.
    """
    
    def __init__(self):
        """Initialize the model registry."""
        self.logger = setup_logging("model_registry")
        self.models = {}
        self._register_models()
        self.logger.info("Model registry initialized")
    
    def _register_models(self):
        """Register all available models with their configurations."""
        # Random Forest
        self.models['random_forest'] = {
            'class': RandomForestRegressor,
            'params': RANDOM_FOREST_PARAMS,
            'description': 'Random Forest Regressor with ensemble learning'
        }
        
        # XGBoost
        self.models['xgboost'] = {
            'class': XGBRegressor,
            'params': XGBOOST_PARAMS,
            'description': 'XGBoost Regressor with gradient boosting'
        }
        
        # Linear Regression
        self.models['linear_regression'] = {
            'class': LinearRegression,
            'params': {
                'fit_intercept': True,
                'copy_X': True,
                'n_jobs': -1
            },
            'description': 'Linear Regression for baseline comparison'
        }
        
        # Ridge Regression
        self.models['ridge'] = {
            'class': Ridge,
            'params': {
                'alpha': 1.0,
                'fit_intercept': True,
                'copy_X': True,
                'max_iter': 1000,
                'random_state': RANDOM_STATE
            },
            'description': 'Ridge Regression with L2 regularization'
        }
        
        # Lasso Regression
        self.models['lasso'] = {
            'class': Lasso,
            'params': {
                'alpha': 1.0,
                'fit_intercept': True,
                'copy_X': True,
                'max_iter': 1000,
                'random_state': RANDOM_STATE
            },
            'description': 'Lasso Regression with L1 regularization'
        }
        
        # Gradient Boosting
        self.models['gradient_boosting'] = {
            'class': GradientBoostingRegressor,
            'params': {
                'n_estimators': 300,
                'learning_rate': 0.1,
                'max_depth': 5,
                'min_samples_split': 2,
                'min_samples_leaf': 1,
                'random_state': RANDOM_STATE
            },
            'description': 'Gradient Boosting Regressor'
        }
        
        # Support Vector Regression
        self.models['svr'] = {
            'class': SVR,
            'params': {
                'kernel': 'rbf',
                'C': 1.0,
                'epsilon': 0.1,
                'gamma': 'scale'
            },
            'description': 'Support Vector Regression with RBF kernel'
        }
        
        # K-Nearest Neighbors
        self.models['knn'] = {
            'class': KNeighborsRegressor,
            'params': {
                'n_neighbors': 5,
                'weights': 'uniform',
                'algorithm': 'auto',
                'n_jobs': -1
            },
            'description': 'K-Nearest Neighbors Regressor'
        }
        
        # Decision Tree
        self.models['decision_tree'] = {
            'class': DecisionTreeRegressor,
            'params': {
                'max_depth': 10,
                'min_samples_split': 2,
                'min_samples_leaf': 1,
                'random_state': RANDOM_STATE
            },
            'description': 'Decision Tree Regressor'
        }
        
        self.logger.info(f"Registered {len(self.models)} models")
    
    def get_model(self, model_name: str) -> Tuple[Any, Dict[str, Any]]:
        """
        Get a model class and its parameters by name.
        
        Args:
            model_name: Name of the model to retrieve
            
        Returns:
            Tuple of (model_class, parameters)
            
        Raises:
            ValueError: If model name is not found
        """
        if model_name not in self.models:
            available_models = list(self.models.keys())
            raise ValueError(f"Model '{model_name}' not found. Available models: {available_models}")
        
        model_info = self.models[model_name]
        return model_info['class'], model_info['params']
    
    def get_available_models(self) -> List[str]:
        """
        Get list of all available model names.
        
        Returns:
            List of model names
        """
        return list(self.models.keys())
    
    def get_model_description(self, model_name: str) -> str:
        """
        Get description of a specific model.
        
        Args:
            model_name: Name of the model
            
        Returns:
            Model description
        """
        if model_name not in self.models:
            return f"Model '{model_name}' not found"
        
        return self.models[model_name]['description']
    
    def update_model_params(self, model_name: str, new_params: Dict[str, Any]) -> bool:
        """
        Update parameters for a specific model.
        
        Args:
            model_name: Name of the model to update
            new_params: New parameters to set
            
        Returns:
            True if successful, False otherwise
        """
        if model_name not in self.models:
            self.logger.error(f"Cannot update parameters for unknown model: {model_name}")
            return False
        
        try:
            self.models[model_name]['params'].update(new_params)
            self.logger.info(f"Updated parameters for model: {model_name}")
            return True
        except Exception as e:
            self.logger.error(f"Error updating parameters for {model_name}: {e}")
            return False

# ============================================================================
# MODEL TRAINER CLASS
# ============================================================================

class ModelTrainer:
    """
    Model trainer class that handles training and basic evaluation of models.
    
    Provides methods to train multiple models, perform cross-validation,
    and get initial performance metrics.
    """
    
    def __init__(self, model_registry: ModelRegistry):
        """
        Initialize the model trainer.
        
        Args:
            model_registry: Instance of ModelRegistry containing available models
        """
        self.logger = setup_logging("model_trainer")
        self.model_registry = model_registry
        self.trained_models = {}
        self.training_results = {}
        
        self.logger.info("Model trainer initialized")
    
    def train_model(self, model_name: str, X_train: pd.DataFrame, y_train: pd.Series,
                   X_val: Optional[pd.DataFrame] = None, y_val: Optional[pd.Series] = None,
                   custom_params: Optional[Dict[str, Any]] = None) -> Any:
        """
        Train a single model with the specified parameters.
        
        Args:
            model_name: Name of the model to train
            X_train: Training features
            y_train: Training target
            X_val: Validation features (optional)
            y_val: Validation target (optional)
            custom_params: Custom parameters to override defaults
            
        Returns:
            Trained model instance
        """
        try:
            # Get model class and parameters
            model_class, default_params = self.model_registry.get_model(model_name)
            
            # Use custom parameters if provided
            if custom_params:
                params = {**default_params, **custom_params}
            else:
                params = default_params
            
            self.logger.info(f"Training {model_name} with parameters: {params}")
            
            # Initialize and train model
            model = model_class(**params)
            model.fit(X_train, y_train)
            
            # Store trained model
            self.trained_models[model_name] = model
            
            # Basic validation if validation data provided
            if X_val is not None and y_val is not None:
                train_score = model.score(X_train, y_train)
                val_score = model.score(X_val, y_val)
                
                self.training_results[model_name] = {
                    'train_score': train_score,
                    'val_score': val_score,
                    'params': params
                }
                
                self.logger.info(f"{model_name} - Train R²: {train_score:.4f}, Val R²: {val_score:.4f}")
            else:
                train_score = model.score(X_train, y_train)
                self.training_results[model_name] = {
                    'train_score': train_score,
                    'val_score': None,
                    'params': params
                }
                self.logger.info(f"{model_name} - Train R²: {train_score:.4f}")
            
            return model
            
        except Exception as e:
            self.logger.error(f"Error training {model_name}: {e}")
            raise
    
    def train_multiple_models(self, model_names: List[str], X_train: pd.DataFrame, 
                            y_train: pd.Series, X_val: Optional[pd.DataFrame] = None,
                            y_val: Optional[pd.Series] = None) -> Dict[str, Any]:
        """
        Train multiple models and return their results.
        
        Args:
            model_names: List of model names to train
            X_train: Training features
            y_train: Training target
            X_val: Validation features (optional)
            y_val: Validation target (optional)
            
        Returns:
            Dictionary containing training results for all models
        """
        self.logger.info(f"Training {len(model_names)} models: {model_names}")
        
        results = {}
        for model_name in model_names:
            try:
                model = self.train_model(model_name, X_train, y_train, X_val, y_val)
                results[model_name] = {
                    'model': model,
                    'results': self.training_results[model_name]
                }
            except Exception as e:
                self.logger.error(f"Failed to train {model_name}: {e}")
                results[model_name] = {'error': str(e)}
        
        return results
    
    def get_best_model(self, metric: str = 'val_score') -> Tuple[str, Any]:
        """
        Get the best performing model based on the specified metric.
        
        Args:
            metric: Metric to use for comparison ('train_score' or 'val_score')
            
        Returns:
            Tuple of (best_model_name, best_model)
        """
        if not self.training_results:
            raise ValueError("No models have been trained yet")
        
        # Filter models with validation scores if metric is val_score
        if metric == 'val_score':
            valid_models = {k: v for k, v in self.training_results.items() 
                          if v['val_score'] is not None}
            if not valid_models:
                self.logger.warning("No models have validation scores, using training scores")
                metric = 'train_score'
                valid_models = self.training_results
        else:
            valid_models = self.training_results
        
        # Find best model
        best_model_name = max(valid_models.keys(), 
                            key=lambda k: valid_models[k][metric])
        best_model = self.trained_models[best_model_name]
        
        self.logger.info(f"Best model by {metric}: {best_model_name}")
        return best_model_name, best_model
    
    def get_model_summary(self) -> pd.DataFrame:
        """
        Get a summary of all trained models and their performance.
        
        Returns:
            DataFrame with model performance summary
        """
        if not self.training_results:
            return pd.DataFrame()
        
        summary_data = []
        for model_name, results in self.training_results.items():
            summary_data.append({
                'Model': model_name,
                'Train_R2': results['train_score'],
                'Val_R2': results['val_score'],
                'Parameters': str(results['params'])
            })
        
        return pd.DataFrame(summary_data)
    
    def save_model(self, model_name: str, filepath: str) -> bool:
        """
        Save a trained model to disk.
        
        Args:
            model_name: Name of the model to save
            filepath: Path where to save the model
            
        Returns:
            True if successful, False otherwise
        """
        if model_name not in self.trained_models:
            self.logger.error(f"Model {model_name} not found in trained models")
            return False
        
        try:
            import joblib
            model = self.trained_models[model_name]
            joblib.dump(model, filepath)
            self.logger.info(f"Model {model_name} saved to: {filepath}")
            return True
        except Exception as e:
            self.logger.error(f"Error saving model {model_name}: {e}")
            return False
    
    def load_model(self, model_name: str, filepath: str) -> bool:
        """
        Load a trained model from disk.
        
        Args:
            model_name: Name to assign to the loaded model
            filepath: Path to the saved model
            
        Returns:
            True if successful, False otherwise
        """
        try:
            import joblib
            model = joblib.load(filepath)
            self.trained_models[model_name] = model
            self.logger.info(f"Model {model_name} loaded from: {filepath}")
            return True
        except Exception as e:
            self.logger.error(f"Error loading model {model_name}: {e}")
            return False
