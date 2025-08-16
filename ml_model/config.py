# -*- coding: utf-8 -*-
"""
Configuration file for Real Estate Price Prediction ML Pipeline

Centralizes all configuration parameters, paths, and hyperparameters
used throughout the machine learning pipeline.
"""

import os
from pathlib import Path

# ============================================================================
# PROJECT PATHS
# ============================================================================

# Base project directory
BASE_DIR = Path(__file__).parent.parent

# Data directories
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"
OUTPUTS_DIR = BASE_DIR / "outputs"

# Create directories if they don't exist
for directory in [DATA_DIR, MODELS_DIR, LOGS_DIR, OUTPUTS_DIR]:
    directory.mkdir(exist_ok=True)

# File paths
DEFAULT_DATA_PATH = DATA_DIR / "real_estate_data.csv"
MODEL_SAVE_PATH = MODELS_DIR / "best_real_estate_model.pkl"
METADATA_SAVE_PATH = MODELS_DIR / "best_real_estate_model_metadata.pkl"
CLEANED_DATA_PATH = OUTPUTS_DIR / "real_estate_cleaned.csv"
SELECTED_DATA_PATH = OUTPUTS_DIR / "real_estate_selected.csv"

# ============================================================================
# ML PIPELINE CONFIGURATION
# ============================================================================

# Random state for reproducibility
RANDOM_STATE = 42

# Data split configuration
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.1

# Feature selection parameters
CORRELATION_THRESHOLD = 0.05
K_FEATURES = 15

# Target column name
TARGET_COLUMN = 'total_price'

# ============================================================================
# MODEL HYPERPARAMETERS
# ============================================================================

# Random Forest parameters
RANDOM_FOREST_PARAMS = {
    'n_estimators': 200,
    'max_depth': None,
    'random_state': RANDOM_STATE,
    'n_jobs': -1,
    'min_samples_split': 2,
    'min_samples_leaf': 1
}

# XGBoost parameters
XGBOOST_PARAMS = {
    'n_estimators': 500,
    'learning_rate': 0.05,
    'max_depth': 6,
    'random_state': RANDOM_STATE,
    'n_jobs': -1,
    'subsample': 0.8,
    'colsample_bytree': 0.8
}

# ============================================================================
# FEATURE ENGINEERING CONFIGURATION
# ============================================================================

# Categorical columns for one-hot encoding
CATEGORICAL_COLUMNS = ['property_type', 'furnishing', 'city']

# Numerical columns to exclude from normalization
EXCLUDE_FROM_NORMALIZATION = ['id', 'total_price']

# Builder credibility score range
BUILDER_CREDIBILITY_MIN = 50
BUILDER_CREDIBILITY_MAX = 100

# ============================================================================
# SHAP CONFIGURATION
# ============================================================================

# SHAP analysis parameters
SHAP_SAMPLE_SIZE = 200
SHAP_MAX_FEATURES = 10

# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================

# Log file path
LOG_FILE = LOGS_DIR / "ml_pipeline.log"

# Log level
LOG_LEVEL = "INFO"

# Log format
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

# ============================================================================
# VALIDATION CONFIGURATION
# ============================================================================

# Required columns for the pipeline to work
REQUIRED_COLUMNS = [
    'city',
    'property_type',
    'furnishing',
    'total_price'
]

# Optional columns that enhance the model
OPTIONAL_COLUMNS = [
    'year_built',
    'price_per_sqft',
    'builder'
]

# ============================================================================
# OUTPUT CONFIGURATION
# ============================================================================

# Save intermediate results
SAVE_INTERMEDIATE_RESULTS = True

# Generate plots and visualizations
GENERATE_PLOTS = True

# Export feature importance
EXPORT_FEATURE_IMPORTANCE = True
