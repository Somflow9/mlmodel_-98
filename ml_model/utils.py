# -*- coding: utf-8 -*-
"""
Utility functions for Real Estate Price Prediction ML Pipeline

Contains helper functions for logging, validation, data manipulation,
and other common operations used throughout the pipeline.
"""

import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple
from config import LOG_FILE, LOG_LEVEL, LOG_FORMAT

# ============================================================================
# LOGGING SETUP
# ============================================================================

def setup_logging(name: str = "ml_pipeline") -> logging.Logger:
    """
    Set up logging configuration for the pipeline.
    
    Args:
        name: Name of the logger
        
    Returns:
        Configured logger instance
    """
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(LOG_LEVEL)
    
    # Avoid adding handlers multiple times
    if not logger.handlers:
        # Create file handler
        file_handler = logging.FileHandler(LOG_FILE)
        file_handler.setLevel(LOG_LEVEL)
        
        # Create console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(LOG_LEVEL)
        
        # Create formatter
        formatter = logging.Formatter(LOG_FORMAT)
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        # Add handlers to logger
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
    
    return logger

# ============================================================================
# DATA VALIDATION FUNCTIONS
# ============================================================================

def validate_dataframe(df: pd.DataFrame, required_columns: List[str]) -> Tuple[bool, List[str]]:
    """
    Validate that a DataFrame contains required columns.
    
    Args:
        df: DataFrame to validate
        required_columns: List of column names that must be present
        
    Returns:
        Tuple of (is_valid, missing_columns)
    """
    missing_columns = [col for col in required_columns if col not in df.columns]
    is_valid = len(missing_columns) == 0
    
    return is_valid, missing_columns

def check_data_quality(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Perform basic data quality checks on the DataFrame.
    
    Args:
        df: DataFrame to check
        
    Returns:
        Dictionary containing quality metrics
    """
    quality_report = {
        'total_rows': len(df),
        'total_columns': len(df.columns),
        'missing_values': df.isnull().sum().to_dict(),
        'duplicate_rows': df.duplicated().sum(),
        'data_types': df.dtypes.to_dict(),
        'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024 / 1024
    }
    
    return quality_report

def print_data_summary(df: pd.DataFrame, title: str = "Data Summary") -> None:
    """
    Print a formatted summary of the DataFrame.
    
    Args:
        df: DataFrame to summarize
        title: Title for the summary
    """
    print(f"\n{title}")
    print("=" * len(title))
    print(f"Shape: {df.shape}")
    print(f"Memory Usage: {df.memory_usage(deep=True).sum() / 1024 / 1024:.2f} MB")
    print(f"Columns: {list(df.columns)}")
    print(f"Data Types:\n{df.dtypes}")
    print(f"Missing Values:\n{df.isnull().sum()}")
    print(f"Duplicate Rows: {df.duplicated().sum()}")

# ============================================================================
# DATA MANIPULATION FUNCTIONS
# ============================================================================

def safe_fill_missing(df: pd.DataFrame, column: str, method: str = 'auto') -> pd.DataFrame:
    """
    Safely fill missing values in a column using appropriate method.
    
    Args:
        df: DataFrame to modify
        column: Column name to fill
        method: Method to use ('auto', 'median', 'mean', 'mode')
        
    Returns:
        DataFrame with filled values
    """
    if column not in df.columns:
        return df
    
    if df[column].isnull().sum() == 0:
        return df
    
    df_copy = df.copy()
    
    if method == 'auto':
        if df_copy[column].dtype in ['int64', 'float64']:
            if df_copy[column].dtype == 'int64':
                # Use median for integers
                fill_value = df_copy[column].median()
                if pd.isna(fill_value):
                    fill_value = 0
                df_copy[column].fillna(int(fill_value), inplace=True)
            else:
                # Use median for floats
                fill_value = df_copy[column].median()
                if pd.isna(fill_value):
                    fill_value = 0.0
                df_copy[column].fillna(fill_value, inplace=True)
        else:
            # Use mode for categorical
            mode_values = df_copy[column].mode()
            if len(mode_values) > 0:
                fill_value = mode_values[0]
            else:
                fill_value = "Unknown"
            df_copy[column].fillna(fill_value, inplace=True)
    else:
        # Use specified method
        if method == 'median':
            fill_value = df_copy[column].median()
        elif method == 'mean':
            fill_value = df_copy[column].mean()
        elif method == 'mode':
            mode_values = df_copy[column].mode()
            fill_value = mode_values[0] if len(mode_values) > 0 else "Unknown"
        else:
            raise ValueError(f"Unknown method: {method}")
        
        df_copy[column].fillna(fill_value, inplace=True)
    
    return df_copy

def remove_outliers_iqr(df: pd.DataFrame, column: str, factor: float = 1.5) -> pd.DataFrame:
    """
    Remove outliers from a column using the IQR method.
    
    Args:
        df: DataFrame to process
        column: Column name to process
        factor: IQR factor for outlier detection
        
    Returns:
        DataFrame with outliers removed
    """
    if column not in df.columns:
        return df
    
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - factor * IQR
    upper_bound = Q3 + factor * IQR
    
    # Count outliers
    outliers_count = len(df[(df[column] < lower_bound) | (df[column] > upper_bound)])
    
    if outliers_count > 0:
        df_clean = df[(df[column] >= lower_bound) & (df[column] <= upper_bound)].copy()
        print(f"Removed {outliers_count} outliers from '{column}' column")
        return df_clean
    
    return df

# ============================================================================
# FEATURE ENGINEERING HELPERS
# ============================================================================

def create_location_premium_index(df: pd.DataFrame, city_col: str, price_col: str) -> pd.Series:
    """
    Create location premium index based on city and price per sqft.
    
    Args:
        df: DataFrame containing the data
        city_col: Name of the city column
        price_col: Name of the price per sqft column
        
    Returns:
        Series containing location premium index
    """
    if city_col not in df.columns or price_col not in df.columns:
        print(f"Required columns '{city_col}' or '{price_col}' not found")
        return pd.Series(1.0, index=df.index)
    
    national_avg = df[price_col].mean()
    city_avg = df.groupby(city_col)[price_col].transform('mean')
    location_premium = city_avg / national_avg
    
    return location_premium

def create_property_age(df: pd.DataFrame, year_col: str) -> pd.Series:
    """
    Create property age feature from year built.
    
    Args:
        df: DataFrame containing the data
        year_col: Name of the year built column
        
    Returns:
        Series containing property age
    """
    if year_col not in df.columns:
        print(f"Column '{year_col}' not found")
        return pd.Series(0, index=df.index)
    
    current_year = pd.Timestamp.now().year
    property_age = current_year - df[year_col]
    
    # Handle invalid years (negative ages or very old properties)
    property_age = property_age.clip(lower=0, upper=100)
    
    return property_age

def create_builder_credibility_score(df: pd.DataFrame, builder_col: str, 
                                   min_score: float = 50, max_score: float = 100) -> pd.Series:
    """
    Create builder credibility score (placeholder implementation).
    
    Args:
        df: DataFrame containing the data
        builder_col: Name of the builder column
        min_score: Minimum credibility score
        max_score: Maximum credibility score
        
    Returns:
        Series containing builder credibility scores
    """
    # This is a placeholder - in production, you would implement
    # actual builder credibility logic based on historical data
    np.random.seed(42)  # For reproducibility
    credibility_scores = np.random.uniform(min_score, max_score, size=len(df))
    
    return pd.Series(credibility_scores, index=df.index)

# ============================================================================
# MODEL EVALUATION HELPERS
# ============================================================================

def calculate_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculate common regression metrics.
    
    Args:
        y_true: True target values
        y_pred: Predicted target values
        
    Returns:
        Dictionary containing metric values
    """
    from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
    
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    # Calculate MAPE (Mean Absolute Percentage Error)
    mape = np.mean(np.abs((y_true - y_pred) / np.where(y_true != 0, y_true, 1))) * 100
    
    metrics = {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'R²': r2,
        'MAPE': mape
    }
    
    return metrics

def print_model_performance(metrics: Dict[str, float], model_name: str) -> None:
    """
    Print formatted model performance metrics.
    
    Args:
        metrics: Dictionary of metric values
        model_name: Name of the model
    """
    print(f"\n{model_name} Performance:")
    print("-" * len(f"{model_name} Performance:"))
    print(f"RMSE: {metrics['RMSE']:.2f}")
    print(f"MAE: {metrics['MAE']:.2f}")
    print(f"R²: {metrics['R²']:.4f}")
    print(f"MAPE: {metrics['MAPE']:.2f}%")

# ============================================================================
# FILE OPERATION HELPERS
# ============================================================================

def ensure_directory_exists(filepath: str) -> None:
    """
    Ensure the directory for a filepath exists.
    
    Args:
        filepath: File path to check
    """
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)

def safe_save_dataframe(df: pd.DataFrame, filepath: str, **kwargs) -> bool:
    """
    Safely save a DataFrame to a file.
    
    Args:
        df: DataFrame to save
        filepath: Path where to save the file
        **kwargs: Additional arguments for pandas to_csv
        
    Returns:
        True if successful, False otherwise
    """
    try:
        ensure_directory_exists(filepath)
        df.to_csv(filepath, index=False, **kwargs)
        print(f"Data saved successfully to: {filepath}")
        return True
    except Exception as e:
        print(f"Error saving data to {filepath}: {e}")
        return False
