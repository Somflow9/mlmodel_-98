# -*- coding: utf-8 -*-
"""
Data Loader for Real Estate Price Prediction ML Pipeline

Handles data loading, validation, and basic data quality checks.
This module is responsible for ensuring data integrity before processing.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
import logging

from config import (
    REQUIRED_COLUMNS, 
    OPTIONAL_COLUMNS, 
    DEFAULT_DATA_PATH,
    LOG_LEVEL
)
from utils import (
    setup_logging, 
    validate_dataframe, 
    check_data_quality, 
    print_data_summary,
    safe_fill_missing
)

# ============================================================================
# DATA LOADER CLASS
# ============================================================================

class RealEstateDataLoader:
    """
    Data loader class for real estate price prediction dataset.
    
    Handles loading, validation, and basic preprocessing of the dataset.
    Ensures data quality and provides informative feedback about the data.
    """
    
    def __init__(self, data_path: Optional[str] = None):
        """
        Initialize the data loader.
        
        Args:
            data_path: Path to the data file. If None, uses default path.
        """
        self.logger = setup_logging("data_loader")
        self.data_path = data_path or str(DEFAULT_DATA_PATH)
        self.df = None
        self.quality_report = None
        
        self.logger.info(f"Data loader initialized with path: {self.data_path}")
    
    def load_data(self, file_path: Optional[str] = None) -> pd.DataFrame:
        """
        Load the dataset from the specified file path.
        
        Args:
            file_path: Path to the data file. If None, uses instance data_path.
            
        Returns:
            Loaded DataFrame
            
        Raises:
            FileNotFoundError: If the data file doesn't exist
            ValueError: If the data file is empty or corrupted
        """
        path = file_path or self.data_path
        self.logger.info(f"Loading data from: {path}")
        
        # Check if file exists
        if not Path(path).exists():
            error_msg = f"Data file not found at: {path}"
            self.logger.error(error_msg)
            raise FileNotFoundError(error_msg)
        
        try:
            # Try to load the data
            self.df = pd.read_csv(path)
            self.logger.info(f"Data loaded successfully. Shape: {self.df.shape}")
            
            # Basic validation
            if self.df.empty:
                error_msg = "Data file is empty"
                self.logger.error(error_msg)
                raise ValueError(error_msg)
            
            # Log basic information
            self.logger.info(f"Columns: {list(self.df.columns)}")
            self.logger.info(f"Data types: {dict(self.df.dtypes)}")
            
            return self.df
            
        except pd.errors.EmptyDataError:
            error_msg = "Data file is empty or contains no data"
            self.logger.error(error_msg)
            raise ValueError(error_msg)
        except pd.errors.ParserError as e:
            error_msg = f"Error parsing CSV file: {e}"
            self.logger.error(error_msg)
            raise ValueError(error_msg)
        except Exception as e:
            error_msg = f"Unexpected error loading data: {e}"
            self.logger.error(error_msg)
            raise Exception(error_msg)
    
    def validate_data(self) -> Tuple[bool, Dict[str, Any]]:
        """
        Validate the loaded dataset for required columns and basic quality.
        
        Returns:
            Tuple of (is_valid, validation_report)
        """
        if self.df is None:
            self.logger.error("No data loaded. Call load_data() first.")
            return False, {}
        
        self.logger.info("Starting data validation...")
        
        # Check required columns
        is_valid, missing_columns = validate_dataframe(self.df, REQUIRED_COLUMNS)
        
        if not is_valid:
            self.logger.error(f"Missing required columns: {missing_columns}")
            return False, {'missing_columns': missing_columns}
        
        # Check optional columns
        _, missing_optional = validate_dataframe(self.df, OPTIONAL_COLUMNS)
        
        # Generate quality report
        self.quality_report = check_data_quality(self.df)
        self.quality_report['missing_optional_columns'] = missing_optional
        
        # Log validation results
        self.logger.info("Data validation completed successfully")
        self.logger.info(f"Total rows: {self.quality_report['total_rows']}")
        self.logger.info(f"Total columns: {self.quality_report['total_columns']}")
        self.logger.info(f"Missing values: {sum(self.quality_report['missing_values'].values())}")
        self.logger.info(f"Duplicate rows: {self.quality_report['duplicate_rows']}")
        
        return True, self.quality_report
    
    def handle_missing_values(self) -> pd.DataFrame:
        """
        Handle missing values in the dataset using appropriate strategies.
        
        Returns:
            DataFrame with missing values handled
        """
        if self.df is None:
            self.logger.error("No data loaded. Call load_data() first.")
            raise ValueError("No data loaded")
        
        self.logger.info("Handling missing values...")
        
        initial_missing = self.df.isnull().sum().sum()
        if initial_missing == 0:
            self.logger.info("No missing values found in the dataset")
            return self.df
        
        self.logger.info(f"Found {initial_missing} missing values across all columns")
        
        # Handle missing values for each column
        for column in self.df.columns:
            missing_count = self.df[column].isnull().sum()
            if missing_count > 0:
                self.logger.info(f"Handling {missing_count} missing values in '{column}'")
                self.df = safe_fill_missing(self.df, column, method='auto')
        
        final_missing = self.df.isnull().sum().sum()
        self.logger.info(f"Missing values after handling: {final_missing}")
        
        return self.df
    
    def remove_duplicates(self) -> pd.DataFrame:
        """
        Remove duplicate rows from the dataset.
        
        Returns:
            DataFrame with duplicates removed
        """
        if self.df is None:
            self.logger.error("No data loaded. Call load_data() first.")
            raise ValueError("No data loaded")
        
        initial_rows = len(self.df)
        self.df.drop_duplicates(inplace=True)
        final_rows = len(self.df)
        
        removed_count = initial_rows - final_rows
        if removed_count > 0:
            self.logger.info(f"Removed {removed_count} duplicate rows")
        else:
            self.logger.info("No duplicate rows found")
        
        return self.df
    
    def get_data_info(self) -> Dict[str, Any]:
        """
        Get comprehensive information about the loaded dataset.
        
        Returns:
            Dictionary containing dataset information
        """
        if self.df is None:
            return {'error': 'No data loaded'}
        
        info = {
            'shape': self.df.shape,
            'columns': list(self.df.columns),
            'data_types': dict(self.df.dtypes),
            'memory_usage_mb': self.df.memory_usage(deep=True).sum() / 1024 / 1024,
            'missing_values': self.df.isnull().sum().to_dict(),
            'duplicate_rows': self.df.duplicated().sum(),
            'numeric_columns': list(self.df.select_dtypes(include=[np.number]).columns),
            'categorical_columns': list(self.df.select_dtypes(include=['object']).columns),
            'date_columns': list(self.df.select_dtypes(include=['datetime64']).columns)
        }
        
        # Add summary statistics for numeric columns
        if info['numeric_columns']:
            info['numeric_summary'] = self.df[info['numeric_columns']].describe().to_dict()
        
        return info
    
    def print_data_summary(self) -> None:
        """
        Print a formatted summary of the dataset.
        """
        if self.df is None:
            print("No data loaded. Call load_data() first.")
            return
        
        print_data_summary(self.df, "Real Estate Dataset Summary")
        
        # Print additional information
        if self.quality_report:
            print(f"\nQuality Report:")
            print(f"  - Total Rows: {self.quality_report['total_rows']:,}")
            print(f"  - Total Columns: {self.quality_report['total_columns']}")
            print(f"  - Memory Usage: {self.quality_report['memory_usage_mb']:.2f} MB")
            print(f"  - Duplicate Rows: {self.quality_report['duplicate_rows']}")
            
            # Show missing values summary
            missing_summary = self.quality_report['missing_values']
            if any(missing_summary.values()):
                print(f"  - Missing Values:")
                for col, count in missing_summary.items():
                    if count > 0:
                        print(f"    * {col}: {count}")
    
    def get_sample_data(self, n_samples: int = 5) -> pd.DataFrame:
        """
        Get a sample of the dataset for inspection.
        
        Args:
            n_samples: Number of samples to return
            
        Returns:
            DataFrame with sample data
        """
        if self.df is None:
            self.logger.error("No data loaded. Call load_data() first.")
            raise ValueError("No data loaded")
        
        n_samples = min(n_samples, len(self.df))
        return self.df.sample(n=n_samples, random_state=42)
    
    def save_processed_data(self, output_path: Optional[str] = None) -> bool:
        """
        Save the processed dataset to a file.
        
        Args:
            output_path: Path where to save the data. If None, uses default path.
            
        Returns:
            True if successful, False otherwise
        """
        if self.df is None:
            self.logger.error("No data loaded. Call load_data() first.")
            return False
        
        path = output_path or str(DEFAULT_DATA_PATH).replace('.csv', '_processed.csv')
        
        try:
            self.df.to_csv(path, index=False)
            self.logger.info(f"Processed data saved to: {path}")
            return True
        except Exception as e:
            self.logger.error(f"Error saving processed data: {e}")
            return False
