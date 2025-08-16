# -*- coding: utf-8 -*-
"""
Feature Engineering Module for Real Estate Price Prediction ML Pipeline

Handles all data preprocessing steps including:
- Missing value handling
- Categorical encoding
- Feature scaling
- Feature engineering (location premium, property age, etc.)
- Data validation and cleaning
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, Any, List, Tuple
import logging
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from pathlib import Path

from config import (
    CATEGORICAL_COLUMNS,
    EXCLUDE_FROM_NORMALIZATION,
    BUILDER_CREDIBILITY_MIN,
    BUILDER_CREDIBILITY_MAX,
    TARGET_COLUMN
)
from utils import setup_logging, safe_save_dataframe

# ============================================================================
# FEATURE ENGINEERING CLASS
# ============================================================================

class FeatureEngineer:
    """
    Feature engineering class for real estate price prediction.
    
    Handles all preprocessing steps including missing value handling,
    categorical encoding, feature scaling, and custom feature creation.
    """
    
    def __init__(self):
        """Initialize the feature engineer with preprocessing components."""
        self.logger = setup_logging("feature_engineer")
        self.scaler = None
        self.label_encoders = {}
        self.imputer = None
        self.feature_names = None
        self.is_fitted = False
        
        self.logger.info("Feature engineer initialized")
    
    def create_location_premium_index(self, df: pd.DataFrame, city_col: str = 'city', 
                                    price_col: str = 'price_per_sqft') -> pd.Series:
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
            self.logger.warning(f"Required columns '{city_col}' or '{price_col}' not found")
            return pd.Series(1.0, index=df.index)
        
        try:
            national_avg = df[price_col].mean()
            city_avg = df.groupby(city_col)[price_col].transform('mean')
            location_premium = city_avg / national_avg
            
            # Handle division by zero
            location_premium = location_premium.replace([np.inf, -np.inf], 1.0)
            
            self.logger.info("Created location premium index feature")
            return location_premium
            
        except Exception as e:
            self.logger.error(f"Error creating location premium index: {e}")
            return pd.Series(1.0, index=df.index)
    
    def create_property_age(self, df: pd.DataFrame, year_col: str = 'year_built') -> pd.Series:
        """
        Create property age feature from year built.
        
        Args:
            df: DataFrame containing the data
            year_col: Name of the year built column
            
        Returns:
            Series containing property age
        """
        if year_col not in df.columns:
            self.logger.warning(f"Column '{year_col}' not found")
            return pd.Series(0, index=df.index)
        
        try:
            current_year = pd.Timestamp.now().year
            property_age = current_year - df[year_col]
            
            # Handle invalid years (negative ages or very old properties)
            property_age = property_age.clip(lower=0, upper=100)
            
            self.logger.info("Created property age feature")
            return property_age
            
        except Exception as e:
            self.logger.error(f"Error creating property age feature: {e}")
            return pd.Series(0, index=df.index)
    
    def create_builder_credibility_score(self, df: pd.DataFrame, builder_col: str = 'builder') -> pd.Series:
        """
        Create builder credibility score (placeholder implementation).
        
        Args:
            df: DataFrame containing the data
            builder_col: Name of the builder column
            
        Returns:
            Series containing builder credibility scores
        """
        try:
            # This is a placeholder - in production, you would implement
            # actual builder credibility logic based on historical data
            np.random.seed(42)  # For reproducibility
            credibility_scores = np.random.uniform(
                BUILDER_CREDIBILITY_MIN, 
                BUILDER_CREDIBILITY_MAX, 
                size=len(df)
            )
            
            self.logger.info("Created builder credibility score feature")
            return pd.Series(credibility_scores, index=df.index)
            
        except Exception as e:
            self.logger.error(f"Error creating builder credibility score: {e}")
            return pd.Series(50.0, index=df.index)
    
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values using appropriate strategies for each column type.
        
        Args:
            df: DataFrame to process
            
        Returns:
            DataFrame with missing values handled
        """
        if df.isnull().sum().sum() == 0:
            self.logger.info("No missing values found in the dataset")
            return df
        
        self.logger.info("Handling missing values...")
        df_processed = df.copy()
        
        # Handle numerical columns
        numerical_cols = df_processed.select_dtypes(include=[np.number]).columns
        if numerical_cols.any():
            self.imputer = SimpleImputer(strategy='median')
            df_processed[numerical_cols] = self.imputer.fit_transform(df_processed[numerical_cols])
            self.logger.info(f"Imputed missing values in {len(numerical_cols)} numerical columns")
        
        # Handle categorical columns
        categorical_cols = df_processed.select_dtypes(include=['object']).columns
        if categorical_cols.any():
            for col in categorical_cols:
                if df_processed[col].isnull().any():
                    mode_val = df_processed[col].mode()[0] if len(df_processed[col].mode()) > 0 else "Unknown"
                    df_processed[col].fillna(mode_val, inplace=True)
                    self.logger.info(f"Filled missing values in '{col}' with mode: {mode_val}")
        
        return df_processed
    
    def encode_categorical_variables(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Encode categorical variables using label encoding.
        
        Args:
            df: DataFrame to process
            
        Returns:
            DataFrame with encoded categorical variables
        """
        self.logger.info("Encoding categorical variables...")
        df_encoded = df.copy()
        
        categorical_cols = df_encoded.select_dtypes(include=['object']).columns
        
        for col in categorical_cols:
            if col in df_encoded.columns:
                # Create label encoder for this column
                le = LabelEncoder()
                df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
                self.label_encoders[col] = le
                self.logger.info(f"Encoded '{col}' column with {len(le.classes_)} unique values")
        
        return df_encoded
    
    def scale_numerical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Scale numerical features using MinMaxScaler.
        
        Args:
            df: DataFrame to process
            
        Returns:
            DataFrame with scaled numerical features
        """
        self.logger.info("Scaling numerical features...")
        df_scaled = df.copy()
        
        # Identify numerical columns to scale
        numerical_cols = df_scaled.select_dtypes(include=[np.number]).columns
        scale_cols = [col for col in numerical_cols if col not in EXCLUDE_FROM_NORMALIZATION]
        
        if scale_cols:
            self.scaler = MinMaxScaler()
            df_scaled[scale_cols] = self.scaler.fit_transform(df_scaled[scale_cols])
            self.logger.info(f"Scaled {len(scale_cols)} numerical columns")
        else:
            self.logger.info("No numerical columns to scale")
        
        return df_scaled
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create engineered features for the model.
        
        Args:
            df: DataFrame to process
            
        Returns:
            DataFrame with engineered features
        """
        self.logger.info("Creating engineered features...")
        df_engineered = df.copy()
        
        # Create location premium index
        if 'city' in df_engineered.columns and 'price_per_sqft' in df_engineered.columns:
            df_engineered['location_premium_index'] = self.create_location_premium_index(
                df_engineered, 'city', 'price_per_sqft'
            )
        
        # Create property age
        if 'year_built' in df_engineered.columns:
            df_engineered['property_age'] = self.create_property_age(df_engineered, 'year_built')
        
        # Create builder credibility score
        if 'builder' in df_engineered.columns:
            df_engineered['builder_credibility_score'] = self.create_builder_credibility_score(
                df_engineered, 'builder'
            )
        else:
            # Create default builder credibility score if column doesn't exist
            df_engineered['builder_credibility_score'] = self.create_builder_credibility_score(
                df_engineered
            )
        
        self.logger.info(f"Feature engineering complete. Final shape: {df_engineered.shape}")
        return df_engineered
    
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fit the preprocessing pipeline and transform the data.
        
        Args:
            df: DataFrame to process
            
        Returns:
            Transformed DataFrame
        """
        self.logger.info("Starting feature engineering pipeline...")
        
        # Store original shape
        original_shape = df.shape
        self.logger.info(f"Original data shape: {original_shape}")
        
        # Step 1: Handle missing values
        df_processed = self.handle_missing_values(df)
        
        # Step 2: Engineer features
        df_engineered = self.engineer_features(df_processed)
        
        # Step 3: Encode categorical variables
        df_encoded = self.encode_categorical_variables(df_engineered)
        
        # Step 4: Scale numerical features
        df_scaled = self.scale_numerical_features(df_encoded)
        
        # Store feature names for later use
        self.feature_names = [col for col in df_scaled.columns if col != TARGET_COLUMN]
        
        # Mark as fitted
        self.is_fitted = True
        
        final_shape = df_scaled.shape
        self.logger.info(f"Feature engineering complete. Final shape: {final_shape}")
        self.logger.info(f"Features created: {len(self.feature_names)}")
        
        return df_scaled
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform new data using the fitted preprocessing pipeline.
        
        Args:
            df: DataFrame to transform
            
        Returns:
            Transformed DataFrame
            
        Raises:
            ValueError: If the pipeline hasn't been fitted yet
        """
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted before calling transform")
        
        self.logger.info("Transforming new data...")
        
        # Apply the same preprocessing steps
        df_processed = self.handle_missing_values(df)
        df_engineered = self.engineer_features(df_processed)
        df_encoded = self.encode_categorical_variables(df_engineered)
        df_scaled = self.scale_numerical_features(df_encoded)
        
        return df_scaled
    
    def get_feature_names(self) -> List[str]:
        """
        Get the list of feature names after preprocessing.
        
        Returns:
            List of feature names
        """
        if not self.is_fitted:
            self.logger.warning("Pipeline not fitted yet")
            return []
        
        return self.feature_names.copy()
    
    def save_preprocessing_components(self, filepath: str) -> bool:
        """
        Save the fitted preprocessing components.
        
        Args:
            filepath: Base path for saving components
            
        Returns:
            True if successful, False otherwise
        """
        if not self.is_fitted:
            self.logger.error("Cannot save unfitted pipeline")
            return False
        
        try:
            import joblib
            
            # Save scaler
            if self.scaler:
                scaler_path = filepath.replace('.pkl', '_scaler.pkl')
                joblib.dump(self.scaler, scaler_path)
                self.logger.info(f"Scaler saved to: {scaler_path}")
            
            # Save label encoders
            if self.label_encoders:
                encoders_path = filepath.replace('.pkl', '_encoders.pkl')
                joblib.dump(self.label_encoders, encoders_path)
                self.logger.info(f"Label encoders saved to: {encoders_path}")
            
            # Save imputer
            if self.imputer:
                imputer_path = filepath.replace('.pkl', '_imputer.pkl')
                joblib.dump(self.imputer, imputer_path)
                self.logger.info(f"Imputer saved to: {imputer_path}")
            
            # Save feature names
            features_path = filepath.replace('.pkl', '_features.pkl')
            joblib.dump(self.feature_names, features_path)
            self.logger.info(f"Feature names saved to: {features_path}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error saving preprocessing components: {e}")
            return False
    
    def load_preprocessing_components(self, filepath: str) -> bool:
        """
        Load the fitted preprocessing components.
        
        Args:
            filepath: Base path for loading components
            
        Returns:
            True if successful, False otherwise
        """
        try:
            import joblib
            
            # Load scaler
            scaler_path = filepath.replace('.pkl', '_scaler.pkl')
            if Path(scaler_path).exists():
                self.scaler = joblib.load(scaler_path)
                self.logger.info(f"Scaler loaded from: {scaler_path}")
            
            # Load label encoders
            encoders_path = filepath.replace('.pkl', '_encoders.pkl')
            if Path(encoders_path).exists():
                self.label_encoders = joblib.load(encoders_path)
                self.logger.info(f"Label encoders loaded from: {encoders_path}")
            
            # Load imputer
            imputer_path = filepath.replace('.pkl', '_imputer.pkl')
            if Path(imputer_path).exists():
                self.imputer = joblib.load(imputer_path)
                self.logger.info(f"Imputer loaded from: {imputer_path}")
            
            # Load feature names
            features_path = filepath.replace('.pkl', '_features.pkl')
            if Path(features_path).exists():
                self.feature_names = joblib.load(features_path)
                self.logger.info(f"Feature names loaded from: {features_path}")
                self.is_fitted = True
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error loading preprocessing components: {e}")
            return False
