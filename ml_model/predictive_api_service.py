#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Real Estate Predictive API Service

A production-ready FastAPI backend service that provides on-demand predictions,
batch CSV processing, and model insights for the real estate price prediction pipeline.

Features:
    - Single record predictions via JSON API
    - Batch CSV processing with file upload
    - Model performance metrics and SHAP analysis
    - Automatic model loading/training
    - Concurrent request handling
    - Comprehensive error handling and logging
    - Production-ready with async support

Endpoints:
    - POST /predict-single: Single record prediction
    - POST /predict-batch: Batch CSV processing
    - GET /summary: Model performance metrics
    - GET /health: Service health check
    - GET /docs: Interactive API documentation

Usage:
    uvicorn predictive_api_service:app --host 0.0.0.0 --port 8000
"""

import os
import sys
import logging
import warnings
import json
import tempfile
import shutil
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
from datetime import datetime
import uuid

import uvicorn
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, BackgroundTasks
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np
import joblib

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Add current directory to path for local module imports
sys.path.append(str(Path(__file__).parent))

# Import local ML pipeline modules
from config import (
    MODEL_SAVE_PATH, 
    METADATA_SAVE_PATH, 
    LOGS_DIR, 
    OUTPUTS_DIR,
    RANDOM_STATE,
    TARGET_COLUMN
)
from data_loader import RealEstateDataLoader
from features import FeatureEngineer
from model import ModelRegistry, ModelTrainer
from train import TrainingPipeline
from evaluate import ModelEvaluator
from utils import setup_logging

# ============================================================================
# API MODELS AND SCHEMAS
# ============================================================================

class PredictionRequest(BaseModel):
    """Single prediction request model."""
    
    # Core property features
    square_feet: float = Field(..., description="Property square footage")
    bedrooms: int = Field(..., description="Number of bedrooms")
    bathrooms: float = Field(..., description="Number of bathrooms")
    year_built: int = Field(..., description="Year property was built")
    
    # Location features
    latitude: float = Field(..., description="Property latitude")
    longitude: float = Field(..., description="Property longitude")
    zip_code: str = Field(..., description="Property ZIP code")
    
    # Optional features
    lot_size: Optional[float] = Field(None, description="Lot size in square feet")
    garage_spaces: Optional[int] = Field(None, description="Number of garage spaces")
    pool: Optional[bool] = Field(False, description="Whether property has pool")
    fireplace: Optional[bool] = Field(False, description="Whether property has fireplace")
    
    class Config:
        schema_extra = {
            "example": {
                "square_feet": 2500.0,
                "bedrooms": 3,
                "bathrooms": 2.5,
                "year_built": 2010,
                "latitude": 40.7128,
                "longitude": -74.0060,
                "zip_code": "10001",
                "lot_size": 5000.0,
                "garage_spaces": 2,
                "pool": False,
                "fireplace": True
            }
        }

class PredictionResponse(BaseModel):
    """Single prediction response model."""
    
    prediction_id: str
    predicted_price: float
    confidence_score: float
    feature_importance: Dict[str, float]
    processing_time: float
    timestamp: str
    model_info: Dict[str, Any]

class BatchPredictionResponse(BaseModel):
    """Batch prediction response model."""
    
    batch_id: str
    total_records: int
    predictions_generated: int
    output_files: Dict[str, str]
    processing_time: float
    timestamp: str
    model_info: Dict[str, Any]

class ModelSummaryResponse(BaseModel):
    """Model performance summary response model."""
    
    model_type: str
    training_date: str
    performance_metrics: Dict[str, float]
    feature_importance: Dict[str, float]
    shap_plot_path: Optional[str]
    model_metadata: Dict[str, Any]
    last_updated: str

class HealthResponse(BaseModel):
    """Service health check response model."""
    
    status: str
    timestamp: str
    model_loaded: bool
    uptime: str
    version: str

# ============================================================================
# ML PIPELINE INTEGRATION
# ============================================================================

class MLPipelineService:
    """Service class that integrates with existing ML pipeline modules."""
    
    def __init__(self):
        """Initialize ML pipeline service."""
        self.logger = logging.getLogger("ml_pipeline_service")
        
        # Initialize components
        self.model_registry = ModelRegistry()
        self.feature_engineer = FeatureEngineer()
        self.evaluator = ModelEvaluator()
        
        # Pipeline state
        self.trained_model = None
        self.model_metadata = None
        self.model_type = "xgboost"
        self.start_time = datetime.now()
        
        # Load existing model if available
        self._load_existing_model()
        
        self.logger.info("ML Pipeline Service initialized")
    
    def _load_existing_model(self):
        """Load existing pre-trained model if available."""
        try:
            if MODEL_SAVE_PATH.exists() and METADATA_SAVE_PATH.exists():
                self.trained_model = joblib.load(MODEL_SAVE_PATH)
                self.model_metadata = joblib.load(METADATA_SAVE_PATH)
                self.logger.info("Loaded existing pre-trained model")
            else:
                self.logger.info("No existing model found, will train new one when needed")
        except Exception as e:
            self.logger.warning(f"Could not load existing model: {e}")
    
    def _train_model_if_needed(self, training_data: pd.DataFrame) -> bool:
        """
        Train model if needed.
        
        Args:
            training_data: Training data DataFrame
            
        Returns:
            True if model training successful, False otherwise
        """
        try:
            if self.trained_model is None:
                self.logger.info("Training new model...")
                
                # Save training data temporarily
                temp_data_path = OUTPUTS_DIR / f"temp_training_data_{uuid.uuid4().hex[:8]}.csv"
                training_data.to_csv(temp_data_path, index=False)
                
                # Initialize training pipeline
                training_pipeline = TrainingPipeline(str(temp_data_path))
                
                # Run complete training pipeline
                training_results = training_pipeline.run_complete_pipeline(
                    model_names=[self.model_type],
                    validation_split=True,
                    save_results=True
                )
                
                # Load the trained model
                self._load_existing_model()
                
                # Clean up temp file
                if temp_data_path.exists():
                    temp_data_path.unlink()
                
                if self.trained_model is None:
                    raise RuntimeError("Failed to load trained model after training")
                
                self.logger.info("Model training completed successfully")
                return True
            else:
                self.logger.info("Using existing pre-trained model")
                return True
                
        except Exception as e:
            self.logger.error(f"Model training failed: {e}")
            return False
    
    def predict_single(self, request: PredictionRequest) -> PredictionResponse:
        """
        Make prediction for a single record.
        
        Args:
            request: Single prediction request
            
        Returns:
            Prediction response with results
        """
        start_time = datetime.now()
        
        try:
            # Convert request to DataFrame
            df = pd.DataFrame([request.dict()])
            
            # Apply feature engineering
            df_engineered = self.feature_engineer.engineer_features(df)
            
            # Train model if needed
            if not self._train_model_if_needed(df_engineered):
                raise RuntimeError("Model training failed")
            
            # Generate prediction
            prediction = self.trained_model.predict(df_engineered)[0]
            
            # Get feature importance (SHAP values)
            shap_results = self.evaluator.perform_shap_analysis(
                model=self.trained_model,
                X=df_engineered,
                sample_size=1
            )
            
            # Extract feature importance
            feature_importance = {}
            if shap_results and 'feature_names' in shap_results:
                feature_names = shap_results['feature_names']
                shap_values = shap_results['shap_values'][0]  # Single sample
                for i, feature in enumerate(feature_names):
                    feature_importance[feature] = float(abs(shap_values[i]))
            
            # Calculate confidence score (simple approach)
            confidence_score = 0.85  # Placeholder - could be enhanced with uncertainty quantification
            
            processing_time = (datetime.now() - start_time).total_seconds()
            
            return PredictionResponse(
                prediction_id=str(uuid.uuid4()),
                predicted_price=float(prediction),
                confidence_score=confidence_score,
                feature_importance=feature_importance,
                processing_time=processing_time,
                timestamp=datetime.now().isoformat(),
                model_info={
                    "model_type": self.model_type,
                    "training_date": self.model_metadata.get('training_date', 'Unknown') if self.model_metadata else 'Unknown',
                    "features_used": len(df_engineered.columns)
                }
            )
            
        except Exception as e:
            self.logger.error(f"Single prediction failed: {e}")
            raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
    
    def predict_batch(self, csv_file: UploadFile, background_tasks: BackgroundTasks) -> BatchPredictionResponse:
        """
        Process batch CSV file for predictions.
        
        Args:
            csv_file: Uploaded CSV file
            background_tasks: FastAPI background tasks
            
        Returns:
            Batch prediction response with results
        """
        start_time = datetime.now()
        batch_id = str(uuid.uuid4())
        
        try:
            # Save uploaded file temporarily
            temp_file_path = OUTPUTS_DIR / f"temp_batch_{batch_id}.csv"
            with open(temp_file_path, "wb") as buffer:
                shutil.copyfileobj(csv_file.file, buffer)
            
            # Load and preprocess data
            data_loader = RealEstateDataLoader(str(temp_file_path))
            df = data_loader.load_data()
            
            # Validate data quality
            is_valid, validation_report = data_loader.validate_data()
            if not is_valid:
                self.logger.warning(f"Data validation warnings: {validation_report}")
            
            # Handle missing values and remove duplicates
            df = data_loader.handle_missing_values()
            df = data_loader.remove_duplicates()
            
            # Apply feature engineering
            df_engineered = self.feature_engineer.engineer_features(df)
            
            # Train model if needed
            if not self._train_model_if_needed(df_engineered):
                raise RuntimeError("Model training failed")
            
            # Generate predictions
            predictions = self.trained_model.predict(df_engineered)
            
            # Perform SHAP analysis
            shap_results = self.evaluator.perform_shap_analysis(
                model=self.trained_model,
                X=df_engineered,
                sample_size=min(200, len(df_engineered))
            )
            
            # Create output files
            output_base = f"batch_{batch_id}"
            output_folder = OUTPUTS_DIR
            
            # Save predictions CSV
            output_df = df_engineered.copy()
            output_df['predicted_price'] = predictions
            
            # Add SHAP values for top features
            if shap_results and 'feature_names' in shap_results:
                feature_names = shap_results['feature_names']
                for i, feature in enumerate(feature_names[:5]):
                    if feature in output_df.columns:
                        output_df[f'{feature}_importance'] = shap_results['shap_values'][:, i]
            
            predictions_csv = output_folder / f"{output_base}_predictions.csv"
            output_df.to_csv(predictions_csv, index=False)
            
            # Save SHAP plot
            shap_plot_path = output_folder / f"{output_base}_shap.png"
            if shap_results:
                self.evaluator.plot_shap_summary(
                    shap_values=shap_results['shap_values'],
                    X=df_engineered,
                    save_path=str(shap_plot_path)
                )
            
            # Generate summary statistics
            summary_path = output_folder / f"{output_base}_summary.txt"
            self._generate_batch_summary(
                summary_path, csv_file.filename, df_engineered, predictions, 
                shap_results, start_time
            )
            
            # Clean up temp file
            if temp_file_path.exists():
                temp_file_path.unlink()
            
            processing_time = (datetime.now() - start_time).total_seconds()
            
            return BatchPredictionResponse(
                batch_id=batch_id,
                total_records=len(df_engineered),
                predictions_generated=len(predictions),
                output_files={
                    'predictions_csv': str(predictions_csv),
                    'shap_plot': str(shap_plot_path),
                    'summary': str(summary_path)
                },
                processing_time=processing_time,
                timestamp=datetime.now().isoformat(),
                model_info={
                    "model_type": self.model_type,
                    "training_date": self.model_metadata.get('training_date', 'Unknown') if self.model_metadata else 'Unknown',
                    "features_used": len(df_engineered.columns)
                }
            )
            
        except Exception as e:
            self.logger.error(f"Batch prediction failed: {e}")
            raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")
    
    def get_model_summary(self) -> ModelSummaryResponse:
        """
        Get model performance summary and insights.
        
        Returns:
            Model summary response
        """
        try:
            if self.trained_model is None:
                raise HTTPException(status_code=404, detail="No trained model available")
            
            # Get model performance metrics
            performance_metrics = {}
            if self.model_metadata:
                performance_metrics = self.model_metadata.get('performance_metrics', {})
            
            # Get feature importance
            feature_importance = {}
            if self.model_metadata:
                feature_importance = self.model_metadata.get('feature_importance', {})
            
            # Generate SHAP summary plot if not exists
            shap_plot_path = None
            if self.model_metadata:
                shap_plot_path = OUTPUTS_DIR / "model_shap_summary.png"
                if not shap_plot_path.exists():
                    # Generate sample data for SHAP analysis
                    sample_data = self._generate_sample_data()
                    if sample_data is not None:
                        shap_results = self.evaluator.perform_shap_analysis(
                            model=self.trained_model,
                            X=sample_data,
                            sample_size=100
                        )
                        if shap_results:
                            self.evaluator.plot_shap_summary(
                                shap_values=shap_results['shap_values'],
                                X=sample_data,
                                save_path=str(shap_plot_path)
                            )
            
            return ModelSummaryResponse(
                model_type=self.model_type,
                training_date=self.model_metadata.get('training_date', 'Unknown') if self.model_metadata else 'Unknown',
                performance_metrics=performance_metrics,
                feature_importance=feature_importance,
                shap_plot_path=str(shap_plot_path) if shap_plot_path and shap_plot_path.exists() else None,
                model_metadata=self.model_metadata or {},
                last_updated=datetime.now().isoformat()
            )
            
        except Exception as e:
            self.logger.error(f"Failed to get model summary: {e}")
            raise HTTPException(status_code=500, detail=f"Failed to get model summary: {str(e)}")
    
    def _generate_batch_summary(self, 
                               summary_path: Path,
                               filename: str,
                               data: pd.DataFrame,
                               predictions: np.ndarray,
                               shap_results: Dict[str, Any],
                               start_time: datetime):
        """Generate summary statistics file for batch processing."""
        try:
            with open(summary_path, 'w') as f:
                f.write("Real Estate Price Prediction - Batch Processing Summary\n")
                f.write("=" * 60 + "\n\n")
                f.write(f"Input File: {filename}\n")
                f.write(f"Processing Date: {start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Model: {self.model_type}\n")
                f.write(f"Processing Mode: API Batch Processing\n\n")
                
                f.write("Data Summary:\n")
                f.write(f"  Total Records: {len(data):,}\n")
                f.write(f"  Features: {len(data.columns)}\n")
                f.write(f"  Data Shape: {data.shape}\n\n")
                
                f.write("Prediction Summary:\n")
                f.write(f"  Predictions Generated: {len(predictions):,}\n")
                f.write(f"  Mean Predicted Price: {np.mean(predictions):,.2f}\n")
                f.write(f"  Min Predicted Price: {np.min(predictions):,.2f}\n")
                f.write(f"  Max Predicted Price: {np.max(predictions):,.2f}\n")
                f.write(f"  Standard Deviation: {np.std(predictions):,.2f}\n\n")
                
                if shap_results and 'feature_names' in shap_results:
                    f.write("Top Feature Importance:\n")
                    feature_names = shap_results['feature_names']
                    for i, feature in enumerate(feature_names[:10]):
                        f.write(f"  {i+1:2d}. {feature}\n")
                
                f.write(f"\nProcessing completed in: {datetime.now() - start_time}\n")
                f.write(f"API batch processing completed successfully.\n")
                
        except Exception as e:
            self.logger.error(f"Failed to generate batch summary: {e}")
    
    def _generate_sample_data(self) -> Optional[pd.DataFrame]:
        """Generate sample data for SHAP analysis."""
        try:
            # Create sample data with typical property values
            sample_data = pd.DataFrame({
                'square_feet': [2000, 2500, 3000, 1500, 3500],
                'bedrooms': [3, 4, 4, 2, 5],
                'bathrooms': [2.0, 2.5, 3.0, 1.5, 3.5],
                'year_built': [2010, 2005, 2015, 1995, 2020],
                'latitude': [40.7128, 40.7589, 40.7505, 40.7484, 40.7527],
                'longitude': [-74.0060, -73.9851, -73.9934, -73.9857, -73.9772],
                'zip_code': ['10001', '10036', '10001', '10001', '10001'],
                'lot_size': [4000, 5000, 6000, 3000, 7000],
                'garage_spaces': [1, 2, 2, 1, 3],
                'pool': [False, False, True, False, True],
                'fireplace': [True, False, True, True, False]
            })
            
            # Apply feature engineering
            return self.feature_engineer.engineer_features(sample_data)
            
        except Exception as e:
            self.logger.error(f"Failed to generate sample data: {e}")
            return None

# ============================================================================
# FASTAPI APPLICATION
# ============================================================================

# Initialize FastAPI app
app = FastAPI(
    title="Real Estate Predictive API Service",
    description="Production-ready API service for real estate price predictions using ML pipeline",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize ML pipeline service
ml_service = MLPipelineService()

# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.get("/", response_class=JSONResponse)
async def root():
    """Root endpoint with service information."""
    return {
        "service": "Real Estate Predictive API Service",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "single_prediction": "/predict-single",
            "batch_prediction": "/predict-batch",
            "model_summary": "/summary",
            "health_check": "/health",
            "documentation": "/docs"
        }
    }

@app.post("/predict-single", response_model=PredictionResponse)
async def predict_single(request: PredictionRequest):
    """
    Make prediction for a single property record.
    
    Accepts property features in JSON format and returns predicted price
    with feature importance and confidence metrics.
    """
    return ml_service.predict_single(request)

@app.post("/predict-batch", response_model=BatchPredictionResponse)
async def predict_batch(
    file: UploadFile = File(..., description="CSV file with property data"),
    background_tasks: BackgroundTasks = BackgroundTasks()
):
    """
    Process batch CSV file for predictions.
    
    Accepts CSV file upload and returns batch processing results
    with output file locations for predictions and SHAP analysis.
    """
    # Validate file type
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="File must be a CSV")
    
    return ml_service.predict_batch(file, background_tasks)

@app.get("/summary", response_model=ModelSummaryResponse)
async def get_model_summary():
    """
    Get model performance summary and insights.
    
    Returns model metrics, feature importance, and SHAP analysis
    for the currently loaded model.
    """
    return ml_service.get_model_summary()

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Service health check endpoint."""
    uptime = datetime.now() - ml_service.start_time
    
    return HealthResponse(
        status="healthy",
        timestamp=datetime.now().isoformat(),
        model_loaded=ml_service.trained_model is not None,
        uptime=str(uptime),
        version="1.0.0"
    )

@app.get("/download/{file_type}/{batch_id}")
async def download_file(file_type: str, batch_id: str):
    """
    Download output files from batch processing.
    
    Args:
        file_type: Type of file (predictions, shap, summary)
        batch_id: Batch processing ID
    """
    try:
        file_mapping = {
            'predictions': f"batch_{batch_id}_predictions.csv",
            'shap': f"batch_{batch_id}_shap.png",
            'summary': f"batch_{batch_id}_summary.txt"
        }
        
        if file_type not in file_mapping:
            raise HTTPException(status_code=400, detail="Invalid file type")
        
        file_path = OUTPUTS_DIR / file_mapping[file_type]
        
        if not file_path.exists():
            raise HTTPException(status_code=404, detail="File not found")
        
        return FileResponse(
            path=str(file_path),
            filename=file_mapping[file_type],
            media_type='application/octet-stream'
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Download failed: {str(e)}")

# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler for unhandled errors."""
    logging.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "error": str(exc)}
    )

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    # Set up logging
    setup_logging()
    
    # Create output directories if they don't exist
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Run the FastAPI application
    uvicorn.run(
        "predictive_api_service:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
