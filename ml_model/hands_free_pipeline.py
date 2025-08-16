#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Real Estate ML Pipeline - Hands-Free Autonomous Execution Script

A fully autonomous, production-ready script that runs continuously in the background
with ZERO manual intervention. This script automatically monitors input folders for
new CSV files and processes them through the complete ML pipeline without any human
interaction required.

Features:
    - Continuous background monitoring (runs indefinitely)
    - Zero manual intervention required
    - Automatic CSV detection and processing
    - End-to-end ML pipeline execution
    - Automatic email reporting with attachments
    - Robust error handling and recovery
    - Production-ready logging and monitoring
    - Graceful error recovery without stopping

Usage:
    python hands_free_pipeline.py [--config-file config.yaml]
    
    The script will run continuously in the background, processing new CSV files
    automatically as they appear in the input folder.

Architecture:
    - Background monitoring service
    - Automatic file processing queue
    - Error recovery and retry mechanisms
    - Comprehensive logging and monitoring
    - Email notification system
"""

import argparse
import sys
import logging
import warnings
import time
import os
import smtplib
import signal
import threading
import queue
import yaml
import json
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple, Union
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import joblib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email import encoders
import hashlib
import traceback
import psutil
import schedule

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

# Default configuration
DEFAULT_CONFIG = {
    'monitoring': {
        'input_folder': 'input_data',
        'output_folder': 'output_data',
        'logs_folder': 'logs',
        'monitor_interval': 10,  # seconds
        'file_stability_delay': 5,  # seconds to wait for file to stabilize
        'max_retries': 3,
        'retry_delay': 60  # seconds between retries
    },
    'email': {
        'enabled': True,
        'smtp_server': 'smtp.gmail.com',
        'smtp_port': 587,
        'username': 'your_email@gmail.com',
        'password': 'your_app_password',
        'use_tls': True,
        'recipients': ['user@example.com'],
        'subject_prefix': 'Real Estate ML Pipeline'
    },
    'processing': {
        'max_concurrent_files': 2,
        'model_type': 'xgboost',
        'force_retrain': False,
        'shap_sample_size': 200,
        'enable_cross_validation': True
    },
    'logging': {
        'level': 'INFO',
        'max_log_files': 100,
        'log_rotation_days': 7
    }
}

# Global state
PROCESSED_FILES_LOG = "processed_files.json"
PROCESSING_QUEUE = queue.Queue()
SHUTDOWN_REQUESTED = False

# ============================================================================
# CONFIGURATION MANAGEMENT
# ============================================================================

class ConfigurationManager:
    """Manages configuration loading and validation."""
    
    def __init__(self, config_file: Optional[str] = None):
        """
        Initialize configuration manager.
        
        Args:
            config_file: Path to configuration file (optional)
        """
        self.config = DEFAULT_CONFIG.copy()
        self.config_file = config_file
        
        if config_file and Path(config_file).exists():
            self._load_config_file()
        
        self._validate_config()
        self._create_directories()
    
    def _load_config_file(self):
        """Load configuration from YAML file."""
        try:
            with open(self.config_file, 'r') as f:
                file_config = yaml.safe_load(f)
                if file_config:
                    self._deep_merge(self.config, file_config)
                    logging.info(f"Configuration loaded from: {self.config_file}")
        except Exception as e:
            logging.warning(f"Could not load config file {self.config_file}: {e}")
    
    def _deep_merge(self, base: dict, update: dict):
        """Deep merge two dictionaries."""
        for key, value in update.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                self._deep_merge(base[key], value)
            else:
                base[key] = value
    
    def _validate_config(self):
        """Validate configuration parameters."""
        required_folders = ['input_folder', 'output_folder', 'logs_folder']
        for folder in required_folders:
            if not self.config['monitoring'].get(folder):
                raise ValueError(f"Missing required configuration: monitoring.{folder}")
        
        if self.config['email']['enabled']:
            required_email = ['smtp_server', 'smtp_port', 'username', 'password']
            for param in required_email:
                if not self.config['email'].get(param):
                    raise ValueError(f"Missing required email configuration: {param}")
    
    def _create_directories(self):
        """Create necessary directories."""
        dirs_to_create = [
            self.config['monitoring']['input_folder'],
            self.config['monitoring']['output_folder'],
            self.config['monitoring']['logs_folder']
        ]
        
        for dir_path in dirs_to_create:
            Path(dir_path).mkdir(parents=True, exist_ok=True)
    
    def get(self, key_path: str, default: Any = None) -> Any:
        """
        Get configuration value using dot notation.
        
        Args:
            key_path: Configuration key path (e.g., 'monitoring.input_folder')
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key_path.split('.')
        value = self.config
        
        try:
            for key in keys:
                value = value[key]
            return value
        except (KeyError, TypeError):
            return default

# ============================================================================
# EMAIL REPORTING SYSTEM
# ============================================================================

class EmailReporter:
    """Handles automatic email reporting with attachments."""
    
    def __init__(self, config: ConfigurationManager):
        """
        Initialize email reporter.
        
        Args:
            config: Configuration manager instance
        """
        self.config = config
        self.logger = logging.getLogger("email_reporter")
        self.smtp_config = {
            'server': config.get('email.smtp_server'),
            'port': config.get('email.smtp_port'),
            'username': config.get('email.username'),
            'password': config.get('email.password'),
            'use_tls': config.get('email.use_tls', True)
        }
        
        if not config.get('email.enabled'):
            self.logger.info("Email reporting disabled")
            return
        
        self.logger.info("Email reporter initialized")
    
    def send_processing_report(self, 
                             filename: str,
                             processing_result: Dict[str, Any],
                             attachments: List[Tuple[str, str]]) -> bool:
        """
        Send processing completion report.
        
        Args:
            filename: Name of processed file
            processing_result: Processing results summary
            attachments: List of (file_path, display_name) tuples
            
        Returns:
            True if email sent successfully, False otherwise
        """
        if not self.config.get('email.enabled'):
            return True
        
        try:
            subject = f"{self.config.get('email.subject_prefix')}: {filename} - Processing Complete"
            
            body = self._generate_report_body(filename, processing_result)
            
            # Send to all configured recipients
            success_count = 0
            recipients = self.config.get('email.recipients', [])
            
            for recipient in recipients:
                if self._send_single_email(recipient, subject, body, attachments):
                    success_count += 1
            
            self.logger.info(f"Email reports sent to {success_count}/{len(recipients)} recipients")
            return success_count > 0
            
        except Exception as e:
            self.logger.error(f"Failed to send email report: {e}")
            return False
    
    def _generate_report_body(self, filename: str, processing_result: Dict[str, Any]) -> str:
        """Generate email body text."""
        body = f"""
Real Estate ML Pipeline - Processing Complete

File: {filename}
Processing Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Status: {'SUCCESS' if processing_result.get('success') else 'FAILED'}

Processing Summary:
- Records Processed: {processing_result.get('records_processed', 'N/A')}
- Predictions Generated: {processing_result.get('predictions_generated', 'N/A')}
- Processing Time: {processing_result.get('processing_time', 'N/A')}
- Model Used: {processing_result.get('model_type', 'N/A')}

Attachments:
"""
        
        for _, display_name in processing_result.get('attachments', []):
            body += f"- {display_name}\n"
        
        if processing_result.get('success'):
            body += "\nThe pipeline has successfully processed your data and generated predictions with SHAP analysis for model interpretability."
        else:
            body += f"\nProcessing failed with error: {processing_result.get('error', 'Unknown error')}"
        
        body += "\n\nBest regards,\nReal Estate ML Pipeline (Hands-Free Mode)"
        
        return body
    
    def _send_single_email(self, 
                          recipient: str,
                          subject: str,
                          body: str,
                          attachments: List[Tuple[str, str]]) -> bool:
        """Send email to a single recipient."""
        try:
            msg = MIMEMultipart()
            msg['From'] = self.smtp_config['username']
            msg['To'] = recipient
            msg['Subject'] = subject
            
            # Add body
            msg.attach(MIMEText(body, 'plain'))
            
            # Add attachments
            for file_path, display_name in attachments:
                if Path(file_path).exists():
                    with open(file_path, "rb") as attachment:
                        part = MIMEBase('application', 'octet-stream')
                        part.set_payload(attachment.read())
                    
                    encoders.encode_base64(part)
                    part.add_header(
                        'Content-Disposition',
                        f'attachment; filename= {display_name}'
                    )
                    msg.attach(part)
            
            # Send email
            with smtplib.SMTP(self.smtp_config['server'], self.smtp_config['port']) as server:
                if self.smtp_config['use_tls']:
                    server.starttls()
                server.login(self.smtp_config['username'], self.smtp_config['password'])
                server.send_message(msg)
            
            self.logger.info(f"Email sent successfully to {recipient}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to send email to {recipient}: {e}")
            return False

# ============================================================================
# AUTONOMOUS FILE MONITORING
# ============================================================================

class AutonomousFileMonitor:
    """Continuously monitors input folder for new CSV files."""
    
    def __init__(self, config: ConfigurationManager):
        """
        Initialize autonomous file monitor.
        
        Args:
            config: Configuration manager instance
        """
        self.config = config
        self.logger = logging.getLogger("file_monitor")
        self.input_folder = Path(config.get('monitoring.input_folder'))
        self.processed_files = self._load_processed_files()
        self.monitor_interval = config.get('monitoring.monitor_interval', 10)
        self.file_stability_delay = config.get('monitoring.file_stability_delay', 5)
        
        # Create input folder if it doesn't exist
        self.input_folder.mkdir(exist_ok=True)
        
        self.logger.info(f"File monitor initialized for: {self.input_folder}")
        self.logger.info(f"Monitor interval: {self.monitor_interval}s")
    
    def _load_processed_files(self) -> Dict[str, Dict[str, Any]]:
        """Load processed files tracking information."""
        log_file = Path(PROCESSED_FILES_LOG)
        if log_file.exists():
            try:
                with open(log_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                self.logger.warning(f"Could not load processed files log: {e}")
        return {}
    
    def _save_processed_files(self):
        """Save processed files tracking information."""
        try:
            with open(PROCESSED_FILES_LOG, 'w') as f:
                json.dump(self.processed_files, f, indent=2, default=str)
        except Exception as e:
            self.logger.error(f"Could not save processed files log: {e}")
    
    def get_new_csv_files(self) -> List[Path]:
        """
        Get list of new CSV files that haven't been processed.
        
        Returns:
            List of new CSV file paths
        """
        new_files = []
        
        if not self.input_folder.exists():
            return new_files
        
        for csv_file in self.input_folder.glob("*.csv"):
            file_id = self._get_file_id(csv_file)
            
            # Check if file is new (not processed before)
            if file_id not in self.processed_files:
                # Check if file is completely written and stable
                if self._is_file_stable(csv_file):
                    new_files.append(csv_file)
                    self.logger.info(f"New CSV file detected: {csv_file.name}")
        
        return new_files
    
    def _get_file_id(self, file_path: Path) -> str:
        """Generate unique file ID based on content and metadata."""
        try:
            stat = file_path.stat()
            # Use file size and modification time for ID
            content = f"{file_path.name}_{stat.st_size}_{stat.st_mtime}"
            return hashlib.md5(content.encode()).hexdigest()
        except Exception:
            # Fallback to filename if metadata unavailable
            return file_path.name
    
    def _is_file_stable(self, file_path: Path) -> bool:
        """
        Check if file is stable (not being written to).
        
        Args:
            file_path: Path to file to check
            
        Returns:
            True if file is stable, False otherwise
        """
        try:
            initial_size = file_path.stat().st_size
            time.sleep(self.file_stability_delay)
            final_size = file_path.stat().st_size
            
            return initial_size == final_size and initial_size > 0
            
        except Exception as e:
            self.logger.warning(f"Could not check file stability for {file_path}: {e}")
            return False
    
    def mark_file_processed(self, file_path: Path, processing_result: Dict[str, Any]):
        """
        Mark a file as processed with results.
        
        Args:
            file_path: Path to processed file
            processing_result: Processing results
        """
        file_id = self._get_file_id(file_path)
        
        self.processed_files[file_id] = {
            'filename': file_path.name,
            'file_path': str(file_path),
            'processed_at': datetime.now().isoformat(),
            'processing_result': processing_result,
            'file_size': file_path.stat().st_size if file_path.exists() else 0
        }
        
        self._save_processed_files()
        self.logger.info(f"Marked file as processed: {file_path.name}")

# ============================================================================
# AUTONOMOUS PIPELINE PROCESSOR
# ============================================================================

class AutonomousPipelineProcessor:
    """Processes CSV files through the complete ML pipeline autonomously."""
    
    def __init__(self, config: ConfigurationManager):
        """
        Initialize autonomous pipeline processor.
        
        Args:
            config: Configuration manager instance
        """
        self.config = config
        self.logger = logging.getLogger("pipeline_processor")
        
        # Initialize components
        self.model_registry = ModelRegistry()
        self.feature_engineer = FeatureEngineer()
        self.evaluator = ModelEvaluator()
        
        # Pipeline state
        self.trained_model = None
        self.model_metadata = None
        
        # Load existing model if available
        self._load_existing_model()
        
        self.logger.info("Autonomous pipeline processor initialized")
    
    def _load_existing_model(self):
        """Load existing pre-trained model if available."""
        try:
            if MODEL_SAVE_PATH.exists() and METADATA_SAVE_PATH.exists():
                self.trained_model = joblib.load(MODEL_SAVE_PATH)
                self.model_metadata = joblib.load(METADATA_SAVE_PATH)
                self.logger.info("Loaded existing pre-trained model")
            else:
                self.logger.info("No existing model found, will train new one")
        except Exception as e:
            self.logger.warning(f"Could not load existing model: {e}")
    
    def _train_model_if_needed(self, data_path: str) -> bool:
        """
        Train model if needed.
        
        Args:
            data_path: Path to training data
            
        Returns:
            True if model training successful, False otherwise
        """
        try:
            if (self.config.get('processing.force_retrain') or 
                self.trained_model is None):
                self.logger.info("Training new model...")
                
                # Initialize training pipeline
                training_pipeline = TrainingPipeline(data_path)
                
                # Run complete training pipeline
                training_results = training_pipeline.run_complete_pipeline(
                    model_names=[self.config.get('processing.model_type', 'xgboost')],
                    validation_split=True,
                    save_results=True
                )
                
                # Load the trained model
                self._load_existing_model()
                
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
    
    def process_csv_file(self, csv_file: Path) -> Dict[str, Any]:
        """
        Process a single CSV file through the complete pipeline.
        
        Args:
            csv_file: Path to CSV file to process
            
        Returns:
            Dictionary containing processing results
        """
        start_time = datetime.now()
        processing_result = {
            'success': False,
            'error': None,
            'processing_time': None,
            'records_processed': 0,
            'predictions_generated': 0,
            'model_type': self.config.get('processing.model_type', 'xgboost'),
            'attachments': [],
            'output_files': {}
        }
        
        try:
            self.logger.info(f"Starting autonomous processing of: {csv_file.name}")
            
            # Step 1: Load and preprocess data
            self.logger.info("Step 1: Loading and preprocessing data...")
            data_loader = RealEstateDataLoader(str(csv_file))
            df = data_loader.load_data()
            
            # Validate data quality
            is_valid, validation_report = data_loader.validate_data()
            if not is_valid:
                self.logger.warning(f"Data validation warnings: {validation_report}")
            
            # Handle missing values and remove duplicates
            df = data_loader.handle_missing_values()
            df = data_loader.remove_duplicates()
            self.logger.info(f"Data preprocessing completed. Shape: {df.shape}")
            
            # Step 2: Apply feature engineering
            self.logger.info("Step 2: Applying feature engineering...")
            df_engineered = self.feature_engineer.engineer_features(df)
            self.logger.info("Feature engineering completed")
            
            # Step 3: Train model if needed
            if not self._train_model_if_needed(str(csv_file)):
                raise RuntimeError("Model training failed")
            
            # Step 4: Generate predictions
            self.logger.info("Step 3: Generating predictions...")
            
            # Prepare features for prediction
            if TARGET_COLUMN in df_engineered.columns:
                X_pred = df_engineered.drop(columns=[TARGET_COLUMN])
            else:
                X_pred = df_engineered
            
            # Generate predictions
            predictions = self.trained_model.predict(X_pred)
            self.logger.info(f"Predictions generated successfully. Shape: {predictions.shape}")
            
            # Step 5: Perform SHAP analysis
            self.logger.info("Step 4: Performing SHAP analysis...")
            shap_results = self.evaluator.perform_shap_analysis(
                model=self.trained_model,
                X=X_pred,
                sample_size=min(self.config.get('processing.shap_sample_size', 200), len(X_pred))
            )
            
            # Step 6: Generate outputs
            self.logger.info("Step 5: Generating outputs...")
            
            # Create output filename base
            output_base = csv_file.stem
            output_folder = Path(self.config.get('monitoring.output_folder'))
            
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
            self.logger.info(f"Predictions saved to: {predictions_csv}")
            
            # Save SHAP plot
            shap_plot_path = output_folder / f"{output_base}_shap.png"
            if shap_results:
                self.evaluator.plot_shap_summary(
                    shap_values=shap_results['shap_values'],
                    X=X_pred,
                    save_path=str(shap_plot_path)
                )
                self.logger.info(f"SHAP plot saved to: {shap_plot_path}")
            
            # Generate summary statistics
            summary_path = output_folder / f"{output_base}_summary.txt"
            self._generate_summary(
                summary_path, csv_file.name, df_engineered, predictions, 
                shap_results, start_time
            )
            self.logger.info(f"Summary saved to: {summary_path}")
            
            # Update processing result
            processing_result.update({
                'success': True,
                'records_processed': len(df_engineered),
                'predictions_generated': len(predictions),
                'processing_time': str(datetime.now() - start_time),
                'attachments': [
                    (str(predictions_csv), f"{output_base}_predictions.csv"),
                    (str(shap_plot_path), f"{output_base}_shap.png"),
                    (str(summary_path), f"{output_base}_summary.txt")
                ],
                'output_files': {
                    'predictions': str(predictions_csv),
                    'shap_plot': str(shap_plot_path),
                    'summary': str(summary_path)
                }
            })
            
            self.logger.info(f"Autonomous processing completed successfully in {processing_result['processing_time']}")
            
        except Exception as e:
            error_msg = f"Processing failed: {str(e)}"
            self.logger.error(error_msg)
            processing_result.update({
                'success': False,
                'error': error_msg,
                'processing_time': str(datetime.now() - start_time)
            })
        
        return processing_result
    
    def _generate_summary(self, 
                         summary_path: Path,
                         filename: str,
                         data: pd.DataFrame,
                         predictions: np.ndarray,
                         shap_results: Dict[str, Any],
                         start_time: datetime):
        """Generate summary statistics file."""
        try:
            with open(summary_path, 'w') as f:
                f.write("Real Estate Price Prediction Results Summary\n")
                f.write("=" * 50 + "\n\n")
                f.write(f"Input File: {filename}\n")
                f.write(f"Processing Date: {start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Model: {self.config.get('processing.model_type', 'xgboost')}\n")
                f.write(f"Processing Mode: Autonomous (Hands-Free)\n\n")
                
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
                f.write(f"Autonomous processing completed without human intervention.\n")
                
        except Exception as e:
            self.logger.error(f"Failed to generate summary: {e}")

# ============================================================================
# BACKGROUND PROCESSING SERVICE
# ============================================================================

class BackgroundProcessingService:
    """Background service that processes files automatically."""
    
    def __init__(self, config: ConfigurationManager):
        """
        Initialize background processing service.
        
        Args:
            config: Configuration manager instance
        """
        self.config = config
        self.logger = logging.getLogger("background_service")
        self.max_concurrent = config.get('processing.max_concurrent_files', 2)
        self.processing_threads = []
        self.shutdown_event = threading.Event()
        
        # Initialize components
        self.file_monitor = AutonomousFileMonitor(config)
        self.pipeline_processor = AutonomousPipelineProcessor(config)
        self.email_reporter = EmailReporter(config)
        
        self.logger.info("Background processing service initialized")
    
    def start(self):
        """Start the background processing service."""
        self.logger.info("Starting background processing service...")
        self.logger.info("Service will run continuously in the background")
        self.logger.info("Press Ctrl+C to stop")
        
        # Start monitoring thread
        monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        monitor_thread.start()
        
        # Start processing threads
        for i in range(self.max_concurrent):
            thread = threading.Thread(target=self._processing_worker, args=(i,), daemon=True)
            thread.start()
            self.processing_threads.append(thread)
        
        try:
            # Main loop - keep service running
            while not self.shutdown_event.is_set():
                time.sleep(1)
                
        except KeyboardInterrupt:
            self.logger.info("Shutdown requested...")
            self.shutdown_event.set()
            
            # Wait for processing threads to finish
            for thread in self.processing_threads:
                thread.join(timeout=10)
            
            self.logger.info("Background processing service stopped")
    
    def _monitor_loop(self):
        """Main monitoring loop that detects new files."""
        while not self.shutdown_event.is_set():
            try:
                # Check for new CSV files
                new_files = self.file_monitor.get_new_csv_files()
                
                if new_files:
                    self.logger.info(f"Found {len(new_files)} new CSV file(s)")
                    
                    # Add files to processing queue
                    for csv_file in new_files:
                        if not self.shutdown_event.is_set():
                            PROCESSING_QUEUE.put(csv_file)
                            self.logger.info(f"Queued for processing: {csv_file.name}")
                
                # Wait before next check
                time.sleep(self.config.get('monitoring.monitor_interval', 10))
                
            except Exception as e:
                self.logger.error(f"Error in monitoring loop: {e}")
                time.sleep(30)  # Wait longer on error
    
    def _processing_worker(self, worker_id: int):
        """Worker thread that processes files from the queue."""
        self.logger.info(f"Processing worker {worker_id} started")
        
        while not self.shutdown_event.is_set():
            try:
                # Get file from queue (with timeout for shutdown check)
                try:
                    csv_file = PROCESSING_QUEUE.get(timeout=1)
                except queue.Empty:
                    continue
                
                self.logger.info(f"Worker {worker_id} processing: {csv_file.name}")
                
                # Process the file
                processing_result = self.pipeline_processor.process_csv_file(csv_file)
                
                # Mark as processed
                self.file_monitor.mark_file_processed(csv_file, processing_result)
                
                # Send email report
                if processing_result.get('success'):
                    self.email_reporter.send_processing_report(
                        csv_file.name, processing_result, processing_result.get('attachments', [])
                    )
                    self.logger.info(f"Worker {worker_id} completed: {csv_file.name}")
                else:
                    self.logger.error(f"Worker {worker_id} failed: {csv_file.name}")
                
                # Mark task as done
                PROCESSING_QUEUE.task_done()
                
            except Exception as e:
                self.logger.error(f"Worker {worker_id} error: {e}")
                time.sleep(5)  # Brief pause on error
        
        self.logger.info(f"Processing worker {worker_id} stopped")

# ============================================================================
# SYSTEM MONITORING AND HEALTH CHECKS
# ============================================================================

class SystemMonitor:
    """Monitors system health and performance."""
    
    def __init__(self, config: ConfigurationManager):
        """
        Initialize system monitor.
        
        Args:
            config: Configuration manager instance
        """
        self.config = config
        self.logger = logging.getLogger("system_monitor")
        self.start_time = datetime.now()
        
        # Schedule health checks
        schedule.every(30).minutes.do(self._health_check)
        schedule.every(1).hours.do(self._performance_report)
        
        self.logger.info("System monitor initialized")
    
    def start_monitoring(self):
        """Start system monitoring."""
        self.logger.info("Starting system monitoring...")
        
        # Start monitoring thread
        monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        monitor_thread.start()
    
    def _monitor_loop(self):
        """Main monitoring loop."""
        while not SHUTDOWN_REQUESTED:
            try:
                schedule.run_pending()
                time.sleep(60)  # Check every minute
            except Exception as e:
                self.logger.error(f"Error in monitoring loop: {e}")
                time.sleep(300)  # Wait 5 minutes on error
    
    def _health_check(self):
        """Perform system health check."""
        try:
            # Check disk space
            disk_usage = psutil.disk_usage('/')
            disk_percent = disk_usage.percent
            
            if disk_percent > 90:
                self.logger.warning(f"Disk usage high: {disk_percent:.1f}%")
            else:
                self.logger.info(f"Disk usage: {disk_percent:.1f}%")
            
            # Check memory usage
            memory = psutil.virtual_memory()
            memory_percent = memory.percent
            
            if memory_percent > 80:
                self.logger.warning(f"Memory usage high: {memory_percent:.1f}%")
            else:
                self.logger.info(f"Memory usage: {memory_percent:.1f}%")
            
            # Check CPU usage
            cpu_percent = psutil.cpu_percent(interval=1)
            if cpu_percent > 80:
                self.logger.warning(f"CPU usage high: {cpu_percent:.1f}%")
            
        except Exception as e:
            self.logger.error(f"Health check failed: {e}")
    
    def _performance_report(self):
        """Generate performance report."""
        try:
            uptime = datetime.now() - self.start_time
            self.logger.info(f"System uptime: {uptime}")
            
            # Log queue status
            queue_size = PROCESSING_QUEUE.qsize()
            self.logger.info(f"Processing queue size: {queue_size}")
            
        except Exception as e:
            self.logger.error(f"Performance report failed: {e}")

# ============================================================================
# SIGNAL HANDLING AND GRACEFUL SHUTDOWN
# ============================================================================

def signal_handler(signum, frame):
    """Handle shutdown signals gracefully."""
    global SHUTDOWN_REQUESTED
    SHUTDOWN_REQUESTED = True
    print("\n🔄 Shutdown requested. Waiting for current operations to complete...")
    print("Press Ctrl+C again to force exit.")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function."""
    global SHUTDOWN_REQUESTED
    
    try:
        # Parse arguments
        parser = argparse.ArgumentParser(
            description="Real Estate ML Pipeline - Hands-Free Autonomous Mode",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog="""
This script runs continuously in the background, automatically processing new CSV files
as they appear in the input folder. No manual intervention is required.

Examples:
    # Run with default configuration
    python hands_free_pipeline.py
    
    # Run with custom configuration file
    python hands_free_pipeline.py --config-file my_config.yaml
    
    # The script will run indefinitely until stopped with Ctrl+C
            """
        )
        
        parser.add_argument(
            '--config-file', '-c',
            help='Path to configuration file (YAML format)'
        )
        
        args = parser.parse_args()
        
        # Set up signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)
        
        # Load configuration
        config = ConfigurationManager(args.config_file)
        
        # Set up logging
        log_level = getattr(logging, config.get('logging.level', 'INFO'))
        logging.basicConfig(
            level=log_level,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(f"{config.get('monitoring.logs_folder')}/hands_free_pipeline.log"),
                logging.StreamHandler()
            ]
        )
        
        # Log startup information
        logging.info("=" * 80)
        logging.info("Real Estate ML Pipeline - Hands-Free Autonomous Mode")
        logging.info("=" * 80)
        logging.info("Starting fully autonomous pipeline with zero manual intervention")
        logging.info(f"Input folder: {config.get('monitoring.input_folder')}")
        logging.info(f"Output folder: {config.get('monitoring.output_folder')}")
        logging.info(f"Logs folder: {config.get('monitoring.logs_folder')}")
        logging.info(f"Email reporting: {'Enabled' if config.get('email.enabled') else 'Disabled'}")
        logging.info("=" * 80)
        
        # Initialize and start system monitor
        system_monitor = SystemMonitor(config)
        system_monitor.start_monitoring()
        
        # Initialize and start background processing service
        processing_service = BackgroundProcessingService(config)
        
        # Start the service (this will run indefinitely)
        processing_service.start()
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Hands-free pipeline stopped by user")
        sys.exit(130)
    except Exception as e:
        print(f"\n❌ Hands-free pipeline error: {e}")
        logging.error(f"Fatal error: {e}")
        logging.error(traceback.format_exc())
        sys.exit(1)

if __name__ == "__main__":
    main()