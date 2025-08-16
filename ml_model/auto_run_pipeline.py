#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Real Estate ML Pipeline - Automated Execution Script

A fully automated, production-ready script that monitors input folders for new CSV files
and automatically processes them through the complete ML pipeline. Features include:
- Automatic CSV detection and processing
- End-to-end pipeline execution
- Email reporting capabilities
- Continuous monitoring and processing
- Comprehensive output organization

Usage:
    python auto_run_pipeline.py --input-folder input_data/ --output-folder output_data/ --train --verbose --email

Features:
    - File system monitoring for new CSV files
    - Automatic data processing and model training
    - SHAP analysis and visualization
    - Email reporting with attachments
    - Robust error handling and logging
    - Production-ready scalability
"""

import argparse
import sys
import logging
import warnings
import time
import os
import smtplib
import email
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import joblib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email import encoders
import threading
import queue
import hashlib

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

# Default directories
DEFAULT_INPUT_FOLDER = "input_data"
DEFAULT_OUTPUT_FOLDER = "output_data"
DEFAULT_LOGS_FOLDER = "logs"

# Email configuration (can be overridden in config.py)
DEFAULT_SMTP_CONFIG = {
    'server': 'smtp.gmail.com',
    'port': 587,
    'username': 'your_email@gmail.com',
    'password': 'your_app_password',
    'use_tls': True
}

# File monitoring settings
MONITOR_INTERVAL = 5  # seconds
PROCESSED_FILES_LOG = "processed_files.txt"

# ============================================================================
# EMAIL UTILITIES
# ============================================================================

class EmailReporter:
    """Handles email reporting functionality."""
    
    def __init__(self, smtp_config: Dict[str, Any]):
        """
        Initialize email reporter.
        
        Args:
            smtp_config: SMTP configuration dictionary
        """
        self.smtp_config = smtp_config
        self.logger = logging.getLogger("email_reporter")
        
    def send_report(self, 
                   recipient: str,
                   subject: str,
                   body: str,
                   attachments: List[Tuple[str, str]] = None) -> bool:
        """
        Send email report with optional attachments.
        
        Args:
            recipient: Email recipient
            subject: Email subject
            body: Email body text
            attachments: List of (file_path, display_name) tuples
            
        Returns:
            True if email sent successfully, False otherwise
        """
        try:
            # Create message
            msg = MIMEMultipart()
            msg['From'] = self.smtp_config['username']
            msg['To'] = recipient
            msg['Subject'] = subject
            
            # Add body
            msg.attach(MIMEText(body, 'plain'))
            
            # Add attachments
            if attachments:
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
                        self.logger.info(f"Attached: {display_name}")
            
            # Send email
            with smtplib.SMTP(self.smtp_config['server'], self.smtp_config['port']) as server:
                if self.smtp_config['use_tls']:
                    server.starttls()
                server.login(self.smtp_config['username'], self.smtp_config['password'])
                server.send_message(msg)
            
            self.logger.info(f"Email sent successfully to {recipient}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to send email: {e}")
            return False

# ============================================================================
# FILE MONITORING
# ============================================================================

class FileMonitor:
    """Monitors input folder for new CSV files."""
    
    def __init__(self, input_folder: str, processed_files_log: str):
        """
        Initialize file monitor.
        
        Args:
            input_folder: Folder to monitor
            processed_files_log: Log file for processed files
        """
        self.input_folder = Path(input_folder)
        self.processed_files_log = Path(processed_files_log)
        self.logger = logging.getLogger("file_monitor")
        self.processed_files = self._load_processed_files()
        
        # Create input folder if it doesn't exist
        self.input_folder.mkdir(exist_ok=True)
        
    def _load_processed_files(self) -> set:
        """Load list of previously processed files."""
        if self.processed_files_log.exists():
            try:
                with open(self.processed_files_log, 'r') as f:
                    return set(line.strip() for line in f if line.strip())
            except Exception as e:
                self.logger.warning(f"Could not load processed files log: {e}")
        return set()
    
    def _save_processed_files(self):
        """Save list of processed files."""
        try:
            with open(self.processed_files_log, 'w') as f:
                for file_path in sorted(self.processed_files):
                    f.write(f"{file_path}\n")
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
            # Check if file is new (not processed before)
            if str(csv_file) not in self.processed_files:
                # Check if file is completely written (not being written to)
                try:
                    # Get file size and wait a bit to ensure it's complete
                    initial_size = csv_file.stat().st_size
                    time.sleep(1)
                    final_size = csv_file.stat().st_size
                    
                    if initial_size == final_size and initial_size > 0:
                        new_files.append(csv_file)
                        self.logger.info(f"New CSV file detected: {csv_file}")
                    else:
                        self.logger.debug(f"File {csv_file} is still being written to")
                        
                except Exception as e:
                    self.logger.warning(f"Could not check file {csv_file}: {e}")
        
        return new_files
    
    def mark_file_processed(self, file_path: Path):
        """Mark a file as processed."""
        self.processed_files.add(str(file_path))
        self._save_processed_files()
        self.logger.info(f"Marked file as processed: {file_path}")

# ============================================================================
# AUTOMATED PIPELINE PROCESSOR
# ============================================================================

class AutomatedPipelineProcessor:
    """Processes CSV files through the complete ML pipeline."""
    
    def __init__(self, 
                 input_folder: str,
                 output_folder: str,
                 logs_folder: str,
                 force_train: bool = False,
                 email_reporter: Optional[EmailReporter] = None):
        """
        Initialize the automated pipeline processor.
        
        Args:
            input_folder: Input folder path
            output_folder: Output folder path
            logs_folder: Logs folder path
            force_train: Force model retraining
            email_reporter: Optional email reporter instance
        """
        self.input_folder = Path(input_folder)
        self.output_folder = Path(output_folder)
        self.logs_folder = Path(logs_folder)
        self.force_train = force_train
        self.email_reporter = email_reporter
        
        # Create necessary directories
        self.output_folder.mkdir(exist_ok=True)
        self.logs_folder.mkdir(exist_ok=True)
        
        # Initialize components
        self.model_registry = ModelRegistry()
        self.feature_engineer = FeatureEngineer()
        self.evaluator = ModelEvaluator()
        
        # Pipeline state
        self.trained_model = None
        self.model_metadata = None
        
        # Load existing model if available
        self._load_existing_model()
        
    def _load_existing_model(self):
        """Load existing pre-trained model if available."""
        try:
            if MODEL_SAVE_PATH.exists() and METADATA_SAVE_PATH.exists():
                self.trained_model = joblib.load(MODEL_SAVE_PATH)
                self.model_metadata = joblib.load(METADATA_SAVE_PATH)
                logging.info("Loaded existing pre-trained model")
            else:
                logging.info("No existing model found, will train new one")
        except Exception as e:
            logging.warning(f"Could not load existing model: {e}")
    
    def _train_model_if_needed(self, data_path: str) -> bool:
        """
        Train model if needed.
        
        Args:
            data_path: Path to training data
            
        Returns:
            True if model training successful, False otherwise
        """
        try:
            if self.force_train or self.trained_model is None:
                logging.info("Training new model...")
                
                # Initialize training pipeline
                training_pipeline = TrainingPipeline(data_path)
                
                # Run complete training pipeline
                training_results = training_pipeline.run_complete_pipeline(
                    model_names=['xgboost'],  # Default to XGBoost
                    validation_split=True,
                    save_results=True
                )
                
                # Load the trained model
                self._load_existing_model()
                
                if self.trained_model is None:
                    raise RuntimeError("Failed to load trained model after training")
                
                logging.info("Model training completed successfully")
                return True
            else:
                logging.info("Using existing pre-trained model")
                return True
                
        except Exception as e:
            logging.error(f"Model training failed: {e}")
            return False
    
    def process_csv_file(self, csv_file: Path) -> bool:
        """
        Process a single CSV file through the complete pipeline.
        
        Args:
            csv_file: Path to CSV file to process
            
        Returns:
            True if processing successful, False otherwise
        """
        start_time = datetime.now()
        file_logger = self._setup_file_logger(csv_file)
        
        try:
            file_logger.info("=" * 60)
            file_logger.info(f"Starting processing of: {csv_file.name}")
            file_logger.info("=" * 60)
            
            # Step 1: Load and preprocess data
            file_logger.info("Step 1: Loading and preprocessing data...")
            data_loader = RealEstateDataLoader(str(csv_file))
            df = data_loader.load_data()
            
            # Validate data quality
            is_valid, validation_report = data_loader.validate_data()
            if not is_valid:
                file_logger.warning(f"Data validation warnings: {validation_report}")
            
            # Handle missing values and remove duplicates
            df = data_loader.handle_missing_values()
            df = data_loader.remove_duplicates()
            file_logger.info(f"Data preprocessing completed. Shape: {df.shape}")
            
            # Step 2: Apply feature engineering
            file_logger.info("Step 2: Applying feature engineering...")
            df_engineered = self.feature_engineer.engineer_features(df)
            file_logger.info("Feature engineering completed")
            
            # Step 3: Train model if needed
            if not self._train_model_if_needed(str(csv_file)):
                return False
            
            # Step 4: Generate predictions
            file_logger.info("Step 3: Generating predictions...")
            
            # Prepare features for prediction
            if TARGET_COLUMN in df_engineered.columns:
                X_pred = df_engineered.drop(columns=[TARGET_COLUMN])
            else:
                X_pred = df_engineered
            
            # Generate predictions
            predictions = self.trained_model.predict(X_pred)
            file_logger.info(f"Predictions generated successfully. Shape: {predictions.shape}")
            
            # Step 5: Perform SHAP analysis
            file_logger.info("Step 4: Performing SHAP analysis...")
            shap_results = self.evaluator.perform_shap_analysis(
                model=self.trained_model,
                X=X_pred,
                sample_size=min(200, len(X_pred))
            )
            
            # Step 6: Generate outputs
            file_logger.info("Step 5: Generating outputs...")
            
            # Create output filename base
            output_base = csv_file.stem
            
            # Save predictions CSV
            output_df = df_engineered.copy()
            output_df['predicted_price'] = predictions
            
            # Add SHAP values for top features
            if shap_results and 'feature_names' in shap_results:
                feature_names = shap_results['feature_names']
                for i, feature in enumerate(feature_names[:5]):
                    if feature in output_df.columns:
                        output_df[f'{feature}_importance'] = shap_results['shap_values'][:, i]
            
            predictions_csv = self.output_folder / f"{output_base}_predictions.csv"
            output_df.to_csv(predictions_csv, index=False)
            file_logger.info(f"Predictions saved to: {predictions_csv}")
            
            # Save SHAP plot
            shap_plot_path = self.output_folder / f"{output_base}_shap.png"
            if shap_results:
                self.evaluator.plot_shap_summary(
                    shap_values=shap_results['shap_values'],
                    X=X_pred,
                    save_path=str(shap_plot_path)
                )
                file_logger.info(f"SHAP plot saved to: {shap_plot_path}")
            
            # Generate summary statistics
            summary_path = self.output_folder / f"{output_base}_summary.txt"
            self._generate_summary(
                summary_path, csv_file.name, df_engineered, predictions, 
                shap_results, start_time
            )
            file_logger.info(f"Summary saved to: {summary_path}")
            
            # Step 7: Send email report if configured
            if self.email_reporter:
                self._send_email_report(
                    csv_file.name, predictions_csv, shap_plot_path, summary_path
                )
            
            processing_time = datetime.now() - start_time
            file_logger.info(f"Processing completed successfully in {processing_time}")
            file_logger.info("=" * 60)
            
            return True
            
        except Exception as e:
            file_logger.error(f"Processing failed: {e}")
            return False
    
    def _setup_file_logger(self, csv_file: Path) -> logging.Logger:
        """Set up logger for specific file processing."""
        log_file = self.logs_folder / f"{csv_file.stem}.log"
        
        # Create file handler
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)
        
        # Create formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(formatter)
        
        # Create logger
        logger = logging.getLogger(f"file_processor_{csv_file.stem}")
        logger.setLevel(logging.INFO)
        logger.addHandler(file_handler)
        
        return logger
    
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
                f.write(f"Model: XGBoost (Auto-selected)\n\n")
                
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
                
        except Exception as e:
            logging.error(f"Failed to generate summary: {e}")
    
    def _send_email_report(self, 
                          filename: str,
                          predictions_csv: Path,
                          shap_plot: Path,
                          summary_path: Path):
        """Send email report with attachments."""
        try:
            subject = f"Real Estate ML Pipeline Results: {filename}"
            body = f"""
Real Estate Price Prediction Pipeline Results

File Processed: {filename}
Processing Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

Attachments:
- Predictions CSV: {predictions_csv.name}
- SHAP Analysis Plot: {shap_plot.name}
- Summary Report: {summary_path.name}

The pipeline has successfully processed your data and generated predictions with SHAP analysis for model interpretability.

Best regards,
Real Estate ML Pipeline
            """
            
            attachments = [
                (str(predictions_csv), f"{filename}_predictions.csv"),
                (str(shap_plot), f"{filename}_shap.png"),
                (str(summary_path), f"{filename}_summary.txt")
            ]
            
            # Send to a default recipient (you can modify this)
            recipient = "user@example.com"  # Change this to your email
            
            self.email_reporter.send_report(
                recipient=recipient,
                subject=subject,
                body=body,
                attachments=attachments
            )
            
        except Exception as e:
            logging.error(f"Failed to send email report: {e}")

# ============================================================================
# MAIN AUTOMATION CLASS
# ============================================================================

class RealEstatePipelineAutomation:
    """Main automation class that orchestrates the complete automated pipeline."""
    
    def __init__(self, 
                 input_folder: str,
                 output_folder: str,
                 logs_folder: str,
                 force_train: bool = False,
                 enable_email: bool = False,
                 smtp_config: Optional[Dict[str, Any]] = None):
        """
        Initialize the automation system.
        
        Args:
            input_folder: Input folder to monitor
            output_folder: Output folder for results
            logs_folder: Logs folder
            force_train: Force model retraining
            enable_email: Enable email reporting
            smtp_config: SMTP configuration
        """
        self.input_folder = input_folder
        self.output_folder = output_folder
        self.logs_folder = logs_folder
        self.force_train = force_train
        self.enable_email = enable_email
        
        # Set up logging
        self.logger = self._setup_main_logger()
        
        # Initialize components
        self.file_monitor = FileMonitor(input_folder, PROCESSED_FILES_LOG)
        
        # Initialize email reporter if enabled
        self.email_reporter = None
        if enable_email:
            smtp_config = smtp_config or DEFAULT_SMTP_CONFIG
            self.email_reporter = EmailReporter(smtp_config)
            self.logger.info("Email reporting enabled")
        
        # Initialize pipeline processor
        self.pipeline_processor = AutomatedPipelineProcessor(
            input_folder=input_folder,
            output_folder=output_folder,
            logs_folder=logs_folder,
            force_train=force_train,
            email_reporter=self.email_reporter
        )
        
        self.logger.info("Real Estate Pipeline Automation initialized")
        self.logger.info(f"Monitoring folder: {input_folder}")
        self.logger.info(f"Output folder: {output_folder}")
        self.logger.info(f"Logs folder: {logs_folder}")
    
    def _setup_main_logger(self) -> logging.Logger:
        """Set up main logger."""
        # Create main log file
        main_log_file = Path(self.logs_folder) / "automation.log"
        
        # Create formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        
        # Create file handler
        file_handler = logging.FileHandler(main_log_file)
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(formatter)
        
        # Create console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(formatter)
        
        # Create logger
        logger = logging.getLogger("pipeline_automation")
        logger.setLevel(logging.INFO)
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        
        return logger
    
    def run_continuous_monitoring(self):
        """Run continuous monitoring and processing."""
        self.logger.info("Starting continuous monitoring...")
        self.logger.info("Press Ctrl+C to stop")
        
        try:
            while True:
                # Check for new CSV files
                new_files = self.file_monitor.get_new_csv_files()
                
                if new_files:
                    self.logger.info(f"Found {len(new_files)} new CSV file(s)")
                    
                    for csv_file in new_files:
                        try:
                            self.logger.info(f"Processing: {csv_file.name}")
                            
                            # Process the file
                            success = self.pipeline_processor.process_csv_file(csv_file)
                            
                            if success:
                                # Mark as processed
                                self.file_monitor.mark_file_processed(csv_file)
                                self.logger.info(f"Successfully processed: {csv_file.name}")
                            else:
                                self.logger.error(f"Failed to process: {csv_file.name}")
                                
                        except Exception as e:
                            self.logger.error(f"Error processing {csv_file.name}: {e}")
                
                # Wait before next check
                time.sleep(MONITOR_INTERVAL)
                
        except KeyboardInterrupt:
            self.logger.info("Monitoring stopped by user")
        except Exception as e:
            self.logger.error(f"Monitoring error: {e}")
            raise

# ============================================================================
# COMMAND LINE INTERFACE
# ============================================================================

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Real Estate ML Pipeline Automation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic monitoring with default folders
    python auto_run_pipeline.py
    
    # Custom folders with training
    python auto_run_pipeline.py --input-folder data/ --output-folder results/ --train
    
    # Full automation with email reporting
    python auto_run_pipeline.py --train --verbose --email
    
    # Custom SMTP settings
    python auto_run_pipeline.py --email --smtp-server smtp.company.com --smtp-port 587
        """
    )
    
    parser.add_argument(
        '--input-folder', '-i',
        default=DEFAULT_INPUT_FOLDER,
        help=f'Input folder to monitor (default: {DEFAULT_INPUT_FOLDER})'
    )
    
    parser.add_argument(
        '--output-folder', '-o',
        default=DEFAULT_OUTPUT_FOLDER,
        help=f'Output folder for results (default: {DEFAULT_OUTPUT_FOLDER})'
    )
    
    parser.add_argument(
        '--logs-folder', '-l',
        default=DEFAULT_LOGS_FOLDER,
        help=f'Logs folder (default: {DEFAULT_LOGS_FOLDER})'
    )
    
    parser.add_argument(
        '--train', '-t',
        action='store_true',
        help='Force model retraining even if pre-trained model exists'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable detailed logging'
    )
    
    parser.add_argument(
        '--email', '-e',
        action='store_true',
        help='Enable email reporting'
    )
    
    # SMTP configuration options
    parser.add_argument(
        '--smtp-server',
        help='SMTP server address'
    )
    
    parser.add_argument(
        '--smtp-port',
        type=int,
        help='SMTP server port'
    )
    
    parser.add_argument(
        '--smtp-username',
        help='SMTP username/email'
    )
    
    parser.add_argument(
        '--smtp-password',
        help='SMTP password/app password'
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
        
        # Prepare SMTP configuration
        smtp_config = None
        if args.email:
            smtp_config = DEFAULT_SMTP_CONFIG.copy()
            
            # Override with command line arguments
            if args.smtp_server:
                smtp_config['server'] = args.smtp_server
            if args.smtp_port:
                smtp_config['port'] = args.smtp_port
            if args.smtp_username:
                smtp_config['username'] = args.smtp_username
            if args.smtp_password:
                smtp_config['password'] = args.smtp_password
        
        # Initialize automation system
        automation = RealEstatePipelineAutomation(
            input_folder=args.input_folder,
            output_folder=args.output_folder,
            logs_folder=args.logs_folder,
            force_train=args.train,
            enable_email=args.email,
            smtp_config=smtp_config
        )
        
        # Start continuous monitoring
        automation.run_continuous_monitoring()
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Automation stopped by user")
        sys.exit(130)
    except Exception as e:
        print(f"\n❌ Automation error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
