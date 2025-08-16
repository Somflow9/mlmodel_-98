# Real Estate Price Prediction ML Pipeline

A comprehensive, production-ready machine learning pipeline for predicting residential property prices in Indian Tier 1 and Tier 2 cities. This project demonstrates best practices in ML pipeline development with clean, modular code, comprehensive logging, and robust error handling.

## 🏗️ Project Overview

This ML pipeline is designed to:
- **Load and preprocess** real estate datasets
- **Engineer features** including location premium, property age, and builder credibility
- **Train multiple models** (Random Forest, XGBoost, Linear Regression, etc.)
- **Evaluate performance** with comprehensive metrics and SHAP analysis
- **Export trained models** for production use

## 🚀 Key Features

- **Modular Architecture**: Clean separation of concerns with dedicated modules
- **Production Ready**: Comprehensive logging, error handling, and configuration management
- **Multiple Algorithms**: Support for various regression models with hyperparameter tuning
- **Model Interpretability**: SHAP analysis for understanding feature importance
- **Comprehensive Evaluation**: Multiple metrics (RMSE, MAE, R², MAPE) and visualizations
- **Flexible Configuration**: Centralized configuration with easy customization
- **Command Line Interface**: Easy-to-use CLI for running the complete pipeline

## 📁 Project Structure

```
ml_model/
├── config.py              # Centralized configuration and constants
├── utils.py               # Utility functions and helpers
├── data_loader.py         # Data loading and validation
├── features.py            # Feature engineering and preprocessing
├── model.py               # Model definitions and training
├── train.py               # Complete training pipeline
├── evaluate.py            # Model evaluation and analysis
├── main.py                # Main pipeline orchestration
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## 🛠️ Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. **Clone or download the project files**

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Verify installation**:
   ```bash
   python -c "import pandas, sklearn, xgboost; print('All packages installed successfully!')"
   ```

## 📊 Data Requirements

The pipeline expects a CSV file with the following structure:

### Required Columns
- `city`: City name (e.g., "Mumbai", "Delhi")
- `property_type`: Type of property (e.g., "Apartment", "House")
- `furnishing`: Furnishing status (e.g., "Furnished", "Semi-furnished")
- `total_price`: Target variable - property price in INR

### Optional Columns (Enhance Model Performance)
- `year_built`: Year the property was built
- `price_per_sqft`: Price per square foot
- `builder`: Builder/developer name

### Sample Data Format
```csv
city,property_type,furnishing,total_price,year_built,price_per_sqft,builder
Mumbai,Apartment,Furnished,15000000,2015,25000,ABC Developers
Delhi,House,Semi-furnished,8000000,2010,18000,XYZ Builders
```

## 🚀 Usage

### Quick Start

Run the complete pipeline with default settings:
```bash
python main.py
```

### Advanced Usage

#### Custom Data Path
```bash
python main.py --data_path /path/to/your/data.csv
```

#### Train Specific Models
```bash
python main.py --models random_forest xgboost
```

#### Custom Output Directory
```bash
python main.py --output_dir /path/to/outputs
```

#### Skip Validation Set
```bash
python main.py --no_validation
```

#### Verbose Logging
```bash
python main.py --verbose
```

### Available Models

The pipeline supports the following models:
- `random_forest`: Random Forest Regressor
- `xgboost`: XGBoost Regressor
- `linear_regression`: Linear Regression
- `ridge`: Ridge Regression
- `lasso`: Lasso Regression
- `gradient_boosting`: Gradient Boosting Regressor
- `svr`: Support Vector Regression
- `knn`: K-Nearest Neighbors
- `decision_tree`: Decision Tree Regressor

## 🔧 Configuration

All configuration parameters are centralized in `config.py`:

### Key Configuration Options

```python
# Data split configuration
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.1

# Feature selection
CORRELATION_THRESHOLD = 0.05
K_FEATURES = 15

# Model hyperparameters
RANDOM_FOREST_PARAMS = {...}
XGBOOST_PARAMS = {...}

# Output settings
SAVE_INTERMEDIATE_RESULTS = True
GENERATE_PLOTS = True
EXPORT_FEATURE_IMPORTANCE = True
```

## 📈 Pipeline Workflow

### 1. Data Loading & Validation
- Load CSV dataset
- Validate required columns
- Check data quality
- Handle missing values

### 2. Feature Engineering
- Create location premium index
- Calculate property age
- Generate builder credibility scores
- Encode categorical variables
- Scale numerical features

### 3. Model Training
- Split data into train/validation/test sets
- Train multiple models
- Perform cross-validation
- Hyperparameter tuning (optional)

### 4. Model Evaluation
- Calculate performance metrics (RMSE, MAE, R², MAPE)
- Generate performance visualizations
- Perform SHAP analysis for interpretability
- Compare model performance

### 5. Results Export
- Save best trained model
- Export preprocessing components
- Generate evaluation reports
- Save processed datasets

## 📊 Output Files

The pipeline generates the following outputs:

### Models
- `best_real_estate_model.pkl`: Trained best model
- `best_real_estate_model_metadata.pkl`: Model metadata
- `best_real_estate_model_scaler.pkl`: Feature scaler
- `best_real_estate_model_encoders.pkl`: Label encoders

### Data
- `real_estate_cleaned.csv`: Preprocessed dataset
- `real_estate_selected.csv`: Feature-selected dataset

### Reports
- `evaluation_report/`: Directory containing:
  - Performance plots for each model
  - SHAP analysis plots
  - Feature importance CSV files
  - Model comparison visualizations

### Logs
- `logs/ml_pipeline.log`: Comprehensive pipeline logs

## 🧪 Testing

Run the test suite:
```bash
pytest tests/
```

Run with coverage:
```bash
pytest tests/ --cov=. --cov-report=html
```

## 🔍 Troubleshooting

### Common Issues

1. **Missing Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Data Format Issues**
   - Ensure CSV file has required columns
   - Check for proper data types
   - Verify no encoding issues

3. **Memory Issues**
   - Reduce dataset size for testing
   - Use fewer models initially
   - Adjust SHAP sample size in config

4. **SHAP Installation Issues**
   ```bash
   pip install shap --no-deps
   pip install numpy pandas scipy
   ```

### Log Files

Check the log files in `logs/` directory for detailed error information:
```bash
tail -f logs/ml_pipeline.log
```

## 🚀 Production Deployment

### Model Serving

The trained model can be loaded and used for predictions:

```python
import joblib
import pandas as pd

# Load model and preprocessing components
model = joblib.load('models/best_real_estate_model.pkl')
scaler = joblib.load('models/best_real_estate_model_scaler.pkl')
encoders = joblib.load('models/best_real_estate_model_encoders.pkl')

# Make predictions
def predict_price(property_data):
    # Preprocess input data
    # Apply same preprocessing as training
    # Make prediction
    prediction = model.predict(processed_data)
    return prediction
```

### API Integration

The pipeline can be integrated into FastAPI or Flask applications for real-time predictions.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Ensure code follows PEP8 standards
6. Submit a pull request

## 📝 Development Guidelines

### Code Style
- Follow PEP8 standards
- Use type hints
- Add comprehensive docstrings
- Include inline comments for complex logic

### Testing
- Write unit tests for all functions
- Maintain >80% code coverage
- Test edge cases and error conditions

### Documentation
- Update README for new features
- Document configuration changes
- Include usage examples

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **scikit-learn**: For the excellent ML library
- **XGBoost**: For gradient boosting implementation
- **SHAP**: For model interpretability
- **pandas**: For data manipulation
- **matplotlib/seaborn**: For visualization

## 📞 Support

For questions, issues, or contributions:
- Check the troubleshooting section
- Review log files for error details
- Open an issue with detailed information
- Provide sample data and error messages

---

**Built with ❤️ for the ML community**

*This pipeline demonstrates production-ready ML development practices and can serve as a template for other ML projects.*
