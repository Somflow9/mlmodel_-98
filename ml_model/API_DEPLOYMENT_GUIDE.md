# API Deployment Guide
## Real Estate Predictive API Service

**Version:** 1.0.0  
**Last Updated:** December 2024  
**Service:** `predictive_api_service.py`  
**Target Audience:** DevOps Engineers, ML Engineers, API Developers  

---

## Table of Contents

1. [Overview](#1-overview)
2. [Quick Start](#2-quick-start)
3. [Local Development](#3-local-development)
4. [Production Deployment](#4-production-deployment)
5. [API Endpoints](#5-api-endpoints)
6. [Testing & Validation](#6-testing--validation)
7. [Monitoring & Maintenance](#7-monitoring--maintenance)
8. [Troubleshooting](#8-troubleshooting)

---

## 1. Overview

### 1.1 What It Is
The **Real Estate Predictive API Service** is a production-ready FastAPI backend that transforms the autonomous ML pipeline into a RESTful API service. It provides:

- **Single Predictions**: Real-time property price predictions via JSON API
- **Batch Processing**: CSV file upload and processing for multiple properties
- **Model Insights**: Performance metrics, feature importance, and SHAP analysis
- **Production Ready**: Async support, error handling, logging, and monitoring

### 1.2 Key Features
- **FastAPI Framework**: Modern, fast, async-capable web framework
- **ML Pipeline Integration**: Reuses existing `data_loader.py`, `features.py`, `model.py`, `evaluate.py`
- **Automatic Model Management**: Loads existing models or trains new ones as needed
- **Comprehensive Outputs**: Predictions, SHAP plots, summaries, and downloadable files
- **Type Safety**: Full Pydantic validation and type hints
- **Interactive Documentation**: Auto-generated Swagger/OpenAPI docs at `/docs`

---

## 2. Quick Start

### 2.1 Prerequisites
```bash
# Python 3.8+ required
python --version

# Install dependencies
pip install -r requirements_api.txt
```

### 2.2 Start Service
```bash
# Navigate to ml_model directory
cd ml_model

# Start the API service
uvicorn predictive_api_service:app --host 0.0.0.0 --port 8000 --reload
```

### 2.3 Verify Service
```bash
# Health check
curl http://localhost:8000/health

# Interactive documentation
# Open http://localhost:8000/docs in your browser
```

---

## 3. Local Development

### 3.1 Development Setup
```bash
# Create virtual environment
python -m venv api_env
source api_env/bin/activate  # Linux/Mac
# or
api_env\Scripts\activate     # Windows

# Install development dependencies
pip install -r requirements_api.txt

# Install additional dev tools (optional)
pip install pytest pytest-asyncio httpx
```

### 3.2 Development Server
```bash
# Start with auto-reload (development)
uvicorn predictive_api_service:app --reload --host 0.0.0.0 --port 8000

# Start with specific log level
uvicorn predictive_api_service:app --reload --log-level debug

# Start with custom host/port
uvicorn predictive_api_service:app --reload --host 127.0.0.1 --port 8080
```

### 3.3 Development Workflow
1. **Edit Code**: Modify `predictive_api_service.py`
2. **Auto-reload**: Server automatically restarts on code changes
3. **Test Endpoints**: Use `/docs` interface or test scripts
4. **Check Logs**: Monitor console output for errors and requests

---

## 4. Production Deployment

### 4.1 Production Dependencies
```bash
# Install production dependencies
pip install -r requirements_api.txt

# Additional production packages
pip install gunicorn
```

### 4.2 Gunicorn Deployment (Recommended)
```bash
# Start with Gunicorn + Uvicorn workers
gunicorn predictive_api_service:app -w 4 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000

# With custom configuration
gunicorn predictive_api_service:app \
  --workers 4 \
  --worker-class uvicorn.workers.UvicornWorker \
  --bind 0.0.0.0:8000 \
  --timeout 120 \
  --keep-alive 2 \
  --max-requests 1000 \
  --max-requests-jitter 100
```

### 4.3 Systemd Service (Linux)
Create `/etc/systemd/system/real-estate-api.service`:

```ini
[Unit]
Description=Real Estate Predictive API Service
After=network.target

[Service]
Type=notify
User=api_user
WorkingDirectory=/path/to/ml_model
Environment=PATH=/path/to/venv/bin
ExecStart=/path/to/venv/bin/gunicorn predictive_api_service:app \
  --workers 4 \
  --worker-class uvicorn.workers.UvicornWorker \
  --bind 0.0.0.0:8000 \
  --timeout 120
ExecReload=/bin/kill -s HUP $MAINPID
KillMode=mixed
TimeoutStopSec=5
PrivateTmp=true

[Install]
WantedBy=multi-user.target
```

**Enable and start:**
```bash
sudo systemctl daemon-reload
sudo systemctl enable real-estate-api
sudo systemctl start real-estate-api
sudo systemctl status real-estate-api
```

### 4.4 Docker Deployment
Create `Dockerfile`:

```dockerfile
FROM python:3.9-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements_api.txt .
RUN pip install --no-cache-dir -r requirements_api.txt

# Copy application code
COPY . .

# Create output directories
RUN mkdir -p output_data logs

# Expose port
EXPOSE 8000

# Start the application
CMD ["gunicorn", "predictive_api_service:app", \
     "--workers", "4", \
     "--worker-class", "uvicorn.workers.UvicornWorker", \
     "--bind", "0.0.0.0:8000"]
```

**Build and run:**
```bash
# Build image
docker build -t real-estate-api .

# Run container
docker run -d \
  --name real-estate-api \
  -p 8000:8000 \
  -v $(pwd)/output_data:/app/output_data \
  -v $(pwd)/logs:/app/logs \
  real-estate-api
```

### 4.5 Nginx Reverse Proxy
Configure Nginx for production:

```nginx
server {
    listen 80;
    server_name api.yourdomain.com;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        
        # Timeouts
        proxy_connect_timeout 60s;
        proxy_send_timeout 60s;
        proxy_read_timeout 60s;
    }
}
```

---

## 5. API Endpoints

### 5.1 Core Endpoints

#### **GET /** - Service Information
```bash
curl http://localhost:8000/
```
**Response:**
```json
{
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
```

#### **GET /health** - Health Check
```bash
curl http://localhost:8000/health
```
**Response:**
```json
{
  "status": "healthy",
  "timestamp": "2024-12-17T10:30:00",
  "model_loaded": true,
  "uptime": "0:15:30",
  "version": "1.0.0"
}
```

#### **POST /predict-single** - Single Property Prediction
```bash
curl -X POST "http://localhost:8000/predict-single" \
  -H "Content-Type: application/json" \
  -d '{
    "square_feet": 2500.0,
    "bedrooms": 3,
    "bathrooms": 2.5,
    "year_built": 2010,
    "latitude": 40.7128,
    "longitude": -74.0060,
    "zip_code": "10001",
    "lot_size": 5000.0,
    "garage_spaces": 2,
    "pool": false,
    "fireplace": true
  }'
```

**Response:**
```json
{
  "prediction_id": "uuid-string",
  "predicted_price": 750000.0,
  "confidence_score": 0.85,
  "feature_importance": {
    "square_feet": 0.2345,
    "location_premium": 0.1892,
    "year_built": 0.1567
  },
  "processing_time": 0.045,
  "timestamp": "2024-12-17T10:30:00",
  "model_info": {
    "model_type": "xgboost",
    "training_date": "2024-12-15",
    "features_used": 15
  }
}
```

#### **POST /predict-batch** - Batch CSV Processing
```bash
curl -X POST "http://localhost:8000/predict-batch" \
  -F "file=@properties.csv"
```

**Response:**
```json
{
  "batch_id": "uuid-string",
  "total_records": 1000,
  "predictions_generated": 1000,
  "output_files": {
    "predictions_csv": "/path/to/batch_uuid_predictions.csv",
    "shap_plot": "/path/to/batch_uuid_shap.png",
    "summary": "/path/to/batch_uuid_summary.txt"
  },
  "processing_time": 12.5,
  "timestamp": "2024-12-17T10:30:00",
  "model_info": {
    "model_type": "xgboost",
    "training_date": "2024-12-15",
    "features_used": 15
  }
}
```

#### **GET /summary** - Model Performance Summary
```bash
curl http://localhost:8000/summary
```

**Response:**
```json
{
  "model_type": "xgboost",
  "training_date": "2024-12-15",
  "performance_metrics": {
    "r2_score": 0.8923,
    "mae": 45000.0,
    "rmse": 65000.0
  },
  "feature_importance": {
    "square_feet": 0.2345,
    "location_premium": 0.1892,
    "year_built": 0.1567
  },
  "shap_plot_path": "/path/to/model_shap_summary.png",
  "model_metadata": {...},
  "last_updated": "2024-12-17T10:30:00"
}
```

### 5.2 File Download Endpoints

#### **GET /download/{file_type}/{batch_id}** - Download Output Files
```bash
# Download predictions CSV
curl -O "http://localhost:8000/download/predictions/batch_uuid"

# Download SHAP plot
curl -O "http://localhost:8000/download/shap/batch_uuid"

# Download summary
curl -O "http://localhost:8000/download/summary/batch_uuid"
```

### 5.3 Interactive Documentation
- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`
- **OpenAPI Schema**: `http://localhost:8000/openapi.json`

---

## 6. Testing & Validation

### 6.1 Run Test Suite
```bash
# Run comprehensive tests
python test_api_service.py

# Test with custom base URL
python test_api_service.py --base-url https://api.example.com
```

### 6.2 Manual Testing with curl

#### **Health Check**
```bash
curl -v http://localhost:8000/health
```

#### **Single Prediction**
```bash
curl -X POST "http://localhost:8000/predict-single" \
  -H "Content-Type: application/json" \
  -d @sample_property.json
```

#### **Batch Processing**
```bash
curl -X POST "http://localhost:8000/predict-batch" \
  -F "file=@sample_properties.csv"
```

### 6.3 Python Client Testing
```python
import requests
import json

# Test single prediction
property_data = {
    "square_feet": 2500.0,
    "bedrooms": 3,
    "bathrooms": 2.5,
    "year_built": 2010,
    "latitude": 40.7128,
    "longitude": -74.0060,
    "zip_code": "10001"
}

response = requests.post(
    "http://localhost:8000/predict-single",
    json=property_data
)

if response.status_code == 200:
    prediction = response.json()
    print(f"Predicted Price: ${prediction['predicted_price']:,.2f}")
else:
    print(f"Error: {response.status_code} - {response.text}")
```

---

## 7. Monitoring & Maintenance

### 7.1 Log Monitoring
```bash
# Monitor API logs
tail -f logs/hands_free_pipeline.log

# Monitor system logs (if using systemd)
sudo journalctl -u real-estate-api -f

# Monitor Nginx logs (if using reverse proxy)
sudo tail -f /var/log/nginx/access.log
sudo tail -f /var/log/nginx/error.log
```

### 7.2 Health Monitoring
```bash
# Check service status
curl http://localhost:8000/health

# Check systemd status
sudo systemctl status real-estate-api

# Check process status
ps aux | grep predictive_api_service
```

### 7.3 Performance Monitoring
```bash
# Check response times
curl -w "@curl-format.txt" -o /dev/null -s "http://localhost:8000/health"

# Monitor resource usage
htop
iostat
```

### 7.4 Output File Management
```bash
# Check output directory size
du -sh output_data/

# List recent batch outputs
ls -la output_data/batch_*

# Clean up old files (optional)
find output_data/ -name "batch_*" -mtime +30 -delete
```

---

## 8. Troubleshooting

### 8.1 Common Issues

#### **Service Won't Start**
```bash
# Check Python version
python --version  # Must be 3.8+

# Check dependencies
pip list | grep fastapi

# Check port availability
netstat -tlnp | grep :8000

# Check logs
tail -f logs/hands_free_pipeline.log
```

#### **Import Errors**
```bash
# Ensure you're in the ml_model directory
pwd  # Should show /path/to/ml_model

# Check module availability
python -c "import data_loader; import features; import model; print('Modules OK')"
```

#### **Model Loading Issues**
```bash
# Check if model files exist
ls -la models/

# Check model file permissions
ls -la models/*.joblib

# Verify model metadata
python -c "import joblib; print(joblib.load('models/model_metadata.joblib'))"
```

#### **Memory Issues**
```bash
# Check available memory
free -h

# Monitor memory usage during processing
htop

# Reduce batch size or use smaller SHAP sample size
```

### 8.2 Performance Issues

#### **Slow Response Times**
```bash
# Check worker count
ps aux | grep uvicorn | wc -l

# Increase workers
gunicorn predictive_api_service:app -w 8 -k uvicorn.workers.UvicornWorker

# Check system resources
top
iostat
```

#### **High Memory Usage**
```bash
# Monitor memory usage
watch -n 1 'free -h'

# Check for memory leaks
ps aux --sort=-%mem | head -10

# Restart service if needed
sudo systemctl restart real-estate-api
```

### 8.3 Network Issues

#### **Connection Refused**
```bash
# Check if service is running
sudo systemctl status real-estate-api

# Check if port is listening
netstat -tlnp | grep :8000

# Check firewall settings
sudo ufw status
```

#### **CORS Issues**
```bash
# Check CORS configuration in code
# Ensure allow_origins is configured correctly

# Test with different origin
curl -H "Origin: http://localhost:3000" \
  -H "Access-Control-Request-Method: POST" \
  -H "Access-Control-Request-Headers: Content-Type" \
  -X OPTIONS http://localhost:8000/predict-single
```

### 8.4 Recovery Procedures

#### **Service Crash Recovery**
```bash
# Check crash logs
sudo journalctl -u real-estate-api --since "1 hour ago"

# Restart service
sudo systemctl restart real-estate-api

# Verify recovery
curl http://localhost:8000/health
```

#### **Model Corruption Recovery**
```bash
# Backup corrupted model
cp models/real_estate_model.joblib models/real_estate_model.joblib.backup

# Remove corrupted model
rm models/real_estate_model.joblib

# Restart service (will trigger retraining)
sudo systemctl restart real-estate-api
```

---

## Summary

The **Real Estate Predictive API Service** successfully transforms your autonomous ML pipeline into a production-ready backend service that provides:

✅ **Real-time predictions** via RESTful API  
✅ **Batch CSV processing** with comprehensive outputs  
✅ **Model insights** and performance metrics  
✅ **Production deployment** options (Gunicorn, Docker, Systemd)  
✅ **Comprehensive testing** and validation tools  
✅ **Monitoring and maintenance** procedures  
✅ **Troubleshooting** guides for common issues  

**Next Steps:**
1. **Deploy locally** for development and testing
2. **Test all endpoints** using the provided test scripts
3. **Deploy to production** using your preferred method
4. **Monitor performance** and adjust configuration as needed
5. **Integrate with your applications** using the API endpoints

Your ML pipeline is now accessible as a **professional, scalable API service**! 🚀
