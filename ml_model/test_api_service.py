#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test Script for Real Estate Predictive API Service

This script demonstrates how to use the API service for:
1. Single property predictions
2. Batch CSV processing
3. Model performance insights
4. Health monitoring

Usage:
    python test_api_service.py [--base-url BASE_URL]
    
Examples:
    # Test with default localhost
    python test_api_service.py
    
    # Test with remote server
    python test_api_service.py --base-url https://api.example.com
"""

import argparse
import json
import time
import requests
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Optional

# ============================================================================
# TEST CONFIGURATION
# ============================================================================

DEFAULT_BASE_URL = "http://localhost:8000"
API_ENDPOINTS = {
    "root": "/",
    "health": "/health",
    "single_prediction": "/predict-single",
    "batch_prediction": "/predict-batch",
    "summary": "/summary",
    "docs": "/docs"
}

# Sample property data for testing
SAMPLE_PROPERTY = {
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

# Sample CSV data for batch testing
SAMPLE_CSV_DATA = [
    {
        "square_feet": 2000.0,
        "bedrooms": 2,
        "bathrooms": 2.0,
        "year_built": 2005,
        "latitude": 40.7589,
        "longitude": -73.9851,
        "zip_code": "10036",
        "lot_size": 4000.0,
        "garage_spaces": 1,
        "pool": False,
        "fireplace": False
    },
    {
        "square_feet": 3000.0,
        "bedrooms": 4,
        "bathrooms": 3.0,
        "year_built": 2015,
        "latitude": 40.7505,
        "longitude": -73.9934,
        "zip_code": "10001",
        "lot_size": 6000.0,
        "garage_spaces": 2,
        "pool": True,
        "fireplace": True
    },
    {
        "square_feet": 1500.0,
        "bedrooms": 1,
        "bathrooms": 1.0,
        "year_built": 1995,
        "latitude": 40.7484,
        "longitude": -73.9857,
        "zip_code": "10001",
        "lot_size": 3000.0,
        "garage_spaces": 0,
        "pool": False,
        "fireplace": False
    }
]

# ============================================================================
# TEST FUNCTIONS
# ============================================================================

def test_health_check(base_url: str) -> bool:
    """Test the health check endpoint."""
    print("🔍 Testing health check endpoint...")
    
    try:
        response = requests.get(f"{base_url}{API_ENDPOINTS['health']}")
        
        if response.status_code == 200:
            health_data = response.json()
            print(f"✅ Health check passed: {health_data['status']}")
            print(f"   Model loaded: {health_data['model_loaded']}")
            print(f"   Uptime: {health_data['uptime']}")
            print(f"   Version: {health_data['version']}")
            return True
        else:
            print(f"❌ Health check failed: {response.status_code}")
            return False
            
    except Exception as e:
        print(f"❌ Health check error: {e}")
        return False

def test_single_prediction(base_url: str) -> bool:
    """Test single property prediction endpoint."""
    print("\n🏠 Testing single prediction endpoint...")
    
    try:
        response = requests.post(
            f"{base_url}{API_ENDPOINTS['single_prediction']}",
            json=SAMPLE_PROPERTY,
            headers={"Content-Type": "application/json"}
        )
        
        if response.status_code == 200:
            prediction_data = response.json()
            print(f"✅ Single prediction successful!")
            print(f"   Prediction ID: {prediction_data['prediction_id']}")
            print(f"   Predicted Price: ${prediction_data['predicted_price']:,.2f}")
            print(f"   Confidence Score: {prediction_data['confidence_score']:.2f}")
            print(f"   Processing Time: {prediction_data['processing_time']:.3f}s")
            print(f"   Features Used: {prediction_data['model_info']['features_used']}")
            
            # Show top feature importance
            if prediction_data['feature_importance']:
                print("   Top Feature Importance:")
                sorted_features = sorted(
                    prediction_data['feature_importance'].items(),
                    key=lambda x: x[1],
                    reverse=True
                )[:5]
                for feature, importance in sorted_features:
                    print(f"     {feature}: {importance:.4f}")
            
            return True
        else:
            print(f"❌ Single prediction failed: {response.status_code}")
            print(f"   Error: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ Single prediction error: {e}")
        return False

def test_batch_prediction(base_url: str) -> bool:
    """Test batch CSV processing endpoint."""
    print("\n📊 Testing batch prediction endpoint...")
    
    try:
        # Create temporary CSV file
        temp_csv_path = Path("temp_test_batch.csv")
        df = pd.DataFrame(SAMPLE_CSV_DATA)
        df.to_csv(temp_csv_path, index=False)
        
        # Upload CSV file
        with open(temp_csv_path, 'rb') as csv_file:
            files = {'file': ('test_batch.csv', csv_file, 'text/csv')}
            response = requests.post(
                f"{base_url}{API_ENDPOINTS['batch_prediction']}",
                files=files
            )
        
        # Clean up temp file
        if temp_csv_path.exists():
            temp_csv_path.unlink()
        
        if response.status_code == 200:
            batch_data = response.json()
            print(f"✅ Batch prediction successful!")
            print(f"   Batch ID: {batch_data['batch_id']}")
            print(f"   Total Records: {batch_data['total_records']}")
            print(f"   Predictions Generated: {batch_data['predictions_generated']}")
            print(f"   Processing Time: {batch_data['processing_time']:.3f}s")
            print(f"   Model Type: {batch_data['model_info']['model_type']}")
            
            # Show output files
            print("   Output Files:")
            for file_type, file_path in batch_data['output_files'].items():
                print(f"     {file_type}: {file_path}")
            
            return True, batch_data['batch_id']
        else:
            print(f"❌ Batch prediction failed: {response.status_code}")
            print(f"   Error: {response.text}")
            return False, None
            
    except Exception as e:
        print(f"❌ Batch prediction error: {e}")
        return False, None

def test_model_summary(base_url: str) -> bool:
    """Test model summary endpoint."""
    print("\n📈 Testing model summary endpoint...")
    
    try:
        response = requests.get(f"{base_url}{API_ENDPOINTS['summary']}")
        
        if response.status_code == 200:
            summary_data = response.json()
            print(f"✅ Model summary retrieved!")
            print(f"   Model Type: {summary_data['model_type']}")
            print(f"   Training Date: {summary_data['training_date']}")
            print(f"   Last Updated: {summary_data['last_updated']}")
            
            # Show performance metrics
            if summary_data['performance_metrics']:
                print("   Performance Metrics:")
                for metric, value in summary_data['performance_metrics'].items():
                    print(f"     {metric}: {value:.4f}")
            
            # Show feature importance
            if summary_data['feature_importance']:
                print("   Top Feature Importance:")
                sorted_features = sorted(
                    summary_data['feature_importance'].items(),
                    key=lambda x: x[1],
                    reverse=True
                )[:10]
                for feature, importance in sorted_features:
                    print(f"     {feature}: {importance:.4f}")
            
            return True
        else:
            print(f"❌ Model summary failed: {response.status_code}")
            print(f"   Error: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ Model summary error: {e}")
        return False

def test_download_files(base_url: str, batch_id: str) -> bool:
    """Test file download functionality."""
    print(f"\n📥 Testing file download for batch {batch_id}...")
    
    try:
        file_types = ['predictions', 'shap', 'summary']
        
        for file_type in file_types:
            response = requests.get(f"{base_url}/download/{file_type}/{batch_id}")
            
            if response.status_code == 200:
                print(f"✅ {file_type} file downloaded successfully")
                print(f"   Content-Type: {response.headers.get('content-type', 'Unknown')}")
                print(f"   Content-Length: {len(response.content)} bytes")
            else:
                print(f"❌ Failed to download {file_type} file: {response.status_code}")
        
        return True
        
    except Exception as e:
        print(f"❌ File download error: {e}")
        return False

def test_root_endpoint(base_url: str) -> bool:
    """Test the root endpoint."""
    print("\n🏠 Testing root endpoint...")
    
    try:
        response = requests.get(f"{base_url}{API_ENDPOINTS['root']}")
        
        if response.status_code == 200:
            root_data = response.json()
            print(f"✅ Root endpoint accessible!")
            print(f"   Service: {root_data['service']}")
            print(f"   Version: {root_data['version']}")
            print(f"   Status: {root_data['status']}")
            print("   Available Endpoints:")
            for name, path in root_data['endpoints'].items():
                print(f"     {name}: {path}")
            return True
        else:
            print(f"❌ Root endpoint failed: {response.status_code}")
            return False
            
    except Exception as e:
        print(f"❌ Root endpoint error: {e}")
        return False

# ============================================================================
# CURL COMMAND EXAMPLES
# ============================================================================

def print_curl_examples(base_url: str):
    """Print example curl commands for testing the API."""
    print("\n" + "="*60)
    print("📋 CURL COMMAND EXAMPLES")
    print("="*60)
    
    # Health check
    print(f"\n🔍 Health Check:")
    print(f"curl -X GET '{base_url}/health'")
    
    # Single prediction
    print(f"\n🏠 Single Prediction:")
    sample_json = json.dumps(SAMPLE_PROPERTY, indent=2)
    print(f"curl -X POST '{base_url}/predict-single' \\")
    print(f"  -H 'Content-Type: application/json' \\")
    print(f"  -d '{sample_json}'")
    
    # Batch prediction
    print(f"\n📊 Batch Prediction:")
    print(f"curl -X POST '{base_url}/predict-batch' \\")
    print(f"  -F 'file=@your_data.csv'")
    
    # Model summary
    print(f"\n📈 Model Summary:")
    print(f"curl -X GET '{base_url}/summary'")
    
    # Root endpoint
    print(f"\n🏠 Root Endpoint:")
    print(f"curl -X GET '{base_url}/'")

# ============================================================================
# PYTHON REQUESTS EXAMPLES
# ============================================================================

def print_python_examples(base_url: str):
    """Print example Python requests code for testing the API."""
    print("\n" + "="*60)
    print("🐍 PYTHON REQUESTS EXAMPLES")
    print("="*60)
    
    print(f"""
import requests
import json

base_url = "{base_url}"

# Health check
response = requests.get(f"{{base_url}}/health")
print("Health:", response.json())

# Single prediction
property_data = {json.dumps(SAMPLE_PROPERTY, indent=2)}
response = requests.post(
    f"{{base_url}}/predict-single",
    json=property_data
)
prediction = response.json()
print("Predicted Price:", prediction['predicted_price'])

# Batch prediction
with open('your_data.csv', 'rb') as csv_file:
    files = {{'file': ('data.csv', csv_file, 'text/csv')}}
    response = requests.post(
        f"{{base_url}}/predict-batch",
        files=files
    )
batch_result = response.json()
print("Batch ID:", batch_result['batch_id'])

# Model summary
response = requests.get(f"{{base_url}}/summary")
summary = response.json()
print("Model Type:", summary['model_type'])
""")

# ============================================================================
# MAIN TEST EXECUTION
# ============================================================================

def run_all_tests(base_url: str) -> Dict[str, bool]:
    """Run all API tests and return results."""
    print(f"🚀 Starting API Service Tests")
    print(f"📍 Base URL: {base_url}")
    print("="*60)
    
    test_results = {}
    
    # Test root endpoint
    test_results['root'] = test_root_endpoint(base_url)
    
    # Test health check
    test_results['health'] = test_health_check(base_url)
    
    # Test single prediction
    test_results['single_prediction'] = test_single_prediction(base_url)
    
    # Test batch prediction
    batch_result, batch_id = test_batch_prediction(base_url)
    test_results['batch_prediction'] = batch_result
    
    # Test model summary
    test_results['summary'] = test_model_summary(base_url)
    
    # Test file download if batch was successful
    if batch_result and batch_id:
        test_results['file_download'] = test_download_files(base_url, batch_id)
    
    return test_results

def print_test_summary(test_results: Dict[str, bool]):
    """Print summary of all test results."""
    print("\n" + "="*60)
    print("📊 TEST RESULTS SUMMARY")
    print("="*60)
    
    total_tests = len(test_results)
    passed_tests = sum(test_results.values())
    
    print(f"Total Tests: {total_tests}")
    print(f"Passed: {passed_tests}")
    print(f"Failed: {total_tests - passed_tests}")
    print(f"Success Rate: {(passed_tests/total_tests)*100:.1f}%")
    
    print("\nDetailed Results:")
    for test_name, result in test_results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"  {test_name}: {status}")
    
    if passed_tests == total_tests:
        print("\n🎉 All tests passed! API service is working correctly.")
    else:
        print(f"\n⚠️  {total_tests - passed_tests} test(s) failed. Check the service configuration.")

def main():
    """Main test execution function."""
    parser = argparse.ArgumentParser(description="Test Real Estate Predictive API Service")
    parser.add_argument(
        '--base-url',
        default=DEFAULT_BASE_URL,
        help=f'Base URL for API service (default: {DEFAULT_BASE_URL})'
    )
    
    args = parser.parse_args()
    
    try:
        # Run all tests
        test_results = run_all_tests(args.base_url)
        
        # Print test summary
        print_test_summary(test_results)
        
        # Print examples
        print_curl_examples(args.base_url)
        print_python_examples(args.base_url)
        
        print("\n" + "="*60)
        print("📚 USAGE INSTRUCTIONS")
        print("="*60)
        print("1. Start the API service: uvicorn predictive_api_service:app --host 0.0.0.0 --port 8000")
        print("2. Access interactive docs: http://localhost:8000/docs")
        print("3. Use the examples above to test the endpoints")
        print("4. Check output_data/ folder for generated files")
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Testing interrupted by user")
    except Exception as e:
        print(f"\n❌ Testing failed with error: {e}")

if __name__ == "__main__":
    main()
