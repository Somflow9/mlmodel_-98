# -*- coding: utf-8 -*-
"""
Basic Test Script for Real Estate Price Prediction ML Pipeline

This script tests basic functionality and imports to ensure the pipeline
is working correctly.
"""

import sys
import traceback

def test_imports():
    """Test that all required modules can be imported."""
    print("🧪 Testing module imports...")
    
    try:
        # Test core imports
        from config import RANDOM_STATE, TEST_SIZE, TARGET_COLUMN
        print("✅ Config module imported successfully")
        
        from utils import setup_logging, calculate_regression_metrics
        print("✅ Utils module imported successfully")
        
        from data_loader import RealEstateDataLoader
        print("✅ Data loader module imported successfully")
        
        from features import FeatureEngineer
        print("✅ Features module imported successfully")
        
        from model import ModelRegistry, ModelTrainer
        print("✅ Model module imported successfully")
        
        from train import TrainingPipeline
        print("✅ Training module imported successfully")
        
        from evaluate import ModelEvaluator
        print("✅ Evaluation module imported successfully")
        
        from main import RealEstateMLPipeline
        print("✅ Main pipeline module imported successfully")
        
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        traceback.print_exc()
        return False
    except Exception as e:
        print(f"❌ Unexpected error during import: {e}")
        traceback.print_exc()
        return False

def test_configuration():
    """Test that configuration values are properly set."""
    print("\n🔧 Testing configuration...")
    
    try:
        from config import (
            RANDOM_STATE, TEST_SIZE, TARGET_COLUMN,
            RANDOM_FOREST_PARAMS, XGBOOST_PARAMS
        )
        
        # Check basic config
        assert RANDOM_STATE == 42, f"RANDOM_STATE should be 42, got {RANDOM_STATE}"
        assert 0 < TEST_SIZE < 1, f"TEST_SIZE should be between 0 and 1, got {TEST_SIZE}"
        assert TARGET_COLUMN == 'total_price', f"TARGET_COLUMN should be 'total_price', got {TARGET_COLUMN}"
        
        # Check model params
        assert 'n_estimators' in RANDOM_FOREST_PARAMS, "RANDOM_FOREST_PARAMS missing n_estimators"
        assert 'n_estimators' in XGBOOST_PARAMS, "XGBOOST_PARAMS missing n_estimators"
        
        print("✅ Configuration values are properly set")
        return True
        
    except Exception as e:
        print(f"❌ Configuration test failed: {e}")
        traceback.print_exc()
        return False

def test_basic_initialization():
    """Test that basic classes can be initialized."""
    print("\n🚀 Testing basic initialization...")
    
    try:
        # Test data loader
        from data_loader import RealEstateDataLoader
        data_loader = RealEstateDataLoader()
        print("✅ DataLoader initialized successfully")
        
        # Test feature engineer
        from features import FeatureEngineer
        feature_engineer = FeatureEngineer()
        print("✅ FeatureEngineer initialized successfully")
        
        # Test model registry
        from model import ModelRegistry
        model_registry = ModelRegistry()
        print("✅ ModelRegistry initialized successfully")
        
        # Test model trainer
        from model import ModelTrainer
        model_trainer = ModelTrainer(model_registry)
        print("✅ ModelTrainer initialized successfully")
        
        # Test evaluator
        from evaluate import ModelEvaluator
        evaluator = ModelEvaluator()
        print("✅ ModelEvaluator initialized successfully")
        
        return True
        
    except Exception as e:
        print(f"❌ Initialization test failed: {e}")
        traceback.print_exc()
        return False

def test_utility_functions():
    """Test basic utility functions."""
    print("\n🛠️ Testing utility functions...")
    
    try:
        from utils import setup_logging, calculate_regression_metrics
        import numpy as np
        
        # Test logging setup
        logger = setup_logging("test_logger")
        assert logger is not None, "Logger should not be None"
        print("✅ Logging setup works")
        
        # Test metrics calculation
        y_true = np.array([100, 200, 300, 400, 500])
        y_pred = np.array([110, 190, 310, 390, 510])
        
        metrics = calculate_regression_metrics(y_true, y_pred)
        assert 'RMSE' in metrics, "Metrics should contain RMSE"
        assert 'R²' in metrics, "Metrics should contain R²"
        assert 'MAE' in metrics, "Metrics should contain MAE"
        
        print("✅ Utility functions work correctly")
        return True
        
    except Exception as e:
        print(f"❌ Utility function test failed: {e}")
        traceback.print_exc()
        return False

def run_all_tests():
    """Run all basic tests."""
    print("🧪 REAL ESTATE ML PIPELINE - BASIC TESTS")
    print("=" * 50)
    
    tests = [
        ("Module Imports", test_imports),
        ("Configuration", test_configuration),
        ("Basic Initialization", test_basic_initialization),
        ("Utility Functions", test_utility_functions)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n📋 Running: {test_name}")
        try:
            if test_func():
                passed += 1
                print(f"✅ {test_name} PASSED")
            else:
                print(f"❌ {test_name} FAILED")
        except Exception as e:
            print(f"❌ {test_name} FAILED with exception: {e}")
    
    print("\n" + "=" * 50)
    print(f"📊 TEST RESULTS: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! The pipeline is ready to use.")
        return True
    else:
        print("⚠️ Some tests failed. Please check the errors above.")
        return False

if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
