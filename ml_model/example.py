# -*- coding: utf-8 -*-
"""
Example Script for Real Estate Price Prediction ML Pipeline

This script demonstrates how to use the pipeline with sample data
and shows various configuration options.
"""

import pandas as pd
import numpy as np
from pathlib import Path

from main import RealEstateMLPipeline

# ============================================================================
# SAMPLE DATA GENERATION
# ============================================================================

def generate_sample_data(n_samples: int = 1000) -> pd.DataFrame:
    """
    Generate sample real estate data for demonstration.
    
    Args:
        n_samples: Number of sample records to generate
        
    Returns:
        DataFrame with sample real estate data
    """
    np.random.seed(42)
    
    # Cities and their base prices
    cities = ['Mumbai', 'Delhi', 'Bangalore', 'Chennai', 'Hyderabad', 'Pune']
    city_base_prices = {
        'Mumbai': 25000,
        'Delhi': 20000,
        'Bangalore': 18000,
        'Chennai': 16000,
        'Hyderabad': 17000,
        'Pune': 15000
    }
    
    # Property types
    property_types = ['Apartment', 'House', 'Villa', 'Penthouse']
    property_type_multipliers = {
        'Apartment': 1.0,
        'House': 1.3,
        'Villa': 1.8,
        'Penthouse': 2.2
    }
    
    # Furnishing options
    furnishing_options = ['Unfurnished', 'Semi-furnished', 'Furnished']
    furnishing_multipliers = {
        'Unfurnished': 1.0,
        'Semi-furnished': 1.1,
        'Furnished': 1.25
    }
    
    # Generate data
    data = []
    for i in range(n_samples):
        city = np.random.choice(cities)
        property_type = np.random.choice(property_types)
        furnishing = np.random.choice(furnishing_options)
        
        # Base price from city
        base_price_per_sqft = city_base_prices[city]
        
        # Apply multipliers
        price_per_sqft = (base_price_per_sqft * 
                         property_type_multipliers[property_type] * 
                         furnishing_multipliers[furnishing])
        
        # Add some randomness
        price_per_sqft *= np.random.uniform(0.8, 1.2)
        
        # Generate other features
        area_sqft = np.random.uniform(500, 3000)
        year_built = np.random.randint(1990, 2024)
        bedrooms = np.random.randint(1, 5)
        bathrooms = np.random.randint(1, 4)
        
        # Calculate total price
        total_price = price_per_sqft * area_sqft
        
        # Add some noise to make it realistic
        total_price *= np.random.uniform(0.9, 1.1)
        
        # Builder (some properties won't have this)
        if np.random.random() > 0.3:
            builders = ['ABC Developers', 'XYZ Builders', 'Premium Constructions', 'Elite Homes']
            builder = np.random.choice(builders)
        else:
            builder = 'Unknown'
        
        data.append({
            'id': i + 1,
            'city': city,
            'property_type': property_type,
            'furnishing': furnishing,
            'area_sqft': area_sqft,
            'bedrooms': bedrooms,
            'bathrooms': bathrooms,
            'year_built': year_built,
            'price_per_sqft': price_per_sqft,
            'total_price': total_price,
            'builder': builder
        })
    
    return pd.DataFrame(data)

# ============================================================================
# EXAMPLE USAGE
# ============================================================================

def run_basic_example():
    """Run a basic example of the ML pipeline."""
    print("🏠 Real Estate Price Prediction ML Pipeline - Basic Example")
    print("=" * 60)
    
    # Generate sample data
    print("\n📊 Generating sample data...")
    sample_data = generate_sample_data(500)
    
    # Save sample data
    data_path = "sample_real_estate_data.csv"
    sample_data.to_csv(data_path, index=False)
    print(f"✅ Sample data saved to: {data_path}")
    print(f"   Shape: {sample_data.shape}")
    print(f"   Columns: {list(sample_data.columns)}")
    
    # Initialize pipeline
    print("\n🚀 Initializing ML pipeline...")
    pipeline = RealEstateMLPipeline(data_path=data_path)
    
    # Run complete pipeline
    print("\n🔄 Running complete ML pipeline...")
    try:
        results = pipeline.run_complete_pipeline(
            model_names=['random_forest', 'xgboost', 'linear_regression'],
            validation_split=True
        )
        
        # Print summary
        pipeline.print_summary(results)
        
        print("\n🎉 Example completed successfully!")
        print("\n📁 Check the following directories for outputs:")
        print("   • models/ - Trained models")
        print("   • outputs/ - Processed data")
        print("   • logs/ - Pipeline logs")
        print("   • evaluation_report/ - Performance analysis")
        
    except Exception as e:
        print(f"\n❌ Pipeline failed: {e}")
        print("Check the logs for detailed error information.")

def run_advanced_example():
    """Run an advanced example with custom configuration."""
    print("\n🏠 Real Estate Price Prediction ML Pipeline - Advanced Example")
    print("=" * 60)
    
    # Generate larger dataset
    print("\n📊 Generating larger sample dataset...")
    sample_data = generate_sample_data(2000)
    
    # Save sample data
    data_path = "advanced_sample_data.csv"
    sample_data.to_csv(data_path, index=False)
    print(f"✅ Advanced sample data saved to: {data_path}")
    
    # Initialize pipeline with custom output directory
    output_dir = "advanced_outputs"
    print(f"\n🚀 Initializing ML pipeline with custom output: {output_dir}")
    pipeline = RealEstateMLPipeline(data_path=data_path, output_dir=output_dir)
    
    # Run with specific models and no validation
    print("\n🔄 Running advanced ML pipeline...")
    try:
        results = pipeline.run_complete_pipeline(
            model_names=['random_forest', 'xgboost', 'gradient_boosting'],
            validation_split=False
        )
        
        # Print summary
        pipeline.print_summary(results)
        
        print(f"\n🎉 Advanced example completed successfully!")
        print(f"📁 Outputs saved to: {output_dir}")
        
    except Exception as e:
        print(f"\n❌ Advanced pipeline failed: {e}")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("🏠 Real Estate Price Prediction ML Pipeline - Examples")
    print("=" * 60)
    
    # Check if required packages are available
    try:
        import sklearn
        import xgboost
        import pandas
        print("✅ All required packages are available")
    except ImportError as e:
        print(f"❌ Missing required package: {e}")
        print("Please install requirements: pip install -r requirements.txt")
        exit(1)
    
    # Run examples
    try:
        # Basic example
        run_basic_example()
        
        # Advanced example
        run_advanced_example()
        
        print("\n🎉 All examples completed successfully!")
        print("\n💡 You can now:")
        print("   • Use your own data by modifying the data path")
        print("   • Customize models and parameters in config.py")
        print("   • Run the pipeline with: python main.py --data_path your_data.csv")
        
    except Exception as e:
        print(f"\n❌ Examples failed: {e}")
        print("Check the logs for detailed error information.")
