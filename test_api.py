"""
Test script for the Fraud Detection API
"""

import requests
import json
import pandas as pd
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

def test_api_endpoints():
    """Test the API endpoints"""
    print("=== Testing Fraud Detection API ===")
    
    base_url = "http://localhost:8000"
    
    try:
        # Test health endpoint
        print("Testing health endpoint...")
        response = requests.get(f"{base_url}/health")
        if response.status_code == 200:
            print("✓ Health endpoint working")
            print(f"  Response: {response.json()}")
        else:
            print(f"✗ Health endpoint failed: {response.status_code}")
            return False
        
        # Test root endpoint
        print("\nTesting root endpoint...")
        response = requests.get(f"{base_url}/")
        if response.status_code == 200:
            print("✓ Root endpoint working")
            print(f"  Response: {response.json()}")
        else:
            print(f"✗ Root endpoint failed: {response.status_code}")
            return False
        
        return True
        
    except requests.exceptions.ConnectionError:
        print("✗ Could not connect to API. Is the server running?")
        return False
    except Exception as e:
        print(f"✗ Error testing API: {e}")
        return False

def test_prediction_endpoint():
    """Test the prediction endpoint with sample data"""
    print("\n=== Testing Prediction Endpoint ===")
    
    base_url = "http://localhost:8000"
    
    # Load sample data for testing
    try:
        df_sample = pd.read_csv('creditcard.csv', nrows=5)
        
        # Prepare test data (remove Class column)
        test_data = df_sample.drop('Class', axis=1)
        
        # Convert to list of dictionaries for API
        transactions = test_data.to_dict('records')
        
        print(f"Testing with {len(transactions)} sample transactions...")
        
        # Test batch prediction
        print("Testing batch prediction...")
        response = requests.post(
            f"{base_url}/predict",
            json=transactions,
            headers={"Content-Type": "application/json"}
        )
        
        if response.status_code == 200:
            result = response.json()
            print("✓ Batch prediction successful")
            print(f"  Predictions: {result['predictions']}")
            print(f"  Fraud probabilities: {[f'{p:.4f}' for p in result['fraud_probabilities']]}")
        else:
            print(f"✗ Batch prediction failed: {response.status_code}")
            print(f"  Error: {response.text}")
            return False
        
        # Test single prediction
        print("\nTesting single prediction...")
        single_transaction = transactions[0]
        
        response = requests.post(
            f"{base_url}/predict_single",
            json=single_transaction,
            headers={"Content-Type": "application/json"}
        )
        
        if response.status_code == 200:
            result = response.json()
            print("✓ Single prediction successful")
            print(f"  Prediction: {result['prediction']}")
            print(f"  Fraud probability: {result['fraud_probability']:.4f}")
            print(f"  Is fraudulent: {result['is_fraudulent']}")
        else:
            print(f"✗ Single prediction failed: {response.status_code}")
            print(f"  Error: {response.text}")
            return False
        
        return True
        
    except Exception as e:
        print(f"✗ Error testing prediction: {e}")
        return False

def main():
    """Main test function"""
    print("Starting API tests...")
    
    # Test basic endpoints
    if not test_api_endpoints():
        print("\n✗ API endpoint tests failed")
        return False
    
    # Test prediction endpoints
    if not test_prediction_endpoint():
        print("\n✗ Prediction endpoint tests failed")
        return False
    
    print("\n✓ All API tests completed successfully!")
    return True

if __name__ == "__main__":
    main()
