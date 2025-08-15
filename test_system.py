"""
Comprehensive System Test Script
Consolidates all testing functionality for the fraud detection system
"""

import sys
import os
import pandas as pd
import numpy as np
import requests
import time
from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, recall_score, precision_score, f1_score

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from model_training import FraudDetectionModel

def test_dataset():
    """Test basic dataset functionality"""
    print("=== Testing Credit Card Fraud Dataset ===")
    
    try:
        # Load a small sample
        print("Loading sample data...")
        df = pd.read_csv('creditcard.csv', nrows=1000)
        print(f"✓ Successfully loaded {df.shape[0]} rows, {df.shape[1]} columns")
        
        # Check basic structure
        print(f"✓ Columns: {list(df.columns)}")
        print(f"✓ Data types: {df.dtypes.unique()}")
        
        # Check for missing values
        missing = df.isnull().sum().sum()
        print(f"✓ Missing values: {missing}")
        
        # Check class distribution
        class_dist = df['Class'].value_counts()
        print(f"✓ Class distribution: {dict(class_dist)}")
        
        # Check key features
        print(f"✓ Time range: {df['Time'].min()} to {df['Time'].max()}")
        print(f"✓ Amount range: {df['Amount'].min():.2f} to {df['Amount'].max():.2f}")
        
        print("\n✓ Dataset test completed successfully!")
        return True, df
        
    except Exception as e:
        print(f"✗ Error: {e}")
        return False, None

def test_model_training():
    """Test the model training functionality"""
    print("\n=== Testing Model Training ===")
    
    try:
        # Load sample data for training
        print("Loading sample data...")
        df_sample = pd.read_csv('creditcard.csv', nrows=20000)
        print(f"✓ Loaded {df_sample.shape[0]} samples")
        
        # Check class distribution
        class_dist = df_sample['Class'].value_counts()
        print(f"✓ Class distribution: {dict(class_dist)}")
        
        # Test model training
        print("\nTesting model training...")
        model = FraudDetectionModel()
        X_train, X_test, y_train, y_test = model.prepare_data(df_sample, use_smote=True)
        model.train_model(X_train, y_train)
        metrics, y_pred, y_proba = model.evaluate_model(X_test, y_test)
        
        print("\n✓ Model training test completed successfully!")
        print(f"✓ Final ROC-AUC: {metrics['roc_auc']:.4f}")
        print(f"✓ Final Recall: {metrics['recall']:.4f}")
        print(f"✓ Final Precision: {metrics['precision']:.4f}")
        
        return True, model, metrics
        
    except Exception as e:
        print(f"✗ Error in model training test: {e}")
        import traceback
        traceback.print_exc()
        return False, None, None

def test_data_leakage():
    """Test for data leakage by checking if model can predict on shuffled data"""
    print("\n=== Testing for Data Leakage ===")
    
    try:
        # Load data
        df = pd.read_csv('creditcard.csv', nrows=10000)
        X = df.drop('Class', axis=1)
        y = df['Class']
        
        # Create model
        model = FraudDetectionModel(random_state=42)
        
        # Train on original data
        X_train, X_test, y_train, y_test = model.prepare_data(df, test_size=0.2, use_smote=True)
        model.train_model(X_train, y_train)
        
        # Test on original test data
        metrics_original, _, _ = model.evaluate_model(X_test, y_test)
        print(f"Original test ROC-AUC: {metrics_original['roc_auc']:.4f}")
        
        # Shuffle the features (break feature-target relationships)
        X_shuffled = X.copy()
        for col in X_shuffled.columns:
            X_shuffled[col] = shuffle(X_shuffled[col], random_state=42)
        
        # Split shuffled data
        X_train_shuffled, X_test_shuffled, y_train_shuffled, y_test_shuffled = train_test_split(
            X_shuffled, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train new model on shuffled data
        model_shuffled = FraudDetectionModel(random_state=42)
        X_train_balanced_shuffled, _, y_train_balanced_shuffled, _ = model_shuffled.prepare_data(
            pd.concat([X_train_shuffled, y_train_shuffled], axis=1), use_smote=True
        )
        model_shuffled.train_model(X_train_balanced_shuffled, y_train_balanced_shuffled)
        
        # Test on shuffled test data
        metrics_shuffled, _, _ = model_shuffled.evaluate_model(X_test_shuffled, y_test_shuffled)
        print(f"Shuffled test ROC-AUC: {metrics_shuffled['roc_auc']:.4f}")
        
        # If shuffled performance is still high, there might be data leakage
        if metrics_shuffled['roc_auc'] > 0.8:
            print("⚠️  WARNING: High performance on shuffled data suggests possible data leakage!")
            return False
        else:
            print("✓ Shuffled data performance is reasonable - no obvious data leakage")
            return True
            
    except Exception as e:
        print(f"✗ Error in data leakage test: {e}")
        return False

def test_api_endpoints():
    """Test the API endpoints"""
    print("\n=== Testing Fraud Detection API ===")
    
    base_url = "http://localhost:8000"
    
    try:
        # Test health endpoint
        print("Testing health endpoint...")
        response = requests.get(f"{base_url}/health", timeout=5)
        if response.status_code == 200:
            print("✓ Health endpoint working")
            print(f"  Response: {response.json()}")
        else:
            print(f"✗ Health endpoint failed: {response.status_code}")
            return False
        
        # Test root endpoint
        print("\nTesting root endpoint...")
        response = requests.get(f"{base_url}/", timeout=5)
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
            headers={"Content-Type": "application/json"},
            timeout=10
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
            headers={"Content-Type": "application/json"},
            timeout=10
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

def test_model_validation():
    """Test model performance across different scenarios"""
    print("\n=== Testing Model Validation ===")
    
    try:
        # Load data
        df = pd.read_csv('creditcard.csv', nrows=20000)
        print(f"Loaded {df.shape[0]} samples")
        
        # Test with different random seeds
        seeds = [42, 123, 456]
        results = []
        
        for seed in seeds:
            print(f"\n--- Testing with random_state={seed} ---")
            
            # Create model with specific seed
            model = FraudDetectionModel(random_state=seed)
            
            # Prepare data
            X_train, X_test, y_train, y_test = model.prepare_data(df, test_size=0.2, use_smote=True)
            
            # Train model
            model.train_model(X_train, y_train)
            
            # Evaluate
            metrics, y_pred, y_proba = model.evaluate_model(X_test, y_test)
            
            results.append({
                'seed': seed,
                'roc_auc': metrics['roc_auc'],
                'recall': metrics['recall'],
                'precision': metrics['precision'],
                'f1_score': metrics['f1_score']
            })
            
            print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
        
        # Analyze results
        print("\n=== Results Summary ===")
        df_results = pd.DataFrame(results)
        
        for metric in ['roc_auc', 'recall', 'precision', 'f1_score']:
            mean_val = df_results[metric].mean()
            std_val = df_results[metric].std()
            print(f"{metric.replace('_', ' ').title()}: {mean_val:.4f} ± {std_val:.4f}")
        
        return True
        
    except Exception as e:
        print(f"✗ Error in model validation: {e}")
        return False

def main():
    """Run all system tests"""
    print("=== Fraud Detection System - Comprehensive Testing ===")
    
    results = {}
    
    # Test dataset
    dataset_ok, df = test_dataset()
    results['dataset'] = dataset_ok
    
    # Test model training
    if dataset_ok:
        training_ok, model, metrics = test_model_training()
        results['training'] = training_ok
        
        # Test data leakage
        if training_ok:
            leakage_ok = test_data_leakage()
            results['data_leakage'] = leakage_ok
            
            # Test model validation
            validation_ok = test_model_validation()
            results['validation'] = validation_ok
    
    # Test API (only if server is running)
    print("\n=== API Testing ===")
    print("Note: API tests require the server to be running (py src/api.py)")
    
    api_endpoints_ok = test_api_endpoints()
    results['api_endpoints'] = api_endpoints_ok
    
    if api_endpoints_ok:
        api_prediction_ok = test_prediction_endpoint()
        results['api_prediction'] = api_prediction_ok
    
    # Summary
    print("\n=== Test Results Summary ===")
    for test_name, result in results.items():
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{test_name.replace('_', ' ').title()}: {status}")
    
    all_passed = all(results.values())
    if all_passed:
        print("\n🎉 All tests passed! System is working correctly.")
    else:
        print("\n⚠️  Some tests failed. Please review the issues above.")
    
    return all_passed

if __name__ == "__main__":
    main()
