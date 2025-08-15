"""
Model Training Module for Credit Card Fraud Detection
Implements ensemble model training with stacking classifier
"""

import pandas as pd
import numpy as np
import logging
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import StackingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, confusion_matrix, classification_report
)
from imblearn.over_sampling import SMOTE
import joblib
import warnings
import os
from typing import Tuple, Dict, Any, Optional
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class FraudDetectionModel:
    """Ensemble model for credit card fraud detection"""
    
    def __init__(self, random_state: int = 42):
        """
        Initialize the fraud detection model
        
        Args:
            random_state: Random seed for reproducibility
        """
        if not isinstance(random_state, int) or random_state < 0:
            raise ValueError("random_state must be a non-negative integer")
            
        self.random_state = random_state
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = None
        self.smote = SMOTE(random_state=random_state, k_neighbors=1)
        self.is_trained = False
        
        logger.info(f"FraudDetectionModel initialized with random_state={random_state}")
        
    def prepare_data(self, df: pd.DataFrame, test_size: float = 0.2, use_smote: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Prepare data for training with proper validation
        
        Args:
            df: Input DataFrame with features and target
            test_size: Proportion of data to use for testing
            use_smote: Whether to apply SMOTE for class balancing
            
        Returns:
            Tuple of (X_train_balanced, X_test, y_train_balanced, y_test)
        """
        logger.info("=== Preparing Data (No Data Leakage) ===")
        
        # Input validation
        if not isinstance(df, pd.DataFrame):
            raise TypeError("df must be a pandas DataFrame")
        if 'Class' not in df.columns:
            raise ValueError("DataFrame must contain 'Class' column")
        if not (0 < test_size < 1):
            raise ValueError("test_size must be between 0 and 1")
        if df.empty:
            raise ValueError("DataFrame cannot be empty")
        
        # Check for missing values
        missing_values = df.isnull().sum().sum()
        if missing_values > 0:
            logger.warning(f"Found {missing_values} missing values in dataset")
        
        # Separate features and target
        X = df.drop('Class', axis=1)
        y = df['Class']
        
        # Validate target values
        unique_classes = y.unique()
        if len(unique_classes) != 2:
            raise ValueError(f"Expected 2 classes, found {len(unique_classes)}: {unique_classes}")
        if not all(cls in [0, 1] for cls in unique_classes):
            raise ValueError("Target values must be 0 or 1")
        
        # Store feature columns for later use
        self.feature_columns = list(X.columns)
        
        # Split data with stratification to maintain class distribution
        # IMPORTANT: Split BEFORE any scaling to prevent data leakage
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, 
            stratify=y
        )
        
        logger.info(f"Original training set: {X_train.shape[0]} samples")
        logger.info(f"Original training class distribution: {y_train.value_counts().to_dict()}")
        
        # Apply SMOTE to balance the training data (ONLY on training data)
        if use_smote and y_train.value_counts()[1] > 5:  # Need at least 5 fraud cases for SMOTE
            logger.info("Applying SMOTE to balance training data...")
            # Use more conservative balancing (not 1:1)
            minority_ratio = len(y_train[y_train==1]) / len(y_train[y_train==0])
            sampling_strategy = min(0.3, minority_ratio * 2)  # Double the minority ratio, cap at 0.3
            self.smote = SMOTE(
                random_state=self.random_state, 
                k_neighbors=min(5, y_train.value_counts()[1] - 1),
                sampling_strategy=sampling_strategy
            )
            X_train_balanced, y_train_balanced = self.smote.fit_resample(X_train, y_train)
            logger.info(f"Balanced training set: {X_train_balanced.shape[0]} samples")
            logger.info(f"Balanced training class distribution: {pd.Series(y_train_balanced).value_counts().to_dict()}")
        else:
            X_train_balanced, y_train_balanced = X_train, y_train
            logger.info("SMOTE skipped - insufficient fraud cases or disabled")
        
        logger.info(f"Test set: {X_test.shape[0]} samples")
        logger.info(f"Test class distribution: {y_test.value_counts().to_dict()}")
        
        return X_train_balanced, X_test, y_train_balanced, y_test
    
    def create_ensemble_model(self):
        """Create the ensemble model with stacking classifier"""
        print("=== Creating Ensemble Model ===")
        
        # Define base models with better parameters for imbalanced data
        base_models = [
            ('lr', LogisticRegression(
                solver='liblinear', 
                random_state=self.random_state, 
                class_weight='balanced',
                max_iter=1000,
                C=1.0
            )),
            ('rf', RandomForestClassifier(
                n_estimators=100,  # Reduced for faster training
                random_state=self.random_state, 
                class_weight='balanced',
                n_jobs=-1,
                max_depth=8,  # Reduced to prevent overfitting
                min_samples_split=10,
                min_samples_leaf=4
            ))
        ]
        
        # Meta-model
        meta_model = LogisticRegression(
            solver='liblinear', 
            random_state=self.random_state, 
            class_weight='balanced',
            C=0.1
        )
        
        # Create stacking classifier
        self.model = StackingClassifier(
            estimators=base_models,
            final_estimator=meta_model,
            cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=self.random_state),
            passthrough=False
        )
        
        print("✓ Ensemble model created successfully")
        print(f"Base models: {[name for name, _ in base_models]}")
        print(f"Meta-model: {type(meta_model).__name__}")
        
    def train_model(self, X_train, y_train):
        """Train the ensemble model - FIXED: Scaler fit only on training data"""
        print("=== Training Model ===")
        
        if self.model is None:
            self.create_ensemble_model()
        
        # CRITICAL FIX: Scale features using ONLY training data
        print("Fitting scaler on training data only...")
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # Train the model
        print("Training ensemble model...")
        self.model.fit(X_train_scaled, y_train)
        
        print("✓ Model training completed")
        
    def evaluate_model(self, X_test, y_test):
        """Evaluate the trained model - FIXED: Transform test data with fitted scaler"""
        print("=== Model Evaluation ===")
        
        # CRITICAL FIX: Transform test data using the scaler fitted on training data
        X_test_scaled = self.scaler.transform(X_test)
        
        # Make predictions
        y_pred = self.model.predict(X_test_scaled)
        y_proba = self.model.predict_proba(X_test_scaled)[:, 1]
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1_score': f1_score(y_test, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_test, y_proba) if len(np.unique(y_test)) > 1 else 0.5
        }
        
        # Print results
        print("Model Performance Metrics:")
        for metric, value in metrics.items():
            print(f"  {metric.replace('_', ' ').title()}: {value:.4f}")
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        print(f"\nConfusion Matrix:\n{cm}")
        
        # Classification report
        print(f"\nClassification Report:\n{classification_report(y_test, y_pred, zero_division=0)}")
        
        return metrics, y_pred, y_proba
    
    def cross_validate_model(self, X, y, cv_folds=5):
        """Perform cross-validation to get more realistic performance estimates"""
        print("=== Cross-Validation ===")
        
        # Create a pipeline that includes scaling and the ensemble model
        from sklearn.pipeline import Pipeline as SklearnPipeline
        
        # Define base models for CV
        base_models = [
            ('lr', LogisticRegression(
                solver='liblinear', 
                random_state=self.random_state, 
                class_weight='balanced',
                max_iter=1000
            )),
            ('rf', RandomForestClassifier(
                n_estimators=50,  # Smaller for CV
                random_state=self.random_state, 
                class_weight='balanced',
                n_jobs=-1
            ))
        ]
        
        # Create stacking classifier for CV
        cv_model = StackingClassifier(
            estimators=base_models,
            final_estimator=LogisticRegression(solver='liblinear', random_state=self.random_state),
            cv=3
        )
        
        # Create pipeline with scaling
        pipeline = SklearnPipeline([
            ('scaler', StandardScaler()),
            ('classifier', cv_model)
        ])
        
        # Perform cross-validation
        cv_scores = cross_val_score(
            pipeline, X, y, 
            cv=StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=self.random_state),
            scoring='roc_auc'
        )
        
        print(f"Cross-validation ROC-AUC scores: {cv_scores}")
        print(f"Mean CV ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        return cv_scores
    
    def save_model(self, filepath='models/fraud_detection_model.pkl'):
        """Save the trained model"""
        # Create models directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Save the complete pipeline
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_columns': self.feature_columns,
            'random_state': self.random_state
        }
        
        joblib.dump(model_data, filepath)
        print(f"✓ Model saved to {filepath}")
    
    def load_model(self, filepath='models/fraud_detection_model.pkl'):
        """Load a trained model"""
        model_data = joblib.load(filepath)
        
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_columns = model_data['feature_columns']
        self.random_state = model_data['random_state']
        
        print(f"✓ Model loaded from {filepath}")
    
    def predict(self, X):
        """Make predictions on new data"""
        if self.model is None:
            raise ValueError("Model not trained or loaded")
        
        # Ensure correct column order
        if self.feature_columns:
            X = X[self.feature_columns]
        
        # Scale features using the fitted scaler
        X_scaled = self.scaler.transform(X)
        
        # Make predictions
        predictions = self.model.predict(X_scaled)
        probabilities = self.model.predict_proba(X_scaled)
        
        return predictions, probabilities

def train_fraud_detection_model(df, save_model=True, use_smote=True, perform_cv=True):
    """Complete training pipeline with data leakage fixes"""
    print("=== Fraud Detection Model Training Pipeline (Fixed) ===")
    
    # Initialize model
    model = FraudDetectionModel()
    
    # Prepare data (no data leakage)
    X_train, X_test, y_train, y_test = model.prepare_data(df, use_smote=use_smote)
    
    # Perform cross-validation if requested
    if perform_cv:
        print("\nPerforming cross-validation on full dataset...")
        X_full = df.drop('Class', axis=1)
        y_full = df['Class']
        cv_scores = model.cross_validate_model(X_full, y_full)
    
    # Train model
    model.train_model(X_train, y_train)
    
    # Evaluate model
    metrics, y_pred, y_proba = model.evaluate_model(X_test, y_test)
    
    # Save model
    if save_model:
        model.save_model()
    
    print("\n=== Training Pipeline Completed ===")
    return model, metrics

if __name__ == "__main__":
    # Test with sample data
    print("Testing model training with sample data...")
    
    # Load sample data
    df_sample = pd.read_csv('creditcard.csv', nrows=10000)
    
    # Train model
    model, metrics = train_fraud_detection_model(df_sample, save_model=False, perform_cv=True)
    
    print("✓ Model training test completed!")
