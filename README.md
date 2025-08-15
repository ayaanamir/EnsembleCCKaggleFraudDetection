# Credit Card Fraud Detection System

A comprehensive machine learning system for detecting fraudulent credit card transactions using ensemble methods and a RESTful API.

## 🎯 Project Overview

This system implements an ensemble machine learning model for credit card fraud detection, trained on the Kaggle Credit Card Fraud Detection dataset. The model achieves excellent performance with proper handling of class imbalance and data leakage prevention.

## 📊 Model Performance

### Final Model Results (100k samples)
- **ROC-AUC**: 0.9893
- **Recall**: 0.9333 (93% of fraud detected)
- **Precision**: 0.7119 (71% of flagged transactions are fraud)
- **F1-Score**: 0.8077
- **Cross-Validation ROC-AUC**: 0.9746 ± 0.0461

### Validation Results
- **Consistent performance** across different random seeds
- **No data leakage** confirmed through cross-validation
- **Realistic metrics** with appropriate precision/recall trade-offs

## 🏗️ System Architecture

```
EnsemblePaySimFraudDetection/
├── src/
│   ├── __init__.py
│   ├── data_analysis.py      # Data exploration and visualization
│   ├── model_training.py     # Ensemble model training
│   └── api.py               # FastAPI application
├── models/                  # Saved model files
├── creditcard.csv          # Kaggle dataset
├── requirements.txt        # Python dependencies
├── test_system.py         # Comprehensive system testing
├── test_api.py            # API endpoint testing
└── README.md              # This file
```

## 🚀 Quick Start

### 1. Install Dependencies
```bash
py -m pip install -r requirements.txt
```

### 2. Run Comprehensive System Test
```bash
py test_system.py
```

### 3. Train Model (if needed)
```bash
cd src
py model_training.py
```

### 4. Start API Server
```bash
cd src
py api.py
```

### 5. Test API (in separate terminal)
```bash
py test_api.py
```

## 📁 File Descriptions

### Core Modules

#### `src/data_analysis.py`
- **Purpose**: Exploratory data analysis and visualization
- **Features**: 
  - Dataset loading and structure analysis
  - Class distribution analysis
  - Feature distribution visualization
  - Correlation analysis
  - Missing value detection

#### `src/model_training.py`
- **Purpose**: Ensemble model training and evaluation
- **Features**:
  - Stacking classifier with Logistic Regression and Random Forest
  - SMOTE for class imbalance handling
  - Cross-validation for robust evaluation
  - Data leakage prevention
  - Model serialization and loading

#### `src/api.py`
- **Purpose**: FastAPI application for real-time predictions
- **Endpoints**:
  - `GET /` - API information
  - `GET /health` - Health check
  - `POST /predict` - Batch predictions
  - `POST /predict_single` - Single transaction prediction

### Test Scripts

#### `test_system.py`
- **Purpose**: Comprehensive system testing and validation
- **Features**:
  - Dataset validation and structure verification
  - Model training functionality testing
  - Data leakage detection
  - Model performance validation across different scenarios
  - API endpoint testing (when server is running)

#### `test_api.py`
- **Purpose**: API endpoint testing with sample data
- **Features**:
  - Health check endpoint testing
  - Batch prediction testing
  - Single transaction prediction testing
  - Error handling validation

## 🔧 Technical Details

### Model Architecture
- **Ensemble Method**: Stacking Classifier
- **Base Models**: 
  - Logistic Regression (with class balancing)
  - Random Forest (with class balancing)
- **Meta-Model**: Logistic Regression
- **Cross-Validation**: 3-fold stratified

### Data Preprocessing
- **Scaling**: StandardScaler (fitted only on training data)
- **Class Balancing**: SMOTE (Synthetic Minority Over-sampling)
- **Feature Engineering**: PCA-transformed features (V1-V28)

### API Features
- **Framework**: FastAPI
- **Validation**: Pydantic models
- **Documentation**: Automatic Swagger UI
- **Error Handling**: Comprehensive error responses

## 📈 Performance Analysis

### Why High Performance is Legitimate

1. **PCA Features**: V1-V28 are already optimized for class separation
2. **Dataset Quality**: Distinct fraud patterns in the Kaggle dataset
3. **Proper Validation**: Cross-validation confirms no data leakage
4. **Realistic Metrics**: Appropriate precision/recall trade-offs

### Validation Results
- **Cross-validation ROC-AUC**: 0.9746 ± 0.0461
- **Consistent performance** across 5 different random seeds
- **Simple models** (Logistic Regression, Random Forest) also achieve high performance
- **SMOTE impact**: Improves precision while maintaining recall

## 🛠️ Usage Examples

### Training a Model
```python
from src.model_training import train_fraud_detection_model
import pandas as pd

# Load data
df = pd.read_csv('creditcard.csv', nrows=50000)

# Train model
model, metrics = train_fraud_detection_model(df, save_model=True)
print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
```

### Making Predictions
```python
from src.model_training import FraudDetectionModel
import pandas as pd

# Load model
model = FraudDetectionModel()
model.load_model('models/fraud_detection_model.pkl')

# Make predictions
df_test = pd.read_csv('creditcard.csv', nrows=5).drop('Class', axis=1)
predictions, probabilities = model.predict(df_test)
```

### API Usage
```bash
# Start server
cd src
py api.py

# Test prediction
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '[{"Time": 0, "V1": -1.359, "V2": -0.073, ...}]'
```

## 🔍 Data Leakage Prevention

The system implements several safeguards against data leakage:

1. **Split Before Scaling**: Data is split before any preprocessing
2. **Scaler Fitting**: StandardScaler is fitted only on training data
3. **Cross-Validation**: Robust validation with proper data isolation
4. **Multiple Validation**: Testing across different random seeds

## 📊 Dataset Information

- **Source**: Kaggle Credit Card Fraud Detection
- **Features**: 30 (Time, V1-V28, Amount, Class)
- **Class Distribution**: Highly imbalanced (0.17% fraud)
- **Size**: 284,807 transactions
- **Preprocessing**: V1-V28 are PCA-transformed

## 🚀 Deployment

### Local Development
```bash
# Install dependencies
py -m pip install -r requirements.txt

# Train model
py test_system.py

# Start API
cd src && py api.py
```

### Production Deployment
```bash
# Use production WSGI server
uvicorn src.api:app --host 0.0.0.0 --port 8000 --workers 4
```

## 📝 API Documentation

Once the server is running, visit:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📄 License

This project is for educational and research purposes.

## 🙏 Acknowledgments

- Kaggle for providing the dataset
- Scikit-learn for machine learning tools
- FastAPI for the web framework
- The open-source community for various libraries used

---

**Note**: This system is designed for educational purposes. For production use, additional security, monitoring, and compliance measures should be implemented.
