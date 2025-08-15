"""
FastAPI Application for Credit Card Fraud Detection
Provides RESTful API endpoints for real-time fraud detection
"""

from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator
from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np
import joblib
import os
import sys
import logging
from pathlib import Path
from datetime import datetime
import time

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from model_training import FraudDetectionModel

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Configuration
MODEL_PATH = os.getenv("MODEL_PATH", "models/fraud_detection_model.pkl")
MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "1000"))
API_VERSION = "1.0.0"

# Initialize FastAPI app
app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="Real-time fraud detection API using ensemble machine learning model",
    version=API_VERSION,
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model instance
model = None
model_load_time = None

# Pydantic model for transaction features with validation
class TransactionFeatures(BaseModel):
    """Transaction features model for API input validation"""
    Time: float = Field(..., description="Time of transaction", ge=0)
    V1: float = Field(..., description="PCA transformed feature V1")
    V2: float = Field(..., description="PCA transformed feature V2")
    V3: float = Field(..., description="PCA transformed feature V3")
    V4: float = Field(..., description="PCA transformed feature V4")
    V5: float = Field(..., description="PCA transformed feature V5")
    V6: float = Field(..., description="PCA transformed feature V6")
    V7: float = Field(..., description="PCA transformed feature V7")
    V8: float = Field(..., description="PCA transformed feature V8")
    V9: float = Field(..., description="PCA transformed feature V9")
    V10: float = Field(..., description="PCA transformed feature V10")
    V11: float = Field(..., description="PCA transformed feature V11")
    V12: float = Field(..., description="PCA transformed feature V12")
    V13: float = Field(..., description="PCA transformed feature V13")
    V14: float = Field(..., description="PCA transformed feature V14")
    V15: float = Field(..., description="PCA transformed feature V15")
    V16: float = Field(..., description="PCA transformed feature V16")
    V17: float = Field(..., description="PCA transformed feature V17")
    V18: float = Field(..., description="PCA transformed feature V18")
    V19: float = Field(..., description="PCA transformed feature V19")
    V20: float = Field(..., description="PCA transformed feature V20")
    V21: float = Field(..., description="PCA transformed feature V21")
    V22: float = Field(..., description="PCA transformed feature V22")
    V23: float = Field(..., description="PCA transformed feature V23")
    V24: float = Field(..., description="PCA transformed feature V24")
    V25: float = Field(..., description="PCA transformed feature V25")
    V26: float = Field(..., description="PCA transformed feature V26")
    V27: float = Field(..., description="PCA transformed feature V27")
    V28: float = Field(..., description="PCA transformed feature V28")
    Amount: float = Field(..., description="Transaction amount", ge=0)
    
    @validator('*')
    def check_finite(cls, v):
        """Check that all values are finite"""
        if not np.isfinite(v):
            raise ValueError('Value must be finite')
        return v

class PredictionResponse(BaseModel):
    """Response model for predictions"""
    predictions: List[int] = Field(..., description="Predicted class (0=legitimate, 1=fraudulent)")
    probabilities: List[List[float]] = Field(..., description="Prediction probabilities [legitimate, fraudulent]")
    fraud_probabilities: List[float] = Field(..., description="Probability of fraud for each transaction")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")
    timestamp: str = Field(..., description="Prediction timestamp")

class HealthResponse(BaseModel):
    """Health check response model"""
    status: str = Field(..., description="Service status")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    model_load_time: Optional[str] = Field(None, description="When model was loaded")
    uptime_seconds: float = Field(..., description="Service uptime in seconds")
    version: str = Field(..., description="API version")

# Global variables for monitoring
startup_time = time.time()

def load_model() -> bool:
    """Load the trained model with proper error handling"""
    global model, model_load_time
    
    try:
        # Use absolute path for model loading
        model_path = Path(MODEL_PATH)
        if not model_path.is_absolute():
            # Make relative to current working directory
            model_path = Path.cwd() / model_path
            
        if not model_path.exists():
            logger.error(f"Model file not found at {model_path}")
            return False
        
        model = FraudDetectionModel()
        model.load_model(str(model_path))
        model_load_time = datetime.now().isoformat()
        
        logger.info(f"✓ Model loaded successfully from {model_path}")
        return True
        
    except Exception as e:
        logger.error(f"✗ Error loading model: {e}")
        return False

def get_model() -> FraudDetectionModel:
    """Dependency to get the loaded model"""
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Please check server logs."
        )
    return model

@app.on_event("startup")
async def startup_event():
    """Initialize the application on startup"""
    logger.info("=== Starting Fraud Detection API ===")
    
    # Load the trained model
    if not load_model():
        logger.warning("⚠️  Warning: Model could not be loaded. API will not function properly.")
    else:
        logger.info("✓ API initialized successfully")

@app.get("/", response_model=Dict[str, Any])
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Credit Card Fraud Detection API",
        "version": API_VERSION,
        "status": "running",
        "model_loaded": model is not None,
        "endpoints": {
            "predict": "/predict",
            "predict_single": "/predict_single",
            "health": "/health",
            "docs": "/docs"
        }
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint with detailed status"""
    uptime = time.time() - startup_time
    
    return HealthResponse(
        status="healthy" if model is not None else "unhealthy",
        model_loaded=model is not None,
        model_load_time=model_load_time,
        uptime_seconds=uptime,
        version=API_VERSION
    )

@app.post("/predict", response_model=PredictionResponse, summary="Predict fraud for transactions")
async def predict_fraud(
    transactions: List[TransactionFeatures],
    model: FraudDetectionModel = Depends(get_model)
):
    """
    Predict whether transactions are fraudulent
    
    - **transactions**: List of transaction features to analyze
    
    Returns:
    - **predictions**: List of predicted classes (0=legitimate, 1=fraudulent)
    - **probabilities**: List of probability arrays [legitimate_prob, fraudulent_prob]
    - **fraud_probabilities**: List of fraud probabilities for each transaction
    - **processing_time_ms**: Processing time in milliseconds
    - **timestamp**: Prediction timestamp
    """
    
    start_time = time.time()
    
    # Input validation
    if not transactions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No transactions provided"
        )
    
    if len(transactions) > MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Too many transactions. Maximum {MAX_BATCH_SIZE} per request."
        )
    
    try:
        # Convert Pydantic models to DataFrame
        data_dicts = [t.dict() for t in transactions]
        input_df = pd.DataFrame(data_dicts)
        
        # Use the model's stored feature columns to ensure correct order
        if model.feature_columns:
            # Ensure all required columns are present
            missing_cols = set(model.feature_columns) - set(input_df.columns)
            if missing_cols:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Missing required columns: {list(missing_cols)}"
                )
            # Reorder columns to match training data
            input_df = input_df[model.feature_columns]
        else:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Model feature columns not available"
            )
        
        # Make predictions
        predictions, probabilities = model.predict(input_df)
        
        # Extract fraud probabilities
        fraud_probabilities = probabilities[:, 1].tolist()
        
        processing_time = (time.time() - start_time) * 1000  # Convert to milliseconds
        
        logger.info(f"Processed {len(transactions)} transactions in {processing_time:.2f}ms")
        
        return PredictionResponse(
            predictions=predictions.tolist(),
            probabilities=probabilities.tolist(),
            fraud_probabilities=fraud_probabilities,
            processing_time_ms=processing_time,
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, 
            detail=f"Prediction error: {str(e)}"
        )

@app.post("/predict_single", response_model=Dict[str, Any], summary="Predict fraud for a single transaction")
async def predict_single_transaction(transaction: TransactionFeatures):
    """
    Predict fraud for a single transaction
    
    - **transaction**: Single transaction features to analyze
    
    Returns:
    - **prediction**: Predicted class (0=legitimate, 1=fraudulent)
    - **probabilities**: Probability array [legitimate_prob, fraudulent_prob]
    - **fraud_probability**: Probability of fraud
    - **is_fraudulent**: Boolean indicating if transaction is flagged as fraudulent
    """
    
    if model is None:
        raise HTTPException(
            status_code=500, 
            detail="Model not loaded. Please check server logs."
        )
    
    try:
        # Convert single transaction to list format
        transactions = [transaction]
        
        # Use the main predict endpoint
        result = await predict_fraud(transactions)
        
        # Extract single result
        prediction = result.predictions[0]
        probabilities = result.probabilities[0]
        fraud_probability = result.fraud_probabilities[0]
        
        return {
            "prediction": prediction,
            "probabilities": probabilities,
            "fraud_probability": fraud_probability,
            "is_fraudulent": bool(prediction),
            "confidence": max(probabilities)
        }
        
    except Exception as e:
        raise HTTPException(
            status_code=400, 
            detail=f"Prediction error: {str(e)}"
        )

if __name__ == "__main__":
    import uvicorn
    
    # Run the API server
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
