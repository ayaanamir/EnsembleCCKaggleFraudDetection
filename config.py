"""
Configuration management for the Fraud Detection System
"""

import os
from pathlib import Path
from typing import Optional
from dataclasses import dataclass

@dataclass
class ModelConfig:
    """Model training and inference configuration"""
    random_state: int = 42
    test_size: float = 0.2
    use_smote: bool = True
    smote_sampling_strategy: float = 0.3
    cv_folds: int = 5
    
    # Ensemble parameters
    n_estimators_rf: int = 100
    max_depth_rf: int = 8
    min_samples_split_rf: int = 10
    min_samples_leaf_rf: int = 4
    
    # Logistic Regression parameters
    max_iter_lr: int = 1000
    C_lr: float = 1.0
    C_meta: float = 0.1

@dataclass
class APIConfig:
    """API configuration"""
    host: str = "0.0.0.0"
    port: int = 8000
    reload: bool = True
    log_level: str = "info"
    max_batch_size: int = 1000
    version: str = "1.0.0"
    
    # CORS settings
    allow_origins: list = None
    allow_credentials: bool = True
    allow_methods: list = None
    allow_headers: list = None
    
    def __post_init__(self):
        if self.allow_origins is None:
            self.allow_origins = ["*"]
        if self.allow_methods is None:
            self.allow_methods = ["*"]
        if self.allow_headers is None:
            self.allow_headers = ["*"]

@dataclass
class DataConfig:
    """Data processing configuration"""
    dataset_path: str = "creditcard.csv"
    model_save_path: str = "models/fraud_detection_model.pkl"
    max_memory_usage: Optional[int] = None  # MB
    
    # Feature validation
    expected_columns: list = None
    required_columns: list = None
    
    def __post_init__(self):
        if self.expected_columns is None:
            self.expected_columns = ['Time', 'Amount'] + [f'V{i}' for i in range(1, 29)] + ['Class']
        if self.required_columns is None:
            self.required_columns = ['Time', 'Amount', 'Class'] + [f'V{i}' for i in range(1, 29)]

@dataclass
class LoggingConfig:
    """Logging configuration"""
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    file_path: Optional[str] = None
    max_file_size: int = 10 * 1024 * 1024  # 10MB
    backup_count: int = 5

class Config:
    """Main configuration class"""
    
    def __init__(self):
        # Load from environment variables
        self.model = ModelConfig(
            random_state=int(os.getenv("RANDOM_STATE", "42")),
            test_size=float(os.getenv("TEST_SIZE", "0.2")),
            use_smote=os.getenv("USE_SMOTE", "true").lower() == "true",
            smote_sampling_strategy=float(os.getenv("SMOTE_SAMPLING_STRATEGY", "0.3")),
            cv_folds=int(os.getenv("CV_FOLDS", "5"))
        )
        
        self.api = APIConfig(
            host=os.getenv("API_HOST", "0.0.0.0"),
            port=int(os.getenv("API_PORT", "8000")),
            reload=os.getenv("API_RELOAD", "true").lower() == "true",
            log_level=os.getenv("API_LOG_LEVEL", "info"),
            max_batch_size=int(os.getenv("MAX_BATCH_SIZE", "1000")),
            version=os.getenv("API_VERSION", "1.0.0")
        )
        
        self.data = DataConfig(
            dataset_path=os.getenv("DATASET_PATH", "creditcard.csv"),
            model_save_path=os.getenv("MODEL_PATH", "models/fraud_detection_model.pkl"),
            max_memory_usage=int(os.getenv("MAX_MEMORY_USAGE", "0")) if os.getenv("MAX_MEMORY_USAGE") else None
        )
        
        self.logging = LoggingConfig(
            level=os.getenv("LOG_LEVEL", "INFO"),
            format=os.getenv("LOG_FORMAT", "%(asctime)s - %(name)s - %(levelname)s - %(message)s"),
            file_path=os.getenv("LOG_FILE_PATH"),
            max_file_size=int(os.getenv("LOG_MAX_FILE_SIZE", str(10 * 1024 * 1024))),
            backup_count=int(os.getenv("LOG_BACKUP_COUNT", "5"))
        )
    
    def validate(self):
        """Validate configuration settings"""
        errors = []
        
        # Validate model config
        if not (0 < self.model.test_size < 1):
            errors.append("test_size must be between 0 and 1")
        if self.model.cv_folds < 2:
            errors.append("cv_folds must be at least 2")
        if self.model.random_state < 0:
            errors.append("random_state must be non-negative")
        
        # Validate API config
        if not (1024 <= self.api.port <= 65535):
            errors.append("port must be between 1024 and 65535")
        if self.api.max_batch_size <= 0:
            errors.append("max_batch_size must be positive")
        
        # Validate data config
        if not Path(self.data.dataset_path).exists():
            errors.append(f"Dataset file not found: {self.data.dataset_path}")
        
        if errors:
            raise ValueError(f"Configuration validation failed: {'; '.join(errors)}")
    
    def get_model_path(self) -> Path:
        """Get absolute path to model file"""
        model_path = Path(self.data.model_save_path)
        if not model_path.is_absolute():
            model_path = Path.cwd() / model_path
        return model_path
    
    def get_dataset_path(self) -> Path:
        """Get absolute path to dataset file"""
        dataset_path = Path(self.data.dataset_path)
        if not dataset_path.is_absolute():
            dataset_path = Path.cwd() / dataset_path
        return dataset_path

# Global configuration instance
config = Config()

def load_config_from_env():
    """Load configuration from environment variables"""
    global config
    config = Config()
    config.validate()
    return config
