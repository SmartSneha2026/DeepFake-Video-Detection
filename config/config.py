import os
from pathlib import Path
from typing import Dict, Any
import logging
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Config:
    """Base configuration class"""
    
    # Project paths
    BASE_DIR = Path(__file__).parent.parent
    MODELS_DIR = BASE_DIR / "models"
    DATA_DIR = BASE_DIR / "data"
    STATIC_DIR = BASE_DIR / "static"
    UPLOADS_DIR = STATIC_DIR / "uploads"
    RESULTS_DIR = STATIC_DIR / "results"
    
    # Create directories if they don't exist
    for dir_path in [MODELS_DIR, DATA_DIR, STATIC_DIR, UPLOADS_DIR, RESULTS_DIR]:
        dir_path.mkdir(exist_ok=True)
    
    # Model configurations
    MODEL_CONFIG = {
        'xception': {
            'input_size': (299, 299, 3),
            'preprocessing': 'xception',
            'weights': 'imagenet',
            'pooling': 'avg'
        },
        'lstm': {
            'sequence_length': 64,
            'hidden_units': 128,
            'dropout': 0.2,
            'recurrent_dropout': 0.2
        },
        'transformer': {
            'num_heads': 8,
            'ff_dim': 256,
            'num_transformer_blocks': 4,
            'embedding_dim': 256
        },
        'conv2d': {
            'filters': [32, 64, 128, 256],
            'kernel_size': 3,
            'pool_size': 2,
            'dropout': 0.3
        }
    }
    
    # Ensemble configuration
    ENSEMBLE_CONFIG = {
        'models': ['xception', 'lstm', 'transformer', 'conv2d'],
        'weights': [0.3, 0.2, 0.3, 0.2],  # Weight for each model
        'voting': 'soft'  # soft or hard voting
    }
    
    # Training configuration
    TRAINING_CONFIG = {
        'batch_size': 32,
        'epochs': 100,
        'learning_rate': 0.001,
        'patience': 10,
        'min_delta': 0.001,
        'validation_split': 0.2
    }
    
    # API configuration
    API_CONFIG = {
        'host': os.getenv('API_HOST', '0.0.0.0'),
        'port': int(os.getenv('API_PORT', 8000)),
        'debug': os.getenv('DEBUG', 'False').lower() == 'true',
        'max_file_size': 50 * 1024 * 1024,  # 50MB
        'allowed_extensions': {'.jpg', '.jpeg', '.png', '.gif', '.mp4', '.avi', '.mov'},
        'cors_origins': ['http://localhost:4200', 'http://localhost:3000']
    }
    
    # Database configuration
    DATABASE_CONFIG = {
        'url': os.getenv('DATABASE_URL', f'sqlite:///{BASE_DIR}/data/deepfake.db'),
        'echo': os.getenv('DB_ECHO', 'False').lower() == 'true'
    }
    
    # Logging configuration
    LOGGING_CONFIG = {
        'level': os.getenv('LOG_LEVEL', 'INFO'),
        'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        'file': BASE_DIR / 'logs' / 'app.log'
    }
    
    # Explainable AI configuration
    XAI_CONFIG = {
        'gradcam_layer': 'block14_sepconv2_act',  # Xception layer
        'shap_samples': 100,
        'lime_samples': 1000,
        'attention_heads': 8,
        'visualization_size': (224, 224)
    }
    
    # Security configuration
    SECURITY_CONFIG = {
        'secret_key': os.getenv('SECRET_KEY', 'your-secret-key-here'),
        'algorithm': 'HS256',
        'access_token_expire_minutes': 30
    }
    
    @classmethod
    def get_config(cls) -> Dict[str, Any]:
        """Get all configuration as a dictionary"""
        return {
            'model': cls.MODEL_CONFIG,
            'ensemble': cls.ENSEMBLE_CONFIG,
            'training': cls.TRAINING_CONFIG,
            'api': cls.API_CONFIG,
            'database': cls.DATABASE_CONFIG,
            'logging': cls.LOGGING_CONFIG,
            'xai': cls.XAI_CONFIG,
            'security': cls.SECURITY_CONFIG
        }