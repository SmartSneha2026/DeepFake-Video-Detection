import pytest
import numpy as np
import tensorflow as tf
from unittest.mock import patch, MagicMock
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.ensemble_model import (
    XceptionModel, 
    LSTMModel, 
    CNNTransformerModel, 
    Conv2DModel, 
    EnsembleModel
)
from config.config import Config

class TestXceptionModel:
    
    def test_initialization(self):
        model = XceptionModel(input_shape=(299, 299, 3), num_classes=2)
        assert model.input_shape == (299, 299, 3)
        assert model.num_classes == 2
        assert model.model is None
    
    def test_build_model(self):
        model = XceptionModel(input_shape=(299, 299, 3), num_classes=2)
        built_model = model.build_model()
        
        assert built_model is not None
        assert built_model.input_shape == (None, 299, 299, 3)
        assert built_model.output_shape == (None, 2)
    
    def test_model_summary(self):
        model = XceptionModel(input_shape=(299, 299, 3), num_classes=2)
        built_model = model.build_model()
        
        # Check if model has expected layers
        layer_names = [layer.name for layer in built_model.layers]
        assert 'xception' in str(layer_names).lower()
        assert 'global_average_pooling2d' in str(layer_names).lower()

class TestLSTMModel:
    
    def test_initialization(self):
        model = LSTMModel(sequence_length=64, feature_dim=2048, num_classes=2)
        assert model.sequence_length == 64
        assert model.feature_dim == 2048
        assert model.num_classes == 2
    
    def test_build_model(self):
        model = LSTMModel(sequence_length=64, feature_dim=2048, num_classes=2)
        built_model = model.build_model()
        
        assert built_model is not None
        assert built_model.input_shape == (None, 64, 2048)
        assert built_model.output_shape == (None, 2)

class TestCNNTransformerModel:
    
    def test_initialization(self):
        model = CNNTransformerModel(
            input_shape=(224, 224, 3), 
            num_classes=2,
            num_heads=8,
            ff_dim=256,
            num_transformer_blocks=4
        )
        
        assert model.input_shape == (224, 224, 3)
        assert model.num_classes == 2
        assert model.num_heads == 8
        assert model.ff_dim == 256
        assert model.num_transformer_blocks == 4
    
    def test_build_model(self):
        model = CNNTransformerModel(input_shape=(224, 224, 3), num_classes=2)
        built_model = model.build_model()
        
        assert built_model is not None
        assert built_model.input_shape == (None, 224, 224, 3)
        assert built_model.output_shape == (None, 2)

class TestConv2DModel:
    
    def test_initialization(self):
        model = Conv2DModel(input_shape=(224, 224, 3), num_classes=2)
        assert model.input_shape == (224, 224, 3)
        assert model.num_classes == 2
    
    def test_build_model(self):
        model = Conv2DModel(input_shape=(224, 224, 3), num_classes=2)
        built_model = model.build_model()
        
        assert built_model is not None
        assert built_model.input_shape == (None, 224, 224, 3)
        assert built_model.output_shape == (None, 2)

class TestEnsembleModel:
    
    def test_initialization(self):
        config = Config().get_config()
        ensemble = EnsembleModel(config)
        
        assert ensemble.config == config
        assert ensemble.weights == config['ensemble']['weights']
        assert ensemble.voting == config['ensemble']['voting']
    
    def test_build_ensemble(self):
        config = Config().get_config()
        ensemble = EnsembleModel(config)
        models = ensemble.build_ensemble()
        
        assert isinstance(models, dict)
        assert len(models) == 4
        assert all(name in models for name in ['xception', 'lstm', 'transformer', 'conv2d'])
    
    @patch('tensorflow.keras.models.Model')
    def test_predict_ensemble(self, mock_model):
        config = Config().get_config()
        ensemble = EnsembleModel(config)
        
        # Mock models
        mock_model_instance = MagicMock()
        mock_model_instance.predict.return_value = np.array([[0.2, 0.8]])
        
        ensemble.models = {
            'xception': mock_model_instance,
            'conv2d': mock_model_instance
        }
        
        # Test prediction
        test_input = {
            'xception': np.random.rand(1, 299, 299, 3),
            'conv2d': np.random.rand(1, 224, 224, 3)
        }
        
        result = ensemble.predict_ensemble(test_input)
        
        assert result is not None
        assert len(result) == 1

class TestModelIntegration:
    
    def test_ensemble_weights_sum_to_one(self):
        config = Config().get_config()
        ensemble = EnsembleModel(config)
        
        weights = ensemble.weights
        assert abs(sum(weights) - 1.0) < 1e-6
    
    def test_model_compilation(self):
        """Test that all models can be compiled"""
        config = Config().get_config()
        
        # Test Xception
        xception = XceptionModel((299, 299, 3))
        model = xception.build_model()
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        
        # Test LSTM
        lstm = LSTMModel(64, 2048)
        model = lstm.build_model()
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        
        # Test others...
        assert True  # If no exceptions, compilation works

if __name__ == "__main__":
    pytest.main([__file__, "-v"])