import tensorflow as tf
from tensorflow.keras.applications import Xception
from tensorflow.keras.layers import (LSTM, Dense, Dropout, GlobalAveragePooling2D,
                                   TimeDistributed, Conv2D, MaxPooling2D, Flatten,
                                   MultiHeadAttention, LayerNormalization, Input,
                                   Concatenate, BatchNormalization, Activation)
from tensorflow.keras.models import Model
import numpy as np
from typing import Tuple, Dict, Any
import logging

class XceptionModel:
    """XceptionNet-based feature extractor"""
    
    def __init__(self, input_shape: Tuple[int, int, int], num_classes: int = 2):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
        
    def build_model(self) -> Model:
        """Build Xception model with custom classification head"""
        base_model = Xception(
            weights='imagenet',
            include_top=False,
            input_shape=self.input_shape
        )
        
        # Freeze early layers
        for layer in base_model.layers[:100]:
            layer.trainable = False
            
        # Add custom layers
        x = base_model.output
        x = GlobalAveragePooling2D()(x)
        x = Dense(512, activation='relu')(x)
        x = Dropout(0.5)(x)
        x = Dense(256, activation='relu')(x)
        x = Dropout(0.3)(x)
        outputs = Dense(self.num_classes, activation='softmax', name='xception_output')(x)
        
        self.model = Model(inputs=base_model.input, outputs=outputs)
        return self.model

class LSTMModel:
    """LSTM-based temporal model"""
    
    def __init__(self, sequence_length: int, feature_dim: int, num_classes: int = 2):
        self.sequence_length = sequence_length
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.model = None
        
    def build_model(self) -> Model:
        """Build LSTM model for sequence processing"""
        inputs = Input(shape=(self.sequence_length, self.feature_dim))
        
        # LSTM layers with dropout
        x = LSTM(128, return_sequences=True, dropout=0.2, recurrent_dropout=0.2)(inputs)
        x = LSTM(64, return_sequences=True, dropout=0.2, recurrent_dropout=0.2)(x)
        x = LSTM(32, dropout=0.2, recurrent_dropout=0.2)(x)
        
        # Dense layers
        x = Dense(64, activation='relu')(x)
        x = Dropout(0.3)(x)
        outputs = Dense(self.num_classes, activation='softmax', name='lstm_output')(x)
        
        self.model = Model(inputs=inputs, outputs=outputs)
        return self.model

class CNNTransformerModel:
    """CNN-Transformer hybrid model"""
    
    def __init__(self, input_shape: Tuple[int, int, int], num_classes: int = 2,
                 num_heads: int = 8, ff_dim: int = 256, num_transformer_blocks: int = 4):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.num_transformer_blocks = num_transformer_blocks
        self.model = None
        
    def transformer_block(self, inputs, num_heads: int, ff_dim: int):
        """Single transformer block"""
        # Multi-head attention
        attn_output = MultiHeadAttention(
            num_heads=num_heads, 
            key_dim=inputs.shape[-1]
        )(inputs, inputs)
        attn_output = Dropout(0.1)(attn_output)
        out1 = LayerNormalization(epsilon=1e-6)(inputs + attn_output)
        
        # Feed forward network
        ffn_output = Dense(ff_dim, activation="relu")(out1)
        ffn_output = Dense(inputs.shape[-1])(ffn_output)
        ffn_output = Dropout(0.1)(ffn_output)
        out2 = LayerNormalization(epsilon=1e-6)(out1 + ffn_output)
        
        return out2
    
    def build_model(self) -> Model:
        """Build CNN-Transformer model"""
        inputs = Input(shape=self.input_shape)
        
        # CNN feature extraction
        x = Conv2D(64, 3, activation='relu', padding='same')(inputs)
        x = MaxPooling2D(2)(x)
        x = Conv2D(128, 3, activation='relu', padding='same')(x)
        x = MaxPooling2D(2)(x)
        x = Conv2D(256, 3, activation='relu', padding='same')(x)
        x = MaxPooling2D(2)(x)
        
        # Prepare for transformer
        x = Conv2D(256, 1, activation='relu')(x)
        x = GlobalAveragePooling2D()(x)
        x = tf.expand_dims(x, axis=1)  # Add sequence dimension
        
        # Transformer blocks
        for _ in range(self.num_transformer_blocks):
            x = self.transformer_block(x, self.num_heads, self.ff_dim)
        
        x = tf.squeeze(x, axis=1)  # Remove sequence dimension
        
        # Classification head
        x = Dense(128, activation='relu')(x)
        x = Dropout(0.3)(x)
        outputs = Dense(self.num_classes, activation='softmax', name='transformer_output')(x)
        
        self.model = Model(inputs=inputs, outputs=outputs)
        return self.model

class Conv2DModel:
    """Traditional Conv2D model"""
    
    def __init__(self, input_shape: Tuple[int, int, int], num_classes: int = 2):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
        
    def build_model(self) -> Model:
        """Build Conv2D model"""
        inputs = Input(shape=self.input_shape)
        
        # Conv blocks
        x = Conv2D(32, 3, activation='relu', padding='same')(inputs)
        x = MaxPooling2D(2)(x)
        x = BatchNormalization()(x)
        
        x = Conv2D(64, 3, activation='relu', padding='same')(x)
        x = MaxPooling2D(2)(x)
        x = BatchNormalization()(x)
        
        x = Conv2D(128, 3, activation='relu', padding='same')(x)
        x = MaxPooling2D(2)(x)
        x = BatchNormalization()(x)
        
        x = Conv2D(256, 3, activation='relu', padding='same')(x)
        x = MaxPooling2D(2)(x)
        x = BatchNormalization()(x)
        
        # Classification head
        x = GlobalAveragePooling2D()(x)
        x = Dense(512, activation='relu')(x)
        x = Dropout(0.5)(x)
        x = Dense(256, activation='relu')(x)
        x = Dropout(0.3)(x)
        outputs = Dense(self.num_classes, activation='softmax', name='conv2d_output')(x)
        
        self.model = Model(inputs=inputs, outputs=outputs)
        return self.model

class EnsembleModel:
    """Ensemble model combining all individual models"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.models = {}
        self.weights = config['ensemble']['weights']
        self.voting = config['ensemble']['voting']
        
    def build_ensemble(self) -> Model:
        """Build complete ensemble model"""
        # Build individual models
        xception_model = XceptionModel(
            input_shape=self.config['model']['xception']['input_size']
        ).build_model()
        
        lstm_model = LSTMModel(
            sequence_length=self.config['model']['lstm']['sequence_length'],
            feature_dim=2048  # Feature dimension from CNN
        ).build_model()
        
        transformer_model = CNNTransformerModel(
            input_shape=self.config['model']['transformer']['embedding_dim']
        ).build_model()
        
        conv2d_model = Conv2DModel(
            input_shape=self.config['model']['conv2d']['filters'][-1]
        ).build_model()
        
        # Store models
        self.models = {
            'xception': xception_model,
            'lstm': lstm_model,
            'transformer': transformer_model,
            'conv2d': conv2d_model
        }
        
        # Create ensemble (for now, return individual models)
        # Actual ensemble will be handled in prediction phase
        return self.models
    
    def predict_ensemble(self, inputs: Dict[str, np.ndarray]) -> np.ndarray:
        """Make ensemble prediction"""
        predictions = []
        
        for model_name, model in self.models.items():
            if model_name in inputs:
                pred = model.predict(inputs[model_name])
                predictions.append(pred * self.weights[
                    self.config['ensemble']['models'].index(model_name)
                ])
        
        if self.voting == 'soft':
            # Soft voting: weighted average of probabilities
            ensemble_pred = np.sum(predictions, axis=0)
        else:
            # Hard voting: majority vote
            votes = [np.argmax(p, axis=1) for p in predictions]
            ensemble_pred = np.array([np.bincount(v).argmax() for v in np.array(votes).T])
            
        return ensemble_pred
    
    def save_models(self, directory: str):
        """Save all models to directory"""
        import os
        os.makedirs(directory, exist_ok=True)
        
        for name, model in self.models.items():
            model_path = os.path.join(directory, f"{name}_model.h5")
            model.save(model_path)
            logging.info(f"Saved {name} model to {model_path}")
    
    def load_models(self, directory: str):
        """Load all models from directory"""
        import os
        
        for name in self.models.keys():
            model_path = os.path.join(directory, f"{name}_model.h5")
            if os.path.exists(model_path):
                self.models[name] = tf.keras.models.load_model(model_path)
                logging.info(f"Loaded {name} model from {model_path}")