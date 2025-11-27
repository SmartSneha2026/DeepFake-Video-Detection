import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Tuple, Any
import logging
import os
from datetime import datetime
import json

class DataPreprocessor:
    """Data preprocessing and augmentation"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.target_size = config['model']['xception']['input_size'][:2]
        
    def preprocess_image(self, image_path: str) -> np.ndarray:
        """Preprocess single image"""
        from tensorflow.keras.preprocessing import image
        
        img = image.load_img(image_path, target_size=self.target_size)
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = tf.keras.applications.xception.preprocess_input(img_array)
        
        return img_array
    
    def preprocess_video(self, video_path: str) -> np.ndarray:
        """Preprocess video frames"""
        import cv2
        
        cap = cv2.VideoCapture(video_path)
        frames = []
        
        while len(frames) < self.config['model']['lstm']['sequence_length']:
            ret, frame = cap.read()
            if not ret:
                break
                
            frame = cv2.resize(frame, self.target_size)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = frame / 255.0
            frames.append(frame)
        
        cap.release()
        
        # Pad or truncate to required sequence length
        if len(frames) < self.config['model']['lstm']['sequence_length']:
            # Pad with last frame
            while len(frames) < self.config['model']['lstm']['sequence_length']:
                frames.append(frames[-1] if frames else np.zeros((*self.target_size, 3)))
        else:
            # Sample frames
            indices = np.linspace(0, len(frames)-1, self.config['model']['lstm']['sequence_length'], dtype=int)
            frames = [frames[i] for i in indices]
        
        return np.array(frames)
    
    def create_data_generators(self, data_dir: str, batch_size: int):
        """Create data generators for training"""
        from tensorflow.keras.preprocessing.image import ImageDataGenerator
        
        # Data augmentation
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            horizontal_flip=True,
            zoom_range=0.2,
            validation_split=0.2
        )
        
        test_datagen = ImageDataGenerator(rescale=1./255)
        
        train_generator = train_datagen.flow_from_directory(
            data_dir,
            target_size=self.target_size,
            batch_size=batch_size,
            class_mode='binary',
            subset='training'
        )
        
        validation_generator = train_datagen.flow_from_directory(
            data_dir,
            target_size=self.target_size,
            batch_size=batch_size,
            class_mode='binary',
            subset='validation'
        )
        
        return train_generator, validation_generator

class TrainingPipeline:
    """Complete training pipeline for ensemble model"""
    
    def __init__(self, config: Dict[str, Any], models: Dict[str, Any]):
        self.config = config
        self.models = models
        self.preprocessor = DataPreprocessor(config)
        self.training_history = {}
        
    def compile_model(self, model, learning_rate: float = 0.001):
        """Compile model with optimizer and loss"""
        optimizer = Adam(learning_rate=learning_rate)
        
        model.compile(
            optimizer=optimizer,
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
        )
        
        return model
    
    def create_callbacks(self, model_name: str) -> list:
        """Create training callbacks"""
        callbacks = []
        
        # Model checkpoint
        checkpoint_path = f"models/checkpoints/{model_name}_best.h5"
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        
        checkpoint_callback = ModelCheckpoint(
            checkpoint_path,
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        )
        callbacks.append(checkpoint_callback)
        
        # Early stopping
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=self.config['training']['patience'],
            restore_best_weights=True,
            verbose=1
        )
        callbacks.append(early_stopping)
        
        # Learning rate reduction
        lr_reduction = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
        callbacks.append(lr_reduction)
        
        # TensorBoard
        log_dir = f"logs/{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        tensorboard = TensorBoard(log_dir=log_dir, histogram_freq=1)
        callbacks.append(tensorboard)
        
        return callbacks
    
    def train_model(self, model, train_data, val_data, model_name: str) -> Dict[str, Any]:
        """Train individual model"""
        logging.info(f"Training {model_name} model...")
        
        # Compile model
        model = self.compile_model(model, self.config['training']['learning_rate'])
        
        # Create callbacks
        callbacks = self.create_callbacks(model_name)
        
        # Train model
        history = model.fit(
            train_data,
            epochs=self.config['training']['epochs'],
            validation_data=val_data,
            callbacks=callbacks,
            verbose=1
        )
        
        self.training_history[model_name] = history.history
        
        return history
    
    def evaluate_model(self, model, test_data, model_name: str) -> Dict[str, Any]:
        """Evaluate model performance"""
        logging.info(f"Evaluating {model_name} model...")
        
        # Get predictions
        y_pred = model.predict(test_data)
        y_pred_classes = (y_pred > 0.5).astype(int)
        y_true = test_data.classes
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred_classes),
            'precision': precision_score(y_true, y_pred_classes),
            'recall': recall_score(y_true, y_pred_classes),
            'f1_score': f1_score(y_true, y_pred_classes),
            'confusion_matrix': confusion_matrix(y_true, y_pred_classes).tolist()
        }
        
        # Classification report
        report = classification_report(y_true, y_pred_classes, output_dict=True)
        metrics['classification_report'] = report
        
        logging.info(f"{model_name} metrics: {metrics}")
        
        return metrics
    
    def plot_training_history(self, history, model_name: str):
        """Plot training history"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy
        axes[0, 0].plot(history.history['accuracy'], label='Training Accuracy')
        axes[0, 0].plot(history.history['val_accuracy'], label='Validation Accuracy')
        axes[0, 0].set_title(f'{model_name} - Accuracy')
        axes[0, 0].legend()
        
        # Loss
        axes[0, 1].plot(history.history['loss'], label='Training Loss')
        axes[0, 1].plot(history.history['val_loss'], label='Validation Loss')
        axes[0, 1].set_title(f'{model_name} - Loss')
        axes[0, 1].legend()
        
        # Precision
        axes[1, 0].plot(history.history['precision'], label='Training Precision')
        axes[1, 0].plot(history.history['val_precision'], label='Validation Precision')
        axes[1, 0].set_title(f'{model_name} - Precision')
        axes[1, 0].legend()
        
        # Recall
        axes[1, 1].plot(history.history['recall'], label='Training Recall')
        axes[1, 1].plot(history.history['val_recall'], label='Validation Recall')
        axes[1, 1].set_title(f'{model_name} - Recall')
        axes[1, 1].legend()
        
        plt.tight_layout()
        plt.savefig(f"results/{model_name}_training_history.png")
        plt.close()
    
    def plot_confusion_matrix(self, confusion_matrix_data, model_name: str):
        """Plot confusion matrix"""
        plt.figure(figsize=(8, 6))
        sns.heatmap(confusion_matrix_data, annot=True, fmt='d', cmap='Blues')
        plt.title(f'{model_name} - Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.savefig(f"results/{model_name}_confusion_matrix.png")
        plt.close()
    
    def train_ensemble(self, data_dir: str) -> Dict[str, Any]:
        """Train complete ensemble"""
        logging.info("Starting ensemble training...")
        
        # Create data generators
        batch_size = self.config['training']['batch_size']
        train_generator, val_generator = self.preprocessor.create_data_generators(
            data_dir, batch_size
        )
        
        # Create test generator
        test_datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1./255)
        test_generator = test_datagen.flow_from_directory(
            data_dir,
            target_size=self.preprocessor.target_size,
            batch_size=batch_size,
            class_mode='binary',
            subset='validation'
        )
        
        results = {}
        
        # Train each model
        for model_name, model in self.models.items():
            logging.info(f"Training {model_name}...")
            
            # Train model
            history = self.train_model(model, train_generator, val_generator, model_name)
            
            # Evaluate model
            metrics = self.evaluate_model(model, test_generator, model_name)
            
            # Plot results
            self.plot_training_history(history, model_name)
            self.plot_confusion_matrix(metrics['confusion_matrix'], model_name)
            
            results[model_name] = {
                'history': history.history,
                'metrics': metrics
            }
        
        # Save results
        self.save_training_results(results)
        
        return results
    
    def save_training_results(self, results: Dict[str, Any]):
        """Save training results to file"""
        results_dir = "results"
        os.makedirs(results_dir, exist_ok=True)
        
        # Save JSON results
        with open(f"{results_dir}/training_results.json", 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        # Create summary report
        summary = self.create_summary_report(results)
        with open(f"{results_dir}/training_summary.md", 'w') as f:
            f.write(summary)
        
        logging.info("Training results saved successfully")
    
    def create_summary_report(self, results: Dict[str, Any]) -> str:
        """Create markdown summary report"""
        report = "# Deepfake Detection Training Summary\n\n"
        
        for model_name, result in results.items():
            metrics = result['metrics']
            report += f"## {model_name.title()} Model\n\n"
            report += f"- **Accuracy**: {metrics['accuracy']:.4f}\n"
            report += f"- **Precision**: {metrics['precision']:.4f}\n"
            report += f"- **Recall**: {metrics['recall']:.4f}\n"
            report += f"- **F1-Score**: {metrics['f1_score']:.4f}\n\n"
        
        return report

# Usage example
if __name__ == "__main__":
    from config.config import Config
    
    # Initialize configuration
    config = Config()
    
    # Build ensemble models
    from models.ensemble_model import EnsembleModel
    ensemble = EnsembleModel(config.get_config())
    models = ensemble.build_ensemble()
    
    # Create training pipeline
    pipeline = TrainingPipeline(config.get_config(), models)
    
    # Train ensemble (uncomment when ready)
    # results = pipeline.train_ensemble("path/to/your/data")