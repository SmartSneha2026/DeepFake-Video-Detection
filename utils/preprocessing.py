import cv2
import numpy as np
from PIL import Image
import tensorflow as tf
from typing import Dict, Any, Tuple
import logging
import os

def preprocess_image(image_path: str, target_size: Tuple[int, int] = (299, 299)) -> np.ndarray:
    """Preprocess image for model input"""
    try:
        # Load image
        img = Image.open(image_path)
        img = img.convert('RGB')  # Ensure RGB
        
        # Resize image
        img = img.resize(target_size)
        
        # Convert to array
        img_array = np.array(img)
        
        # Normalize based on model requirements
        img_array = tf.keras.applications.xception.preprocess_input(img_array)
        
        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
        
    except Exception as e:
        logging.error(f"Error preprocessing image {image_path}: {str(e)}")
        raise

def preprocess_video(video_path: str, sequence_length: int = 64, 
                    target_size: Tuple[int, int] = (299, 299)) -> np.ndarray:
    """Preprocess video for LSTM model"""
    try:
        cap = cv2.VideoCapture(video_path)
        frames = []
        
        # Get total frames
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if total_frames == 0:
            raise ValueError("Could not read video frames")
        
        # Sample frames evenly
        indices = np.linspace(0, total_frames - 1, min(sequence_length, total_frames), dtype=int)
        
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            
            if ret:
                # Convert BGR to RGB
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Resize frame
                frame = cv2.resize(frame, target_size)
                
                # Normalize
                frame = frame.astype(np.float32) / 255.0
                
                frames.append(frame)
        
        cap.release()
        
        # Pad or truncate to required sequence length
        if len(frames) < sequence_length:
            # Pad with last frame or zeros
            while len(frames) < sequence_length:
                frames.append(frames[-1] if frames else np.zeros((*target_size, 3)))
        elif len(frames) > sequence_length:
            # Sample frames
            indices = np.linspace(0, len(frames) - 1, sequence_length, dtype=int)
            frames = [frames[i] for i in indices]
        
        return np.array(frames)
        
    except Exception as e:
        logging.error(f"Error preprocessing video {video_path}: {str(e)}")
        raise

def preprocess_input(input_path: str, input_type: str = "image", **kwargs) -> np.ndarray:
    """General preprocessing function"""
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")
    
    if input_type.lower() == "image":
        target_size = kwargs.get('target_size', (299, 299))
        return preprocess_image(input_path, target_size)
    
    elif input_type.lower() == "video":
        sequence_length = kwargs.get('sequence_length', 64)
        target_size = kwargs.get('target_size', (299, 299))
        return preprocess_video(input_path, sequence_length, target_size)
    
    else:
        raise ValueError(f"Unsupported input type: {input_type}")

def validate_input_file(file_path: str, input_type: str) -> bool:
    """Validate input file"""
    if not os.path.exists(file_path):
        return False
    
    file_size = os.path.getsize(file_path)
    max_size = 50 * 1024 * 1024  # 50MB
    
    if file_size > max_size:
        return False
    
    # Check file extension
    valid_extensions = {
        "image": ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff'],
        "video": ['.mp4', '.avi', '.mov', '.wmv', '.flv', '.webm']
    }
    
    file_extension = os.path.splitext(file_path)[1].lower()
    
    if input_type in valid_extensions:
        return file_extension in valid_extensions[input_type]
    
    return False

def augment_image(image_array: np.ndarray, augmentation_config: Dict[str, Any] = None) -> np.ndarray:
    """Apply data augmentation to image"""
    if augmentation_config is None:
        augmentation_config = {
            'rotation_range': 20,
            'width_shift_range': 0.2,
            'height_shift_range': 0.2,
            'horizontal_flip': True,
            'zoom_range': 0.2
        }
    
    # Create augmentation layer
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomRotation(augmentation_config.get('rotation_range', 20) / 360),
        tf.keras.layers.RandomTranslation(
            height_factor=augmentation_config.get('height_shift_range', 0.2),
            width_factor=augmentation_config.get('width_shift_range', 0.2)
        ),
        tf.keras.layers.RandomFlip("horizontal" if augmentation_config.get('horizontal_flip') else None),
        tf.keras.layers.RandomZoom(augmentation_config.get('zoom_range', 0.2))
    ])
    
    augmented = data_augmentation(image_array)
    return augmented

def extract_features_for_lstm(image_path: str, feature_extractor: Any) -> np.ndarray:
    """Extract features for LSTM processing"""
    img = preprocess_image(image_path, target_size=(224, 224))
    
    # Remove batch dimension for feature extraction
    img = img[0]
    
    # Extract features (this would use a pre-trained CNN)
    # For now, return flattened image as placeholder
    features = img.flatten()
    
    return features

def normalize_features(features: np.ndarray, method: str = "minmax") -> np.ndarray:
    """Normalize extracted features"""
    if method == "minmax":
        min_val = np.min(features)
        max_val = np.max(features)
        if max_val - min_val > 0:
            return (features - min_val) / (max_val - min_val)
        return features
    
    elif method == "zscore":
        mean = np.mean(features)
        std = np.std(features)
        if std > 0:
            return (features - mean) / std
        return features
    
    elif method == "l2":
        norm = np.linalg.norm(features)
        if norm > 0:
            return features / norm
        return features
    
    else:
        raise ValueError(f"Unsupported normalization method: {method}")

# Usage example
if __name__ == "__main__":
    # Test image preprocessing
    test_image = "test.jpg"
    if os.path.exists(test_image):
        processed = preprocess_input(test_image, "image")
        print(f"Processed image shape: {processed.shape}")
    
    # Test video preprocessing
    test_video = "test.mp4"
    if os.path.exists(test_video):
        processed = preprocess_input(test_video, "video", sequence_length=32)
        print(f"Processed video shape: {processed.shape}")