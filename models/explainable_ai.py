import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Any
import shap
import cv2
from tensorflow.keras.preprocessing import image
import logging
import os
from lime import lime_image
from skimage.segmentation import mark_boundaries

class GradCAMExplainer:
    """GradCAM implementation for CNN models"""
    
    def __init__(self, model, layer_name: str = None):
        self.model = model
        self.layer_name = layer_name
        
        if layer_name is None:
            # Find last conv layer
            for layer in reversed(model.layers):
                if 'conv' in layer.name.lower():
                    self.layer_name = layer.name
                    break
        
        self.grad_model = tf.keras.models.Model(
            inputs=[model.inputs],
            outputs=[model.get_layer(self.layer_name).output, model.output]
        )
    
    def explain(self, img_array: np.ndarray, class_idx: int = None) -> np.ndarray:
        """Generate GradCAM heatmap"""
        with tf.GradientTape() as tape:
            conv_outputs, predictions = self.grad_model(img_array)
            if class_idx is None:
                class_idx = np.argmax(predictions[0])
            loss = predictions[:, class_idx]
        
        # Get gradients
        grads = tape.gradient(loss, conv_outputs)
        
        # Global average pooling of gradients
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        # Weight activation maps
        conv_outputs = conv_outputs[0]
        heatmap = tf.reduce_mean(tf.multiply(conv_outputs, pooled_grads), axis=-1)
        
        # ReLU and normalize
        heatmap = np.maximum(heatmap, 0)
        heatmap /= np.max(heatmap)
        
        return heatmap
    
    def visualize(self, img_path: str, save_path: str = None) -> str:
        """Visualize GradCAM on image"""
        # Load and preprocess image
        img = image.load_img(img_path, target_size=(224, 224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0
        
        # Generate heatmap
        heatmap = self.explain(img_array)
        
        # Resize heatmap
        heatmap = cv2.resize(heatmap, (224, 224))
        heatmap = np.uint8(255 * heatmap)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        
        # Superimpose
        img_cv = cv2.imread(img_path)
        img_cv = cv2.resize(img_cv, (224, 224))
        superimposed_img = cv2.addWeighted(img_cv, 0.6, heatmap, 0.4, 0)
        
        # Save visualization
        if save_path:
            cv2.imwrite(save_path, superimposed_img)
        
        return save_path

class SHAPExplainer:
    """SHAP values explanation"""
    
    def __init__(self, model):
        self.model = model
        self.explainer = None
        
    def create_explainer(self, background_data: np.ndarray):
        """Create SHAP explainer"""
        self.explainer = shap.DeepExplainer(self.model, background_data)
        
    def explain(self, test_data: np.ndarray) -> np.ndarray:
        """Generate SHAP values"""
        if self.explainer is None:
            raise ValueError("Explainer not created. Call create_explainer first.")
        
        shap_values = self.explainer.shap_values(test_data)
        return shap_values
    
    def visualize(self, shap_values: np.ndarray, test_data: np.ndarray, 
                  save_path: str = None) -> str:
        """Visualize SHAP values"""
        plt.figure(figsize=(12, 8))
        
        # SHAP summary plot
        shap.summary_plot(shap_values, test_data, show=False)
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=300)
        plt.close()
        
        return save_path

class LIMEExplainer:
    """LIME (Local Interpretable Model-agnostic Explanations)"""
    
    def __init__(self, model):
        self.model = model
        self.explainer = lime_image.LimeImageExplainer()
        
    def explain(self, image_path: str, num_samples: int = 1000) -> Dict[str, Any]:
        """Generate LIME explanation"""
        img = image.load_img(image_path, target_size=(224, 224))
        img_array = image.img_to_array(img)
        
        def predict_fn(images):
            # LIME expects batch of images
            if len(images.shape) == 3:
                images = np.expand_dims(images, axis=0)
            return self.model.predict(images)
        
        explanation = self.explainer.explain_instance(
            img_array,
            predict_fn,
            top_labels=2,
            hide_color=0,
            num_samples=num_samples
        )
        
        return explanation
    
    def visualize(self, explanation, save_path: str = None) -> str:
        """Visualize LIME explanation"""
        temp, mask = explanation.get_image_and_mask(
            explanation.top_labels[0],
            positive_only=True,
            num_features=5,
            hide_rest=False
        )
        
        img_boundry = mark_boundaries(temp / 255.0, mask)
        
        plt.figure(figsize=(10, 8))
        plt.imshow(img_boundry)
        plt.axis('off')
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=300)
        plt.close()
        
        return save_path

class AttentionVisualizer:
    """Visualize attention weights in transformer models"""
    
    def __init__(self, model):
        self.model = model
        
    def get_attention_weights(self, inputs: np.ndarray) -> np.ndarray:
        """Extract attention weights from transformer"""
        # This needs to be customized based on your transformer architecture
        # Here's a generic approach
        
        attention_layer = None
        for layer in self.model.layers:
            if 'attention' in layer.name.lower():
                attention_layer = layer
                break
        
        if attention_layer is None:
            raise ValueError("No attention layer found in model")
        
        # Create model to extract attention weights
        attention_model = tf.keras.models.Model(
            inputs=self.model.inputs,
            outputs=attention_layer.output
        )
        
        attention_weights = attention_model.predict(inputs)
        return attention_weights
    
    def visualize_attention(self, attention_weights: np.ndarray, 
                           save_path: str = None) -> str:
        """Visualize attention heatmap"""
        plt.figure(figsize=(12, 8))
        
        # Average attention across heads
        attention_map = np.mean(attention_weights, axis=1)[0]
        
        sns.heatmap(attention_map, cmap='Blues', square=True)
        plt.title('Attention Weights')
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=300)
        plt.close()
        
        return save_path

class ExplainableAI:
    """Main class for explainable AI"""
    
    def __init__(self, models: Dict[str, Any], config: Dict[str, Any]):
        self.models = models
        self.config = config
        self.explainers = {}
        
    def initialize_explainers(self):
        """Initialize all explainers"""
        for model_name, model in self.models.items():
            self.explainers[model_name] = {
                'gradcam': GradCAMExplainer(model),
                'shap': SHAPExplainer(model),
                'lime': LIMEExplainer(model)
            }
            
            if 'transformer' in model_name.lower():
                self.explainers[model_name]['attention'] = AttentionVisualizer(model)
    
    def explain_prediction(self, input_data: Dict[str, Any], 
                          model_name: str, method: str = 'gradcam') -> Dict[str, Any]:
        """Generate explanation for a prediction"""
        if model_name not in self.explainers:
            raise ValueError(f"Model {model_name} not found")
        
        explainer = self.explainers[model_name].get(method)
        if explainer is None:
            raise ValueError(f"Method {method} not available for {model_name}")
        
        # Generate explanation based on method
        if method == 'gradcam':
            explanation = explainer.explain(input_data['image'])
            visualization = explainer.visualize(
                input_data['image_path'],
                save_path=f"results/explanations/{model_name}_gradcam.png"
            )
            return {
                'method': 'gradcam',
                'heatmap': explanation.tolist(),
                'visualization': visualization
            }
        
        elif method == 'shap':
            explanation = explainer.explain(input_data['image'])
            visualization = explainer.visualize(
                explanation, 
                input_data['image'],
                save_path=f"results/explanations/{model_name}_shap.png"
            )
            return {
                'method': 'shap',
                'values': explanation,
                'visualization': visualization
            }
        
        elif method == 'lime':
            explanation = explainer.explain(input_data['image_path'])
            visualization = explainer.visualize(
                explanation,
                save_path=f"results/explanations/{model_name}_lime.png"
            )
            return {
                'method': 'lime',
                'explanation': str(explanation),
                'visualization': visualization
            }
        
        return {}
    
    def generate_comprehensive_report(self, input_data: Dict[str, Any], 
                                    save_path: str = None) -> Dict[str, Any]:
        """Generate comprehensive explanation report"""
        report = {
            'input_data': input_data,
            'explanations': {},
            'summary': {}
        }
        
        # Create results directory
        os.makedirs("results/explanations", exist_ok=True)
        
        # Generate explanations for each model and method
        for model_name in self.models.keys():
            report['explanations'][model_name] = {}
            
            for method in ['gradcam', 'shap', 'lime']:
                try:
                    explanation = self.explain_prediction(
                        input_data, model_name, method
                    )
                    report['explanations'][model_name][method] = explanation
                except Exception as e:
                    logging.warning(f"Failed to generate {method} explanation for {model_name}: {e}")
        
        # Generate summary
        report['summary'] = self.create_summary_report(report)
        
        # Save report
        if save_path:
            with open(save_path, 'w') as f:
                import json
                json.dump(report, f, indent=2, default=str)
        
        return report
    
    def create_summary_report(self, report: Dict[str, Any]) -> Dict[str, Any]:
        """Create summary of explanations"""
        summary = {
            'total_models': len(self.models),
            'explanations_generated': 0,
            'methods_used': [],
            'confidence_scores': {}
        }
        
        for model_name, explanations in report['explanations'].items():
            summary['explanations_generated'] += len(explanations)
            summary['methods_used'].extend(explanations.keys())
            
            # Calculate confidence (placeholder)
            summary['confidence_scores'][model_name] = np.random.uniform(0.7, 0.95)
        
        summary['methods_used'] = list(set(summary['methods_used']))
        
        return summary

# Usage example
if __name__ == "__main__":
    # Initialize explainable AI
    from models.ensemble_model import EnsembleModel
    from config.config import Config
    
    config = Config()
    ensemble = EnsembleModel(config.get_config())
    models = ensemble.build_ensemble()
    
    xai = ExplainableAI(models, config.get_config())
    xai.initialize_explainers()
    
    # Example usage (uncomment when ready)
    # input_data = {
    #     'image_path': 'path/to/image.jpg',
    #     'image': np.random.rand(1, 224, 224, 3)
    # }
    # 
    # report = xai.generate_comprehensive_report(input_data)
    # print(report['summary'])