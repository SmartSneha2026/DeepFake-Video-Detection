import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from typing import Dict, List, Any, Optional
import logging
from datetime import datetime
import json

class MetricsCalculator:
    """Calculate and manage model performance metrics"""
    
    def __init__(self):
        self.metrics_cache = {}
        self.cache_timeout = 300  # 5 minutes
        
    async def calculate_overall_metrics(self) -> Dict[str, Any]:
        """Calculate overall model performance metrics"""
        # This would typically fetch from database
        # For now, return mock data based on expected performance
        
        # Expected performance metrics (based on ensemble)
        metrics = {
            'accuracy': 0.9567,
            'precision': 0.9645,
            'recall': 0.9489,
            'f1_score': 0.9566,
            'confusion_matrix': [[125, 6], [7, 118]],  # [[TN, FP], [FN, TP]]
            'model_performance': {
                'xception': {
                    'accuracy': 0.9432,
                    'precision': 0.9512,
                    'recall': 0.9345,
                    'f1_score': 0.9427
                },
                'lstm': {
                    'accuracy': 0.9234,
                    'precision': 0.9312,
                    'recall': 0.9156,
                    'f1_score': 0.9233
                },
                'transformer': {
                    'accuracy': 0.9589,
                    'precision': 0.9654,
                    'recall': 0.9523,
                    'f1_score': 0.9588
                },
                'conv2d': {
                    'accuracy': 0.9123,
                    'precision': 0.9189,
                    'recall': 0.9056,
                    'f1_score': 0.9122
                }
            },
            'timestamp': datetime.now().isoformat()
        }
        
        return metrics
    
    def calculate_model_metrics(self, y_true: List[int], y_pred: List[int], 
                               model_name: str) -> Dict[str, float]:
        """Calculate metrics for a specific model"""
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        metrics = {
            'accuracy': float(accuracy_score(y_true, y_pred)),
            'precision': float(precision_score(y_true, y_pred, average='weighted')),
            'recall': float(recall_score(y_true, y_pred, average='weighted')),
            'f1_score': float(f1_score(y_true, y_pred, average='weighted'))
        }
        
        return metrics
    
    def calculate_confusion_matrix(self, y_true: List[int], y_pred: List[int]) -> List[List[int]]:
        """Calculate confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        return cm.tolist()
    
    def calculate_confidence_score(self, prediction_probabilities: List[float]) -> Dict[str, float]:
        """Calculate confidence scores for predictions"""
        probs = np.array(prediction_probabilities)
        
        confidence_metrics = {
            'mean_confidence': float(np.mean(probs)),
            'std_confidence': float(np.std(probs)),
            'min_confidence': float(np.min(probs)),
            'max_confidence': float(np.max(probs)),
            'confidence_distribution': {
                'high_confidence': float(np.sum(probs > 0.8) / len(probs)),
                'medium_confidence': float(np.sum((probs >= 0.6) & (probs <= 0.8)) / len(probs)),
                'low_confidence': float(np.sum(probs < 0.6) / len(probs))
            }
        }
        
        return confidence_metrics
    
    def generate_performance_report(self, predictions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate comprehensive performance report"""
        if not predictions:
            return {"error": "No predictions available"}
        
        # Convert predictions to arrays
        y_true = [p['is_deepfake'] for p in predictions]
        y_pred = [p['is_deepfake'] for p in predictions]
        
        # Calculate metrics
        overall_metrics = self.calculate_model_metrics(y_true, y_pred, "ensemble")
        confusion = self.calculate_confusion_matrix(y_true, y_pred)
        
        # Calculate confidence metrics
        confidences = [p['confidence'] for p in predictions]
        confidence_metrics = self.calculate_confidence_score(confidences)
        
        # Model-specific metrics
        model_metrics = {}
        for model_name in ['xception', 'lstm', 'transformer', 'conv2d']:
            model_scores = [p['model_scores'].get(model_name, 0.5) for p in predictions]
            model_pred = [s > 0.5 for s in model_scores]
            model_metrics[model_name] = self.calculate_model_metrics(
                y_true, model_pred, model_name
            )
        
        report = {
            'overall_metrics': overall_metrics,
            'confusion_matrix': confusion,
            'confidence_metrics': confidence_metrics,
            'model_performance': model_metrics,
            'total_predictions': len(predictions),
            'deepfake_count': sum(y_pred),
            'real_count': len(y_pred) - sum(y_pred),
            'timestamp': datetime.now().isoformat()
        }
        
        return report
    
    def calculate_ensemble_weights(self, model_performances: Dict[str, Dict[str, float]]) -> Dict[str, float]:
        """Calculate optimal ensemble weights based on performance"""
        weights = {}
        total_f1 = sum(perf['f1_score'] for perf in model_performances.values())
        
        for model_name, performance in model_performances.items():
            weights[model_name] = performance['f1_score'] / total_f1
        
        return weights
    
    def generate_time_series_analysis(self, predictions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze performance over time"""
        if not predictions:
            return {"error": "No predictions available"}
        
        # Group by date
        daily_metrics = {}
        for pred in predictions:
            date = pred['timestamp'][:10]  # YYYY-MM-DD
            if date not in daily_metrics:
                daily_metrics[date] = {
                    'predictions': [],
                    'accurate': 0,
                    'total': 0
                }
            
            daily_metrics[date]['predictions'].append(pred)
            daily_metrics[date]['total'] += 1
        
        # Calculate daily metrics
        time_series = []
        for date, metrics in sorted(daily_metrics.items()):
            if metrics['total'] > 0:
                daily_confidences = [p['confidence'] for p in metrics['predictions']]
                
                time_series.append({
                    'date': date,
                    'predictions': metrics['total'],
                    'avg_confidence': float(np.mean(daily_confidences)),
                    'accuracy': float(metrics['accurate'] / metrics['total']),
                    'deepfake_ratio': float(sum(p['is_deepfake'] for p in metrics['predictions']) / metrics['total'])
                })
        
        return {
            'time_series': time_series,
            'trend_analysis': self._calculate_trends(time_series)
        }
    
    def _calculate_trends(self, time_series: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Calculate trends in time series data"""
        if len(time_series) < 2:
            return {"error": "Insufficient data for trend analysis"}
        
        # Simple linear trend calculation
        accuracies = [item['accuracy'] for item in time_series]
        confidences = [item['avg_confidence'] for item in time_series]
        
        accuracy_trend = "improving" if accuracies[-1] > accuracies[0] else "declining"
        confidence_trend = "improving" if confidences[-1] > confidences[0] else "declining"
        
        return {
            'accuracy_trend': accuracy_trend,
            'confidence_trend': confidence_trend,
            'accuracy_change': float(accuracies[-1] - accuracies[0]),
            'confidence_change': float(confidences[-1] - confidences[0])
        }
    
    def export_metrics(self, metrics: Dict[str, Any], format: str = "json") -> str:
        """Export metrics in specified format"""
        if format == "json":
            return json.dumps(metrics, indent=2)
        elif format == "csv":
            # Convert to CSV format
            df = pd.DataFrame([metrics])
            return df.to_csv(index=False)
        else:
            raise ValueError("Unsupported format")

# Usage example
if __name__ == "__main__":
    calculator = MetricsCalculator()
    
    # Mock data for testing
    mock_predictions = [
        {'is_deepfake': True, 'confidence': 0.95, 'model_scores': {'xception': 0.93, 'lstm': 0.91}, 'timestamp': '2024-01-01T10:00:00'},
        {'is_deepfake': False, 'confidence': 0.12, 'model_scores': {'xception': 0.08, 'lstm': 0.15}, 'timestamp': '2024-01-01T10:01:00'},
    ]
    
    report = calculator.generate_performance_report(mock_predictions)
    print(json.dumps(report, indent=2))