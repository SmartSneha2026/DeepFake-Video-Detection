import sqlite3
import asyncio
import json
from datetime import datetime
from typing import Dict, List, Any, Optional
import logging
from pathlib import Path
import aiosqlite

logger = logging.getLogger(__name__)

class DatabaseManager:
    """Async database manager for storing predictions and metrics"""
    
    def __init__(self, database_url: str):
        self.database_url = database_url.replace("sqlite:///", "")
        self.db_path = Path(self.database_url)
        
    async def initialize(self):
        """Initialize database tables"""
        # Ensure directory exists
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        
        async with aiosqlite.connect(self.database_url) as db:
            # Create predictions table
            await db.execute("""
                CREATE TABLE IF NOT EXISTS predictions (
                    prediction_id TEXT PRIMARY KEY,
                    confidence REAL NOT NULL,
                    prediction TEXT NOT NULL,
                    is_deepfake BOOLEAN NOT NULL,
                    model_scores TEXT NOT NULL,
                    explanations TEXT,
                    processing_time REAL NOT NULL,
                    timestamp TEXT NOT NULL,
                    file_path TEXT,
                    file_type TEXT
                )
            """)
            
            # Create metrics table
            await db.execute("""
                CREATE TABLE IF NOT EXISTS metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    accuracy REAL NOT NULL,
                    precision_score REAL NOT NULL,
                    recall REAL NOT NULL,
                    f1_score REAL NOT NULL,
                    confusion_matrix TEXT NOT NULL,
                    model_performance TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                )
            """)
            
            # Create model performance table
            await db.execute("""
                CREATE TABLE IF NOT EXISTS model_performance (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_name TEXT NOT NULL,
                    accuracy REAL NOT NULL,
                    precision_score REAL NOT NULL,
                    recall REAL NOT NULL,
                    f1_score REAL NOT NULL,
                    timestamp TEXT NOT NULL
                )
            """)
            
            await db.commit()
            
        logger.info("Database initialized successfully")
    
    async def save_prediction(self, prediction_data: Dict[str, Any]) -> bool:
        """Save prediction to database"""
        try:
            async with aiosqlite.connect(self.database_url) as db:
                await db.execute("""
                    INSERT INTO predictions (
                        prediction_id, confidence, prediction, is_deepfake,
                        model_scores, explanations, processing_time, timestamp,
                        file_path, file_type
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    prediction_data['prediction_id'],
                    prediction_data['confidence'],
                    prediction_data['prediction'],
                    prediction_data['is_deepfake'],
                    json.dumps(prediction_data['model_scores']),
                    json.dumps(prediction_data.get('explanations', {})),
                    prediction_data['processing_time'],
                    prediction_data['timestamp'].isoformat() if hasattr(prediction_data['timestamp'], 'isoformat') else str(prediction_data['timestamp']),
                    prediction_data.get('file_path', ''),
                    prediction_data.get('file_type', 'unknown')
                ))
                
                await db.commit()
                
            logger.info(f"Prediction saved: {prediction_data['prediction_id']}")
            return True
            
        except Exception as e:
            logger.error(f"Error saving prediction: {str(e)}")
            return False
    
    async def get_prediction(self, prediction_id: str) -> Optional[Dict[str, Any]]:
        """Get specific prediction by ID"""
        try:
            async with aiosqlite.connect(self.database_url) as db:
                async with db.execute(
                    "SELECT * FROM predictions WHERE prediction_id = ?",
                    (prediction_id,)
                ) as cursor:
                    row = await cursor.fetchone()
                    
                    if row:
                        # Convert to dictionary
                        columns = [description[0] for description in cursor.description]
                        prediction = dict(zip(columns, row))
                        
                        # Parse JSON fields
                        prediction['model_scores'] = json.loads(prediction['model_scores'])
                        if prediction['explanations']:
                            prediction['explanations'] = json.loads(prediction['explanations'])
                        
                        return prediction
                    
            return None
            
        except Exception as e:
            logger.error(f"Error getting prediction {prediction_id}: {str(e)}")
            return None
    
    async def list_predictions(self, limit: int = 100, offset: int = 0) -> List[Dict[str, Any]]:
        """List predictions with pagination"""
        try:
            async with aiosqlite.connect(self.database_url) as db:
                async with db.execute("""
                    SELECT * FROM predictions 
                    ORDER BY timestamp DESC 
                    LIMIT ? OFFSET ?
                """, (limit, offset)) as cursor:
                    rows = await cursor.fetchall()
                    
                    predictions = []
                    columns = [description[0] for description in cursor.description]
                    
                    for row in rows:
                        prediction = dict(zip(columns, row))
                        
                        # Parse JSON fields
                        prediction['model_scores'] = json.loads(prediction['model_scores'])
                        if prediction['explanations']:
                            prediction['explanations'] = json.loads(prediction['explanations'])
                        
                        predictions.append(prediction)
                    
                    return predictions
                    
        except Exception as e:
            logger.error(f"Error listing predictions: {str(e)}")
            return []
    
    async def get_prediction_statistics(self) -> Dict[str, Any]:
        """Get prediction statistics"""
        try:
            async with aiosqlite.connect(self.database_url) as db:
                # Total predictions
                async with db.execute("SELECT COUNT(*) FROM predictions") as cursor:
                    total_predictions = (await cursor.fetchone())[0]
                
                # Deepfake vs Real
                async with db.execute("""
                    SELECT is_deepfake, COUNT(*) 
                    FROM predictions 
                    GROUP BY is_deepfake
                """) as cursor:
                    classification_counts = {}
                    async for row in cursor:
                        classification_counts[str(row[0])] = row[1]
                
                # Average confidence
                async with db.execute("SELECT AVG(confidence) FROM predictions") as cursor:
                    avg_confidence = (await cursor.fetchone())[0] or 0
                
                # Recent predictions (last 24 hours)
                async with db.execute("""
                    SELECT COUNT(*) FROM predictions 
                    WHERE timestamp >= datetime('now', '-1 day')
                """) as cursor:
                    recent_predictions = (await cursor.fetchone())[0] or 0
                
                # Model usage statistics
                async with db.execute("""
                    SELECT model_name, COUNT(*) as count
                    FROM (
                        SELECT json_extract(value, '$') as model_score, key as model_name
                        FROM predictions, json_each(model_scores)
                    )
                    GROUP BY model_name
                """) as cursor:
                    model_usage = {}
                    async for row in cursor:
                        model_usage[row[0]] = row[1]
                
                return {
                    'total_predictions': total_predictions,
                    'classification_counts': classification_counts,
                    'average_confidence': float(avg_confidence),
                    'recent_predictions': recent_predictions,
                    'model_usage': model_usage,
                    'timestamp': datetime.now().isoformat()
                }
                
        except Exception as e:
            logger.error(f"Error getting statistics: {str(e)}")
            return {}
    
    async def save_metrics(self, metrics_data: Dict[str, Any]) -> bool:
        """Save metrics to database"""
        try:
            async with aiosqlite.connect(self.database_url) as db:
                await db.execute("""
                    INSERT INTO metrics (
                        accuracy, precision_score, recall, f1_score,
                        confusion_matrix, model_performance, timestamp
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    metrics_data['accuracy'],
                    metrics_data['precision'],
                    metrics_data['recall'],
                    metrics_data['f1_score'],
                    json.dumps(metrics_data['confusion_matrix']),
                    json.dumps(metrics_data['model_performance']),
                    metrics_data['timestamp']
                ))
                
                await db.commit()
                
            logger.info("Metrics saved successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error saving metrics: {str(e)}")
            return False
    
    async def get_latest_metrics(self) -> Optional[Dict[str, Any]]:
        """Get latest metrics"""
        try:
            async with aiosqlite.connect(self.database_url) as db:
                async with db.execute("""
                    SELECT * FROM metrics 
                    ORDER BY timestamp DESC 
                    LIMIT 1
                """) as cursor:
                    row = await cursor.fetchone()
                    
                    if row:
                        columns = [description[0] for description in cursor.description]
                        metrics = dict(zip(columns, row))
                        
                        # Parse JSON fields
                        metrics['confusion_matrix'] = json.loads(metrics['confusion_matrix'])
                        metrics['model_performance'] = json.loads(metrics['model_performance'])
                        
                        return metrics
                    
            return None
            
        except Exception as e:
            logger.error(f"Error getting latest metrics: {str(e)}")
            return None
    
    async def cleanup_old_predictions(self, days_to_keep: int = 30) -> int:
        """Clean up old predictions"""
        try:
            async with aiosqlite.connect(self.database_url) as db:
                cursor = await db.execute("""
                    DELETE FROM predictions 
                    WHERE timestamp < datetime('now', '-' || ? || ' days')
                """, (days_to_keep,))
                
                deleted_count = cursor.rowcount
                await db.commit()
                
                logger.info(f"Cleaned up {deleted_count} old predictions")
                return deleted_count
                
        except Exception as e:
            logger.error(f"Error cleaning up predictions: {str(e)}")
            return 0
    
    async def get_model_performance_history(self, model_name: str, limit: int = 100) -> List[Dict[str, Any]]:
        """Get historical performance for a specific model"""
        try:
            async with aiosqlite.connect(self.database_url) as db:
                async with db.execute("""
                    SELECT * FROM model_performance 
                    WHERE model_name = ? 
                    ORDER BY timestamp DESC 
                    LIMIT ?
                """, (model_name, limit)) as cursor:
                    rows = await cursor.fetchall()
                    
                    performance_history = []
                    columns = [description[0] for description in cursor.description]
                    
                    for row in rows:
                        performance = dict(zip(columns, row))
                        performance_history.append(performance)
                    
                    return performance_history
                    
        except Exception as e:
            logger.error(f"Error getting model performance history: {str(e)}")
            return []
    
    async def export_data(self, table_name: str, format: str = "json") -> str:
        """Export data from database"""
        try:
            async with aiosqlite.connect(self.database_url) as db:
                async with db.execute(f"SELECT * FROM {table_name}") as cursor:
                    rows = await cursor.fetchall()
                    
                    if not rows:
                        return json.dumps({"error": "No data found"})
                    
                    columns = [description[0] for description in cursor.description]
                    data = [dict(zip(columns, row)) for row in rows]
                    
                    if format == "json":
                        return json.dumps(data, indent=2, default=str)
                    elif format == "csv":
                        import pandas as pd
                        df = pd.DataFrame(data)
                        return df.to_csv(index=False)
                    else:
                        return json.dumps({"error": "Unsupported format"})
                        
        except Exception as e:
            logger.error(f"Error exporting data: {str(e)}")
            return json.dumps({"error": str(e)})
    
    async def close(self):
        """Close database connection"""
        logger.info("Database connection closed")

# Sync wrapper for convenience
class SyncDatabaseManager:
    """Synchronous wrapper for database operations"""
    
    def __init__(self, database_url: str):
        self.async_manager = DatabaseManager(database_url)
    
    def initialize(self):
        """Initialize database (sync)"""
        return asyncio.run(self.async_manager.initialize())
    
    def save_prediction(self, prediction_data: Dict[str, Any]) -> bool:
        """Save prediction (sync)"""
        return asyncio.run(self.async_manager.save_prediction(prediction_data))
    
    def get_prediction(self, prediction_id: str) -> Optional[Dict[str, Any]]:
        """Get prediction (sync)"""
        return asyncio.run(self.async_manager.get_prediction(prediction_id))
    
    def list_predictions(self, limit: int = 100, offset: int = 0) -> List[Dict[str, Any]]:
        """List predictions (sync)"""
        return asyncio.run(self.async_manager.list_predictions(limit, offset))

# Usage example
if __name__ == "__main__":
    import asyncio
    
    async def test_database():
        # Initialize database
        db_manager = DatabaseManager("sqlite:///test.db")
        await db_manager.initialize()
        
        # Test prediction
        test_prediction = {
            'prediction_id': 'test_123',
            'confidence': 0.95,
            'prediction': 'Deepfake',
            'is_deepfake': True,
            'model_scores': {'xception': 0.93, 'lstm': 0.91},
            'explanations': {'gradcam': 'path/to/explanation.png'},
            'processing_time': 1.5,
            'timestamp': datetime.now(),
            'file_path': 'test.jpg',
            'file_type': 'image'
        }
        
        success = await db_manager.save_prediction(test_prediction)
        print(f"Prediction saved: {success}")
        
        # Get statistics
        stats = await db_manager.get_prediction_statistics()
        print(f"Statistics: {stats}")
        
        await db_manager.close()
    
    # Run test
    asyncio.run(test_database())