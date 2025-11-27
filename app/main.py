from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Dict, Any, List, Optional
import uvicorn
import os
import uuid
import logging
from datetime import datetime
import asyncio
import json
from pathlib import Path

# Import our modules
from models.ensemble_model import EnsembleModel
from models.explainable_ai import ExplainableAI
from utils.metrics import MetricsCalculator
from utils.preprocessing import preprocess_input
from utils.database import DatabaseManager
from config.config import Config

# Initialize logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Deepfake Detection API",
    description="Advanced ensemble model for deepfake detection with explainable AI",
    version="1.0.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=Config.API_CONFIG['cors_origins'],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# Global variables
config = Config()
ensemble_model = None
xai_system = None
db_manager = None
metrics_calculator = None

class PredictionRequest(BaseModel):
    image_path: Optional[str] = None
    video_path: Optional[str] = None
    generate_explanations: bool = True
    explanation_methods: List[str] = ["gradcam", "shap", "lime"]

class PredictionResponse(BaseModel):
    prediction_id: str
    confidence: float
    prediction: str
    is_deepfake: bool
    model_scores: Dict[str, float]
    explanations: Optional[Dict[str, Any]] = None
    processing_time: float
    timestamp: datetime

class MetricsResponse(BaseModel):
    overall_accuracy: float
    precision: float
    recall: float
    f1_score: float
    confusion_matrix: List[List[int]]
    model_performance: Dict[str, Dict[str, float]]
    timestamp: datetime

@app.on_event("startup")
async def startup_event():
    """Initialize models and services on startup"""
    global ensemble_model, xai_system, db_manager, metrics_calculator
    
    logger.info("Starting Deepfake Detection API...")
    
    try:
        # Initialize ensemble model
        ensemble_model = EnsembleModel(config.get_config())
        models = ensemble_model.build_ensemble()
        
        # Load pre-trained models if available
        model_dir = "models/pretrained"
        if os.path.exists(model_dir):
            ensemble_model.load_models(model_dir)
            logger.info("Loaded pre-trained models")
        
        # Initialize explainable AI
        xai_system = ExplainableAI(models, config.get_config())
        xai_system.initialize_explainers()
        
        # Initialize database
        db_manager = DatabaseManager(config.DATABASE_CONFIG['url'])
        await db_manager.initialize()
        
        # Initialize metrics calculator
        metrics_calculator = MetricsCalculator()
        
        logger.info("API startup complete")
        
    except Exception as e:
        logger.error(f"Startup error: {str(e)}")
        raise

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    logger.info("Shutting down API...")
    if db_manager:
        await db_manager.close()

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Deepfake Detection API is running",
        "version": "1.0.0",
        "models": ["xception", "lstm", "transformer", "conv2d"],
        "features": ["ensemble_prediction", "explainable_ai", "real_time_metrics"]
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now(),
        "models_loaded": ensemble_model is not None,
        "database_connected": db_manager is not None
    }

@app.post("/predict/image", response_model=PredictionResponse)
async def predict_image(
    file: UploadFile = File(...),
    generate_explanations: bool = True,
    explanation_methods: List[str] = ["gradcam", "shap", "lime"]
):
    """Predict if an image is a deepfake"""
    import time
    
    start_time = time.time()
    
    try:
        # Validate file
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="Invalid file type")
        
        # Save uploaded file
        file_id = str(uuid.uuid4())
        file_path = f"static/uploads/{file_id}_{file.filename}"
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        
        with open(file_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
        
        # Preprocess input
        processed_input = preprocess_input(file_path, input_type="image")
        
        # Make prediction
        prediction_scores = {}
        for model_name, model in ensemble_model.models.items():
            if model_name == "xception":
                score = float(model.predict(processed_input)[0][1])
            elif model_name == "conv2d":
                score = float(model.predict(processed_input)[0][1])
            else:
                # Handle other models appropriately
                score = 0.5
            prediction_scores[model_name] = score
        
        # Calculate ensemble prediction
        ensemble_score = ensemble_model.predict_ensemble({
            "xception": processed_input,
            "conv2d": processed_input
        })
        
        confidence = float(ensemble_score[0][1]) if isinstance(ensemble_score[0], np.ndarray) else float(ensemble_score[0])
        is_deepfake = confidence > 0.5
        
        # Generate explanations
        explanations = None
        if generate_explanations and xai_system:
            explanations = {}
            for method in explanation_methods:
                try:
                    exp = xai_system.explain_prediction(
                        {"image_path": file_path, "image": processed_input},
                        "xception",
                        method
                    )
                    explanations[method] = exp
                except Exception as e:
                    logger.warning(f"Failed to generate {method} explanation: {str(e)}")
        
        # Calculate processing time
        processing_time = time.time() - start_time
        
        # Create response
        response = PredictionResponse(
            prediction_id=file_id,
            confidence=confidence,
            prediction="Deepfake" if is_deepfake else "Real",
            is_deepfake=is_deepfake,
            model_scores=prediction_scores,
            explanations=explanations,
            processing_time=processing_time,
            timestamp=datetime.now()
        )
        
        # Save to database
        if db_manager:
            await db_manager.save_prediction(response.dict())
        
        return response
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/video", response_model=PredictionResponse)
async def predict_video(
    file: UploadFile = File(...),
    generate_explanations: bool = True
):
    """Predict if a video is a deepfake"""
    import time
    
    start_time = time.time()
    
    try:
        # Validate file
        if not file.content_type.startswith('video/'):
            raise HTTPException(status_code=400, detail="Invalid file type")
        
        # Save uploaded file
        file_id = str(uuid.uuid4())
        file_path = f"static/uploads/{file_id}_{file.filename}"
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        
        with open(file_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
        
        # Preprocess video
        processed_input = preprocess_input(file_path, input_type="video")
        
        # Make prediction (simplified for video)
        prediction_scores = {}
        for model_name, model in ensemble_model.models.items():
            if model_name == "lstm":
                score = float(model.predict(processed_input)[0][1])
            else:
                score = 0.5
            prediction_scores[model_name] = score
        
        confidence = np.mean(list(prediction_scores.values()))
        is_deepfake = confidence > 0.5
        
        # Calculate processing time
        processing_time = time.time() - start_time
        
        # Create response
        response = PredictionResponse(
            prediction_id=file_id,
            confidence=confidence,
            prediction="Deepfake" if is_deepfake else "Real",
            is_deepfake=is_deepfake,
            model_scores=prediction_scores,
            processing_time=processing_time,
            timestamp=datetime.now()
        )
        
        # Save to database
        if db_manager:
            await db_manager.save_prediction(response.dict())
        
        return response
        
    except Exception as e:
        logger.error(f"Video prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/metrics", response_model=MetricsResponse)
async def get_metrics():
    """Get overall model performance metrics"""
    try:
        # Get metrics from database
        metrics = await metrics_calculator.calculate_overall_metrics()
        
        return MetricsResponse(
            overall_accuracy=metrics['accuracy'],
            precision=metrics['precision'],
            recall=metrics['recall'],
            f1_score=metrics['f1_score'],
            confusion_matrix=metrics['confusion_matrix'],
            model_performance=metrics['model_performance'],
            timestamp=datetime.now()
        )
        
    except Exception as e:
        logger.error(f"Metrics error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/predictions/{prediction_id}")
async def get_prediction(prediction_id: str):
    """Get specific prediction details"""
    try:
        if db_manager:
            prediction = await db_manager.get_prediction(prediction_id)
            if prediction:
                return prediction
            else:
                raise HTTPException(status_code=404, detail="Prediction not found")
        else:
            raise HTTPException(status_code=500, detail="Database not available")
            
    except Exception as e:
        logger.error(f"Get prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/predictions")
async def list_predictions(limit: int = 100, offset: int = 0):
    """List recent predictions"""
    try:
        if db_manager:
            predictions = await db_manager.list_predictions(limit, offset)
            return predictions
        else:
            raise HTTPException(status_code=500, detail="Database not available")
            
    except Exception as e:
        logger.error(f"List predictions error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/explanation/{prediction_id}")
async def get_explanation(prediction_id: str, method: str = "gradcam"):
    """Get explanation for a specific prediction"""
    try:
        if not xai_system:
            raise HTTPException(status_code=500, detail="XAI system not available")
        
        # This would need to be implemented based on your storage
        explanation_path = f"results/explanations/{prediction_id}_{method}.png"
        
        if os.path.exists(explanation_path):
            return FileResponse(explanation_path)
        else:
            raise HTTPException(status_code=404, detail="Explanation not found")
            
    except Exception as e:
        logger.error(f"Get explanation error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/dashboard")
async def get_dashboard_data():
    """Get dashboard data"""
    try:
        # Get recent predictions
        recent_predictions = []
        if db_manager:
            recent_predictions = await db_manager.list_predictions(limit=50)
        
        # Get metrics
        metrics = {}
        if metrics_calculator:
            metrics = await metrics_calculator.calculate_overall_metrics()
        
        # Get system status
        status = {
            "models_loaded": ensemble_model is not None,
            "database_connected": db_manager is not None,
            "total_predictions": len(recent_predictions),
            "system_health": "healthy"
        }
        
        return {
            "status": status,
            "recent_predictions": recent_predictions,
            "metrics": metrics,
            "timestamp": datetime.now()
        }
        
    except Exception as e:
        logger.error(f"Dashboard error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/batch_predict")
async def batch_predict(
    files: List[UploadFile] = File(...),
    background_tasks: BackgroundTasks = None
):
    """Batch prediction for multiple files"""
    results = []
    
    for file in files:
        try:
            # Create background task for each file
            background_tasks.add_task(
                process_single_file,
                file,
                results
            )
        except Exception as e:
            results.append({
                "filename": file.filename,
                "error": str(e)
            })
    
    return {"message": "Batch processing started", "results": results}

async def process_single_file(file: UploadFile, results: List[Dict[str, Any]]):
    """Process single file in background"""
    try:
        # Similar logic as predict_image but without HTTP response
        # Add result to results list
        pass
    except Exception as e:
        results.append({
            "filename": file.filename,
            "error": str(e)
        })

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=config.API_CONFIG['host'],
        port=config.API_CONFIG['port'],
        reload=config.API_CONFIG['debug']
    )