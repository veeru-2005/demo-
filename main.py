"""
Main FastAPI Application Entrypoint.
Production-grade configuration with model verification on startup,
CORS, comprehensive REST API routing, and health checks.
"""

import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.utils.config import settings
from backend.utils.logger import logger
from backend.database.session import init_db
from backend.ml.model_manager import ModelManager

# Import routers
from backend.api.routes_auth import router as auth_router
from backend.api.routes_transactions import router as transactions_router
from backend.api.routes_customers import router as customers_router
from backend.api.routes_dashboard import router as dashboard_router
from backend.api.routes_risk import router as risk_router
from backend.api.routes_verification import router as verification_router
from backend.api.routes_agents import router as agents_router

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup Lifecycle
    logger.info("Starting AI Multi-Agent Fraud Detection Engine...")
    
    # 1. Initialize DB tables
    init_db()
    logger.info("Database schema initialized.")
    
    # 2. Strict Model Loading Check
    model_mgr = ModelManager.get_instance(models_dir=settings.MODEL_DIR)
    if not model_mgr.check_models_exist():
        error_msg = (
            f"Trained ML models not found in '{settings.MODEL_DIR}'!\n"
            f"You MUST train models before running: python -m backend.training.train_all"
        )
        logger.error(error_msg)
        raise RuntimeError(error_msg)
        
    model_mgr.load_models()
    logger.info("XGBoost, Isolation Forest, and SHAP Explainer loaded successfully into memory.")
    
    yield
    
    # Shutdown Lifecycle
    logger.info("Shutting down AI Multi-Agent Fraud Detection Engine.")

app = FastAPI(
    title="AI Multi-Agent Fraud Detection API",
    description="Production-grade AI Multi-Agent Command Center featuring trained XGBoost, Isolation Forest, SHAP, and LangGraph orchestration.",
    version="1.0.0",
    lifespan=lifespan
)

# CORS Middleware
origins = settings.CORS_ORIGINS if isinstance(settings.CORS_ORIGINS, list) else ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register Routers
app.include_router(auth_router)
app.include_router(transactions_router)
app.include_router(customers_router)
app.include_router(dashboard_router)
app.include_router(risk_router)
app.include_router(verification_router)
app.include_router(agents_router)

@app.get("/api/health", tags=["Health"])
def health_check():
    """Health check endpoint confirming service and ML model readiness."""
    model_mgr = ModelManager.get_instance(models_dir=settings.MODEL_DIR)
    return {
        "status": "healthy",
        "environment": settings.ENVIRONMENT,
        "models_loaded": model_mgr.is_loaded,
        "database": settings.DATABASE_URL.split("///")[0],
        "version": "1.0.0"
    }

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled server error at {request.url.path}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error occurred in fraud detection engine.", "error": str(exc)}
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
