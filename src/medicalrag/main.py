"""
MedicalRAG API
FastAPI application for medical RAG queries
"""

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from medicalrag.api.routes.query import router as query_router
from medicalrag.api.routes.health import router as health_router
from medicalrag.core.factory import auto_register_providers

# Configure logging
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan events"""
    # Startup
    logger.info("Starting MedicalRAG API...")
    auto_register_providers()
    logger.info("MedicalRAG API ready")
    
    yield
    
    # Shutdown
    logger.info("Shutting down MedicalRAG API...")


app = FastAPI(
    title="MedicalRAG API",
    description="Medical Retrieval-Augmented Generation for Clinical Decision Support",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routes
app.include_router(query_router, prefix="/api/v1", tags=["Query"])
app.include_router(health_router, tags=["Health"])


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "name": "MedicalRAG API",
        "version": "0.1.0",
        "docs": "/docs",
        "health": "/health",
    }


def main():
    """Entry point for CLI"""
    import uvicorn
    uvicorn.run(
        "medicalrag.main:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        reload=os.getenv("RELOAD", "false").lower() == "true",
    )


if __name__ == "__main__":
    main()
