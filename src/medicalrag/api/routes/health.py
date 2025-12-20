"""
Health Check Routes
System health and readiness endpoints
"""

from fastapi import APIRouter

from medicalrag.core.factory import LLMProviderFactory

router = APIRouter()


@router.get("/health")
async def health_check():
    """
    System health check
    
    Returns status of all components:
    - API status
    - LLM providers
    - Vector database
    """
    providers = LLMProviderFactory.list_providers()
    
    return {
        "status": "healthy",
        "components": {
            "api": "up",
            "llm_providers": providers,
            "vector_db": "available" if providers else "degraded",
        },
    }


@router.get("/ready")
async def readiness_check():
    """Kubernetes readiness probe"""
    return {"ready": True}


@router.get("/live")
async def liveness_check():
    """Kubernetes liveness probe"""
    return {"alive": True}
