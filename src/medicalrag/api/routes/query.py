"""
Query API Routes
Main RAG query endpoints
"""

from datetime import datetime
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from medicalrag.core.orchestrator import MedicalRAGService
from medicalrag.core.base import MedicalContext

router = APIRouter()
rag_service = MedicalRAGService()


class QueryRequest(BaseModel):
    """Medical query request"""
    query: str = Field(..., min_length=5, max_length=5000, description="Medical question")
    patient_age: Optional[int] = Field(None, ge=0, le=150)
    patient_gender: Optional[str] = None
    medical_context: list[str] = Field(default=[], description="Relevant conditions")
    medications: list[str] = Field(default=[], description="Current medications")
    urgency: str = Field(default="normal", pattern="^(normal|urgent|critical)$")

    class Config:
        json_schema_extra = {
            "example": {
                "query": "What are the first-line treatments for type 2 diabetes?",
                "patient_age": 55,
                "medical_context": ["hypertension", "obesity"],
                "urgency": "normal",
            }
        }


class QueryResponse(BaseModel):
    """RAG query response"""
    answer: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    provider: str
    model: str
    citations: list[dict]
    complexity: str
    tokens_used: int
    latency_ms: int
    timestamp: datetime


@router.post("/query", response_model=QueryResponse)
async def query_medical_rag(request: QueryRequest):
    """
    Query Medical RAG System

    Provides AI-powered clinical decision support based on:
    - PubMed medical literature
    - Clinical guidelines
    - Drug databases

    **Important:** This is for informational purposes only.
    Always consult a healthcare provider for medical advice.
    """
    try:
        # Build medical context
        medical_ctx = MedicalContext(
            query=request.query,
            patient_age=request.patient_age,
            patient_gender=request.patient_gender,
            relevant_conditions=request.medical_context,
            medications=request.medications,
            urgency=request.urgency,
        )

        # Retrieve context (mock for now)
        context = rag_service.retrieve_documents(request.query, top_k=5)
        context_docs = [{"content": doc, "title": f"Reference {i+1}", "source": "PubMed"} 
                       for i, doc in enumerate(context)]

        # Query RAG
        response = await rag_service.query(
            query=request.query,
            context=context_docs,
            medical_ctx=medical_ctx,
        )

        complexity = rag_service.assess_complexity(request.query, medical_ctx)

        return QueryResponse(
            answer=response.content,
            confidence=response.confidence,
            provider=response.provider,
            model=response.model,
            citations=response.citations or [],
            complexity=complexity.value,
            tokens_used=response.tokens_used,
            latency_ms=response.latency_ms,
            timestamp=response.timestamp,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/providers")
async def list_providers():
    """List available LLM providers and their status"""
    from medicalrag.core.factory import LLMProviderFactory
    
    providers = LLMProviderFactory.list_providers()
    return {
        "providers": providers,
        "primary": LLMProviderFactory._config.get("primary"),
        "fallback": LLMProviderFactory._config.get("fallback"),
    }
