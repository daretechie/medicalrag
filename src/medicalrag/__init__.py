"""
MedicalRAG - Medical Retrieval-Augmented Generation

A production-grade RAG engine for clinical decision support.

Components:
- core/: RAG orchestration and LLM routing
- providers/: LLM provider implementations
- api/: FastAPI routes
- ingestion/: PubMed and knowledge ingestion

Usage:
    from medicalrag import MedicalRAGService

    rag = MedicalRAGService()
    response = await rag.query(
        query="What are the symptoms of diabetes?",
        context=retrieved_documents
    )
"""

from medicalrag.core.base import (
    BaseLLMProvider,
    LLMProvider,
    LLMResponse,
    MedicalContext,
    QueryComplexity,
)
from medicalrag.core.factory import LLMProviderFactory
from medicalrag.core.orchestrator import MedicalRAGService
from medicalrag.core.vector_db import VectorDBService

__version__ = "0.1.0"

__all__ = [
    "BaseLLMProvider",
    "LLMResponse",
    "MedicalContext",
    "QueryComplexity",
    "LLMProvider",
    "LLMProviderFactory",
    "MedicalRAGService",
    "VectorDBService",
]
