"""
LLM Provider Abstraction Layer
Base interface for all medical AI providers

DESIGN PRINCIPLES:
- Provider-agnostic: Easy switching between models
- Future-proof: Add new providers without changing code
- Type-safe: Full typing for IDE support
- Observable: Logging and metrics for all calls
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Optional, AsyncIterator
from enum import Enum
from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
import re

logger = logging.getLogger(__name__)


class LLMProvider(str, Enum):
    """Supported LLM providers"""
    MED_GEMINI = "med_gemini"
    GEMINI = "gemini"
    CLAUDE = "claude"
    GPT = "gpt"
    OPENAI = "openai"
    MEDITRON = "meditron"  # Self-hosted


class QueryComplexity(str, Enum):
    """Query complexity for routing"""
    SIMPLE = "simple"  # Code lookup, definitions
    MEDIUM = "medium"  # General medical Q&A
    COMPLEX = "complex"  # Diagnosis, treatment planning
    CRITICAL = "critical"  # Life-threatening, requires ensemble


@dataclass
class LLMResponse:
    """Standardized response from any provider"""
    content: str
    confidence: float  # 0.0 to 1.0
    provider: str
    model: str
    citations: List[Dict] = field(default_factory=list)
    reasoning: Optional[str] = None
    tokens_used: int = 0
    latency_ms: int = 0
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class MedicalContext:
    """Medical context for RAG retrieval"""
    query: str
    patient_age: Optional[int] = None
    patient_gender: Optional[str] = None
    relevant_conditions: List[str] = field(default_factory=list)
    medications: List[str] = field(default_factory=list)
    urgency: str = "normal"  # normal, urgent, critical


class BaseLLMProvider(ABC):
    """
    Abstract base class for all LLM providers
    
    To add a new provider:
    1. Inherit this class
    2. Implement all abstract methods
    3. Register in LLMProviderFactory
    
    Example:
        class NewProvider(BaseLLMProvider):
            async def query(self, prompt, context):
                # Implementation
                pass
    """
    
    def __init__(self, model_name: str | None = None):
        self.model_name = model_name
        self.provider_name = self.__class__.__name__
        
    @abstractmethod
    async def query(
        self,
        prompt: str,
        context: List[Dict],
        temperature: float = 0.1,
        max_tokens: int = 2000,
        system_prompt: Optional[str] = None
    ) -> LLMResponse:
        """
        Query LLM with RAG context
        
        Args:
            prompt: User's medical question
            context: Retrieved documents from vector DB
            temperature: Creativity (0.0-1.0, lower for medical)
            max_tokens: Maximum response length
            system_prompt: Optional system instructions
            
        Returns:
            LLMResponse with content, confidence, citations
        """
        pass
    
    @abstractmethod
    async def stream_response(
        self,
        prompt: str,
        context: List[Dict],
        system_prompt: Optional[str] = None
    ) -> AsyncIterator[str]:
        """
        Stream response for real-time UI
        
        Args:
            prompt: User's question
            context: Retrieved documents
            system_prompt: Optional instructions
            
        Yields:
            String chunks as they're generated
        """
        pass
    
    @abstractmethod
    def get_confidence_score(
        self,
        response: str,
        context: List[Dict]
    ) -> float:
        """
        Calculate confidence score (0.0-1.0)
        
        Factors:
        - Model's internal confidence
        - Citation quality
        - Context relevance
        
        Args:
            response: Generated response
            context: Retrieved context
            
        Returns:
            Confidence score 0.0-1.0
        """
        pass
    
    @abstractmethod
    async def get_embedding(
        self,
        text: str
    ) -> List[float]:
        """
        Get text embedding for semantic search
        
        Args:
            text: Input text
            
        Returns:
            Embedding vector
        """
        pass
    
    def extract_citations(
        self,
        response: str,
        context: List[Dict]
    ) -> List[Dict]:
        """
        Extract citations from response
        
        Default implementation looks for [1], [2] references
        Override for provider-specific citation formats
        
        Args:
            response: Generated response
            context: Retrieved context
            
        Returns:
            List of citation objects
        """
        citations = []
        
        citation_pattern = r'\[(\d+)\]'
        matches = re.findall(citation_pattern, response)
        
        for match in matches:
            idx = int(match) - 1  # Convert to 0-indexed
            if 0 <= idx < len(context):
                citations.append({
                    "index": int(match),
                    "title": context[idx].get("title", "Unknown"),
                    "source": context[idx].get("source", "Unknown"),
                    "url": context[idx].get("url", "")
                })
        
        return citations
    
    def build_medical_prompt(
        self,
        query: str,
        context: List[Dict],
        medical_ctx: Optional[MedicalContext] = None
    ) -> str:
        """
        Build medical-specific prompt with context
        
        Includes:
        - Retrieved medical knowledge
        - Patient context (if provided)
        - Safety disclaimers
        - Citation instructions
        
        Args:
            query: User's question
            context: Retrieved documents
            medical_ctx: Optional patient context
            
        Returns:
            Formatted prompt
        """
        # Format context
        context_str = "\n\n".join([
            f"[{i+1}] {doc.get('title', 'Unknown')}\n{doc.get('content', '')}"
            for i, doc in enumerate(context[:5])  # Top 5 sources
        ])
        
        # Patient context
        patient_info = ""
        if medical_ctx:
            patient_info = f"\nPatient Context: Age {medical_ctx.patient_age}"
            if medical_ctx.patient_gender:
                patient_info += f", {medical_ctx.patient_gender}"
            if medical_ctx.relevant_conditions:
                patient_info += f", Conditions: {', '.join(medical_ctx.relevant_conditions)}"
        
        prompt = f"""You are a medical AI assistant. Answer the following question using ONLY the provided medical literature. Always cite your sources using [1], [2], etc.

Medical Literature:
{context_str}
{patient_info}

Question: {query}

Instructions:
1. Answer based ONLY on the provided literature
2. Cite all sources using [number] format
3. If information is insufficient, clearly state limitations
4. Include confidence level (High/Medium/Low)
5. Provide medical disclaimer for serious conditions

Answer:"""
        
        return prompt
    
    async def health_check(self) -> bool:
        """
        Check if provider is accessible
        
        Returns:
            True if healthy, False otherwise
        """
        try:
            test_response = await self.query(
                prompt="What is aspirin?",
                context=[{"content": "Aspirin is a medication.", "title": "Test"}],
                max_tokens=50
            )
            return bool(test_response.content)
        except Exception as e:
            logger.error(f"{self.provider_name} health check failed: {e}")
            return False
