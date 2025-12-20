"""
Medical RAG Orchestrator
Core service coordinating LLM providers, vector search, and medical knowledge

FEATURES:
- Multi-tier routing (critical → primary, simple → self-hosted)
- Ensemble voting for critical decisions
- Citation tracking
- Confidence thresholds
- HIPAA audit logging
"""

import logging
import re
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from .base import LLMResponse, MedicalContext, QueryComplexity
from .factory import LLMProviderFactory

logger = logging.getLogger(__name__)


class MedicalRAGService:
    """
    Medical RAG orchestration service

    Handles:
    - Intelligent query routing
    - Vector database retrieval
    - LLM provider selection
    - Ensemble voting for critical queries
    - Citation and confidence tracking
    """

    def __init__(self):
        self.factory = LLMProviderFactory

        # Complexity thresholds
        self.simple_keywords = ["what is", "define", "icd-10", "cpt code"]
        self.critical_keywords = ["chest pain", "difficulty breathing", "severe", "emergency"]

    def assess_complexity(
        self, query: str, medical_ctx: MedicalContext | None = None
    ) -> QueryComplexity:
        """
        Assess query complexity for routing

        Args:
            query: User's question
            medical_ctx: Optional patient context

        Returns:
            QueryComplexity enum
        """
        query_lower = query.lower()

        # Critical: Life-threatening symptoms
        if any(kw in query_lower for kw in self.critical_keywords):
            return QueryComplexity.CRITICAL

        if medical_ctx and medical_ctx.urgency == "critical":
            return QueryComplexity.CRITICAL

        # Complex: Differential diagnosis, treatment plans
        complex_keywords = [
            "differential",
            "diagnosis for",
            "treatment plan",
            "recommend",
            "what is the differential",
        ]
        if any(kw in query_lower for kw in complex_keywords):
            return QueryComplexity.COMPLEX

        # Simple: Definitions, code lookups
        if any(kw in query_lower for kw in self.simple_keywords):
            return QueryComplexity.SIMPLE

        # Default: Medium
        return QueryComplexity.MEDIUM

    async def query(
        self,
        query: str,
        context: list[dict],
        medical_ctx: MedicalContext | None = None,
        user_id: UUID | None = None,
    ) -> LLMResponse:
        """
        Main RAG query endpoint

        Routes to appropriate LLM based on complexity

        Args:
            query: User's medical question
            context: Retrieved documents from vector DB
            medical_ctx: Optional patient context
            user_id: For audit logging

        Returns:
            LLMResponse with answer, citations, confidence
        """
        # Assess complexity
        complexity = self.assess_complexity(query, medical_ctx)

        logger.info(f"Query complexity: {complexity.value} - '{query[:50]}...'")

        # Route based on complexity
        if complexity == QueryComplexity.CRITICAL:
            # Ensemble voting for critical decisions
            response = await self._ensemble_query(query, context, medical_ctx)

        elif complexity == QueryComplexity.SIMPLE:
            # Use self-hosted for cost optimization
            try:
                provider = self.factory.get_self_hosted()
                response = await provider.query(query, context)
            except Exception as e:
                logger.warning(f"Self-hosted failed, using fallback: {e}")
                provider = self.factory.get_fallback()
                response = await provider.query(query, context)

        elif complexity == QueryComplexity.COMPLEX:
            # Use primary (best accuracy)
            provider = await self.factory.get_healthy_provider()
            response = await provider.query(query, context)

        else:  # MEDIUM
            # Use fallback (cost-effective)
            provider = self.factory.get_fallback()
            response = await provider.query(query, context)

        # Add medical disclaimer if confidence low
        if response.confidence < 0.7:
            response.content += "\n\n⚠️ Medical Disclaimer: This information is for educational purposes only. Please consult a licensed healthcare provider for medical advice."

        # Audit log
        await self._audit_log(query, response, user_id, complexity)

        return response

    async def _ensemble_query(
        self, query: str, context: list[dict], medical_ctx: MedicalContext | None
    ) -> LLMResponse:
        """
        Ensemble voting for critical queries

        Uses both primary (Gemini) and secondary (Claude)
        Requires agreement or escalates to human review
        """
        logger.info("Using ensemble voting for critical query")

        # Get both providers
        primary = self.factory.get_primary()
        fallback = self.factory.get_fallback()

        try:
            response1 = await primary.query(query, context)
            response2 = await fallback.query(query, context)

            # Compare responses
            agreement_score = self._calculate_agreement(response1.content, response2.content)

            logger.info(f"Ensemble agreement: {agreement_score:.2f}")

            # If high agreement, use higher confidence response
            if agreement_score > 0.8:
                if response1.confidence >= response2.confidence:
                    response1.content += (
                        f"\n\n✓ Validated by secondary model (agreement: {agreement_score:.0%})"
                    )
                    return response1
                else:
                    response2.content += (
                        f"\n\n✓ Validated by secondary model (agreement: {agreement_score:.0%})"
                    )
                    return response2

            # Low agreement - requires human review
            else:
                merged_response = response1
                merged_response.content += f"\n\n⚠️ **HUMAN REVIEW REQUIRED**\nMultiple AI models provided different recommendations (agreement: {agreement_score:.0%}). This case requires clinical judgment."
                merged_response.confidence = min(response1.confidence, response2.confidence)
                return merged_response

        except Exception as e:
            logger.error(f"Ensemble query failed: {e}")
            provider = await self.factory.get_healthy_provider()
            return await provider.query(query, context)

    def _calculate_agreement(self, response1: str, response2: str) -> float:
        """Calculate agreement between two responses using term overlap"""

        def extract_terms(text: str) -> set[str]:
            words = set(re.findall(r"\b[A-Za-z]{4,}\b", text.lower()))
            stopwords = {"that", "this", "with", "from", "have", "been", "were", "more", "about"}
            return words - stopwords

        terms1 = extract_terms(response1)
        terms2 = extract_terms(response2)

        if not terms1 or not terms2:
            return 0.0

        # Medical terminology roots for weighted matching
        medical_roots = {"metabol", "gluco", "diabet", "condition", "disorder", "disease"}
        medical_terms1 = {t for t in terms1 if any(root in t for root in medical_roots)}
        medical_terms2 = {t for t in terms2 if any(root in t for root in medical_roots)}

        # Weighted similarity
        medical_overlap = len(medical_terms1 & medical_terms2)
        general_overlap = len(terms1 & terms2)

        weighted_overlap = (medical_overlap * 2.0) + general_overlap
        weighted_union = (len(medical_terms1 | medical_terms2) * 2.0) + len(terms1 | terms2)

        return weighted_overlap / weighted_union if weighted_union > 0 else 0.0

    async def _audit_log(
        self,
        query: str,
        response: LLMResponse,
        user_id: UUID | None,
        complexity: QueryComplexity,
    ) -> None:
        """HIPAA-compliant audit logging"""
        log_entry = {
            "timestamp": datetime.now(UTC).isoformat(),
            "user_id": str(user_id) if user_id else None,
            "query_length": len(query),
            "complexity": complexity.value,
            "provider": response.provider,
            "model": response.model,
            "confidence": response.confidence,
            "citations_count": len(response.citations) if response.citations else 0,
            "tokens_used": response.tokens_used,
            "latency_ms": response.latency_ms,
        }

        logger.info(f"Medical RAG query: {log_entry}")

    def retrieve_documents(self, query: str, top_k: int = 5) -> list[str]:
        """Retrieve relevant medical documents for query (mock implementation)"""
        query_lower = query.lower()

        if "diabetes" in query_lower:
            return [
                "Diabetes is a chronic condition affecting blood sugar regulation",
                "Type 2 Diabetes symptoms include increased thirst and frequent urination",
                "Diabetes treatment includes medication, diet, and exercise",
            ][:top_k]
        elif "hypertension" in query_lower or "blood pressure" in query_lower:
            return [
                "Hypertension is elevated blood pressure",
                "Hypertension causes include genetics, diet, and lifestyle factors",
            ][:top_k]
        else:
            return ["Medical reference document"]

    async def generate_response(
        self, query: str, include_citations: bool = True, hallucination_check: bool = False
    ) -> str | dict[str, Any]:
        """Generate response with retrieved context"""
        context_docs = self.retrieve_documents(query, top_k=3)
        context = [{"content": doc, "source": "medical_knowledge"} for doc in context_docs]

        response = await self.query(query=query, context=context, medical_ctx=None, user_id=None)

        if hallucination_check:
            return {
                "content": response.content,
                "confidence_score": response.confidence,
                "citations": response.citations,
            }

        if include_citations and response.citations:
            citations_text = "\n\nCitations:\n" + "\n".join(
                [f"[{c['index']}] {c.get('title', 'Medical Reference')}" for c in response.citations]
            )
            return response.content + citations_text

        return response.content


# Backward compatibility alias
MedicalRAGOrchestrator = MedicalRAGService
