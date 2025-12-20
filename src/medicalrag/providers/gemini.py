"""
Google Gemini LLM Provider
Primary provider for medical AI queries
"""

import logging
import os
import time
from typing import AsyncIterator, Dict, List, Optional

from medicalrag.core.base import BaseLLMProvider, LLMResponse, MedicalContext

logger = logging.getLogger(__name__)

# Optional Google GenAI import
try:
    import google.generativeai as genai

    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    logger.warning("google-generativeai not installed")


class GeminiProvider(BaseLLMProvider):
    """
    Google Gemini provider for medical AI

    Uses Gemini 1.5 Pro for high-quality medical responses
    with built-in safety and grounding features.
    """

    def __init__(self, model_name: str = "gemini-1.5-pro"):
        super().__init__(model_name)
        self.api_key = os.getenv("GOOGLE_API_KEY")

        if not GEMINI_AVAILABLE:
            logger.warning("Gemini SDK not available")
            self.model = None
            return

        if not self.api_key:
            logger.warning("GOOGLE_API_KEY not set")
            self.model = None
            return

        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel(model_name)
        logger.info(f"Gemini provider initialized with {model_name}")

    async def query(
        self,
        prompt: str,
        context: List[Dict],
        temperature: float = 0.1,
        max_tokens: int = 2000,
        system_prompt: Optional[str] = None,
    ) -> LLMResponse:
        """Query Gemini with RAG context"""
        start_time = time.time()

        if not self.model:
            return self._mock_response(prompt, context)

        try:
            # Build medical prompt
            full_prompt = self.build_medical_prompt(prompt, context)

            if system_prompt:
                full_prompt = f"{system_prompt}\n\n{full_prompt}"

            # Generate response
            response = self.model.generate_content(
                full_prompt,
                generation_config=genai.GenerationConfig(
                    temperature=temperature,
                    max_output_tokens=max_tokens,
                ),
            )

            content = response.text
            latency_ms = int((time.time() - start_time) * 1000)

            # Extract citations
            citations = self.extract_citations(content, context)

            # Calculate confidence
            confidence = self.get_confidence_score(content, context)

            return LLMResponse(
                content=content,
                confidence=confidence,
                provider="gemini",
                model=self.model_name or "gemini-1.5-pro",
                citations=citations,
                tokens_used=response.usage_metadata.total_token_count if hasattr(response, 'usage_metadata') else 0,
                latency_ms=latency_ms,
            )

        except Exception as e:
            logger.error(f"Gemini query failed: {e}")
            return self._mock_response(prompt, context)

    async def stream_response(
        self,
        prompt: str,
        context: List[Dict],
        system_prompt: Optional[str] = None,
    ) -> AsyncIterator[str]:
        """Stream response for real-time UI"""
        if not self.model:
            yield "Gemini not available. Using mock response."
            return

        try:
            full_prompt = self.build_medical_prompt(prompt, context)
            if system_prompt:
                full_prompt = f"{system_prompt}\n\n{full_prompt}"

            response = self.model.generate_content(full_prompt, stream=True)

            for chunk in response:
                if chunk.text:
                    yield chunk.text

        except Exception as e:
            logger.error(f"Gemini streaming failed: {e}")
            yield f"Error: {e}"

    def get_confidence_score(self, response: str, context: List[Dict]) -> float:
        """Calculate confidence based on citation quality"""
        if not response:
            return 0.0

        # Base confidence
        confidence = 0.5

        # Check for citations
        citations = self.extract_citations(response, context)
        if citations:
            confidence += 0.2 * min(len(citations) / 3, 1.0)

        # Check for uncertainty markers
        uncertainty_markers = ["may", "might", "possibly", "unclear", "uncertain"]
        uncertainty_count = sum(1 for m in uncertainty_markers if m in response.lower())
        confidence -= 0.05 * uncertainty_count

        # Check for strong assertions
        strong_markers = ["research shows", "studies indicate", "evidence suggests"]
        strong_count = sum(1 for m in strong_markers if m in response.lower())
        confidence += 0.1 * min(strong_count, 2)

        return max(0.0, min(1.0, confidence))

    async def get_embedding(self, text: str) -> List[float]:
        """Get text embedding using Gemini"""
        if not GEMINI_AVAILABLE or not self.api_key:
            # Return mock embedding
            return [0.0] * 768

        try:
            result = genai.embed_content(
                model="models/embedding-001",
                content=text,
                task_type="retrieval_document",
            )
            return result["embedding"]

        except Exception as e:
            logger.error(f"Embedding failed: {e}")
            return [0.0] * 768

    def _mock_response(self, prompt: str, context: List[Dict]) -> LLMResponse:
        """Return mock response when Gemini unavailable"""
        content = "This is a mock response. Gemini API key not configured or SDK unavailable."

        if context:
            content += f"\n\nBased on {len(context)} context document(s)."

        return LLMResponse(
            content=content,
            confidence=0.5,
            provider="gemini",
            model="mock",
            citations=[],
            tokens_used=0,
            latency_ms=0,
        )
