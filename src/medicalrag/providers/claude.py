"""
Anthropic Claude LLM Provider
Secondary/fallback provider for medical AI queries
"""

import logging
import os
import time
from typing import AsyncIterator, Dict, List, Optional

from medicalrag.core.base import BaseLLMProvider, LLMResponse

logger = logging.getLogger(__name__)

# Optional Anthropic import
try:
    import anthropic

    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False
    logger.warning("anthropic not installed")


class ClaudeProvider(BaseLLMProvider):
    """
    Anthropic Claude provider for medical AI

    Uses Claude 3.5 Sonnet for nuanced medical reasoning
    """

    def __init__(self, model_name: str = "claude-3-5-sonnet-20241022"):
        super().__init__(model_name)
        self.api_key = os.getenv("ANTHROPIC_API_KEY")

        if not ANTHROPIC_AVAILABLE:
            logger.warning("Anthropic SDK not available")
            self.client = None
            return

        if not self.api_key:
            logger.warning("ANTHROPIC_API_KEY not set")
            self.client = None
            return

        self.client = anthropic.Anthropic(api_key=self.api_key)
        logger.info(f"Claude provider initialized with {model_name}")

    async def query(
        self,
        prompt: str,
        context: List[Dict],
        temperature: float = 0.1,
        max_tokens: int = 2000,
        system_prompt: Optional[str] = None,
    ) -> LLMResponse:
        """Query Claude with RAG context"""
        start_time = time.time()

        if not self.client:
            return self._mock_response(prompt, context)

        try:
            full_prompt = self.build_medical_prompt(prompt, context)

            system = system_prompt or "You are a medical AI assistant. Provide accurate, evidence-based information with citations."

            message = self.client.messages.create(
                model=self.model_name,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": full_prompt}],
            )

            content = message.content[0].text
            latency_ms = int((time.time() - start_time) * 1000)

            citations = self.extract_citations(content, context)
            confidence = self.get_confidence_score(content, context)

            return LLMResponse(
                content=content,
                confidence=confidence,
                provider="claude",
                model=self.model_name or "claude-3-5-sonnet",
                citations=citations,
                tokens_used=message.usage.input_tokens + message.usage.output_tokens,
                latency_ms=latency_ms,
            )

        except Exception as e:
            logger.error(f"Claude query failed: {e}")
            return self._mock_response(prompt, context)

    async def stream_response(
        self,
        prompt: str,
        context: List[Dict],
        system_prompt: Optional[str] = None,
    ) -> AsyncIterator[str]:
        """Stream response for real-time UI"""
        if not self.client:
            yield "Claude not available. Using mock response."
            return

        try:
            full_prompt = self.build_medical_prompt(prompt, context)
            system = system_prompt or "You are a medical AI assistant."

            with self.client.messages.stream(
                model=self.model_name,
                max_tokens=2000,
                system=system,
                messages=[{"role": "user", "content": full_prompt}],
            ) as stream:
                for text in stream.text_stream:
                    yield text

        except Exception as e:
            logger.error(f"Claude streaming failed: {e}")
            yield f"Error: {e}"

    def get_confidence_score(self, response: str, context: List[Dict]) -> float:
        """Calculate confidence based on response quality"""
        if not response:
            return 0.0

        confidence = 0.6  # Claude tends to be more cautious

        citations = self.extract_citations(response, context)
        if citations:
            confidence += 0.15 * min(len(citations) / 3, 1.0)

        uncertainty_markers = ["may", "might", "possibly", "unclear"]
        uncertainty_count = sum(1 for m in uncertainty_markers if m in response.lower())
        confidence -= 0.04 * uncertainty_count

        return max(0.0, min(1.0, confidence))

    async def get_embedding(self, text: str) -> List[float]:
        """Claude doesn't provide embeddings - use Gemini or OpenAI"""
        logger.warning("Claude doesn't provide embeddings")
        return [0.0] * 768

    def _mock_response(self, prompt: str, context: List[Dict]) -> LLMResponse:
        """Return mock response when Claude unavailable"""
        return LLMResponse(
            content="Mock response. Claude API key not configured.",
            confidence=0.5,
            provider="claude",
            model="mock",
            citations=[],
            tokens_used=0,
            latency_ms=0,
        )
