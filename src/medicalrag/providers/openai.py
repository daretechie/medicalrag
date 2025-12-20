"""
OpenAI GPT Provider
Alternative LLM provider for medical AI queries
"""

import logging
import os
import time
from typing import AsyncIterator, Dict, List, Optional

from medicalrag.core.base import BaseLLMProvider, LLMResponse

logger = logging.getLogger(__name__)

try:
    import openai

    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    logger.warning("openai not installed")


class OpenAIProvider(BaseLLMProvider):
    """OpenAI GPT provider for medical AI"""

    def __init__(self, model_name: str = "gpt-4o"):
        super().__init__(model_name)
        self.api_key = os.getenv("OPENAI_API_KEY")

        if not OPENAI_AVAILABLE:
            self.client = None
            return

        if not self.api_key:
            self.client = None
            return

        self.client = openai.OpenAI(api_key=self.api_key)
        logger.info(f"OpenAI provider initialized with {model_name}")

    async def query(
        self,
        prompt: str,
        context: List[Dict],
        temperature: float = 0.1,
        max_tokens: int = 2000,
        system_prompt: Optional[str] = None,
    ) -> LLMResponse:
        """Query OpenAI with RAG context"""
        start_time = time.time()

        if not self.client:
            return self._mock_response(prompt, context)

        try:
            full_prompt = self.build_medical_prompt(prompt, context)
            system = system_prompt or "You are a medical AI assistant providing evidence-based information."

            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": full_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )

            content = response.choices[0].message.content
            latency_ms = int((time.time() - start_time) * 1000)

            return LLMResponse(
                content=content,
                confidence=self.get_confidence_score(content, context),
                provider="openai",
                model=self.model_name or "gpt-4o",
                citations=self.extract_citations(content, context),
                tokens_used=response.usage.total_tokens,
                latency_ms=latency_ms,
            )

        except Exception as e:
            logger.error(f"OpenAI query failed: {e}")
            return self._mock_response(prompt, context)

    async def stream_response(
        self,
        prompt: str,
        context: List[Dict],
        system_prompt: Optional[str] = None,
    ) -> AsyncIterator[str]:
        """Stream response"""
        if not self.client:
            yield "OpenAI not available."
            return

        try:
            full_prompt = self.build_medical_prompt(prompt, context)
            stream = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": full_prompt}],
                stream=True,
            )
            for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            yield f"Error: {e}"

    def get_confidence_score(self, response: str, context: List[Dict]) -> float:
        """Calculate confidence"""
        if not response:
            return 0.0
        confidence = 0.55
        citations = self.extract_citations(response, context)
        if citations:
            confidence += 0.2 * min(len(citations) / 3, 1.0)
        return max(0.0, min(1.0, confidence))

    async def get_embedding(self, text: str) -> List[float]:
        """Get embedding using OpenAI"""
        if not self.client:
            return [0.0] * 1536
        try:
            response = self.client.embeddings.create(
                model="text-embedding-3-small",
                input=text,
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"Embedding failed: {e}")
            return [0.0] * 1536

    def _mock_response(self, prompt: str, context: List[Dict]) -> LLMResponse:
        return LLMResponse(
            content="Mock response. OpenAI API key not configured.",
            confidence=0.5,
            provider="openai",
            model="mock",
            citations=[],
            tokens_used=0,
            latency_ms=0,
        )
