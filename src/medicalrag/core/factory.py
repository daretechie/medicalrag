"""
LLM Provider Factory
Creates and manages LLM provider instances

FEATURES:
- Configuration-based provider selection
- Automatic failover to backup providers
- Provider health monitoring
- Easy registration of new providers
"""

from typing import Dict, Type, Optional, List
import os
import logging

from .base import BaseLLMProvider

logger = logging.getLogger(__name__)


class LLMProviderFactory:
    """
    Factory for creating LLM provider instances
    
    Usage:
        # Get primary provider
        provider = LLMProviderFactory.create()
        
        # Get specific provider
        provider = LLMProviderFactory.create("claude")
        
        # Register custom provider
        LLMProviderFactory.register("custom", CustomProvider)
    """
    
    # Registry of available providers
    _providers: Dict[str, Type[BaseLLMProvider]] = {}
    
    # Lazy-loaded instances (singleton per provider type)
    _instances: Dict[str, BaseLLMProvider] = {}
    
    # Configuration
    _config = {
        "primary": os.getenv("PRIMARY_LLM_PROVIDER", "gemini"),
        "fallback": os.getenv("FALLBACK_LLM_PROVIDER", "claude"),
        "self_hosted": os.getenv("SELF_HOSTED_LLM_PROVIDER", "meditron"),
    }
    
    @classmethod
    def register(
        cls,
        name: str,
        provider_class: Type[BaseLLMProvider]
    ) -> None:
        """
        Register a new provider
        
        Args:
            name: Provider identifier (e.g., "gemini", "claude")
            provider_class: Provider class (must inherit BaseLLMProvider)
        
        Example:
            LLMProviderFactory.register("custom", CustomProvider)
        """
        if not issubclass(provider_class, BaseLLMProvider):
            raise TypeError(f"{provider_class} must inherit from BaseLLMProvider")
        
        cls._providers[name] = provider_class
        logger.info(f"Registered LLM provider: {name}")
    
    @classmethod
    def create(
        cls,
        provider_name: Optional[str] = None,
        **kwargs
    ) -> BaseLLMProvider:
        """
        Create provider instance
        
        Args:
            provider_name: Specific provider or None for primary
            **kwargs: Provider-specific configuration
            
        Returns:
            Provider instance
            
        Raises:
            ValueError: If provider not registered
        """
        # Use primary if not specified
        if provider_name is None:
            provider_name = cls._config["primary"]
        
        # Check registry
        if provider_name not in cls._providers:
            raise ValueError(
                f"Provider '{provider_name}' not registered. "
                f"Available: {list(cls._providers.keys())}"
            )
        
        # Return singleton instance if exists
        if provider_name in cls._instances:
            return cls._instances[provider_name]
        
        # Create new instance
        provider_class = cls._providers[provider_name]
        instance = provider_class(**kwargs)
        
        # Cache instance
        cls._instances[provider_name] = instance
        
        logger.info(f"Created LLM provider: {provider_name}")
        return instance
    
    @classmethod
    def get_primary(cls) -> BaseLLMProvider:
        """Get primary provider"""
        return cls.create(cls._config["primary"])
    
    @classmethod
    def get_fallback(cls) -> BaseLLMProvider:
        """Get fallback provider"""
        return cls.create(cls._config["fallback"])
    
    @classmethod
    def get_self_hosted(cls) -> BaseLLMProvider:
        """Get self-hosted provider (for cost optimization)"""
        return cls.create(cls._config["self_hosted"])
    
    @classmethod
    async def get_healthy_provider(
        cls,
        preferred: Optional[str] = None
    ) -> BaseLLMProvider:
        """
        Get a healthy provider with automatic failover
        
        Args:
            preferred: Preferred provider name
            
        Returns:
            First healthy provider
            
        Raises:
            RuntimeError: If no healthy providers available
        """
        # Try order: preferred → primary → fallback → self-hosted
        try_order: List[str] = []
        
        if preferred:
            try_order.append(preferred)
        
        try_order.extend([
            cls._config["primary"],
            cls._config["fallback"],
            cls._config["self_hosted"]
        ])
        
        # Remove duplicates while preserving order
        seen: set = set()
        try_order = [x for x in try_order if not (x in seen or seen.add(x))]  # type: ignore
        
        # Try each provider
        for provider_name in try_order:
            try:
                provider = cls.create(provider_name)
                
                # Health check
                is_healthy = await provider.health_check()
                
                if is_healthy:
                    logger.info(f"Using healthy provider: {provider_name}")
                    return provider
                else:
                    logger.warning(f"Provider {provider_name} failed health check")
            
            except Exception as e:
                logger.error(f"Failed to create provider {provider_name}: {e}")
                continue
        
        # All providers failed
        raise RuntimeError("No healthy LLM providers available")
    
    @classmethod
    def list_providers(cls) -> List[str]:
        """List all registered providers"""
        return list(cls._providers.keys())
    
    @classmethod
    def configure(cls, **config) -> None:
        """
        Update configuration
        
        Args:
            primary: Primary provider name
            fallback: Fallback provider name
            self_hosted: Self-hosted provider name
        """
        cls._config.update(config)
        logger.info(f"Updated LLM provider config: {cls._config}")


def auto_register_providers() -> None:
    """
    Auto-register all available providers
    
    Called during app startup
    """
    try:
        from medicalrag.providers.gemini import GeminiProvider
        LLMProviderFactory.register("gemini", GeminiProvider)
        LLMProviderFactory.register("med_gemini", GeminiProvider)
    except ImportError as e:
        logger.warning(f"Gemini provider not available: {e}")
    
    try:
        from medicalrag.providers.claude import ClaudeProvider
        LLMProviderFactory.register("claude", ClaudeProvider)
    except ImportError as e:
        logger.warning(f"Claude provider not available: {e}")
    
    try:
        from medicalrag.providers.openai import OpenAIProvider
        LLMProviderFactory.register("gpt", OpenAIProvider)
        LLMProviderFactory.register("openai", OpenAIProvider)
    except ImportError as e:
        logger.warning(f"OpenAI provider not available: {e}")
    
    logger.info(f"Registered providers: {LLMProviderFactory.list_providers()}")
