from functools import lru_cache

from app.config import get_settings
from app.providers.base import EmbeddingProvider, LLMProvider


@lru_cache
def get_llm_provider() -> LLMProvider:
    provider = get_settings().llm_provider
    if provider == "gemini":
        from app.providers.gemini_provider import GeminiLLMProvider

        return GeminiLLMProvider()
    if provider == "openai":
        from app.providers.openai_provider import OpenAILLMProvider

        return OpenAILLMProvider()
    if provider == "anthropic":
        from app.providers.anthropic_provider import AnthropicLLMProvider

        return AnthropicLLMProvider()
    raise ValueError(f"Unknown LLM_PROVIDER: {provider}")


@lru_cache
def get_embedding_provider() -> EmbeddingProvider:
    provider = get_settings().embedding_provider
    if provider == "gemini":
        from app.providers.gemini_provider import GeminiEmbeddingProvider

        return GeminiEmbeddingProvider()
    if provider == "openai":
        from app.providers.openai_provider import OpenAIEmbeddingProvider

        return OpenAIEmbeddingProvider()
    raise ValueError(f"EMBEDDING_PROVIDER '{provider}' has no embeddings implementation")
