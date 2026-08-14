from functools import lru_cache
from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["gemini", "openai", "anthropic"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    service_jwt_secret: str
    service_jwt_issuer_node: str = "medikeep-node"
    service_jwt_audience_ai: str = "medikeep-ai-service"
    service_jwt_issuer_self: str = "medikeep-ai-service"
    service_jwt_audience_node: str = "medikeep-node"
    service_jwt_expiry_seconds: int = 120

    llm_provider: Provider = "gemini"
    embedding_provider: Provider = "gemini"

    gemini_api_key: str | None = None
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None

    pinecone_api_key: str
    pinecone_index_name: str = "medikeep"

    node_internal_base_url: str = "http://localhost:5000/api/v1/internal"

    port: int = 8000

    @model_validator(mode="after")
    def validate_provider_keys(self) -> "Settings":
        provider_keys = {
            "gemini": self.gemini_api_key,
            "openai": self.openai_api_key,
            "anthropic": self.anthropic_api_key,
        }
        if not provider_keys[self.llm_provider]:
            raise ValueError(f"LLM_PROVIDER is '{self.llm_provider}' but its API key is not set")
        if self.embedding_provider == "anthropic":
            raise ValueError("Anthropic has no embeddings API; EMBEDDING_PROVIDER must be gemini or openai")
        if not provider_keys[self.embedding_provider]:
            raise ValueError(f"EMBEDDING_PROVIDER is '{self.embedding_provider}' but its API key is not set")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
