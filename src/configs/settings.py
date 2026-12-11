"""
Central configuration (Pydantic v2).

Values are read, in order of precedence, from:
  1. Real environment variables (e.g. OPENAI_API_KEY)
  2. A `.env` file in the working directory (see `.env.example`)
  3. The defaults below

Invalid values (e.g. overlap >= chunk size) fail fast at import time
instead of surfacing later as confusing runtime errors.
"""
from __future__ import annotations

from dotenv import load_dotenv
from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Also export .env values into os.environ: RAGAS builds its own OpenAI
# client and reads OPENAI_API_KEY from the process environment.
load_dotenv()


class ConfigurationError(RuntimeError):
    """Raised when required configuration is missing or invalid."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # ── OpenAI ────────────────────────────────────────────────
    openai_api_key: SecretStr | None = Field(default=None)
    embedding_model: str = Field(default="text-embedding-3-small")
    chat_model: str = Field(default="gpt-4o-mini")
    openai_timeout_seconds: float = Field(default=60.0, gt=0)
    openai_max_retries: int = Field(default=4, ge=0, le=10)
    embedding_cache_size: int = Field(default=10_000, ge=0)

    # ── Vector store ──────────────────────────────────────────
    chroma_persist_dir: str = Field(default="./chroma_db")
    chroma_collection_name: str = Field(default="rag_collection")

    # ── Retrieval / chunking ──────────────────────────────────
    top_k: int = Field(default=5, ge=1, le=100)
    default_chunk_size: int = Field(default=512, ge=16)
    default_chunk_overlap: int = Field(default=64, ge=0)
    semantic_breakpoint_threshold: float = Field(default=0.85, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_overlap(self) -> Settings:
        if self.default_chunk_overlap >= self.default_chunk_size:
            raise ValueError(
                "DEFAULT_CHUNK_OVERLAP must be smaller than DEFAULT_CHUNK_SIZE "
                f"(got {self.default_chunk_overlap} >= {self.default_chunk_size})"
            )
        return self

    @property
    def has_openai_key(self) -> bool:
        return bool(self.openai_api_key and self.openai_api_key.get_secret_value().strip())

    def require_openai_key(self) -> str:
        """
        Return the OpenAI API key, or raise a clear error if it is not set.

        Call this wherever an OpenAI client is created, so a missing key
        fails immediately with instructions instead of a 401 after retries.
        """
        if not self.has_openai_key:
            raise ConfigurationError(
                "OPENAI_API_KEY is not set. Copy .env.example to .env and add "
                "your key, or export OPENAI_API_KEY in your shell."
            )
        return self.openai_api_key.get_secret_value()  # type: ignore[union-attr]


settings = Settings()
