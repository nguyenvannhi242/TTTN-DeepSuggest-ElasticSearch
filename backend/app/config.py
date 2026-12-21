"""Application configuration managed via Pydantic Settings.

Loads configuration values from environment variables and ``.env`` files
(repository root first, then current working directory as an optional override).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

_REPO_ROOT = Path(__file__).resolve().parents[2]
_ENV_FILES = (str(_REPO_ROOT / ".env"), ".env")


class Settings(BaseSettings):
    """Runtime settings for the DeepSuggest FastAPI backend."""

    model_config = SettingsConfigDict(
        env_file=_ENV_FILES,
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    elasticsearch_host: str = "http://localhost:9200"
    index_name: str = "products"
    click_log_index: str = "click_logs"

    model_name: str = "bkai-foundation-models/vietnamese-bi-encoder"
    vector_dim: int = 768
    use_vi_word_segmentation: bool = True

    reranker_enabled: bool = False
    reranker_model: str = "BAAI/bge-reranker-v2-m3"

    hybrid_rrf_k: int = 60
    hybrid_bm25_weight: float = 0.45
    hybrid_knn_weight: float = 0.55

    cors_origins: str = (
        "http://localhost:3000,"
        "http://127.0.0.1:3000,"
        "http://localhost:5500,"
        "http://127.0.0.1:5500,"
        "null"
    )
    es_request_timeout: int = 30
    click_spam_cooldown_seconds: int = 30

    @property
    def cors_origins_list(self) -> list[str]:
        """Return parsed, non-empty CORS origin entries."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached singleton ``Settings`` instance."""
    return Settings()
