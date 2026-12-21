"""Pydantic v2 request and response schemas for the DeepSuggest API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ClickLogRequest(BaseModel):
    """Payload for recording a user product click event."""

    product_id: str = Field(..., min_length=1, description="Product document ID that was clicked.")
    client_id: str | None = Field(
        default=None,
        description="Optional anonymous client/session identifier for click de-duplication.",
    )


class ParsedFilters(BaseModel):
    """Structured filters extracted from a natural-language search query."""

    clean_query: str = Field(..., description="Query text with detected price phrases removed.")
    price_min: int | None = Field(default=None, description="Inclusive lower price bound in VND.")
    price_max: int | None = Field(default=None, description="Inclusive upper price bound in VND.")
    detected_price_text: str | None = Field(
        default=None,
        description="Original price expression detected in the user query.",
    )


class HybridSearchHit(BaseModel):
    """Single result item returned by hybrid (BM25 + kNN) search."""

    model_config = ConfigDict(populate_by_name=True)

    id: str = Field(..., alias="_id", description="Elasticsearch document ID.")
    product: dict[str, Any] = Field(default_factory=dict, description="Product source fields.")
    score: float = Field(..., description="Final fused or reranked score.")
    bm25_rank: int | None = Field(default=None, description="1-based rank in BM25 retrieval.")
    knn_rank: int | None = Field(default=None, description="1-based rank in kNN retrieval.")
    bm25_score: float | None = Field(default=None, description="Raw BM25 relevance score.")
    knn_score: float | None = Field(default=None, description="Raw kNN vector similarity score.")
    rerank_score: float | None = Field(default=None, description="Cross-encoder reranker score.")
    explanation: str = Field(default="", description="Human-readable match explanation.")


class HybridSearchResponse(BaseModel):
    """Envelope response for hybrid search queries."""

    query: str
    parsed_filters: ParsedFilters
    fusion_method: str
    reranked: bool
    latency_ms: float
    total: int
    brand: str | None = None
    sort_by: str = "relevance"
    results: list[HybridSearchHit] = Field(default_factory=list)


class SuggestItem(BaseModel):
    """Single autocomplete suggestion item."""

    model_config = ConfigDict(populate_by_name=True)

    id: str = Field(..., alias="_id", description="Elasticsearch document ID.")
    name: str
    category: str = ""
    brand: str = ""
    price: float | None = None


class SuggestResponse(BaseModel):
    """Response envelope for query autocomplete suggestions."""

    query: str
    suggestions: list[SuggestItem] = Field(default_factory=list)


class RecommendationItem(BaseModel):
    """Single recommended product similar to a reference item."""

    model_config = ConfigDict(populate_by_name=True)

    id: str = Field(..., alias="_id", description="Elasticsearch document ID.")
    product: dict[str, Any] = Field(default_factory=dict, description="Product source fields.")
    score: float = Field(..., description="Similarity score relative to the reference product.")
    explanation: str = Field(default="", description="Human-readable similarity reason.")


class RecommendationResponse(BaseModel):
    """Response containing the reference product and similar recommendations."""

    original_product: dict[str, Any]
    recommendations: list[RecommendationItem] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Service readiness and dependency health status."""

    status: str
    elasticsearch: bool
    embedding_model: bool
    reranker: bool
    index_name: str
    model_name: str


class FacetsResponse(BaseModel):
    """Available structured attribute facet options for filtering."""

    ram_gb: list[int] = Field(default_factory=list)
    storage_gb: list[int] = Field(default_factory=list)
    has_inverter_available: bool = False
