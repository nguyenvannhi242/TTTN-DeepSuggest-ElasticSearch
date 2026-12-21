"""FastAPI application entrypoint for the DeepSuggest Search & Recommendation API."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .config import get_settings
from .es_client import ESClient
from .schemas import (
    ClickLogRequest,
    FacetsResponse,
    HealthResponse,
    HybridSearchResponse,
    RecommendationResponse,
    SuggestResponse,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

APP_VERSION = "2.0.0"
_settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize Elasticsearch and ML models on startup and release resources on shutdown."""
    settings = get_settings()
    es = ESClient(settings=settings)
    try:
        es.connect()
    except Exception as exc:
        logger.warning("Elasticsearch unavailable at startup: %s", exc)

    es.load_embedding_model()
    if settings.reranker_enabled:
        es.load_reranker()

    app.state.es_client = es
    logger.info("DeepSuggest API v%s started (index='%s').", APP_VERSION, settings.index_name)
    try:
        yield
    finally:
        es.close()
        logger.info("DeepSuggest API shutdown complete.")


app = FastAPI(
    title="DeepSuggest Product Search & Recommendation API",
    description="API tìm kiếm lai (Hybrid BM25 + kNN) và gợi ý sản phẩm tiếng Việt.",
    version=APP_VERSION,
    lifespan=lifespan,
)

_cors_origins = _settings.cors_origins_list
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials="*" not in _cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_es_client(request: Request) -> ESClient:
    """Return the active ``ESClient`` from application state or raise 503."""
    es: ESClient | None = getattr(request.app.state, "es_client", None)
    if es is None:
        raise HTTPException(status_code=503, detail="Elasticsearch client chưa sẵn sàng.")
    return es


ESClientDep = Annotated[ESClient, Depends(get_es_client)]


@app.get("/", tags=["General"])
def read_root() -> dict[str, str]:
    """Return basic API metadata and documentation path."""
    return {
        "message": "Welcome to the DeepSuggest Product Search & Recommendation API!",
        "version": APP_VERSION,
        "docs": "/docs",
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
def health_check(request: Request) -> HealthResponse | JSONResponse:
    """Report Elasticsearch, embedding model, and reranker readiness."""
    settings = get_settings()
    es: ESClient | None = getattr(request.app.state, "es_client", None)

    es_ok = bool(es is not None and es.is_connected())
    emb_ok = bool(es is not None and es.has_embedding_model)
    rerank_ok = bool(es is not None and es.has_reranker)

    if es_ok and emb_ok:
        status_value = "ok"
    elif es_ok:
        status_value = "degraded"
    else:
        status_value = "error"

    payload = HealthResponse(
        status=status_value,
        elasticsearch=es_ok,
        embedding_model=emb_ok,
        reranker=rerank_ok,
        index_name=settings.index_name,
        model_name=settings.model_name,
    )
    if not es_ok:
        return JSONResponse(status_code=503, content=payload.model_dump())
    return payload


@app.post("/log-click", tags=["Logging"])
def log_click_endpoint(
    click_data: ClickLogRequest,
    es: ESClientDep,
) -> dict[str, str]:
    """Record a product click event with cooldown-based spam deduplication."""
    result = es.log_click(click_data.product_id, client_id=click_data.client_id)
    if result in ("logged", "deduplicated"):
        return {"status": result}
    raise HTTPException(status_code=500, detail="Không thể ghi nhận lượt click.")


@app.get(
    "/search-hybrid",
    response_model=HybridSearchResponse,
    response_model_by_alias=True,
    tags=["Search"],
)
def hybrid_search_endpoint(
    es: ESClientDep,
    query: str = Query(""),
    category: str | None = Query(None),
    brand: str | None = Query(None),
    size: int = Query(20, ge=1, le=100),
    price_min: int | None = Query(None, ge=0),
    price_max: int | None = Query(None, ge=0),
    fusion: Literal["rrf", "linear"] = Query("rrf"),
    alpha: float | None = Query(None, ge=0.0, le=1.0),
    rerank: bool = Query(False),
    sort_by: Literal["relevance", "price_asc", "price_desc", "popular"] = Query("relevance"),
    ram_gb: int | None = Query(None, ge=1),
    storage_gb: int | None = Query(None, ge=1),
    has_inverter: bool | None = Query(None),
    min_screen_inch: float | None = Query(None, ge=1.0),
    max_screen_inch: float | None = Query(None, ge=1.0),
) -> dict[str, Any]:
    """Execute hybrid BM25 + kNN search with Vietnamese NLP price extraction."""
    try:
        return es.hybrid_search(
            index_name=es.settings.index_name,
            query_text=query,
            category_filter=category,
            size=size,
            manual_price_min=price_min,
            manual_price_max=price_max,
            fusion=fusion,
            alpha=alpha,
            rerank=rerank,
            brand_filter=brand,
            sort_by=sort_by,
            ram_gb=ram_gb,
            storage_gb=storage_gb,
            has_inverter=has_inverter,
            min_screen_inch=min_screen_inch,
            max_screen_inch=max_screen_inch,
        )
    except Exception as exc:
        logger.error("Hybrid search error: %s", exc)
        raise HTTPException(status_code=500, detail=f"Lỗi hybrid search: {exc}") from exc


@app.get("/search-keyword", tags=["Search"])
def keyword_search_endpoint(
    es: ESClientDep,
    query: str | None = Query(None),
    category: str | None = Query(None),
    brand: str | None = Query(None),
    size: int = Query(20, ge=1, le=100),
    price_min: int | None = Query(None, ge=0),
    price_max: int | None = Query(None, ge=0),
) -> list[dict[str, Any]]:
    """Backward-compatible BM25 keyword search endpoint with single-sided price bounds."""
    try:
        search_query = query.strip() if query and query.strip() else "*"
        return es.keyword_search(
            index_name=es.settings.index_name,
            query_text=search_query,
            category_filter=category,
            size=size,
            apply_price_filter=True,
            manual_price_min=price_min,
            manual_price_max=price_max,
            brand_filter=brand,
        )
    except Exception as exc:
        logger.error("Keyword search error: %s", exc)
        raise HTTPException(status_code=500, detail=f"Lỗi keyword search: {exc}") from exc


@app.get("/search-semantic-suggestions", tags=["Search"])
def semantic_suggestions_endpoint(
    es: ESClientDep,
    query: str | None = Query(None),
    category: str | None = Query(None),
    brand: str | None = Query(None),
    size: int = Query(5, ge=1, le=50),
    price_min: int | None = Query(None, ge=0),
    price_max: int | None = Query(None, ge=0),
) -> list[dict[str, Any]]:
    """Backward-compatible kNN semantic suggestion endpoint."""
    search_query = query.strip() if query and query.strip() else ""
    if not search_query or search_query == "*":
        return []
    if not es.has_embedding_model:
        raise HTTPException(status_code=503, detail="Mô hình embedding chưa sẵn sàng.")
    try:
        return es.semantic_search_suggestions(
            index_name=es.settings.index_name,
            query_text=search_query,
            category_filter=category,
            k=size,
            apply_price_filter=True,
            manual_price_min=price_min,
            manual_price_max=price_max,
            brand_filter=brand,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("Semantic suggestions error: %s", exc)
        raise HTTPException(status_code=500, detail=f"Lỗi semantic suggestions: {exc}") from exc


@app.get(
    "/suggest",
    response_model=SuggestResponse,
    response_model_by_alias=True,
    tags=["Search"],
)
def suggest_endpoint(
    es: ESClientDep,
    q: str = Query(""),
    category: str | None = Query(None),
    size: int = Query(8, ge=1, le=20),
) -> dict[str, Any]:
    """Return prefix autocomplete product suggestions."""
    try:
        suggestions = es.autocomplete_suggest(
            index_name=es.settings.index_name,
            prefix=q,
            category_filter=category,
            size=size,
        )
        return {"query": q, "suggestions": suggestions}
    except Exception as exc:
        logger.error("Autocomplete suggest error: %s", exc)
        raise HTTPException(status_code=500, detail=f"Lỗi gợi ý từ khóa: {exc}") from exc


@app.get("/products", tags=["Products"])
def get_products(
    es: ESClientDep,
    category: str | None = Query(None),
    brand: str | None = Query(None),
    ram_gb: int | None = Query(None, ge=1),
    storage_gb: int | None = Query(None, ge=1),
    has_inverter: bool | None = Query(None),
    min_screen_inch: float | None = Query(None, ge=1.0),
    max_screen_inch: float | None = Query(None, ge=1.0),
    page: int = Query(1, ge=1),
    size: int = Query(20, ge=1, le=100),
) -> dict[str, Any]:
    """Return paginated catalog products optionally filtered by category, brand, and specs."""
    try:
        result_dict = es.search_products(
            index_name=es.settings.index_name,
            category_filter=category,
            page=page,
            size=size,
            brand_filter=brand,
            ram_gb=ram_gb,
            storage_gb=storage_gb,
            has_inverter=has_inverter,
            min_screen_inch=min_screen_inch,
            max_screen_inch=max_screen_inch,
        )
        return {"page": page, "size": size, **result_dict}
    except Exception as exc:
        logger.error("Failed to fetch products: %s", exc)
        raise HTTPException(status_code=500, detail=f"Lỗi tải sản phẩm: {exc}") from exc


@app.get(
    "/recommend/{product_doc_id}",
    response_model=RecommendationResponse,
    response_model_by_alias=True,
    tags=["Products"],
)
def get_recommendations(
    product_doc_id: str,
    es: ESClientDep,
    k: int = Query(5, ge=1, le=20),
    diversify: bool = Query(True),
) -> dict[str, Any]:
    """Return product details and MMR-diversified similar product recommendations."""
    try:
        original_doc = es.get_document(
            es.settings.index_name,
            product_doc_id,
            include_embedding=True,
        )
        if not original_doc:
            raise HTTPException(status_code=404, detail=f"Không tìm thấy ID: {product_doc_id}")

        product_source = {key: val for key, val in original_doc.items() if key != "_id"}
        query_vector = product_source.pop("product_embedding", None)
        if not query_vector:
            raise HTTPException(status_code=500, detail="Thiếu embedding vector")

        recommendations = es.knn_search(
            index_name=es.settings.index_name,
            query_vector=query_vector,
            k=k,
            exclude_id=product_doc_id,
            reference_product=product_source,
            diversify=diversify,
        )

        rating_map = es.get_product_ratings([product_doc_id])
        product_source["rating_count"] = rating_map.get(product_doc_id, 0)

        return {"original_product": product_source, "recommendations": recommendations}
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Recommendation error for '%s': %s", product_doc_id, exc)
        raise HTTPException(status_code=500, detail=f"Lỗi gợi ý: {exc}") from exc


@app.get("/categories", tags=["Products"])
def get_categories(es: ESClientDep) -> list[str]:
    """Return a sorted list of unique product categories."""
    return es.get_categories(index_name=es.settings.index_name)


@app.get("/brands", tags=["Products"])
def get_brands(
    es: ESClientDep,
    category: str | None = Query(None),
) -> list[str]:
    """Return a sorted list of unique product brands."""
    return es.get_brands(index_name=es.settings.index_name, category_filter=category)


@app.get("/facets", response_model=FacetsResponse, tags=["Products"])
def get_facets(
    es: ESClientDep,
    category: str | None = Query(None),
    brand: str | None = Query(None),
) -> dict[str, Any]:
    """Return available structured hardware facet options (RAM, storage, Inverter)."""
    return es.get_facets(
        index_name=es.settings.index_name,
        category_filter=category,
        brand_filter=brand,
    )
