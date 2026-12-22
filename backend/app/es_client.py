"""Elasticsearch client wrapper for hybrid search, kNN recommendations, and analytics."""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import Counter
from datetime import UTC, datetime
from typing import Any

from .config import Settings, get_settings
from .fusion import (
    build_recommendation_explanation,
    mmr_diversify,
    reciprocal_rank_fusion,
    weighted_linear_fusion,
)
from .query_parser import merge_price_bounds, parse_query
from .reranker import CrossEncoderReranker
from .text_utils import prepare_text_for_model

try:
    from elasticsearch import Elasticsearch
except ImportError:  # pragma: no cover - optional in offline unit-test envs
    Elasticsearch = None  # type: ignore[assignment,misc]

logger = logging.getLogger(__name__)

_EMBEDDING_FIELD = "product_embedding"
_SOURCE_EXCLUDE_EMBEDDING: dict[str, list[str]] = {"excludes": [_EMBEDDING_FIELD]}
_CLICK_CACHE_PRUNE_THRESHOLD = 1000
_MAX_CLICKED_PRODUCTS = 1000
# Large enough for one click to outrank any BM25 score, which then only breaks ties.
_CLICK_BOOST = 1000.0
_MAIN_CATEGORY_MIN_SHARE = 0.2
_INTENT_SAMPLE_SIZE = 10


class ESClient:
    """Thread-safe Elasticsearch + ML model facade with dependency injection support."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: Any = None,
        embedding_model: Any = None,
        reranker: Any = None,
    ) -> None:
        """Initialize client state without connecting to ES or loading ML weights."""
        self.settings = settings or get_settings()
        self.product_index = self.settings.index_name
        self.log_index = self.settings.click_log_index
        self.client = client
        self.embedding_model = embedding_model
        self.reranker = reranker
        self._recent_clicks: dict[tuple[str, str], float] = {}
        self._click_lock = threading.Lock()

    def connect(self) -> bool:
        """Connect to Elasticsearch (if no client was injected) and verify with ping."""
        if self.client is None:
            if Elasticsearch is None:
                raise RuntimeError(
                    "The 'elasticsearch' package is not installed in this environment."
                )
            self.client = Elasticsearch(
                hosts=[self.settings.elasticsearch_host],
                verify_certs=False,
                ssl_show_warn=False,
                request_timeout=self.settings.es_request_timeout,
            )

        if not self.client.ping():
            raise ConnectionError(
                f"Failed to ping Elasticsearch at {self.settings.elasticsearch_host}"
            )
        logger.info("Connected to Elasticsearch at %s", self.settings.elasticsearch_host)
        return True

    def load_embedding_model(self) -> bool:
        """Lazy-load the sentence-transformers bi-encoder model onto CPU."""
        if self.embedding_model is not None:
            return True
        try:
            from sentence_transformers import SentenceTransformer

            self.embedding_model = SentenceTransformer(self.settings.model_name, device="cpu")
            logger.info("Loaded embedding model '%s'.", self.settings.model_name)
            return True
        except Exception as exc:
            logger.error("Failed to load embedding model '%s': %s", self.settings.model_name, exc)
            self.embedding_model = None
            return False

    def load_reranker(self) -> bool:
        """Initialize and load the optional Cross-Encoder reranker if enabled."""
        if self.reranker is None:
            self.reranker = CrossEncoderReranker(
                model_name=self.settings.reranker_model,
                enabled=self.settings.reranker_enabled,
                device="cpu",
            )
        return bool(self.reranker.load())

    def close(self) -> None:
        """Close the underlying Elasticsearch transport if open."""
        if self.client is None:
            return
        close_fn = getattr(self.client, "close", None)
        if callable(close_fn):
            try:
                close_fn()
                logger.info("Closed Elasticsearch client connection.")
            except Exception as exc:
                logger.warning("Error while closing Elasticsearch client: %s", exc)

    def is_connected(self) -> bool:
        """Return True if the Elasticsearch client is initialized and responds to ping."""
        if self.client is None:
            return False
        try:
            return bool(self.client.ping())
        except Exception as exc:
            logger.warning("Elasticsearch ping failed: %s", exc)
            return False

    @property
    def has_embedding_model(self) -> bool:
        """Return True when the bi-encoder embedding model is loaded."""
        return self.embedding_model is not None

    @property
    def has_reranker(self) -> bool:
        """Return True when the optional Cross-Encoder reranker is ready."""
        return bool(self.reranker is not None and getattr(self.reranker, "is_ready", False))

    @staticmethod
    def _is_empty_or_wildcard(query_text: str | None) -> bool:
        if not query_text:
            return True
        stripped = query_text.strip()
        return not stripped or stripped == "*"

    @staticmethod
    def _build_es_filters(
        category_filter: str | None,
        price_min: int | None,
        price_max: int | None,
        brand_filter: str | None = None,
        ram_gb: int | None = None,
        storage_gb: int | None = None,
        has_inverter: bool | None = None,
        min_screen_inch: float | None = None,
        max_screen_inch: float | None = None,
    ) -> list[dict[str, Any]]:
        """Build Elasticsearch ``bool.filter`` clauses for category, brand, price, and hardware facets."""
        filters: list[dict[str, Any]] = []
        if category_filter and category_filter.strip():
            filters.append({"term": {"category": category_filter.strip()}})

        if brand_filter and brand_filter.strip():
            filters.append({"term": {"brand": brand_filter.strip()}})

        range_spec: dict[str, int] = {}
        if price_min is not None:
            range_spec["gte"] = int(price_min)
        if price_max is not None:
            range_spec["lte"] = int(price_max)
        if range_spec:
            filters.append({"range": {"price": range_spec}})

        if ram_gb is not None:
            filters.append({"term": {"ram_gb": int(ram_gb)}})

        if storage_gb is not None:
            filters.append({"term": {"storage_gb": int(storage_gb)}})

        if has_inverter is not None:
            filters.append({"term": {"has_inverter": bool(has_inverter)}})

        screen_range: dict[str, float] = {}
        if min_screen_inch is not None:
            screen_range["gte"] = float(min_screen_inch)
        if max_screen_inch is not None:
            screen_range["lte"] = float(max_screen_inch)
        if screen_range:
            filters.append({"range": {"screen_inch": screen_range}})

        return filters

    @staticmethod
    def _valid_positive_price(hit: dict[str, Any]) -> float | None:
        """Extract a finite positive numeric price from a nested hybrid hit, else None."""
        raw_price = (hit.get("product") or {}).get("price")
        if raw_price is None or isinstance(raw_price, bool):
            return None
        try:
            value = float(raw_price)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(value) or value <= 0:
            return None
        return value

    @classmethod
    def _sort_hybrid_results(
        cls,
        results: list[dict[str, Any]],
        sort_by: str,
    ) -> list[dict[str, Any]]:
        """Apply post-retrieval ordering to nested hybrid search hits."""
        if not results or sort_by == "relevance":
            return results
        if sort_by == "price_asc":
            return sorted(
                results,
                key=lambda hit: (
                    (0, price)
                    if (price := cls._valid_positive_price(hit)) is not None
                    else (1, 0.0)
                ),
            )
        if sort_by == "price_desc":
            return sorted(
                results,
                key=lambda hit: (
                    (0, -price)
                    if (price := cls._valid_positive_price(hit)) is not None
                    else (1, 0.0)
                ),
            )
        if sort_by == "popular":
            return sorted(
                results,
                key=lambda hit: (
                    -int((hit.get("product") or {}).get("rating_count") or 0),
                    -float(hit.get("score") or 0.0),
                ),
            )
        return results

    @staticmethod
    def _price_sort_spec(sort_by: str) -> list[dict[str, Any]] | None:
        """Return the Elasticsearch price sort for ``sort_by``, or None for other modes."""
        order = {"price_asc": "asc", "price_desc": "desc"}.get(sort_by)
        return [{"price": {"order": order, "missing": "_last"}}] if order else None

    def _click_boost_clauses(self) -> list[dict[str, Any]]:
        """Build ``should`` clauses that rank products by total click count."""
        try:
            res = self.client.search(
                index=self.log_index,
                size=0,
                aggs={
                    "clicks_per_product": {
                        "terms": {"field": "product_id", "size": _MAX_CLICKED_PRODUCTS}
                    }
                },
            )
        except Exception as exc:
            logger.warning("Failed to fetch click counts for sorting: %s", exc)
            return []

        ids_by_count: dict[int, list[str]] = {}
        buckets = res.get("aggregations", {}).get("clicks_per_product", {}).get("buckets", [])
        for bucket in buckets:
            ids_by_count.setdefault(int(bucket["doc_count"]), []).append(str(bucket["key"]))
        return [
            {
                "constant_score": {
                    "filter": {"ids": {"values": ids}},
                    "boost": count * _CLICK_BOOST,
                }
            }
            for count, ids in ids_by_count.items()
        ]

    @staticmethod
    def _main_categories(hits: list[dict[str, Any]]) -> set[str | None]:
        """Return the categories holding a significant share of ``hits``."""
        counts = Counter((hit.get("product") or {}).get("category") for hit in hits)
        return {
            category
            for category, count in counts.items()
            if count >= _MAIN_CATEGORY_MIN_SHARE * len(hits)
        }

    def _sorted_text_candidates(
        self,
        index_name: str,
        clean_query: str,
        filters: list[dict[str, Any]],
        relevant_hits: list[dict[str, Any]],
        sort_by: str,
        size: int,
    ) -> list[dict[str, Any]]:
        """Return the candidates to order when a text query is not sorted by relevance.

        Sorting only the top relevance hits would hide the cheapest or most popular match,
        so Elasticsearch orders every product whose name, category, and brand contain all
        query terms. Matches stay within the main categories of ``relevant_hits`` so that
        "laptop" does not list laptop RAM first. When too few products match strictly, they
        are combined with the relevance hits instead.
        """
        main_categories = self._main_categories(relevant_hits)
        category_names = sorted(category for category in main_categories if category)
        strict_filters = list(filters)
        if category_names:
            strict_filters.append({"terms": {"category": category_names}})

        query: dict[str, Any] = {
            "bool": {
                "must": [
                    {
                        "multi_match": {
                            "query": clean_query,
                            "fields": ["name", "category.text", "brand.text"],
                            "type": "cross_fields",
                            "operator": "and",
                        }
                    }
                ],
                "filter": strict_filters,
            }
        }
        search_kwargs: dict[str, Any] = {
            "index": index_name,
            "query": query,
            "size": size,
            "_source": _SOURCE_EXCLUDE_EMBEDDING,
        }
        if sort_by == "popular":
            query["bool"]["should"] = self._click_boost_clauses()
        else:
            search_kwargs["sort"] = self._price_sort_spec(sort_by)

        try:
            res = self.client.search(**search_kwargs)
        except Exception as exc:
            logger.warning("Sorted retrieval failed; ordering relevance hits only: %s", exc)
            return relevant_hits

        relevant_by_id = {str(hit["_id"]): hit for hit in relevant_hits}
        strict_hits: dict[str, dict[str, Any]] = {}
        for hit in res.get("hits", {}).get("hits", []):
            doc_id = str(hit["_id"])
            source = dict(hit.get("_source") or {})
            source.pop(_EMBEDDING_FIELD, None)
            strict_hits[doc_id] = relevant_by_id.get(doc_id) or {
                "_id": doc_id,
                "product": source,
                "score": 0.0,
                "bm25_rank": None,
                "knn_rank": None,
                "bm25_score": None,
                "knn_score": None,
                "rerank_score": None,
                "explanation": "Khớp từ khóa",
            }

        if len(strict_hits) >= size:
            return list(strict_hits.values())
        related = {
            doc_id: hit
            for doc_id, hit in relevant_by_id.items()
            if (hit.get("product") or {}).get("category") in main_categories
        }
        return list({**related, **strict_hits}.values())

    def _prune_recent_clicks(self, now: float, cooldown: float) -> None:
        if len(self._recent_clicks) < _CLICK_CACHE_PRUNE_THRESHOLD:
            return
        expired = [key for key, ts in self._recent_clicks.items() if (now - ts) >= cooldown]
        for key in expired:
            self._recent_clicks.pop(key, None)

    def log_click(self, product_id: str, client_id: str | None = None) -> str:
        """Record a click event with in-memory TTL spam deduplication.

        Returns ``"logged"``, ``"deduplicated"``, or ``"error"``.
        """
        pid = str(product_id)
        cid_clean = (client_id or "").strip() or None
        dedup_key = (pid, cid_clean or "anonymous")
        cooldown = max(0, int(self.settings.click_spam_cooldown_seconds))

        now = time.monotonic()
        with self._click_lock:
            if cooldown > 0:
                self._prune_recent_clicks(now, cooldown)
                last_seen = self._recent_clicks.get(dedup_key)
                if last_seen is not None and (now - last_seen) < cooldown:
                    logger.debug("Deduplicated click for product=%s client=%s", pid, dedup_key[1])
                    return "deduplicated"

        if self.client is None:
            logger.error("Cannot log click: Elasticsearch client is not initialized.")
            return "error"

        log_document: dict[str, Any] = {
            "product_id": pid,
            "client_id": cid_clean,
            "timestamp": datetime.now(UTC).isoformat(),
        }
        try:
            self.client.index(index=self.log_index, document=log_document, refresh=False)
            if cooldown > 0:
                with self._click_lock:
                    self._recent_clicks[dedup_key] = now
            return "logged"
        except Exception as exc:
            logger.error("Failed to log click for product '%s': %s", pid, exc)
            return "error"

    def get_product_ratings(self, product_ids: list[str]) -> dict[str, int]:
        """Aggregate click counts per product ID from the click-log index."""
        if not product_ids:
            return {}
        unique_ids = list(dict.fromkeys(str(pid) for pid in product_ids))
        if self.client is None:
            return {pid: 0 for pid in unique_ids}

        try:
            query_body = {
                "size": 0,
                "query": {"terms": {"product_id": unique_ids}},
                "aggs": {
                    "clicks_per_product": {
                        "terms": {"field": "product_id", "size": len(unique_ids)}
                    }
                },
            }
            res = self.client.search(index=self.log_index, body=query_body)
            ratings_map: dict[str, int] = {pid: 0 for pid in unique_ids}
            buckets = (
                res.get("aggregations", {}).get("clicks_per_product", {}).get("buckets", [])
            )
            for bucket in buckets:
                ratings_map[str(bucket["key"])] = int(bucket["doc_count"])
            return ratings_map
        except Exception as exc:
            logger.warning("Failed to fetch product ratings: %s", exc)
            return {pid: 0 for pid in unique_ids}

    def _merge_ratings_to_flat_hits(self, hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not hits:
            return hits
        ratings_map = self.get_product_ratings([str(hit["_id"]) for hit in hits])
        for hit in hits:
            hit["rating_count"] = ratings_map.get(str(hit["_id"]), 0)
        return hits

    def _merge_ratings_to_nested_hits(self, hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not hits:
            return hits
        ratings_map = self.get_product_ratings([str(hit["_id"]) for hit in hits])
        for hit in hits:
            product = hit.setdefault("product", {})
            product["rating_count"] = ratings_map.get(str(hit["_id"]), 0)
        return hits

    def _encode_query(self, clean_query: str) -> list[float]:
        if not self.has_embedding_model:
            raise RuntimeError("Embedding model is not loaded.")
        prepared = prepare_text_for_model(
            clean_query,
            self.settings.model_name,
            use_segmentation=self.settings.use_vi_word_segmentation,
            is_query=True,
        )
        raw_vector = self.embedding_model.encode(prepared)
        if hasattr(raw_vector, "tolist"):
            return [float(x) for x in raw_vector.tolist()]
        return [float(x) for x in raw_vector]

    @staticmethod
    def _build_bm25_query(clean_query: str) -> dict[str, Any]:
        """Build field-boosted BM25 query across name, category, brand, and description.

        Uses exact/folded ``cross_fields`` (boost 2.0) so multi-field Vietnamese queries
        like ``máy lạnh casper`` or ``sạc dự phòng Anker`` match category + brand/name
        together, paired with a conservative ``AUTO:5,8`` fuzzy fallback (boost 0.5) so
        typos in longer words (``latop``, ``logitec``) match without causing false fuzzy
        collisions on 3-4 character Vietnamese syllables (e.g. ``tab`` vs ``tai``).
        """
        search_fields = ["name^3", "category.text^2.5", "brand.text^2", "description"]
        return {
            "bool": {
                "should": [
                    {
                        "multi_match": {
                            "query": clean_query,
                            "fields": search_fields,
                            "type": "cross_fields",
                            "operator": "or",
                            "boost": 2.0,
                        }
                    },
                    {
                        "multi_match": {
                            "query": clean_query,
                            "fields": search_fields,
                            "type": "best_fields",
                            "fuzziness": "AUTO:5,8",
                            "prefix_length": 1,
                            "operator": "or",
                            "boost": 0.5,
                        }
                    },
                ],
                "minimum_should_match": 1,
            }
        }

    def _bm25_candidates(
        self,
        index_name: str,
        clean_query: str,
        filters: list[dict[str, Any]],
        size: int,
    ) -> list[dict[str, Any]]:
        base_query = self._build_bm25_query(clean_query)
        es_query: dict[str, Any] = (
            {"bool": {"must": [base_query], "filter": filters}} if filters else base_query
        )
        res = self.client.search(
            index=index_name,
            query=es_query,
            size=size,
            _source=_SOURCE_EXCLUDE_EMBEDDING,
        )
        hits: list[dict[str, Any]] = []
        for hit in res.get("hits", {}).get("hits", []):
            source = dict(hit.get("_source") or {})
            source.pop(_EMBEDDING_FIELD, None)
            hits.append(
                {
                    "_id": str(hit["_id"]),
                    "product": source,
                    "score": float(hit.get("_score") or 0.0),
                }
            )
        return hits

    def _knn_candidates(
        self,
        index_name: str,
        query_vector: list[float],
        filters: list[dict[str, Any]],
        k: int,
        num_candidates: int,
        include_embedding: bool = False,
    ) -> list[dict[str, Any]]:
        knn_query: dict[str, Any] = {
            "field": _EMBEDDING_FIELD,
            "query_vector": query_vector,
            "k": k,
            "num_candidates": num_candidates,
        }
        if filters:
            knn_query["filter"] = {"bool": {"filter": filters}}

        source_cfg: Any = True if include_embedding else _SOURCE_EXCLUDE_EMBEDDING
        res = self.client.search(
            index=index_name,
            knn=knn_query,
            size=k,
            _source=source_cfg,
        )
        hits: list[dict[str, Any]] = []
        for hit in res.get("hits", {}).get("hits", []):
            source = dict(hit.get("_source") or {})
            if not include_embedding:
                source.pop(_EMBEDDING_FIELD, None)
            hits.append(
                {
                    "_id": str(hit["_id"]),
                    "product": source,
                    "score": float(hit.get("_score") or 0.0),
                }
            )
        return hits

    def keyword_search(
        self,
        index_name: str,
        query_text: str | None,
        category_filter: str | None = None,
        size: int = 20,
        apply_price_filter: bool = True,
        manual_price_min: int | None = None,
        manual_price_max: int | None = None,
        brand_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """Run BM25 keyword search with native ES category, brand, and price pre-filtering."""
        raw_query = (query_text or "").strip()
        if not raw_query:
            return []

        parsed = parse_query(raw_query)
        if apply_price_filter:
            price_min, price_max = merge_price_bounds(parsed, manual_price_min, manual_price_max)
        else:
            price_min, price_max = manual_price_min, manual_price_max

        filters = self._build_es_filters(
            category_filter,
            price_min,
            price_max,
            brand_filter=brand_filter,
        )
        if self._is_empty_or_wildcard(parsed.clean_query):
            base_query: dict[str, Any] = {"match_all": {}}
        else:
            base_query = self._build_bm25_query(parsed.clean_query)

        es_query: dict[str, Any] = (
            {"bool": {"must": [base_query], "filter": filters}} if filters else base_query
        )
        try:
            res = self.client.search(
                index=index_name,
                query=es_query,
                size=size,
                _source=_SOURCE_EXCLUDE_EMBEDDING,
            )
            hits: list[dict[str, Any]] = []
            for hit in res.get("hits", {}).get("hits", []):
                source = dict(hit.get("_source") or {})
                source.pop(_EMBEDDING_FIELD, None)
                hits.append({"_id": str(hit["_id"]), **source})
            return self._merge_ratings_to_flat_hits(hits)
        except Exception as exc:
            logger.error("Keyword search failed for query '%s': %s", raw_query, exc)
            return []

    def semantic_search_suggestions(
        self,
        index_name: str,
        query_text: str | None,
        category_filter: str | None = None,
        k: int = 5,
        apply_price_filter: bool = True,
        manual_price_min: int | None = None,
        manual_price_max: int | None = None,
        brand_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """Run ES 8.x native pre-filtered kNN search for semantic suggestions."""
        parsed = parse_query(query_text or "")
        if self._is_empty_or_wildcard(parsed.clean_query):
            return []

        if apply_price_filter:
            price_min, price_max = merge_price_bounds(parsed, manual_price_min, manual_price_max)
        else:
            price_min, price_max = manual_price_min, manual_price_max

        query_vector = self._encode_query(parsed.clean_query)
        filters = self._build_es_filters(
            category_filter,
            price_min,
            price_max,
            brand_filter=brand_filter,
        )
        try:
            hits = self._knn_candidates(
                index_name=index_name,
                query_vector=query_vector,
                filters=filters,
                k=k,
                num_candidates=max(100, k * 10),
                include_embedding=False,
            )
            return self._merge_ratings_to_nested_hits(hits)
        except Exception as exc:
            logger.error("Semantic search failed for query '%s': %s", query_text, exc)
            return []

    def _fuse(
        self,
        bm25_hits: list[dict[str, Any]],
        knn_hits: list[dict[str, Any]],
        fusion: str,
        alpha: float | None,
        top_k: int,
    ) -> list[dict[str, Any]]:
        """Fuse BM25 and kNN hits; ``alpha`` is the kNN weight and overrides the settings."""
        bm25_weight = self.settings.hybrid_bm25_weight
        knn_weight = self.settings.hybrid_knn_weight
        if fusion == "linear":
            if alpha is None:
                total = bm25_weight + knn_weight
                alpha = knn_weight / total if total > 0 else 0.55
            return weighted_linear_fusion(
                bm25_hits=bm25_hits, knn_hits=knn_hits, alpha=float(alpha), top_k=top_k
            )
        if alpha is not None:
            knn_weight = max(0.0, min(1.0, float(alpha)))
            bm25_weight = 1.0 - knn_weight
        return reciprocal_rank_fusion(
            bm25_hits=bm25_hits,
            knn_hits=knn_hits,
            rrf_k=self.settings.hybrid_rrf_k,
            bm25_weight=bm25_weight,
            knn_weight=knn_weight,
            top_k=top_k,
        )

    def hybrid_search(
        self,
        index_name: str,
        query_text: str | None,
        category_filter: str | None = None,
        size: int = 20,
        manual_price_min: int | None = None,
        manual_price_max: int | None = None,
        fusion: str = "rrf",
        alpha: float | None = None,
        rerank: bool = False,
        brand_filter: str | None = None,
        sort_by: str = "relevance",
        ram_gb: int | None = None,
        storage_gb: int | None = None,
        has_inverter: bool | None = None,
        min_screen_inch: float | None = None,
        max_screen_inch: float | None = None,
    ) -> dict[str, Any]:
        """Execute hybrid BM25 + kNN retrieval with RRF/linear fusion, sorting, and optional rerank."""
        t0 = time.perf_counter()
        raw_query = (query_text or "").strip()
        parsed = parse_query(raw_query)
        price_min, price_max = merge_price_bounds(parsed, manual_price_min, manual_price_max)
        filters = self._build_es_filters(
            category_filter,
            price_min,
            price_max,
            brand_filter=brand_filter,
            ram_gb=ram_gb,
            storage_gb=storage_gb,
            has_inverter=has_inverter,
            min_screen_inch=min_screen_inch,
            max_screen_inch=max_screen_inch,
        )

        parsed_filters = {
            "clean_query": parsed.clean_query,
            "price_min": price_min,
            "price_max": price_max,
            "detected_price_text": parsed.detected_price_text,
        }

        if self._is_empty_or_wildcard(parsed.clean_query):
            es_query: dict[str, Any] = (
                {"bool": {"must": [{"match_all": {}}], "filter": filters}}
                if filters
                else {"match_all": {}}
            )
            sort_spec = self._price_sort_spec(sort_by)
            if sort_by == "relevance" and (price_min is not None or price_max is not None):
                sort_spec = self._price_sort_spec("price_asc")
            elif sort_by == "popular" and (click_clauses := self._click_boost_clauses()):
                es_query = {
                    "bool": {
                        "must": [{"match_all": {}}],
                        "filter": filters,
                        "should": click_clauses,
                    }
                }

            search_kwargs: dict[str, Any] = {
                "index": index_name,
                "query": es_query,
                "size": size,
                "_source": _SOURCE_EXCLUDE_EMBEDDING,
            }
            if sort_spec:
                search_kwargs["sort"] = sort_spec

            res = self.client.search(**search_kwargs)
            results: list[dict[str, Any]] = []
            for hit in res.get("hits", {}).get("hits", []):
                source = dict(hit.get("_source") or {})
                source.pop(_EMBEDDING_FIELD, None)
                results.append(
                    {
                        "_id": str(hit["_id"]),
                        "product": source,
                        "score": 1.0,
                        "bm25_rank": None,
                        "knn_rank": None,
                        "bm25_score": None,
                        "knn_score": None,
                        "rerank_score": None,
                        "explanation": "Lọc theo tiêu chí",
                    }
                )
            results = self._merge_ratings_to_nested_hits(results)
            results = self._sort_hybrid_results(results, sort_by)
            total_obj = res.get("hits", {}).get("total", {})
            total_hits = int(total_obj.get("value", len(results))) if isinstance(total_obj, dict) else int(total_obj or len(results))
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "query": raw_query,
                "parsed_filters": parsed_filters,
                "fusion_method": "filter_only",
                "reranked": False,
                "latency_ms": latency_ms,
                "total": total_hits,
                "brand": brand_filter,
                "sort_by": sort_by,
                "results": results,
            }

        should_rerank = bool(rerank and self.has_reranker)
        candidate_k = max(size * 3, 40)
        num_candidates = max(100, size * 5)

        fusion_method = "linear" if fusion == "linear" else "rrf"

        query_vector: list[float] | None = None
        if self.has_embedding_model:
            try:
                query_vector = self._encode_query(parsed.clean_query)
            except Exception as exc:
                logger.warning("Query encoding failed; continuing with BM25 only: %s", exc)

        def retrieve_bm25(active_filters: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return self._bm25_candidates(
                index_name=index_name,
                clean_query=parsed.clean_query,
                filters=active_filters,
                size=candidate_k,
            )

        def retrieve_knn(active_filters: list[dict[str, Any]]) -> list[dict[str, Any]]:
            if query_vector is None:
                return []
            try:
                return self._knn_candidates(
                    index_name=index_name,
                    query_vector=query_vector,
                    filters=active_filters,
                    k=candidate_k,
                    num_candidates=num_candidates,
                    include_embedding=False,
                )
            except Exception as exc:
                logger.warning("kNN retrieval failed; continuing with BM25 results only: %s", exc)
                return []

        # kNN always returns its nearest neighbours, however unrelated, and its scores do not
        # separate nonsense from real queries. So text must match something in the catalog, and
        # filters may narrow the categories the query is about but never swap in other ones.
        unfiltered_bm25 = retrieve_bm25([])
        if not unfiltered_bm25:
            fused: list[dict[str, Any]] = []
        else:
            if filters and not (category_filter or "").strip():
                intent_hits = self._fuse(
                    unfiltered_bm25, retrieve_knn([]), fusion, alpha, _INTENT_SAMPLE_SIZE
                )
                categories = sorted(c for c in self._main_categories(intent_hits) if c)
                if categories:
                    filters.append({"terms": {"category": categories}})
            fused = self._fuse(
                retrieve_bm25(filters) if filters else unfiltered_bm25,
                retrieve_knn(filters),
                fusion,
                alpha,
                candidate_k if should_rerank else size,
            )

        reranked = False
        if should_rerank and fused:
            fused = self.reranker.rerank(parsed.clean_query, fused, top_k=size)
            reranked = any(hit.get("rerank_score") is not None for hit in fused)
        else:
            fused = fused[:size]

        if fused and sort_by != "relevance":
            fused = self._sorted_text_candidates(
                index_name=index_name,
                clean_query=parsed.clean_query,
                filters=filters,
                relevant_hits=fused,
                sort_by=sort_by,
                size=size,
            )

        results = self._merge_ratings_to_nested_hits(fused)
        results = self._sort_hybrid_results(results, sort_by)[:size]
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "query": raw_query,
            "parsed_filters": parsed_filters,
            "fusion_method": fusion_method,
            "reranked": reranked,
            "latency_ms": latency_ms,
            "total": len(results),
            "brand": brand_filter,
            "sort_by": sort_by,
            "results": results,
        }

    def knn_search(
        self,
        index_name: str,
        query_vector: list[float],
        k: int = 5,
        exclude_id: str | None = None,
        reference_product: dict[str, Any] | None = None,
        diversify: bool = True,
    ) -> list[dict[str, Any]]:
        """Retrieve similar products using ES 8.x native kNN exclusion and optional MMR."""
        if k <= 0:
            return []

        fetch_k = max(k * 3, k + 1) if diversify else k + (1 if exclude_id is not None else 0)
        num_candidates = max(50, fetch_k * 5)

        knn_query: dict[str, Any] = {
            "field": _EMBEDDING_FIELD,
            "query_vector": query_vector,
            "k": fetch_k,
            "num_candidates": num_candidates,
        }
        if exclude_id is not None:
            knn_query["filter"] = {
                "bool": {
                    "must_not": [{"ids": {"values": [str(exclude_id)]}}]
                }
            }

        source_cfg: Any = True if diversify else _SOURCE_EXCLUDE_EMBEDDING
        try:
            res = self.client.search(
                index=index_name,
                knn=knn_query,
                size=fetch_k,
                _source=source_cfg,
            )
            exclude_str = str(exclude_id) if exclude_id is not None else None
            candidates: list[dict[str, Any]] = []
            for hit in res.get("hits", {}).get("hits", []):
                doc_id = str(hit["_id"])
                if exclude_str is not None and doc_id == exclude_str:
                    continue
                source = dict(hit.get("_source") or {})
                vector = source.pop(_EMBEDDING_FIELD, None)
                candidates.append(
                    {
                        "_id": doc_id,
                        "product": source,
                        "score": float(hit.get("_score") or 0.0),
                        "_vector": vector,
                    }
                )

            ref_category = reference_product.get("category") if reference_product else None
            ref_price = reference_product.get("price") if reference_product else None

            if diversify:
                selected = mmr_diversify(
                    candidates=candidates,
                    query_vector=query_vector,
                    k=k,
                    lambda_mult=0.75,
                    reference_price=ref_price,
                    price_weight=0.15,
                )
            else:
                selected = [
                    {key: val for key, val in cand.items() if key != "_vector"}
                    for cand in candidates[:k]
                ]

            for item in selected:
                product = item.get("product") or {}
                item["explanation"] = build_recommendation_explanation(
                    similarity_score=float(item.get("score") or 0.0),
                    same_category=bool(ref_category and product.get("category") == ref_category),
                    reference_price=ref_price,
                    candidate_price=product.get("price"),
                )

            return self._merge_ratings_to_nested_hits(selected)
        except Exception as exc:
            logger.error("kNN recommendation search failed: %s", exc)
            return []

    def search_products(
        self,
        index_name: str,
        category_filter: str | None = None,
        page: int = 1,
        size: int = 20,
        brand_filter: str | None = None,
        ram_gb: int | None = None,
        storage_gb: int | None = None,
        has_inverter: bool | None = None,
        min_screen_inch: float | None = None,
        max_screen_inch: float | None = None,
    ) -> dict[str, Any]:
        """Return a paginated list of products with click-count ratings merged."""
        try:
            start_from = (page - 1) * size
            filters = self._build_es_filters(
                category_filter,
                None,
                None,
                brand_filter=brand_filter,
                ram_gb=ram_gb,
                storage_gb=storage_gb,
                has_inverter=has_inverter,
                min_screen_inch=min_screen_inch,
                max_screen_inch=max_screen_inch,
            )
            query: dict[str, Any] = (
                {"bool": {"filter": filters}} if filters else {"match_all": {}}
            )
            res = self.client.search(
                index=index_name,
                query=query,
                from_=start_from,
                size=size,
                _source=_SOURCE_EXCLUDE_EMBEDDING,
            )
            hits: list[dict[str, Any]] = []
            for hit in res.get("hits", {}).get("hits", []):
                source = dict(hit.get("_source") or {})
                source.pop(_EMBEDDING_FIELD, None)
                hits.append({"_id": str(hit["_id"]), **source})

            total_obj = res.get("hits", {}).get("total", {})
            total_hits = int(total_obj.get("value", len(hits))) if isinstance(total_obj, dict) else int(total_obj or len(hits))
            return {"data": self._merge_ratings_to_flat_hits(hits), "total": total_hits}
        except Exception as exc:
            logger.error("search_products failed: %s", exc)
            return {"data": [], "total": 0}

    def get_document(
        self,
        index_name: str,
        doc_id: str,
        include_embedding: bool = False,
    ) -> dict[str, Any] | None:
        """Fetch a single product document by ID, optionally including its embedding."""
        try:
            if include_embedding:
                res = self.client.get(index=index_name, id=doc_id, _source=True)
            else:
                res = self.client.get(
                    index=index_name,
                    id=doc_id,
                    _source_excludes=[_EMBEDDING_FIELD],
                )
            source = dict(res.get("_source") or {})
            if not include_embedding:
                source.pop(_EMBEDDING_FIELD, None)
            return {"_id": str(res["_id"]), **source}
        except Exception as exc:
            logger.debug("get_document(%s, %s) returned None: %s", index_name, doc_id, exc)
            return None

    def get_categories(self, index_name: str | None = None) -> list[str]:
        """Return a sorted list of unique product categories from Elasticsearch."""
        target_index = index_name or self.product_index
        try:
            body = {
                "size": 0,
                "aggs": {"unique_categories": {"terms": {"field": "category", "size": 100}}},
            }
            res = self.client.search(
                index=target_index,
                body=body,
                request_timeout=self.settings.es_request_timeout,
            )
            buckets = (
                res.get("aggregations", {}).get("unique_categories", {}).get("buckets", [])
            )
            return sorted(str(bucket["key"]) for bucket in buckets)
        except Exception as exc:
            logger.error("Failed to fetch categories: %s", exc)
            return []

    def get_brands(
        self,
        index_name: str | None = None,
        category_filter: str | None = None,
    ) -> list[str]:
        """Return a sorted list of unique non-empty product brands from Elasticsearch."""
        target_index = index_name or self.product_index
        try:
            body: dict[str, Any] = {
                "size": 0,
                "aggs": {"unique_brands": {"terms": {"field": "brand", "size": 200}}},
            }
            if category_filter and category_filter.strip():
                body["query"] = {"term": {"category": category_filter.strip()}}
            res = self.client.search(
                index=target_index,
                body=body,
                request_timeout=self.settings.es_request_timeout,
            )
            buckets = (
                res.get("aggregations", {}).get("unique_brands", {}).get("buckets", [])
            )
            unique_brands = {
                str(bucket["key"]).strip()
                for bucket in buckets
                if str(bucket.get("key") or "").strip()
            }
            return sorted(unique_brands, key=lambda b: (b == "Khác", b.casefold()))
        except Exception as exc:
            logger.error("Failed to fetch brands: %s", exc)
            return []

    def get_facets(
        self,
        index_name: str | None = None,
        category_filter: str | None = None,
        brand_filter: str | None = None,
    ) -> dict[str, Any]:
        """Return available structured facet values (ram_gb, storage_gb, has_inverter)."""
        target_index = index_name or self.product_index
        try:
            filters = self._build_es_filters(
                category_filter,
                None,
                None,
                brand_filter=brand_filter,
            )
            body: dict[str, Any] = {
                "size": 0,
                "aggs": {
                    "ram_gb": {"terms": {"field": "ram_gb", "size": 30}},
                    "storage_gb": {"terms": {"field": "storage_gb", "size": 30}},
                    "has_inverter": {"terms": {"field": "has_inverter", "size": 5}},
                },
            }
            if filters:
                body["query"] = {"bool": {"filter": filters}}
            res = self.client.search(
                index=target_index,
                body=body,
                request_timeout=self.settings.es_request_timeout,
            )
            aggs = res.get("aggregations", {})
            ram_vals = sorted(
                int(b["key"]) for b in aggs.get("ram_gb", {}).get("buckets", []) if b.get("key") is not None
            )
            storage_vals = sorted(
                int(b["key"]) for b in aggs.get("storage_gb", {}).get("buckets", []) if b.get("key") is not None
            )
            inv_buckets = aggs.get("has_inverter", {}).get("buckets", [])
            has_inv = any(
                b.get("key") in (True, 1, "true") or b.get("key_as_string") == "true"
                for b in inv_buckets
            )
            return {
                "ram_gb": ram_vals,
                "storage_gb": storage_vals,
                "has_inverter_available": has_inv,
            }
        except Exception as exc:
            logger.error("Failed to fetch facets: %s", exc)
            return {"ram_gb": [], "storage_gb": [], "has_inverter_available": False}

    def autocomplete_suggest(
        self,
        index_name: str,
        prefix: str,
        category_filter: str | None = None,
        size: int = 8,
    ) -> list[dict[str, Any]]:
        """Return deduplicated prefix autocomplete suggestions for product names and brands."""
        clean_prefix = (prefix or "").strip()
        if not clean_prefix:
            return []

        base_query: dict[str, Any] = {
            "multi_match": {
                "query": clean_prefix,
                "fields": ["name.autocomplete^3", "name^2", "brand"],
                "type": "bool_prefix",
            }
        }
        filters = self._build_es_filters(category_filter, None, None)
        es_query: dict[str, Any] = (
            {"bool": {"must": [base_query], "filter": filters}} if filters else base_query
        )
        try:
            res = self.client.search(
                index=index_name,
                query=es_query,
                size=size,
                _source=["name", "category", "brand", "price"],
            )
            suggestions: list[dict[str, Any]] = []
            seen_names: set[str] = set()
            for hit in res.get("hits", {}).get("hits", []):
                source = dict(hit.get("_source") or {})
                name = str(source.get("name") or "").strip()
                if not name:
                    continue
                name_key = name.lower()
                if name_key in seen_names:
                    continue
                seen_names.add(name_key)
                raw_price = source.get("price")
                if (
                    isinstance(raw_price, (int, float))
                    and not isinstance(raw_price, bool)
                    and math.isfinite(raw_price)
                ):
                    price: float | None = float(raw_price)
                else:
                    price = None
                suggestions.append(
                    {
                        "_id": str(hit["_id"]),
                        "name": name,
                        "category": str(source.get("category") or ""),
                        "brand": str(source.get("brand") or ""),
                        "price": price,
                    }
                )
            return suggestions
        except Exception as exc:
            logger.error("Autocomplete suggest failed for prefix '%s': %s", clean_prefix, exc)
            return []
