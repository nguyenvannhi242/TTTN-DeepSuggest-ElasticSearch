"""Unit tests for ESClient queries and FastAPI endpoint contracts."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.es_client import ESClient
from tests.conftest import FakeCrossEncoder, FakeElasticsearchClient, FakeEmbeddingModel


def _make_search_response(hits: list[dict[str, Any]], total: int | None = None) -> dict[str, Any]:
    return {
        "hits": {
            "total": {"value": len(hits) if total is None else total},
            "hits": hits,
        },
        "aggregations": {},
    }


def test_build_es_filters_combinations() -> None:
    assert ESClient._build_es_filters(None, None, None) == []
    assert ESClient._build_es_filters("  Laptop ", None, None) == [
        {"term": {"category": "Laptop"}}
    ]
    assert ESClient._build_es_filters(None, 5_000_000, None) == [
        {"range": {"price": {"gte": 5_000_000}}}
    ]
    assert ESClient._build_es_filters(None, None, 15_000_000) == [
        {"range": {"price": {"lte": 15_000_000}}}
    ]
    assert ESClient._build_es_filters("Điện thoại", 5_000_000, 15_000_000) == [
        {"term": {"category": "Điện thoại"}},
        {"range": {"price": {"gte": 5_000_000, "lte": 15_000_000}}},
    ]


def test_log_click_cooldown_isolation_and_refresh_false(
    es_client: ESClient,
    fake_es: FakeElasticsearchClient,
) -> None:
    assert es_client.log_click("p1", client_id="user-a") == "logged"
    assert es_client.log_click("p1", client_id="user-a") == "deduplicated"
    assert es_client.log_click("p1", client_id="user-b") == "logged"

    assert len(fake_es.index_calls) == 2
    assert all(call["refresh"] is False for call in fake_es.index_calls)
    assert fake_es.index_calls[0]["document"]["client_id"] == "user-a"
    assert fake_es.index_calls[1]["document"]["client_id"] == "user-b"


def test_keyword_search_strips_embedding_and_applies_price_filter(
    es_client: ESClient,
    fake_es: FakeElasticsearchClient,
) -> None:
    def handler(**kwargs: Any) -> dict[str, Any]:
        if kwargs.get("index") == es_client.log_index:
            return {
                "aggregations": {
                    "clicks_per_product": {"buckets": [{"key": "p1", "doc_count": 3}]}
                }
            }
        return _make_search_response(
            [
                {
                    "_id": "p1",
                    "_score": 5.0,
                    "_source": {
                        "name": "Laptop A",
                        "price": 12_000_000,
                        "product_embedding": [0.1, 0.2],
                    },
                }
            ]
        )

    fake_es.search_handler = handler
    hits = es_client.keyword_search(
        index_name=es_client.product_index,
        query_text="laptop dưới 15 triệu",
        category_filter="Laptop",
        size=10,
    )
    assert len(hits) == 1
    assert hits[0]["_id"] == "p1"
    assert hits[0]["rating_count"] == 3
    assert "product_embedding" not in hits[0]

    prod_call = fake_es.search_calls[0]
    assert prod_call["_source"] == {"excludes": ["product_embedding"]}
    assert prod_call["query"]["bool"]["filter"] == [
        {"term": {"category": "Laptop"}},
        {"range": {"price": {"gte": 0, "lte": 15_000_000}}},
    ]


def test_semantic_search_suggestions_uses_native_knn_filter(
    es_client: ESClient,
    fake_es: FakeElasticsearchClient,
) -> None:
    fake_es.search_handler = lambda **kwargs: (
        _make_search_response(
            [
                {
                    "_id": "p2",
                    "_score": 0.91,
                    "_source": {"name": "Tai nghe Sony", "price": 1_500_000},
                }
            ]
        )
        if kwargs.get("index") == es_client.product_index
        else {"aggregations": {}}
    )
    results = es_client.semantic_search_suggestions(
        index_name=es_client.product_index,
        query_text="tai nghe dưới 2 triệu",
        category_filter="Tai nghe",
        k=3,
    )
    assert len(results) == 1
    assert results[0]["_id"] == "p2"
    knn_arg = fake_es.search_calls[0]["knn"]
    assert knn_arg["filter"]["bool"]["filter"] == [
        {"term": {"category": "Tai nghe"}},
        {"range": {"price": {"gte": 0, "lte": 2_000_000}}},
    ]


@pytest.mark.parametrize("fusion_mode", ["rrf", "linear"])
def test_hybrid_search_rrf_and_linear(
    es_client: ESClient,
    fake_es: FakeElasticsearchClient,
    fusion_mode: str,
) -> None:
    def handler(**kwargs: Any) -> dict[str, Any]:
        if kwargs.get("index") == es_client.log_index:
            return {"aggregations": {}}
        if "knn" in kwargs:
            return _make_search_response(
                [
                    {"_id": "p2", "_score": 0.95, "_source": {"name": "Laptop B", "price": 14_000_000}},
                    {"_id": "p1", "_score": 0.70, "_source": {"name": "Laptop A", "price": 13_000_000}},
                ]
            )
        return _make_search_response(
            [
                {"_id": "p1", "_score": 10.0, "_source": {"name": "Laptop A", "price": 13_000_000}},
                {"_id": "p2", "_score": 6.0, "_source": {"name": "Laptop B", "price": 14_000_000}},
            ]
        )

    fake_es.search_handler = handler
    resp = es_client.hybrid_search(
        index_name=es_client.product_index,
        query_text="laptop dưới 20 triệu",
        size=5,
        fusion=fusion_mode,
    )
    assert resp["fusion_method"] == fusion_mode
    assert resp["reranked"] is False
    assert resp["parsed_filters"]["clean_query"] == "laptop"
    assert resp["parsed_filters"]["price_max"] == 20_000_000
    assert resp["total"] == 2
    assert {r["_id"] for r in resp["results"]} == {"p1", "p2"}


def test_hybrid_search_filter_only_on_price_only_query(
    es_client: ESClient,
    fake_es: FakeElasticsearchClient,
) -> None:
    fake_es.search_handler = lambda **kwargs: (
        _make_search_response(
            [{"_id": "p3", "_score": 1.0, "_source": {"name": "Chuột", "price": 450_000}}],
            total=1,
        )
        if kwargs.get("index") == es_client.product_index
        else {"aggregations": {}}
    )
    resp = es_client.hybrid_search(
        index_name=es_client.product_index,
        query_text="dưới 500k",
        size=10,
    )
    assert resp["fusion_method"] == "filter_only"
    assert resp["total"] == 1
    assert resp["results"][0]["explanation"] == "Lọc theo tiêu chí"
    assert fake_es.search_calls[0]["sort"] == [{"price": {"order": "asc", "missing": "_last"}}]


def test_hybrid_search_rerank_and_knn_failure_fallback(
    es_settings: Settings,
    fake_es: FakeElasticsearchClient,
    fake_embedding_model: FakeEmbeddingModel,
) -> None:
    from backend.app.reranker import CrossEncoderReranker

    reranker = CrossEncoderReranker(model_name="mock", enabled=True)
    reranker.model = FakeCrossEncoder(scores=[0.2, 0.99])
    reranker.is_ready = True

    es = ESClient(
        settings=es_settings,
        client=fake_es,
        embedding_model=fake_embedding_model,
        reranker=reranker,
    )

    def handler(**kwargs: Any) -> dict[str, Any]:
        if kwargs.get("index") == es.log_index:
            return {"aggregations": {}}
        if "knn" in kwargs:
            raise RuntimeError("kNN cluster timeout")
        return _make_search_response(
            [
                {"_id": "p1", "_score": 10.0, "_source": {"name": "Laptop 1"}},
                {"_id": "p2", "_score": 5.0, "_source": {"name": "Laptop 2"}},
            ]
        )

    fake_es.search_handler = handler
    resp = es.hybrid_search(
        index_name=es.product_index,
        query_text="laptop",
        size=2,
        fusion="rrf",
        rerank=True,
    )
    assert resp["reranked"] is True
    assert [r["_id"] for r in resp["results"]] == ["p2", "p1"]
    assert resp["results"][0]["explanation"].startswith("Rerank AI · ")


def test_knn_search_places_must_not_inside_knn_filter_and_strips_embedding(
    es_client: ESClient,
    fake_es: FakeElasticsearchClient,
) -> None:
    fake_es.search_handler = lambda **kwargs: (
        _make_search_response(
            [
                {
                    "_id": "cand-1",
                    "_score": 0.88,
                    "_source": {
                        "name": "Candidate 1",
                        "category": "Laptop",
                        "price": 15_000_000,
                        "product_embedding": [1.0, 0.0, 0.0, 0.0],
                    },
                }
            ]
        )
        if kwargs.get("index") == es_client.product_index
        else {"aggregations": {}}
    )
    results = es_client.knn_search(
        index_name=es_client.product_index,
        query_vector=[1.0, 0.0, 0.0, 0.0],
        k=3,
        exclude_id="ref-123",
        reference_product={"category": "Laptop", "price": 16_000_000},
        diversify=True,
    )
    assert len(results) == 1
    assert "product_embedding" not in results[0]["product"]
    assert "_vector" not in results[0]

    search_call = fake_es.search_calls[0]
    assert "query" not in search_call
    assert search_call["knn"]["filter"] == {
        "bool": {"must_not": [{"ids": {"values": ["ref-123"]}}]}
    }


def test_get_document_excludes_embedding_when_requested(
    es_client: ESClient,
    fake_es: FakeElasticsearchClient,
) -> None:
    fake_es.documents["doc-1"] = {
        "name": "iPhone 16",
        "price": 22_000_000,
        "product_embedding": [0.1, 0.2, 0.3, 0.4],
    }

    without_emb = es_client.get_document(es_client.product_index, "doc-1", include_embedding=False)
    assert without_emb is not None
    assert "product_embedding" not in without_emb
    assert fake_es.get_calls[0]["_source_excludes"] == ["product_embedding"]

    with_emb = es_client.get_document(es_client.product_index, "doc-1", include_embedding=True)
    assert with_emb is not None
    assert with_emb["product_embedding"] == [0.1, 0.2, 0.3, 0.4]


# ---------------------------------------------------------------------------
# FastAPI TestClient endpoint tests
# ---------------------------------------------------------------------------


def test_api_root_and_health_states(
    test_client: TestClient,
    es_client: ESClient,
    fake_es: FakeElasticsearchClient,
) -> None:
    root = test_client.get("/")
    assert root.status_code == 200
    assert root.json()["docs"] == "/docs"

    # 200 ok
    ok_resp = test_client.get("/health")
    assert ok_resp.status_code == 200
    assert ok_resp.json()["status"] == "ok"

    # 200 degraded (ES ok, embedding missing)
    es_client.embedding_model = None
    deg_resp = test_client.get("/health")
    assert deg_resp.status_code == 200
    assert deg_resp.json()["status"] == "degraded"
    assert deg_resp.json()["embedding_model"] is False

    # 503 error (ES unreachable)
    fake_es.ping_result = False
    err_resp = test_client.get("/health")
    assert err_resp.status_code == 503
    assert err_resp.json()["status"] == "error"
    assert err_resp.json()["elasticsearch"] is False


def test_api_log_click(test_client: TestClient) -> None:
    first = test_client.post("/log-click", json={"product_id": "p-1", "client_id": "c-1"})
    assert first.status_code == 200
    assert first.json() == {"status": "logged"}

    second = test_client.post("/log-click", json={"product_id": "p-1", "client_id": "c-1"})
    assert second.status_code == 200
    assert second.json() == {"status": "deduplicated"}


def test_api_search_hybrid_preserves_id_alias_and_metadata(
    test_client: TestClient,
    es_client: ESClient,
    fake_es: FakeElasticsearchClient,
) -> None:
    fake_es.search_handler = lambda **kwargs: (
        _make_search_response(
            [{"_id": "hyb-1", "_score": 0.9, "_source": {"name": "Laptop Pro", "price": 18_000_000}}]
        )
        if kwargs.get("index") == es_client.product_index
        else {"aggregations": {}}
    )
    resp = test_client.get("/search-hybrid", params={"query": "laptop dưới 20 triệu", "size": 5})
    assert resp.status_code == 200
    body = resp.json()
    assert body["parsed_filters"]["clean_query"] == "laptop"
    assert body["parsed_filters"]["price_max"] == 20_000_000
    assert isinstance(body["latency_ms"], (int, float))
    assert body["results"][0]["_id"] == "hyb-1"


def test_api_search_keyword_single_sided_price_bounds(
    test_client: TestClient,
    es_client: ESClient,
    fake_es: FakeElasticsearchClient,
) -> None:
    fake_es.search_handler = lambda **kwargs: _make_search_response([])

    resp_min = test_client.get("/search-keyword", params={"query": "laptop", "price_min": 10_000_000})
    assert resp_min.status_code == 200
    assert fake_es.search_calls[-1]["query"]["bool"]["filter"] == [
        {"range": {"price": {"gte": 10_000_000}}}
    ]

    resp_max = test_client.get("/search-keyword", params={"query": "laptop", "price_max": 20_000_000})
    assert resp_max.status_code == 200
    assert fake_es.search_calls[-1]["query"]["bool"]["filter"] == [
        {"range": {"price": {"lte": 20_000_000}}}
    ]


def test_api_semantic_suggestions_empty_and_503_when_model_missing(
    test_client: TestClient,
    es_client: ESClient,
) -> None:
    assert test_client.get("/search-semantic-suggestions", params={"query": ""}).json() == []
    assert test_client.get("/search-semantic-suggestions", params={"query": "*"}).json() == []

    es_client.embedding_model = None
    resp = test_client.get("/search-semantic-suggestions", params={"query": "tai nghe bluetooth"})
    assert resp.status_code == 503


def test_api_products_categories_and_recommend(
    test_client: TestClient,
    es_client: ESClient,
    fake_es: FakeElasticsearchClient,
) -> None:
    fake_es.documents["ref-1"] = {
        "name": "Reference Phone",
        "category": "Điện thoại",
        "price": 12_000_000,
        "product_embedding": [1.0, 0.0, 0.0, 0.0],
    }

    def handler(**kwargs: Any) -> dict[str, Any]:
        if kwargs.get("index") == es_client.log_index:
            return {"aggregations": {}}
        if "body" in kwargs and "aggs" in kwargs["body"]:
            return {
                "aggregations": {
                    "unique_categories": {
                        "buckets": [{"key": "Laptop"}, {"key": "Điện thoại"}]
                    }
                }
            }
        return _make_search_response(
            [
                {
                    "_id": "rec-1",
                    "_score": 0.92,
                    "_source": {
                        "name": "Similar Phone",
                        "category": "Điện thoại",
                        "price": 11_500_000,
                        "product_embedding": [0.95, 0.1, 0.0, 0.0],
                    },
                }
            ],
            total=1,
        )

    fake_es.search_handler = handler

    prods = test_client.get("/products", params={"page": 1, "size": 10})
    assert prods.status_code == 200
    assert prods.json()["total"] == 1
    assert prods.json()["data"][0]["_id"] == "rec-1"

    cats = test_client.get("/categories")
    assert cats.status_code == 200
    assert cats.json() == ["Laptop", "Điện thoại"]

    rec = test_client.get("/recommend/ref-1", params={"k": 3})
    assert rec.status_code == 200
    rec_body = rec.json()
    assert "product_embedding" not in rec_body["original_product"]
    assert rec_body["recommendations"][0]["_id"] == "rec-1"
    assert "product_embedding" not in rec_body["recommendations"][0]["product"]

    missing = test_client.get("/recommend/does-not-exist")
    assert missing.status_code == 404
