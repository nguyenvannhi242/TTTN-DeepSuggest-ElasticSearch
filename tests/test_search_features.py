"""Unit tests for ES autocomplete mapping, brand facets, sort modes, API endpoints, and E2E smoke runner."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from backend.app.es_client import ESClient
from scripts.e2e_smoke_test import SmokeTestRunner
from scripts.import_to_elasticsearch import (
    get_es_product_mapping,
    get_es_product_settings,
)
from tests.conftest import FakeElasticsearchClient


def _make_search_response(
    hits: list[dict[str, Any]],
    *,
    total: int | None = None,
    aggregations: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "hits": {
            "total": {"value": len(hits) if total is None else total},
            "hits": hits,
        },
        "aggregations": aggregations or {},
    }


# ----------------------------------------------------------------------
# Elasticsearch settings & mapping tests
# ----------------------------------------------------------------------


def test_es_product_settings_include_autocomplete_analyzers() -> None:
    """Product index settings define vi_edge_ngram and both autocomplete analyzers."""
    settings = get_es_product_settings()
    analysis = settings["analysis"]

    assert "vi_edge_ngram" in analysis["filter"]
    edge_filter = analysis["filter"]["vi_edge_ngram"]
    assert edge_filter["type"] == "edge_ngram"
    assert edge_filter["min_gram"] <= edge_filter["max_gram"]

    assert "vi_autocomplete_analyzer" in analysis["analyzer"]
    assert "vi_edge_ngram" in analysis["analyzer"]["vi_autocomplete_analyzer"]["filter"]

    assert "vi_autocomplete_search_analyzer" in analysis["analyzer"]
    search_filters = analysis["analyzer"]["vi_autocomplete_search_analyzer"]["filter"]
    assert "vi_edge_ngram" not in search_filters
    assert "asciifolding" in search_filters


def test_es_product_mapping_includes_brand_price_suspect_and_autocomplete() -> None:
    """Product mapping defines brand/category keyword+text, price_suspect, and name.autocomplete."""
    mapping = get_es_product_mapping(vector_dim=768)
    props = mapping["properties"]

    assert props["brand"]["type"] == "keyword"
    assert props["brand"]["fields"]["text"]["analyzer"] == "vi_index_analyzer"
    assert props["brand"]["fields"]["text"]["search_analyzer"] == "vi_search_analyzer"
    assert props["category"]["type"] == "keyword"
    assert props["category"]["fields"]["text"]["analyzer"] == "vi_index_analyzer"
    assert props["category"]["fields"]["text"]["search_analyzer"] == "vi_search_analyzer"
    assert props["price_suspect"] == {"type": "boolean"}

    auto_field = props["name"]["fields"]["autocomplete"]
    assert auto_field["type"] == "text"
    assert auto_field["analyzer"] == "vi_autocomplete_analyzer"
    assert auto_field["search_analyzer"] == "vi_autocomplete_search_analyzer"


# ----------------------------------------------------------------------
# ESClient unit tests
# ----------------------------------------------------------------------


def test_build_es_filters_with_brand_alone_and_combined() -> None:
    """_build_es_filters handles brand_filter standalone and combined with category and price."""
    assert ESClient._build_es_filters(None, None, None, brand_filter="  Asus ") == [
        {"term": {"brand": "Asus"}}
    ]
    assert ESClient._build_es_filters(None, None, None, brand_filter="   ") == []
    assert ESClient._build_es_filters(
        "Laptop",
        10_000_000,
        25_000_000,
        brand_filter="Dell",
    ) == [
        {"term": {"category": "Laptop"}},
        {"term": {"brand": "Dell"}},
        {"range": {"price": {"gte": 10_000_000, "lte": 25_000_000}}},
    ]


def test_get_brands_ordering_category_filter_and_blank_skipping(
    es_client: ESClient,
    fake_es: FakeElasticsearchClient,
) -> None:
    """get_brands sorts alphabetically with 'Khác' last, skips blanks, and applies category."""
    fake_es.search_handler = lambda **_kwargs: _make_search_response(
        [],
        aggregations={
            "unique_brands": {
                "buckets": [
                    {"key": "Khác", "doc_count": 2},
                    {"key": "  ", "doc_count": 1},
                    {"key": "", "doc_count": 1},
                    {"key": "samsung", "doc_count": 5},
                    {"key": "Apple", "doc_count": 8},
                    {"key": "Asus", "doc_count": 4},
                ]
            }
        },
    )

    all_brands = es_client.get_brands()
    assert all_brands == ["Apple", "Asus", "samsung", "Khác"]
    assert "query" not in fake_es.search_calls[0]["body"]

    cat_brands = es_client.get_brands(category_filter=" Laptop ")
    assert cat_brands == ["Apple", "Asus", "samsung", "Khác"]
    assert fake_es.search_calls[1]["body"]["query"] == {"term": {"category": "Laptop"}}


def test_autocomplete_suggest_empty_prefix_returns_empty_without_search(
    es_client: ESClient,
    fake_es: FakeElasticsearchClient,
) -> None:
    """Empty or whitespace prefixes return [] immediately without querying ES."""
    assert es_client.autocomplete_suggest(es_client.product_index, "") == []
    assert es_client.autocomplete_suggest(es_client.product_index, "   ") == []
    assert fake_es.search_calls == []


def test_autocomplete_suggest_bool_prefix_dedup_category_and_invalid_prices(
    es_client: ESClient,
    fake_es: FakeElasticsearchClient,
) -> None:
    """autocomplete_suggest sends bool_prefix query, deduplicates names, and sanitizes prices."""
    fake_es.search_handler = lambda **_kwargs: _make_search_response(
        [
            {
                "_id": "s1",
                "_source": {
                    "name": "Laptop Asus ROG",
                    "category": "Laptop",
                    "brand": "Asus",
                    "price": 25_000_000,
                },
            },
            {
                "_id": "s2",
                "_source": {
                    "name": "laptop asus rog",
                    "category": "Laptop",
                    "brand": "Asus",
                    "price": 26_000_000,
                },
            },
            {
                "_id": "s3",
                "_source": {
                    "name": "Laptop Dell XPS",
                    "category": "Laptop",
                    "brand": "Dell",
                    "price": float("nan"),
                },
            },
            {
                "_id": "s4",
                "_source": {
                    "name": "Laptop HP Victus",
                    "category": "Laptop",
                    "brand": "HP",
                    "price": True,
                },
            },
            {
                "_id": "s5",
                "_source": {
                    "name": "Laptop Lenovo LOQ",
                    "category": "Laptop",
                    "brand": "Lenovo",
                    "price": "not-a-price",
                },
            },
            {
                "_id": "s6",
                "_source": {
                    "name": "   ",
                    "category": "Laptop",
                    "brand": "Acer",
                    "price": 15_000_000,
                },
            },
        ]
    )

    suggestions = es_client.autocomplete_suggest(
        es_client.product_index,
        "lap",
        category_filter="Laptop",
        size=6,
    )
    assert [s["_id"] for s in suggestions] == ["s1", "s3", "s4", "s5"]
    assert suggestions[0]["price"] == 25_000_000.0
    assert suggestions[1]["price"] is None
    assert suggestions[2]["price"] is None
    assert suggestions[3]["price"] is None

    call = fake_es.search_calls[0]
    assert call["size"] == 6
    assert call["_source"] == ["name", "category", "brand", "price"]
    assert call["query"]["bool"]["must"] == [
        {
            "multi_match": {
                "query": "lap",
                "fields": ["name.autocomplete^3", "name^2", "brand"],
                "type": "bool_prefix",
            }
        }
    ]
    assert call["query"]["bool"]["filter"] == [{"term": {"category": "Laptop"}}]


def test_hybrid_search_brand_filter_and_all_sort_modes(
    es_client: ESClient,
    fake_es: FakeElasticsearchClient,
) -> None:
    """hybrid_search forwards brand filter and supports relevance, price_asc/desc, and popular."""
    product_hits = [
        {
            "_id": "p-high",
            "_score": 10.0,
            "_source": {"name": "Laptop Asus A", "brand": "Asus", "price": 30_000_000},
        },
        {
            "_id": "p-null",
            "_score": 9.0,
            "_source": {"name": "Laptop Asus B", "brand": "Asus", "price": None},
        },
        {
            "_id": "p-low",
            "_score": 8.0,
            "_source": {"name": "Laptop Asus C", "brand": "Asus", "price": 12_000_000},
        },
        {
            "_id": "p-zero",
            "_score": 7.0,
            "_source": {"name": "Laptop Asus D", "brand": "Asus", "price": 0},
        },
        {
            "_id": "p-mid",
            "_score": 6.0,
            "_source": {"name": "Laptop Asus E", "brand": "Asus", "price": 20_000_000},
        },
    ]
    rating_buckets = [
        {"key": "p-mid", "doc_count": 10},
        {"key": "p-low", "doc_count": 5},
        {"key": "p-high", "doc_count": 5},
        {"key": "p-null", "doc_count": 2},
        {"key": "p-zero", "doc_count": 1},
    ]

    def handler(**kwargs: Any) -> dict[str, Any]:
        if kwargs.get("index") == es_client.log_index:
            return {"aggregations": {"clicks_per_product": {"buckets": rating_buckets}}}
        return _make_search_response(product_hits)

    fake_es.search_handler = handler

    # relevance (BM25 + kNN same order -> p-high first)
    res_rel = es_client.hybrid_search(
        es_client.product_index,
        "laptop",
        brand_filter="Asus",
        sort_by="relevance",
        size=5,
    )
    assert res_rel["brand"] == "Asus"
    assert res_rel["sort_by"] == "relevance"
    assert [r["_id"] for r in res_rel["results"]] == [
        "p-high",
        "p-null",
        "p-low",
        "p-zero",
        "p-mid",
    ]
    # Verify brand term filter was passed to both BM25 and kNN calls
    # (they follow the unfiltered calls that detect which categories the query is about)
    bm25_call = next(c for c in fake_es.search_calls if "filter" in c.get("query", {}).get("bool", {}))
    knn_call = next(c for c in fake_es.search_calls if "filter" in c.get("knn", {}))
    assert {"term": {"brand": "Asus"}} in bm25_call["query"]["bool"]["filter"]
    assert {"term": {"brand": "Asus"}} in knn_call["knn"]["filter"]["bool"]["filter"]

    # price_asc (null and <= 0 last)
    res_asc = es_client.hybrid_search(
        es_client.product_index,
        "laptop",
        brand_filter="Asus",
        sort_by="price_asc",
        size=5,
    )
    asc_ids = [r["_id"] for r in res_asc["results"]]
    assert asc_ids[:3] == ["p-low", "p-mid", "p-high"]
    assert set(asc_ids[3:]) == {"p-null", "p-zero"}

    # price_desc (null and <= 0 last)
    res_desc = es_client.hybrid_search(
        es_client.product_index,
        "laptop",
        brand_filter="Asus",
        sort_by="price_desc",
        size=5,
    )
    desc_ids = [r["_id"] for r in res_desc["results"]]
    assert desc_ids[:3] == ["p-high", "p-mid", "p-low"]
    assert set(desc_ids[3:]) == {"p-null", "p-zero"}

    # popular (rating_count desc, ties broken by score desc -> p-high beats p-low)
    res_pop = es_client.hybrid_search(
        es_client.product_index,
        "laptop",
        brand_filter="Asus",
        sort_by="popular",
        size=5,
    )
    assert [r["_id"] for r in res_pop["results"]] == [
        "p-mid",
        "p-high",
        "p-low",
        "p-null",
        "p-zero",
    ]


def test_hybrid_search_filter_only_price_desc(
    es_client: ESClient,
    fake_es: FakeElasticsearchClient,
) -> None:
    """Filter-only hybrid_search with sort_by='price_desc' sends ES sort and keeps nulls last."""
    product_hits = [
        {"_id": "f-null", "_source": {"name": "SP Null", "price": None}},
        {"_id": "f-low", "_source": {"name": "SP Low", "price": 100_000}},
        {"_id": "f-high", "_source": {"name": "SP High", "price": 450_000}},
    ]
    fake_es.search_handler = lambda **kwargs: (
        {"aggregations": {}}
        if kwargs.get("index") == es_client.log_index
        else _make_search_response(product_hits)
    )

    res = es_client.hybrid_search(
        es_client.product_index,
        "dưới 500k",
        sort_by="price_desc",
        size=5,
    )
    assert res["fusion_method"] == "filter_only"
    assert res["sort_by"] == "price_desc"
    assert [r["_id"] for r in res["results"]] == ["f-high", "f-low", "f-null"]

    prod_call = fake_es.search_calls[0]
    assert prod_call["sort"] == [{"price": {"order": "desc", "missing": "_last"}}]


# ----------------------------------------------------------------------
# FastAPI TestClient endpoint tests
# ----------------------------------------------------------------------


def test_api_brands_endpoint(
    test_client: TestClient,
    fake_es: FakeElasticsearchClient,
) -> None:
    """GET /brands returns sorted brands with optional category filter."""
    fake_es.search_handler = lambda **_kwargs: _make_search_response(
        [],
        aggregations={
            "unique_brands": {
                "buckets": [
                    {"key": "Khác", "doc_count": 1},
                    {"key": "Dell", "doc_count": 3},
                    {"key": "Apple", "doc_count": 5},
                ]
            }
        },
    )

    resp_all = test_client.get("/brands")
    assert resp_all.status_code == 200
    assert resp_all.json() == ["Apple", "Dell", "Khác"]

    resp_cat = test_client.get("/brands", params={"category": "Laptop"})
    assert resp_cat.status_code == 200
    assert resp_cat.json() == ["Apple", "Dell", "Khác"]
    assert fake_es.search_calls[-1]["body"]["query"] == {"term": {"category": "Laptop"}}


def test_api_suggest_endpoint_alias_and_empty_query(
    test_client: TestClient,
    fake_es: FakeElasticsearchClient,
) -> None:
    """GET /suggest preserves _id alias and returns empty suggestions for empty query."""
    fake_es.search_handler = lambda **_kwargs: _make_search_response(
        [
            {
                "_id": "doc-42",
                "_source": {
                    "name": "Laptop Asus Zenbook",
                    "category": "Laptop",
                    "brand": "Asus",
                    "price": 22_000_000,
                },
            }
        ]
    )

    resp = test_client.get("/suggest", params={"q": "lap", "size": 5})
    assert resp.status_code == 200
    body = resp.json()
    assert body["query"] == "lap"
    assert len(body["suggestions"]) == 1
    item = body["suggestions"][0]
    assert item["_id"] == "doc-42"
    assert "id" not in item
    assert item["brand"] == "Asus"

    resp_empty = test_client.get("/suggest", params={"q": ""})
    assert resp_empty.status_code == 200
    assert resp_empty.json() == {"query": "", "suggestions": []}


def test_api_search_hybrid_brand_sort_and_invalid_sort_422(
    test_client: TestClient,
    es_client: ESClient,
    fake_es: FakeElasticsearchClient,
) -> None:
    """GET /search-hybrid validates sort_by and returns sorted brand-filtered results."""
    fake_es.search_handler = lambda **kwargs: (
        {"aggregations": {}}
        if kwargs.get("index") == es_client.log_index
        else _make_search_response(
            [
                {
                    "_id": "a1",
                    "_score": 5.0,
                    "_source": {"name": "Laptop Asus Pro", "brand": "Asus", "price": 28_000_000},
                },
                {
                    "_id": "a2",
                    "_score": 4.0,
                    "_source": {"name": "Laptop Asus Lite", "brand": "Asus", "price": 14_000_000},
                },
            ]
        )
    )

    resp = test_client.get(
        "/search-hybrid",
        params={"query": "laptop", "brand": "Asus", "sort_by": "price_asc"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["brand"] == "Asus"
    assert body["sort_by"] == "price_asc"
    prices = [hit["product"]["price"] for hit in body["results"]]
    assert prices == sorted(prices) == [14_000_000, 28_000_000]

    bad_resp = test_client.get("/search-hybrid", params={"sort_by": "invalid"})
    assert bad_resp.status_code == 422


def test_api_products_keyword_and_semantic_brand_filters(
    test_client: TestClient,
    es_client: ESClient,
    fake_es: FakeElasticsearchClient,
) -> None:
    """GET /products, /search-keyword, and /search-semantic-suggestions pass brand filter to ES."""
    fake_es.search_handler = lambda **kwargs: (
        {"aggregations": {}}
        if kwargs.get("index") == es_client.log_index
        else _make_search_response(
            [
                {
                    "_id": "b1",
                    "_score": 0.9,
                    "_source": {"name": "Test Item", "brand": "Mock", "price": 10_000_000},
                }
            ]
        )
    )

    resp_prod = test_client.get("/products", params={"brand": "Apple"})
    assert resp_prod.status_code == 200
    prod_call = next(c for c in fake_es.search_calls if c.get("index") == es_client.product_index)
    assert {"term": {"brand": "Apple"}} in prod_call["query"]["bool"]["filter"]

    fake_es.search_calls.clear()
    resp_kw = test_client.get("/search-keyword", params={"query": "laptop", "brand": "Dell"})
    assert resp_kw.status_code == 200
    kw_call = next(c for c in fake_es.search_calls if c.get("index") == es_client.product_index)
    assert {"term": {"brand": "Dell"}} in kw_call["query"]["bool"]["filter"]

    fake_es.search_calls.clear()
    resp_sem = test_client.get(
        "/search-semantic-suggestions",
        params={"query": "laptop", "brand": "Lenovo"},
    )
    assert resp_sem.status_code == 200
    sem_call = next(c for c in fake_es.search_calls if c.get("index") == es_client.product_index)
    assert {"term": {"brand": "Lenovo"}} in sem_call["knn"]["filter"]["bool"]["filter"]


# ----------------------------------------------------------------------
# scripts/e2e_smoke_test.py mocked unit tests
# ----------------------------------------------------------------------


def _make_runner() -> SmokeTestRunner:
    return SmokeTestRunner(
        api_url="http://api.local:8001",
        es_url="http://es.local:9200",
        index_name="products",
        timeout=5.0,
    )


def test_smoke_runner_checks_pass_on_valid_payloads() -> None:
    """SmokeTestRunner checks pass when ES and API return valid expected payloads."""
    runner = _make_runner()
    runner.sample_product_id = "p1"

    def fake_request(method: str, url: str, payload: dict[str, Any] | None = None):
        if "/_cluster/health" in url:
            return 200, {"status": "yellow"}, "{}"
        if "/_count" in url:
            return 200, {"count": 120}, "{}"
        if "/_analyze" in url:
            return 200, {"tokens": [{"token": "dien"}, {"token": "smartphone"}]}, "{}"
        if url.endswith("/"):
            return 200, {"version": "2.0.0"}, "{}"
        if "/health" in url:
            return (
                200,
                {
                    "status": "ok",
                    "elasticsearch": True,
                    "embedding_model": True,
                    "reranker": False,
                    "index_name": "products",
                },
                "{}",
            )
        if "/categories" in url:
            return 200, ["Laptop", "Điện thoại"], "[]"
        if "/brands" in url:
            return 200, ["Apple", "Asus"], "[]"
        if "/products" in url:
            return 200, {"total": 120, "data": [{"_id": "p1", "name": "Laptop A"}]}, "{}"
        if "/suggest" in url:
            return 200, {"query": "lap", "suggestions": [{"_id": "p1", "name": "Laptop A"}]}, "{}"
        if "sort_by=price_asc" in url:
            return (
                200,
                {
                    "results": [
                        {"_id": "1", "product": {"price": 6_000_000}},
                        {"_id": "2", "product": {"price": 8_000_000}},
                    ]
                },
                "{}",
            )
        if "laptop+gaming" in url:
            return (
                200,
                {
                    "parsed_filters": {"clean_query": "laptop gaming", "price_max": 20_000_000},
                    "latency_ms": 12.3,
                    "results": [{"_id": "1", "product": {"price": 18_000_000}}],
                },
                "{}",
            )
        if "500k" in url:
            return (
                200,
                {
                    "fusion_method": "filter_only",
                    "results": [{"_id": "1", "product": {"price": 300_000}}],
                },
                "{}",
            )
        if "iPhone+15" in url:
            return (
                200,
                {
                    "parsed_filters": {"price_min": None, "price_max": None},
                    "results": [{"_id": "1", "product": {"price": 22_000_000}}],
                },
                "{}",
            )
        if "/search-keyword" in url:
            return 200, [{"_id": "1", "price": 9_000_000}], "[]"
        if "/search-semantic-suggestions" in url:
            return (
                200,
                [{"_id": "1", "product": {"category": "Tai nghe", "price": 1_500_000}}],
                "[]",
            )
        if "nonexistent-e2e-999999" in url:
            return 404, {"detail": "not found"}, "{}"
        if "/recommend/" in url:
            recs = [
                {"_id": f"r{i}", "product": {"name": f"Rec {i}"}, "explanation": "Tương đồng"}
                for i in range(5)
            ]
            return 200, {"original_product": {"name": "Orig"}, "recommendations": recs}, "{}"
        if "/log-click" in url and method == "POST":
            count = getattr(fake_request, "clicks", 0)
            fake_request.clicks = count + 1
            return 200, {"status": "logged" if count == 0 else "deduplicated"}, "{}"
        return 500, None, f"unhandled {method} {url}"

    with patch.object(runner, "_request", side_effect=fake_request):
        assert runner.run_all() == 0
    assert len(runner.results) == 18
    assert all(result.passed for result in runner.results)


def test_smoke_runner_fails_cleanly_on_bad_payloads() -> None:
    """SmokeTestRunner raises AssertionError and records [FAIL] for invalid payloads."""
    runner = _make_runner()

    # 1. Leaked product_embedding in /products
    with patch.object(
        runner,
        "_request",
        return_value=(
            200,
            {"total": 1, "data": [{"_id": "p1", "product_embedding": [0.1, 0.2]}]},
            "{}",
        ),
    ):
        with pytest.raises(AssertionError, match="product_embedding leaked"):
            runner.check_products()

    # 2. Unsorted price_asc in /search-hybrid
    with patch.object(
        runner,
        "_request",
        return_value=(
            200,
            {
                "results": [
                    {"_id": "1", "product": {"price": 9_000_000}},
                    {"_id": "2", "product": {"price": 6_000_000}},
                ]
            },
            "{}",
        ),
    ):
        with pytest.raises(AssertionError, match="not sorted ascending"):
            runner.check_hybrid_price_range_sorted()

    # 3. Wrong health status recorded cleanly via run_check
    with patch.object(
        runner,
        "_request",
        return_value=(
            200,
            {"status": "degraded", "elasticsearch": True, "embedding_model": False},
            "{}",
        ),
    ):
        runner.run_check("health", runner.check_health)

    assert len(runner.results) == 1
    assert runner.results[0].passed is False
    assert "degraded" in runner.results[0].detail

    # 4. Wrong cluster status in ES health check
    with patch.object(
        runner,
        "_request",
        return_value=(200, {"status": "red"}, "{}"),
    ):
        with pytest.raises(AssertionError, match="cluster status='red'"):
            runner.check_es_health()
