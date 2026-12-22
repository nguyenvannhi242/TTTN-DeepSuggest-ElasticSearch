"""Unit tests for structured hardware spec extraction and faceted ES search."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.app.es_client import ESClient
from backend.app.spec_extractor import extract_specs
from scripts.import_to_elasticsearch import get_es_product_mapping
from tests.conftest import FakeElasticsearchClient


@pytest.mark.parametrize(
    ("product", "expected"),
    [
        (
            {
                "name": "Laptop Lenovo Gaming Legion 5 (i7 13650HX, 16GB, 512GB, RTX 5050 8GB, 15.6 inch)",
                "category": "Laptop",
                "description": "RAM: 16 GB ; Ổ cứng: 512 GB SSD NVMe ; Màn hình: 15.6 inch",
            },
            {"ram_gb": 16, "storage_gb": 512, "screen_inch": 15.6, "has_inverter": None},
        ),
        (
            {
                "name": "Điện thoại Samsung Galaxy S24 FE 5G 8GB/256GB",
                "category": "Điện thoại",
                "description": "Màn hình: 6.7 inch Dynamic AMOLED",
            },
            {"ram_gb": 8, "storage_gb": 256, "screen_inch": 6.7, "has_inverter": None},
        ),
        (
            {
                "name": "Máy tính bảng iPad Pro M4 13 inch 5G 1TB",
                "category": "Máy tính bảng",
                "description": "RAM: 16 GB ; Dung lượng lưu trữ: 1 TB",
            },
            {"ram_gb": 16, "storage_gb": 1024, "screen_inch": 13.0, "has_inverter": None},
        ),
        (
            {
                "name": "Ram 4 16G Bus 3200 Hiksemi, Có Tản Nhiệt Armor",
                "category": "RAM",
                "description": "Dung lượng: 16 GB ; Tốc độ bus: 3200 MHz",
            },
            {"ram_gb": 16, "storage_gb": None, "screen_inch": None, "has_inverter": None},
        ),
        (
            {
                "name": "Ổ cứng SSD Kioxia Exceria 960GB | 3D NAND, 2.5 inch, SATA III",
                "category": "Ổ cứng SSD",
                "description": "Thương hiệu: Kioxia",
            },
            {"ram_gb": None, "storage_gb": 960, "screen_inch": None, "has_inverter": None},
        ),
        (
            {
                "name": "Ổ cứng SSD 500G Team T-Force Delta Max RGB",
                "category": "Ổ cứng SSD",
                "description": "",
            },
            {"ram_gb": None, "storage_gb": 500, "screen_inch": None, "has_inverter": None},
        ),
        (
            {
                "name": "VGA Gigabyte RTX 4060 Gaming OC 8GB",
                "category": "Card đồ họa",
                "description": "Bộ nhớ: 8GB GDDR6",
            },
            {"ram_gb": None, "storage_gb": None, "screen_inch": None, "has_inverter": None},
        ),
        (
            {
                "name": "Casper Inverter 2 HP QH-18IU36A",
                "category": "Máy lạnh",
                "description": "Công suất: 2 HP ; Tiết kiệm điện: Inverter",
            },
            {"ram_gb": None, "storage_gb": None, "screen_inch": None, "has_inverter": True},
        ),
        (
            {
                "name": "Máy giặt Casper 9 kg WT-E9NGR21",
                "category": "Máy giặt",
                "description": "Khối lượng giặt: 9 kg ; Động cơ: Không Inverter",
            },
            {"ram_gb": None, "storage_gb": None, "screen_inch": None, "has_inverter": False},
        ),
    ],
)
def test_extract_specs_across_categories(
    product: dict[str, Any],
    expected: dict[str, Any],
) -> None:
    """Structured hardware attributes extract accurately with category guards."""
    assert extract_specs(product) == expected


def test_es_mapping_includes_structured_facet_fields() -> None:
    """ES mapping defines typed fields for ram_gb, storage_gb, screen_inch, and has_inverter."""
    props = get_es_product_mapping(vector_dim=768)["properties"]
    assert props["ram_gb"] == {"type": "integer"}
    assert props["storage_gb"] == {"type": "integer"}
    assert props["screen_inch"] == {"type": "float"}
    assert props["has_inverter"] == {"type": "boolean"}


def test_build_es_filters_hardware_facets() -> None:
    """_build_es_filters builds term and range clauses for structured specs."""
    filters = ESClient._build_es_filters(
        "Laptop",
        10_000_000,
        25_000_000,
        brand_filter="Asus",
        ram_gb=16,
        storage_gb=512,
        has_inverter=None,
        min_screen_inch=14.0,
        max_screen_inch=16.0,
    )
    assert {"term": {"category": "Laptop"}} in filters
    assert {"term": {"brand": "Asus"}} in filters
    assert {"term": {"ram_gb": 16}} in filters
    assert {"term": {"storage_gb": 512}} in filters
    assert {"range": {"screen_inch": {"gte": 14.0, "lte": 16.0}}} in filters

    inv_filters = ESClient._build_es_filters("Máy lạnh", None, None, has_inverter=True)
    assert {"term": {"has_inverter": True}} in inv_filters


def test_api_facets_and_hybrid_spec_filters(
    test_client: TestClient,
    es_client: ESClient,
    fake_es: FakeElasticsearchClient,
) -> None:
    """GET /facets and GET /search-hybrid support structured hardware facet filtering."""
    fake_es.search_handler = lambda **kwargs: (
        {
            "aggregations": {
                "ram_gb": {"buckets": [{"key": 16, "doc_count": 50}, {"key": 8, "doc_count": 20}]},
                "storage_gb": {"buckets": [{"key": 512, "doc_count": 60}, {"key": 1024, "doc_count": 10}]},
                "has_inverter": {"buckets": [{"key": 1, "key_as_string": "true", "doc_count": 15}]},
            }
        }
        if "body" in kwargs and "aggs" in kwargs["body"]
        else {
            "hits": {"total": {"value": 1}, "hits": [{"_id": "p1", "_score": 1.0, "_source": {}}]},
            "aggregations": {},
        }
    )

    facets_resp = test_client.get("/facets", params={"category": "Laptop"})
    assert facets_resp.status_code == 200
    assert facets_resp.json() == {
        "ram_gb": [8, 16],
        "storage_gb": [512, 1024],
        "has_inverter_available": True,
    }

    fake_es.search_calls.clear()
    hyb_resp = test_client.get(
        "/search-hybrid",
        params={"query": "laptop", "ram_gb": 16, "storage_gb": 512, "min_screen_inch": 14},
    )
    assert hyb_resp.status_code == 200
    bm25_call = next(c for c in fake_es.search_calls if "filter" in c.get("query", {}).get("bool", {}))
    knn_call = next(c for c in fake_es.search_calls if "filter" in c.get("knn", {}))
    assert {"term": {"ram_gb": 16}} in bm25_call["query"]["bool"]["filter"]
    assert {"term": {"storage_gb": 512}} in bm25_call["query"]["bool"]["filter"]
    assert {"range": {"screen_inch": {"gte": 14.0}}} in bm25_call["query"]["bool"]["filter"]
    assert {"term": {"ram_gb": 16}} in knn_call["knn"]["filter"]["bool"]["filter"]
