"""Unit tests for offline ETL scripts, ES import config, and evaluation metrics."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from eval.run_benchmark import (
    QUERY_TYPES,
    mrr_at_k,
    ndcg_at_k,
    percentile,
    precision_at_k,
    price_compliance_rate,
    recall_at_k,
)
from scripts import import_to_elasticsearch as import_es
from scripts.build_dataset import normalize_price
from scripts.embed_to_json import create_product_hash, validate_embeddings
from scripts.evaluate_similarity import calculate_ild_at_k, is_price_tier_relevant
from scripts.preprocess_csv import preprocess_dataframe

BENCHMARK_QUERIES_PATH = Path(__file__).resolve().parent.parent / "eval" / "benchmark_queries.json"


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        ("19990000.0", 19_990_000),
        (19_990_000.0, 19_990_000),
        ("12,9 triệu", 12_900_000),
        ("19.990.000₫", 19_990_000),
        ("Liên hệ", None),
        (None, None),
        (float("nan"), None),
        (True, None),
    ],
)
def test_normalize_price(raw_value: Any, expected: int | None) -> None:
    assert normalize_price(raw_value) == expected


def test_preprocess_dataframe_drops_nan_and_deduplicates() -> None:
    df = pd.DataFrame(
        [
            {
                "id": "100.0",
                "name": "Laptop A",
                "description": "Thiết kế đẹp. Xem thông tin hãng",
                "price": "19.990.000₫",
                "image_url": "https://img/a.jpg",
                "category": "Laptop",
            },
            {
                "id": "100",
                "name": "Laptop A Duplicate",
                "description": "Should be dropped",
                "price": "18.000.000₫",
                "image_url": "https://img/a2.jpg",
                "category": "Laptop",
            },
            {
                "id": float("nan"),
                "name": "Missing NaN ID",
                "description": "Drop before str conversion",
                "price": "5000000",
                "image_url": "",
                "category": "Laptop",
            },
            {
                "id": "nan",
                "name": "Literal nan ID",
                "description": "Drop literal nan",
                "price": "5000000",
                "image_url": "",
                "category": "Laptop",
            },
            {
                "id": "200",
                "name": "Phone B",
                "description": "Pin bền",
                "price": "Liên hệ",
                "image_url": "https://img/b.jpg",
                "category": "Điện thoại",
            },
        ]
    )

    processed, metrics = preprocess_dataframe(df, clean_text=True)
    assert processed["id"].tolist() == ["100", "200"]
    assert processed.loc[0, "price"] == 19_990_000
    assert pd.isna(processed.loc[1, "price"])
    assert "Xem thông tin hãng" not in processed.loc[0, "description"]
    assert metrics["dropped_invalid_ids"] == 2
    assert metrics["duplicates_removed"] == 1
    assert metrics["null_prices"] == 1


def test_create_product_hash_invariance_and_invalidation() -> None:
    base = {
        "id": "p1",
        "name": "Laptop Asus",
        "description": "RAM 16GB SSD 512GB",
        "category": "Laptop",
        "price": 15_000_000,
        "image_url": "https://img/1.jpg",
    }
    price_and_image_changed = {
        **base,
        "price": 14_000_000,
        "image_url": "https://img/2.jpg",
    }
    text_changed = {**base, "description": "RAM 32GB SSD 1TB"}

    model_a = "bkai-foundation-models/vietnamese-bi-encoder"
    model_b = "intfloat/multilingual-e5-base"

    base_hash = create_product_hash(base, model_name=model_a, use_segmentation=True)
    assert create_product_hash(price_and_image_changed, model_name=model_a, use_segmentation=True) == base_hash
    assert create_product_hash(base, model_name=model_b, use_segmentation=True) != base_hash
    assert create_product_hash(base, model_name=model_a, use_segmentation=False) != base_hash
    assert create_product_hash(text_changed, model_name=model_a, use_segmentation=True) != base_hash


def test_validate_embeddings_ok_and_errors() -> None:
    ok, dim, errors = validate_embeddings(
        [
            {"id": "1", "product_embedding": [0.1, 0.2, 0.3]},
            {"id": "2", "product_embedding": [0.4, 0.5, 0.6]},
        ]
    )
    assert ok is True
    assert dim == 3
    assert errors == []

    bad_ok, _, bad_errors = validate_embeddings(
        [
            {"id": "1", "product_embedding": [0.1, 0.2]},
            {"id": "2", "product_embedding": [0.1, 0.2, 0.3]},
            {"id": "3", "product_embedding": [0.1, float("nan")]},
        ]
    )
    assert bad_ok is False
    assert len(bad_errors) == 2


def test_import_to_elasticsearch_schema_and_validation() -> None:
    assert import_es.VECTOR_DIM == 768

    settings = import_es.get_es_product_settings()
    assert "vi_search_analyzer" in settings["analysis"]["analyzer"]
    assert "vi_synonyms" in settings["analysis"]["filter"]
    assert "vi_synonyms" in settings["analysis"]["analyzer"]["vi_search_analyzer"]["filter"]

    mapping = import_es.get_es_product_mapping(vector_dim=import_es.VECTOR_DIM)
    props = mapping["properties"]
    assert props["price"]["type"] == "double"
    assert props["product_embedding"]["type"] == "dense_vector"
    assert props["product_embedding"]["dims"] == 768

    valid, errors = import_es.validate_products_for_import(
        [
            {"id": "ok", "product_embedding": [0.1, 0.2, 0.3]},
            {"id": "wrong-dim", "product_embedding": [0.1, 0.2]},
            {"id": "", "product_embedding": [0.1, 0.2, 0.3]},
            {"id": "nan-vec", "product_embedding": [0.1, float("inf"), 0.3]},
        ],
        expected_dim=3,
    )
    assert [p["id"] for p in valid] == ["ok"]
    assert len(errors) == 3


def test_benchmark_ir_metrics_and_percentile() -> None:
    rel = {"a": 2, "b": 1}
    retrieved = ["x", "a", "y", "b"]

    assert precision_at_k(retrieved, rel, k=4) == pytest.approx(0.5)
    assert recall_at_k(retrieved, rel, k=4) == pytest.approx(1.0)
    assert mrr_at_k(retrieved, rel, k=4) == pytest.approx(0.5)

    dcg = 3.0 / math.log2(3) + 1.0 / math.log2(5)
    idcg = 3.0 / math.log2(2) + 1.0 / math.log2(3)
    assert ndcg_at_k(retrieved, rel, k=4) == pytest.approx(dcg / idcg)

    docs = [{"price": 9_000_000}, {"price": 15_000_000}, {"price": None}]
    assert price_compliance_rate(docs, 0, 10_000_000, k=3) == pytest.approx(1 / 3)
    nested_docs = [
        {"_id": "1", "product": {"price": 9_000_000}},
        {"_id": "2", "product": {"price": 8_000_000}},
    ]
    assert price_compliance_rate(nested_docs, 5_000_000, 10_000_000, k=2) == pytest.approx(1.0)
    assert price_compliance_rate(docs, None, None, k=3) is None
    assert price_compliance_rate([], 0, 10_000_000, k=3) == 0.0

    assert percentile([], 50.0) == 0.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 50.0) == pytest.approx(25.0)
    assert percentile([10.0, 20.0, 30.0, 40.0], 95.0) == pytest.approx(38.5)


def test_benchmark_queries_structure() -> None:
    with BENCHMARK_QUERIES_PATH.open("r", encoding="utf-8") as fh:
        queries = json.load(fh)

    assert len(queries) == 60
    counts = {qtype: sum(1 for q in queries if q["type"] == qtype) for qtype in QUERY_TYPES}
    assert counts == {qtype: 15 for qtype in QUERY_TYPES}
    for q in queries:
        assert q["query"]
        assert isinstance(q["relevant_ids"], dict)


def test_evaluate_similarity_helpers() -> None:
    orthogonal = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    identical = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    single = np.array([[1.0, 0.0]], dtype=np.float32)

    assert calculate_ild_at_k(orthogonal) == pytest.approx(1.0)
    assert calculate_ild_at_k(identical) == pytest.approx(0.0)
    assert calculate_ild_at_k(single) == 0.0

    assert is_price_tier_relevant("Laptop", 10_000_000, "Laptop", 13_000_000, 0.35) is True
    assert is_price_tier_relevant("Laptop", 10_000_000, "Laptop", 15_000_000, 0.35) is False
    assert is_price_tier_relevant("Laptop", 10_000_000, "Điện thoại", 10_000_000, 0.35) is False
    assert is_price_tier_relevant("Laptop", None, "Laptop", 10_000_000, 0.35) is False
