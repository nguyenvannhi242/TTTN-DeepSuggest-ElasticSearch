"""Unit tests for retrieval fusion, MMR diversification, and Cross-Encoder reranking."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from backend.app.fusion import (
    cosine_similarity,
    mmr_diversify,
    reciprocal_rank_fusion,
    weighted_linear_fusion,
)
from backend.app.reranker import CrossEncoderReranker
from tests.conftest import FakeCrossEncoder


def test_cosine_similarity_edge_cases() -> None:
    assert cosine_similarity(None, [1.0, 0.0]) == 0.0
    assert cosine_similarity([1.0, 0.0], None) == 0.0
    assert cosine_similarity([], []) == 0.0
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0
    assert cosine_similarity([1.0, 2.0], [1.0]) == 0.0
    assert cosine_similarity([1.0, 2.0], [1.0, 2.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)


def test_reciprocal_rank_fusion_formula_dedup_tiebreak_and_explanation() -> None:
    bm25_hits = [
        {"_id": "b", "product": {"name": "Doc B"}, "score": 12.0},
        {"_id": "b", "product": {"name": "Doc B dup"}, "score": 11.0},  # duplicate must be ignored
        {"_id": "a", "product": {"name": "Doc A"}, "score": 10.0},
    ]
    knn_hits = [
        {"_id": "a", "product": {"name": "Doc A"}, "score": 0.9},
        {"_id": "c", "product": {"name": "Doc C"}, "score": 0.8},
    ]

    fused = reciprocal_rank_fusion(
        bm25_hits=bm25_hits,
        knn_hits=knn_hits,
        rrf_k=60,
        bm25_weight=1.0,
        knn_weight=1.0,
        top_k=10,
    )
    assert [item["_id"] for item in fused] == ["a", "b", "c"]

    by_id = {item["_id"]: item for item in fused}
    assert by_id["a"]["bm25_rank"] == 2
    assert by_id["a"]["knn_rank"] == 1
    assert by_id["a"]["score"] == pytest.approx(1.0 / 62 + 1.0 / 61)
    assert "Khớp từ khóa (#2) & ngữ nghĩa (#1)" == by_id["a"]["explanation"]

    assert by_id["b"]["bm25_rank"] == 1
    assert by_id["b"]["knn_rank"] is None
    assert by_id["b"]["score"] == pytest.approx(1.0 / 61)
    assert by_id["b"]["product"]["name"] == "Doc B"
    assert by_id["b"]["explanation"] == "Khớp từ khóa (#1)"

    assert by_id["c"]["bm25_rank"] is None
    assert by_id["c"]["knn_rank"] == 2
    assert by_id["c"]["explanation"] == "Khớp ngữ nghĩa (#2)"

    # Equal scores tie-break lexicographically by _id.
    tied = reciprocal_rank_fusion(
        bm25_hits=[{"_id": "z", "product": {}, "score": 1.0}],
        knn_hits=[{"_id": "a", "product": {}, "score": 1.0}],
        rrf_k=60,
        bm25_weight=1.0,
        knn_weight=1.0,
        top_k=5,
    )
    assert [item["_id"] for item in tied] == ["a", "z"]


def test_weighted_linear_fusion_minmax_equal_scores_and_alpha_bounds() -> None:
    bm25_hits = [
        {"_id": "d1", "product": {"name": "One"}, "score": 5.0},
        {"_id": "d2", "product": {"name": "Two"}, "score": 5.0},  # equal positive -> 1.0
    ]
    knn_hits = [
        {"_id": "d2", "product": {"name": "Two"}, "score": 0.9},
        {"_id": "d1", "product": {"name": "One"}, "score": 0.3},
    ]

    # alpha=0.5: d1 gets 0.5*1.0 + 0.5*0.0 = 0.5, d2 gets 0.5*1.0 + 0.5*1.0 = 1.0
    fused = weighted_linear_fusion(bm25_hits, knn_hits, alpha=0.5, top_k=5)
    assert [item["_id"] for item in fused] == ["d2", "d1"]
    assert fused[0]["score"] == pytest.approx(1.0)
    assert fused[1]["score"] == pytest.approx(0.5)

    # alpha > 1.0 is clamped to 1.0 (pure kNN).
    pure_knn = weighted_linear_fusion(bm25_hits, knn_hits, alpha=1.8, top_k=5)
    assert pure_knn[0]["_id"] == "d2"
    assert pure_knn[0]["score"] == pytest.approx(1.0)
    assert pure_knn[1]["score"] == pytest.approx(0.0)

    # alpha < 0.0 is clamped to 0.0 (pure BM25; equal scores tie-break by _id).
    pure_bm25 = weighted_linear_fusion(bm25_hits, knn_hits, alpha=-0.5, top_k=5)
    assert [item["_id"] for item in pure_bm25] == ["d1", "d2"]
    assert all(item["score"] == pytest.approx(1.0) for item in pure_bm25)


def test_mmr_diversify_vector_diversity_and_immutability() -> None:
    candidates: list[dict[str, Any]] = [
        {
            "_id": "a",
            "product": {"name": "Laptop A", "price": 15_000_000},
            "score": 0.95,
            "_vector": [1.0, 0.0, 0.0],
        },
        {
            "_id": "a_dup",
            "product": {"name": "Laptop A Clone", "price": 15_000_000},
            "score": 0.93,
            "_vector": [0.99, 0.01, 0.0],
        },
        {
            "_id": "b",
            "product": {"name": "Laptop B", "price": 15_000_000},
            "score": 0.90,
            "_vector": [0.0, 1.0, 0.0],
        },
    ]
    snapshot = copy.deepcopy(candidates)

    selected = mmr_diversify(
        candidates=candidates,
        query_vector=[1.0, 0.0, 0.0],
        k=2,
        lambda_mult=0.5,
    )
    assert [item["_id"] for item in selected] == ["a", "b"]
    assert all("_vector" not in item for item in selected)
    assert candidates == snapshot  # original input not mutated


def test_mmr_diversify_jaccard_fallback_and_price_proximity() -> None:
    candidates: list[dict[str, Any]] = [
        {"_id": "1", "product": {"name": "iphone 15 pro max", "price": 30_000_000}, "score": 0.90},
        {"_id": "2", "product": {"name": "iphone 15 pro max blue", "price": 30_000_000}, "score": 0.89},
        {"_id": "3", "product": {"name": "samsung galaxy s24 ultra", "price": 29_000_000}, "score": 0.86},
    ]
    diverse = mmr_diversify(candidates=candidates, query_vector=None, k=2, lambda_mult=0.5)
    assert [item["_id"] for item in diverse] == ["1", "3"]

    price_candidates: list[dict[str, Any]] = [
        {"_id": "far", "product": {"name": "Item Far", "price": 50_000_000}, "score": 0.88},
        {"_id": "near", "product": {"name": "Item Near", "price": 10_000_000}, "score": 0.85},
    ]
    ranked_by_price = mmr_diversify(
        candidates=price_candidates,
        query_vector=None,
        k=2,
        lambda_mult=1.0,
        reference_price=10_000_000,
        price_weight=0.3,
    )
    assert [item["_id"] for item in ranked_by_price] == ["near", "far"]


def test_cross_encoder_reranker_disabled_skips_load() -> None:
    reranker = CrossEncoderReranker(model_name="BAAI/bge-reranker-v2-m3", enabled=False)
    assert reranker.load() is False
    assert reranker.is_ready is False

    hits = [{"_id": "1", "product": {"name": "A"}, "score": 0.5}]
    assert reranker.rerank("query", hits, top_k=5) == hits


def test_cross_encoder_reranker_predict_and_explanation_update() -> None:
    reranker = CrossEncoderReranker(model_name="mock-reranker", enabled=True)
    fake_model = FakeCrossEncoder(scores=[0.1, 0.95])
    reranker.model = fake_model
    reranker.is_ready = True

    hits = [
        {
            "_id": "doc1",
            "product": {"name": "Laptop A", "category": "Laptop", "description": "Old rank 1"},
            "score": 0.8,
            "bm25_rank": 1,
            "knn_rank": 2,
            "explanation": "Khớp từ khóa (#1) & ngữ nghĩa (#2)",
        },
        {
            "_id": "doc2",
            "product": {"name": "Laptop B", "category": "Laptop", "description": "Better match"},
            "score": 0.6,
            "bm25_rank": None,
            "knn_rank": 1,
            "explanation": "Khớp ngữ nghĩa (#1)",
        },
    ]

    reranked = reranker.rerank("laptop văn phòng", hits, top_k=2)
    assert len(fake_model.predict_calls) == 1
    assert [item["_id"] for item in reranked] == ["doc2", "doc1"]
    assert reranked[0]["rerank_score"] == pytest.approx(0.95)
    assert reranked[0]["score"] == pytest.approx(0.95)
    assert reranked[0]["explanation"] == "Rerank AI · Khớp ngữ nghĩa (#1)"
    assert reranked[1]["explanation"] == "Rerank AI · Khớp từ khóa (#1) & ngữ nghĩa (#2)"


def test_cross_encoder_reranker_prediction_error_falls_back_gracefully() -> None:
    reranker = CrossEncoderReranker(model_name="mock-reranker", enabled=True)
    reranker.model = FakeCrossEncoder(error=RuntimeError("OOM"))
    reranker.is_ready = True

    hits = [
        {"_id": "first", "product": {"name": "One"}, "score": 0.9},
        {"_id": "second", "product": {"name": "Two"}, "score": 0.7},
    ]
    result = reranker.rerank("query", hits, top_k=1)
    assert [item["_id"] for item in result] == ["first"]
