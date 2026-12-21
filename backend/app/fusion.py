"""Pure Python/NumPy retrieval fusion, MMR diversification, and explanations.

This module intentionally has zero Elasticsearch dependency so ranking and
diversification logic can be unit-tested in isolation and reused across both
the API backend and offline evaluation scripts.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np


def _is_positive_number(value: Any) -> bool:
    """Return True if ``value`` is a finite positive int/float (excluding bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value) and value > 0


def _tokenize_name(name: Any) -> set[str]:
    """Split a product name into lowercase whitespace tokens."""
    if not isinstance(name, str) or not name.strip():
        return set()
    return set(name.lower().split())


def _jaccard_name_similarity(name_a: Any, name_b: Any) -> float:
    """Compute token Jaccard similarity between two product names."""
    tokens_a = _tokenize_name(name_a)
    tokens_b = _tokenize_name(name_b)
    if not tokens_a or not tokens_b:
        return 0.0
    union_size = len(tokens_a | tokens_b)
    if union_size == 0:
        return 0.0
    return len(tokens_a & tokens_b) / union_size


def _min_max_normalize(scores: dict[str, float]) -> dict[str, float]:
    """Min-Max normalize score values independently to ``[0.0, 1.0]``.

    If all scores are identical and strictly positive, they normalize to ``1.0``.
    If all scores are identical and ``<= 0``, they normalize to ``0.0``.
    """
    if not scores:
        return {}
    values = list(scores.values())
    min_score = min(values)
    max_score = max(values)
    span = max_score - min_score
    if span == 0.0:
        fill = 1.0 if max_score > 0.0 else 0.0
        return {doc_id: fill for doc_id in scores}
    return {doc_id: (score - min_score) / span for doc_id, score in scores.items()}


def _index_hits(hits: Sequence[dict[str, Any]]) -> dict[str, tuple[int, float, dict[str, Any]]]:
    """Map each unique ``_id`` to ``(1-based rank, raw score, product dict)``."""
    indexed: dict[str, tuple[int, float, dict[str, Any]]] = {}
    rank = 1
    for hit in hits:
        doc_id = str(hit["_id"])
        if doc_id in indexed:
            continue
        raw_score = hit.get("score")
        score = float(raw_score) if raw_score is not None else 0.0
        product = dict(hit.get("product") or {})
        indexed[doc_id] = (rank, score, product)
        rank += 1
    return indexed


def build_match_explanation(
    bm25_rank: int | None,
    knn_rank: int | None,
    rerank_score: float | None = None,
) -> str:
    """Build a concise Vietnamese label explaining why a product matched."""
    if bm25_rank is not None and knn_rank is not None:
        base = f"Khớp từ khóa (#{bm25_rank}) & ngữ nghĩa (#{knn_rank})"
    elif bm25_rank is not None:
        base = f"Khớp từ khóa (#{bm25_rank})"
    elif knn_rank is not None:
        base = f"Khớp ngữ nghĩa (#{knn_rank})"
    else:
        base = "Lọc theo tiêu chí"

    if rerank_score is not None:
        return f"Rerank AI · {base}"
    return base


def build_recommendation_explanation(
    similarity_score: float,
    same_category: bool,
    reference_price: float | None,
    candidate_price: float | None,
) -> str:
    """Build a concise Vietnamese label explaining a similar-item recommendation."""
    if similarity_score >= 0.85:
        parts = ["Rất tương đồng ngữ nghĩa"]
    elif similarity_score >= 0.70:
        parts = ["Tương đồng ngữ nghĩa cao"]
    else:
        parts = ["Gợi ý theo ngữ nghĩa"]

    if same_category:
        parts.append("cùng danh mục")

    if _is_positive_number(reference_price) and _is_positive_number(candidate_price):
        ref = float(reference_price)
        cand = float(candidate_price)
        diff_ratio = abs(cand - ref) / max(ref, cand)
        if diff_ratio <= 0.20:
            parts.append("cùng tầm giá")
        elif cand < ref:
            parts.append("giá tiết kiệm hơn")
        elif diff_ratio <= 0.50:
            parts.append("phân khúc gần kề")

    return " · ".join(parts)


def cosine_similarity(
    vec_a: Sequence[float] | np.ndarray | None,
    vec_b: Sequence[float] | np.ndarray | None,
) -> float:
    """Compute safe cosine similarity between two numeric vectors.

    Returns ``0.0`` for ``None``, empty, mismatched-length, or zero-norm vectors.
    """
    if vec_a is None or vec_b is None:
        return 0.0
    if len(vec_a) == 0 or len(vec_b) == 0 or len(vec_a) != len(vec_b):
        return 0.0

    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0 or not math.isfinite(norm_a) or not math.isfinite(norm_b):
        return 0.0
    sim = float(np.dot(a, b) / (norm_a * norm_b))
    return sim if math.isfinite(sim) else 0.0


def reciprocal_rank_fusion(
    bm25_hits: Sequence[dict[str, Any]],
    knn_hits: Sequence[dict[str, Any]],
    rrf_k: int = 60,
    bm25_weight: float = 1.0,
    knn_weight: float = 1.0,
    top_k: int = 20,
) -> list[dict[str, Any]]:
    """Fuse BM25 and kNN hit lists using weighted Reciprocal Rank Fusion (RRF).

    Score formula per document:
    ``bm25_weight / (rrf_k + bm25_rank) + knn_weight / (rrf_k + knn_rank)``.
    """
    if top_k <= 0:
        return []

    bm25_map = _index_hits(bm25_hits)
    knn_map = _index_hits(knn_hits)
    all_ids = set(bm25_map) | set(knn_map)

    fused: list[dict[str, Any]] = []
    for doc_id in all_ids:
        bm25_entry = bm25_map.get(doc_id)
        knn_entry = knn_map.get(doc_id)

        bm25_rank = bm25_entry[0] if bm25_entry is not None else None
        bm25_score = bm25_entry[1] if bm25_entry is not None else None
        knn_rank = knn_entry[0] if knn_entry is not None else None
        knn_score = knn_entry[1] if knn_entry is not None else None

        score = 0.0
        if bm25_rank is not None:
            score += bm25_weight / (rrf_k + bm25_rank)
        if knn_rank is not None:
            score += knn_weight / (rrf_k + knn_rank)

        product = bm25_entry[2] if bm25_entry is not None else knn_entry[2]  # type: ignore[index]
        fused.append(
            {
                "_id": doc_id,
                "product": product,
                "score": float(score),
                "bm25_rank": bm25_rank,
                "knn_rank": knn_rank,
                "bm25_score": bm25_score,
                "knn_score": knn_score,
                "rerank_score": None,
                "explanation": build_match_explanation(bm25_rank, knn_rank, rerank_score=None),
            }
        )

    fused.sort(key=lambda item: (-item["score"], item["_id"]))
    return fused[:top_k]


def weighted_linear_fusion(
    bm25_hits: Sequence[dict[str, Any]],
    knn_hits: Sequence[dict[str, Any]],
    alpha: float = 0.55,
    top_k: int = 20,
) -> list[dict[str, Any]]:
    """Fuse BM25 and kNN hit lists using Min-Max normalized weighted linear blend.

    Score formula per document:
    ``(1 - alpha) * norm_bm25 + alpha * norm_knn``.
    """
    if top_k <= 0:
        return []

    alpha_clamped = max(0.0, min(1.0, float(alpha)))
    bm25_map = _index_hits(bm25_hits)
    knn_map = _index_hits(knn_hits)

    norm_bm25 = _min_max_normalize({doc_id: entry[1] for doc_id, entry in bm25_map.items()})
    norm_knn = _min_max_normalize({doc_id: entry[1] for doc_id, entry in knn_map.items()})
    all_ids = set(bm25_map) | set(knn_map)

    fused: list[dict[str, Any]] = []
    for doc_id in all_ids:
        bm25_entry = bm25_map.get(doc_id)
        knn_entry = knn_map.get(doc_id)

        bm25_rank = bm25_entry[0] if bm25_entry is not None else None
        bm25_score = bm25_entry[1] if bm25_entry is not None else None
        knn_rank = knn_entry[0] if knn_entry is not None else None
        knn_score = knn_entry[1] if knn_entry is not None else None

        score = (1.0 - alpha_clamped) * norm_bm25.get(doc_id, 0.0) + alpha_clamped * norm_knn.get(
            doc_id, 0.0
        )

        product = bm25_entry[2] if bm25_entry is not None else knn_entry[2]  # type: ignore[index]
        fused.append(
            {
                "_id": doc_id,
                "product": product,
                "score": float(score),
                "bm25_rank": bm25_rank,
                "knn_rank": knn_rank,
                "bm25_score": bm25_score,
                "knn_score": knn_score,
                "rerank_score": None,
                "explanation": build_match_explanation(bm25_rank, knn_rank, rerank_score=None),
            }
        )

    fused.sort(key=lambda item: (-item["score"], item["_id"]))
    return fused[:top_k]


def _candidate_similarity(cand_a: dict[str, Any], cand_b: dict[str, Any]) -> float:
    """Measure redundancy between two MMR candidates via cosine or token Jaccard."""
    vec_a = cand_a.get("_vector")
    vec_b = cand_b.get("_vector")
    if vec_a is not None and vec_b is not None and len(vec_a) > 0 and len(vec_b) > 0:
        return cosine_similarity(vec_a, vec_b)
    name_a = (cand_a.get("product") or {}).get("name")
    name_b = (cand_b.get("product") or {}).get("name")
    return _jaccard_name_similarity(name_a, name_b)


def mmr_diversify(
    candidates: Sequence[dict[str, Any]],
    query_vector: Sequence[float] | np.ndarray | None,
    k: int = 5,
    lambda_mult: float = 0.75,
    reference_price: float | None = None,
    price_weight: float = 0.15,
) -> list[dict[str, Any]]:
    """Select diverse, relevant recommendations using Maximal Marginal Relevance.

    Each candidate dict contains ``_id``, ``product``, ``score``, and optionally
    ``_vector``. Internal ``_vector`` keys are stripped from returned items.
    """
    if not candidates or k <= 0:
        return []

    lam = max(0.0, min(1.0, float(lambda_mult)))
    p_weight = max(0.0, min(1.0, float(price_weight)))
    has_ref_price = _is_positive_number(reference_price)

    relevances: list[float] = []
    for cand in candidates:
        raw_score = cand.get("score")
        if raw_score is not None:
            sim = float(raw_score)
        else:
            sim = cosine_similarity(query_vector, cand.get("_vector"))

        cand_price = (cand.get("product") or {}).get("price")
        if has_ref_price and _is_positive_number(cand_price):
            ref = float(reference_price)  # type: ignore[arg-type]
            price = float(cand_price)
            price_sim = max(0.0, 1.0 - abs(price - ref) / max(ref, price))
            rel = (1.0 - p_weight) * sim + p_weight * price_sim
        else:
            rel = sim
        relevances.append(rel)

    target_k = min(k, len(candidates))
    remaining = list(range(len(candidates)))
    selected_indices: list[int] = []

    while remaining and len(selected_indices) < target_k:
        best_idx: int | None = None
        best_mmr = -math.inf
        best_doc_id = ""

        for idx in remaining:
            rel = relevances[idx]
            if not selected_indices:
                mmr_score = rel
            else:
                max_redundancy = max(
                    _candidate_similarity(candidates[idx], candidates[sel_idx])
                    for sel_idx in selected_indices
                )
                mmr_score = lam * rel - (1.0 - lam) * max_redundancy

            doc_id = str(candidates[idx].get("_id", ""))
            if (
                best_idx is None
                or mmr_score > best_mmr
                or (mmr_score == best_mmr and doc_id < best_doc_id)
            ):
                best_idx = idx
                best_mmr = mmr_score
                best_doc_id = doc_id

        if best_idx is None:
            break
        selected_indices.append(best_idx)
        remaining.remove(best_idx)

    output: list[dict[str, Any]] = []
    for idx in selected_indices:
        cleaned = {key: val for key, val in candidates[idx].items() if key != "_vector"}
        if "product" in cleaned and isinstance(cleaned["product"], dict):
            cleaned["product"] = dict(cleaned["product"])
        output.append(cleaned)
    return output
