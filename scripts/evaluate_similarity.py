"""Evaluate product-to-product recommendation quality in offline or ES 8.x mode.

Fixes two issues from the original evaluator:
1. ES 8.x kNN filter placement: ``must_not: [{"ids": ...}]`` is placed inside
   ``knn["filter"]`` instead of top-level ``query`` so HNSW pre-filters properly.
2. Circular category-only evaluation: retains Category-Only P@K/mAP@K strictly
   as a baseline reference (flagged as susceptible to category leakage when
   category names are embedded) and adds:
   - Price-Tier Relevance (same category AND candidate price within ±35%)
   - Intra-List Diversity (ILD@K: average pairwise cosine distance)
   - Catalog Coverage (fraction of unique catalog items recommended >= 1 time)
   - Optional Maximal Marginal Relevance (MMR) diversification comparison.

Examples:
    python scripts/evaluate_similarity.py --offline-json data/mock_products_with_embedding.json --limit 200
    python scripts/evaluate_similarity.py --offline-json data/mock_products_with_embedding.json --diversify --output-json eval/results/similarity_report.json
    python scripts/evaluate_similarity.py --es --k 5 --limit 100
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

DEFAULT_ES_HOST = os.getenv("ELASTICSEARCH_HOST", "http://localhost:9200")
DEFAULT_INDEX_NAME = os.getenv("INDEX_NAME", "products")
DEFAULT_TOP_K = 5
DEFAULT_PRICE_TOLERANCE = 0.35
DEFAULT_MMR_LAMBDA = 0.7
DEFAULT_SEED = 42

CATEGORY_LEAKAGE_NOTE = (
    "Category-Only Baseline (note: susceptible to category leakage if category is embedded)."
)


def _configure_utf8_stdout() -> None:
    """Avoid UnicodeEncodeError on Windows cp1252 terminals."""
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError, ValueError):
            return


def is_valid_price(value: Any) -> float | None:
    """Return a positive float price, or ``None`` if missing/invalid."""
    if value is None or isinstance(value, bool):
        return None
    try:
        price = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(price) or price <= 0:
        return None
    return price


def is_price_tier_relevant(
    query_category: str | None,
    query_price: float | None,
    cand_category: str | None,
    cand_price: float | None,
    tolerance: float,
) -> bool:
    """Return True if candidate shares category and price is within ±tolerance."""
    if not query_category or cand_category != query_category:
        return False
    if query_price is None or cand_price is None:
        return False
    return abs(cand_price - query_price) / query_price <= tolerance


def normalize_vectors(matrix: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization safe against zero-norm vectors."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    return matrix / safe_norms


def calculate_ap_at_k(
    actual_relevant_set: set[str],
    predicted_reco_ids: list[str],
    k: int,
) -> float:
    """Compute Average Precision at K without external metric libraries."""
    if not actual_relevant_set or not predicted_reco_ids or k <= 0:
        return 0.0

    ap = 0.0
    relevant_hits = 0
    for rank_idx, reco_id in enumerate(predicted_reco_ids[:k]):
        if reco_id in actual_relevant_set:
            relevant_hits += 1
            ap += relevant_hits / (rank_idx + 1)

    if relevant_hits == 0:
        return 0.0
    return ap / min(len(actual_relevant_set), k)


def calculate_ild_at_k(unit_vectors: np.ndarray) -> float:
    """Compute Intra-List Diversity: mean pairwise cosine distance ``1 - cos(v_i, v_j)``."""
    count = unit_vectors.shape[0]
    if count < 2:
        return 0.0

    sim_matrix = np.clip(unit_vectors @ unit_vectors.T, -1.0, 1.0)
    iu, ju = np.triu_indices(count, k=1)
    pairwise_distances = 1.0 - sim_matrix[iu, ju]
    return float(np.mean(pairwise_distances))


def select_mmr(
    candidate_indices: list[int],
    candidate_scores: dict[int, float],
    unit_matrix: np.ndarray,
    k: int,
    mmr_lambda: float,
) -> list[int]:
    """Greedy Maximal Marginal Relevance (MMR) selection over a candidate pool."""
    if len(candidate_indices) <= k:
        return candidate_indices[:k]

    remaining = list(candidate_indices)
    selected: list[int] = []

    # First item is always the highest-similarity candidate.
    first = max(remaining, key=lambda idx: candidate_scores[idx])
    selected.append(first)
    remaining.remove(first)

    while len(selected) < k and remaining:
        sel_vecs = unit_matrix[selected]  # (m, d)
        rem_vecs = unit_matrix[remaining]  # (r, d)
        max_sim_to_selected = np.max(rem_vecs @ sel_vecs.T, axis=1)

        best_pos = 0
        best_mmr = float("-inf")
        for pos, idx in enumerate(remaining):
            rel = candidate_scores[idx]
            div = float(max_sim_to_selected[pos])
            mmr_score = mmr_lambda * rel - (1.0 - mmr_lambda) * div
            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_pos = pos

        chosen = remaining.pop(best_pos)
        selected.append(chosen)

    return selected


def stratified_sample_indices(
    products: list[dict[str, Any]],
    limit: int | None,
    seed: int,
) -> list[int]:
    """Deterministically sample up to ``limit`` products proportionally by category."""
    n = len(products)
    if limit is None or limit <= 0 or limit >= n:
        return list(range(n))

    rng = random.Random(seed)
    by_cat: dict[str, list[int]] = collections.defaultdict(list)
    for idx, prod in enumerate(products):
        by_cat[str(prod.get("category") or "__none__")].append(idx)

    for indices in by_cat.values():
        rng.shuffle(indices)

    # Proportional allocation with at least 1 item per category (when limit allows).
    selected: list[int] = []
    remainders: list[tuple[float, str]] = []
    taken: dict[str, int] = {}

    for cat, indices in sorted(by_cat.items()):
        exact = (len(indices) / n) * limit
        base = min(len(indices), int(exact))
        if base == 0 and len(indices) > 0 and len(by_cat) <= limit:
            base = 1
        taken[cat] = base
        selected.extend(indices[:base])
        remainders.append((exact - base, cat))

    # Fill remaining slots or trim overshoot deterministically.
    if len(selected) < limit:
        remainders.sort(key=lambda item: (-item[0], item[1]))
        pool_exhausted = False
        while len(selected) < limit and not pool_exhausted:
            pool_exhausted = True
            for _, cat in remainders:
                if len(selected) >= limit:
                    break
                cur = taken[cat]
                if cur < len(by_cat[cat]):
                    selected.append(by_cat[cat][cur])
                    taken[cat] = cur + 1
                    pool_exhausted = False
    elif len(selected) > limit:
        rng.shuffle(selected)
        selected = selected[:limit]

    selected.sort()
    return selected


def build_category_index(products: list[dict[str, Any]]) -> dict[str, set[str]]:
    """Map category -> set of product IDs."""
    by_cat: dict[str, set[str]] = collections.defaultdict(set)
    for p in products:
        cat = p.get("category")
        pid = p.get("_id")
        if cat and pid:
            by_cat[str(cat)].add(str(pid))
    return by_cat


def build_price_tier_index(
    products: list[dict[str, Any]],
) -> dict[str, list[tuple[str, float]]]:
    """Map category -> list of ``(product_id, price)`` for valid-priced items."""
    by_cat: dict[str, list[tuple[str, float]]] = collections.defaultdict(list)
    for p in products:
        cat = p.get("category")
        pid = p.get("_id")
        price = is_valid_price(p.get("price"))
        if cat and pid and price is not None:
            by_cat[str(cat)].append((str(pid), price))
    return by_cat


def finalize_metrics(
    *,
    label: str,
    k: int,
    price_tolerance: float,
    catalog_size: int,
    evaluated_count: int,
    price_eligible_count: int,
    sum_cosine: float,
    sum_cat_p: float,
    sum_cat_ap: float,
    sum_price_p: float,
    sum_price_ap: float,
    sum_ild: float,
    ild_count: int,
    recommended_ids: set[str],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Package aggregated recommendation metrics into a JSON-serializable dict."""
    avg_cosine = sum_cosine / evaluated_count if evaluated_count else 0.0
    cat_p = sum_cat_p / evaluated_count if evaluated_count else 0.0
    cat_map = sum_cat_ap / evaluated_count if evaluated_count else 0.0
    price_p = sum_price_p / price_eligible_count if price_eligible_count else 0.0
    price_map = sum_price_ap / price_eligible_count if price_eligible_count else 0.0
    avg_ild = sum_ild / ild_count if ild_count else 0.0
    coverage = len(recommended_ids) / catalog_size if catalog_size else 0.0

    result: dict[str, Any] = {
        "method": label,
        "k": k,
        "catalog_size": catalog_size,
        "evaluated_count": evaluated_count,
        "avg_cosine": round(avg_cosine, 6),
        "category_baseline": {
            "note": CATEGORY_LEAKAGE_NOTE,
            "precision_at_k": round(cat_p, 6),
            "map_at_k": round(cat_map, 6),
        },
        "price_tier": {
            "tolerance": price_tolerance,
            "eligible_count": price_eligible_count,
            "precision_at_k": round(price_p, 6),
            "map_at_k": round(price_map, 6),
        },
        "diversity": {
            "avg_ild_at_k": round(avg_ild, 6),
            "evaluated_lists": ild_count,
        },
        "coverage": {
            "unique_recommended": len(recommended_ids),
            "catalog_size": catalog_size,
            "catalog_coverage": round(coverage, 6),
        },
    }
    if extra:
        result.update(extra)
    return result


def score_single_query(
    *,
    query_id: str,
    query_cat: str,
    query_price: float | None,
    recommendations: list[dict[str, Any]],
    reco_vectors: np.ndarray | None,
    cat_index: dict[str, set[str]],
    price_index: dict[str, list[tuple[str, float]]],
    k: int,
    price_tolerance: float,
) -> dict[str, Any]:
    """Compute per-query recommendation metrics for one evaluated product."""
    if not recommendations:
        return {
            "avg_cosine": 0.0,
            "cat_p": 0.0,
            "cat_ap": 0.0,
            "price_eligible": False,
            "price_p": 0.0,
            "price_ap": 0.0,
            "ild": None,
            "reco_ids": [],
        }

    reco_ids = [str(r["_id"]) for r in recommendations[:k]]
    cosines = [float(r["cosine"]) for r in recommendations[:k]]
    avg_cosine = sum(cosines) / len(cosines)

    # Category-Only Baseline
    cat_hits = sum(1 for r in recommendations[:k] if r.get("category") == query_cat)
    cat_p = cat_hits / k
    cat_rel_set = cat_index.get(query_cat, set()) - {query_id}
    cat_ap = calculate_ap_at_k(cat_rel_set, reco_ids, k)

    # Price-Tier Relevance (same category AND within ±price_tolerance)
    price_eligible = False
    price_p = 0.0
    price_ap = 0.0
    if query_price is not None:
        price_rel_set = {
            pid
            for pid, price in price_index.get(query_cat, [])
            if pid != query_id and abs(price - query_price) / query_price <= price_tolerance
        }
        if price_rel_set:
            price_eligible = True
            price_hits = sum(1 for rid in reco_ids if rid in price_rel_set)
            price_p = price_hits / k
            price_ap = calculate_ap_at_k(price_rel_set, reco_ids, k)

    # Intra-List Diversity (ILD@K)
    ild: float | None = None
    if reco_vectors is not None and reco_vectors.shape[0] >= 2:
        ild = calculate_ild_at_k(reco_vectors)

    return {
        "avg_cosine": avg_cosine,
        "cat_p": cat_p,
        "cat_ap": cat_ap,
        "price_eligible": price_eligible,
        "price_p": price_p,
        "price_ap": price_ap,
        "ild": ild,
        "reco_ids": reco_ids,
    }


def _accumulate(acc: dict[str, Any], metrics: dict[str, Any]) -> None:
    acc["evaluated_count"] += 1
    acc["sum_cosine"] += metrics["avg_cosine"]
    acc["sum_cat_p"] += metrics["cat_p"]
    acc["sum_cat_ap"] += metrics["cat_ap"]
    if metrics["price_eligible"]:
        acc["price_eligible_count"] += 1
        acc["sum_price_p"] += metrics["price_p"]
        acc["sum_price_ap"] += metrics["price_ap"]
    if metrics["ild"] is not None:
        acc["ild_count"] += 1
        acc["sum_ild"] += metrics["ild"]
    acc["recommended_ids"].update(metrics["reco_ids"])


def _new_accumulator() -> dict[str, Any]:
    return {
        "evaluated_count": 0,
        "price_eligible_count": 0,
        "sum_cosine": 0.0,
        "sum_cat_p": 0.0,
        "sum_cat_ap": 0.0,
        "sum_price_p": 0.0,
        "sum_price_ap": 0.0,
        "sum_ild": 0.0,
        "ild_count": 0,
        "recommended_ids": set(),
    }


# ---------------------------------------------------------------------------
# Offline Mode (exact NumPy cosine similarity)
# ---------------------------------------------------------------------------

def load_offline_products(json_path: Path) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Load products with embeddings from a JSON file and normalize vectors."""
    if not json_path.exists():
        raise FileNotFoundError(f"Offline JSON not found: {json_path}")

    with json_path.open("r", encoding="utf-8") as fh:
        raw_items = json.load(fh)

    if not isinstance(raw_items, list):
        raise TypeError(f"Expected a JSON list in {json_path}, got {type(raw_items).__name__}")

    products: list[dict[str, Any]] = []
    vectors: list[list[float]] = []

    for item in raw_items:
        pid = item.get("_id") or item.get("id")
        vec = item.get("product_embedding") or item.get("embedding")
        cat = item.get("category")
        if pid is None or not cat or not isinstance(vec, list) or not vec:
            continue
        price = is_valid_price(item.get("price"))
        if price is None:
            price = is_valid_price(item.get("price_value"))
        products.append(
            {
                "_id": str(pid),
                "name": item.get("name", ""),
                "category": str(cat),
                "price": price,
            }
        )
        vectors.append(vec)

    if not products:
        raise ValueError(f"No valid products with embeddings found in {json_path}")

    matrix = np.asarray(vectors, dtype=np.float32)
    unit_matrix = normalize_vectors(matrix)
    return products, unit_matrix


def run_offline_eval(
    *,
    json_path: Path,
    k: int,
    limit: int | None,
    price_tolerance: float,
    diversify: bool,
    mmr_lambda: float,
    seed: int,
) -> list[dict[str, Any]]:
    """Run exact cosine recommendation evaluation completely offline using NumPy."""
    print(f"Loading offline embeddings from: {json_path}")
    products, unit_matrix = load_offline_products(json_path)
    n_total = len(products)
    print(f"Loaded {n_total} products with {unit_matrix.shape[1]}-dim embeddings.")

    cat_index = build_category_index(products)
    price_index = build_price_tier_index(products)
    sample_indices = stratified_sample_indices(products, limit, seed)
    print(
        f"Evaluating Top-{k} for {len(sample_indices)} products "
        f"(price tolerance=±{int(price_tolerance * 100)}%, seed={seed})..."
    )

    pool_size = min(n_total - 1, max(k * 5, 25))
    acc_base = _new_accumulator()
    acc_mmr = _new_accumulator() if diversify else None

    for q_idx in tqdm(sample_indices, desc="Offline eval"):
        q_prod = products[q_idx]
        q_id = q_prod["_id"]
        q_cat = q_prod["category"]
        q_price = q_prod["price"]

        sims = unit_matrix @ unit_matrix[q_idx]
        sims[q_idx] = -np.inf  # Exclude self

        # Partial sort for fast top pool selection
        fetch_n = pool_size if diversify else min(n_total - 1, k)
        top_part = np.argpartition(sims, -fetch_n)[-fetch_n:]
        top_sorted = top_part[np.argsort(-sims[top_part])]

        base_idxs = [int(i) for i in top_sorted[:k]]
        base_recos = [
            {
                "_id": products[i]["_id"],
                "category": products[i]["category"],
                "price": products[i]["price"],
                "cosine": float(np.clip(sims[i], -1.0, 1.0)),
            }
            for i in base_idxs
        ]
        base_metrics = score_single_query(
            query_id=q_id,
            query_cat=q_cat,
            query_price=q_price,
            recommendations=base_recos,
            reco_vectors=unit_matrix[base_idxs],
            cat_index=cat_index,
            price_index=price_index,
            k=k,
            price_tolerance=price_tolerance,
        )
        _accumulate(acc_base, base_metrics)

        if acc_mmr is not None:
            pool_idxs = [int(i) for i in top_sorted]
            pool_scores = {i: float(np.clip(sims[i], -1.0, 1.0)) for i in pool_idxs}
            mmr_idxs = select_mmr(pool_idxs, pool_scores, unit_matrix, k, mmr_lambda)
            mmr_recos = [
                {
                    "_id": products[i]["_id"],
                    "category": products[i]["category"],
                    "price": products[i]["price"],
                    "cosine": pool_scores[i],
                }
                for i in mmr_idxs
            ]
            mmr_metrics = score_single_query(
                query_id=q_id,
                query_cat=q_cat,
                query_price=q_price,
                recommendations=mmr_recos,
                reco_vectors=unit_matrix[mmr_idxs],
                cat_index=cat_index,
                price_index=price_index,
                k=k,
                price_tolerance=price_tolerance,
            )
            _accumulate(acc_mmr, mmr_metrics)

    reports = [
        finalize_metrics(
            label="Cosine Top-K (Offline)",
            k=k,
            price_tolerance=price_tolerance,
            catalog_size=n_total,
            **acc_base,
            extra={"mode": "offline", "source": str(json_path)},
        )
    ]
    if acc_mmr is not None:
        reports.append(
            finalize_metrics(
                label=f"MMR Top-K (lambda={mmr_lambda:.2f})",
                k=k,
                price_tolerance=price_tolerance,
                catalog_size=n_total,
                **acc_mmr,
                extra={
                    "mode": "offline",
                    "source": str(json_path),
                    "mmr_lambda": mmr_lambda,
                    "candidate_pool": pool_size,
                },
            )
        )
    return reports


# ---------------------------------------------------------------------------
# Live Elasticsearch 8.x Mode
# ---------------------------------------------------------------------------

def connect_es(es_host: str) -> Any:
    """Connect to Elasticsearch (imported lazily so offline mode needs no ES package)."""
    try:
        from elasticsearch import Elasticsearch  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "The 'elasticsearch' package is required for --es mode. "
            "Install it or run with --offline-json."
        ) from exc

    es = Elasticsearch(hosts=[es_host], verify_certs=False, ssl_show_warn=False)
    if not es.ping():
        raise ConnectionError(f"Failed to ping Elasticsearch at {es_host}")
    print(f"Connected to Elasticsearch at {es_host}")
    return es


def get_all_products_with_embedding(es: Any, index_name: str) -> list[dict[str, Any]]:
    """Fetch product metadata and embeddings from Elasticsearch via scroll."""
    from elasticsearch import NotFoundError  # type: ignore[import-untyped]

    print(f"Loading products and embeddings from ES index '{index_name}'...")
    all_hits: list[dict[str, Any]] = []
    resp = es.search(
        index=index_name,
        query={"match_all": {}},
        scroll="2m",
        size=100,
        _source_includes=["id", "name", "category", "price", "product_embedding"],
    )
    scroll_id = resp["_scroll_id"]
    all_hits.extend(resp["hits"]["hits"])

    while resp["hits"]["hits"]:
        resp = es.scroll(scroll_id=scroll_id, scroll="2m")
        scroll_id = resp["_scroll_id"]
        all_hits.extend(resp["hits"]["hits"])

    try:
        es.clear_scroll(scroll_id=scroll_id)
    except NotFoundError:
        pass

    products: list[dict[str, Any]] = []
    for hit in all_hits:
        src = hit.get("_source", {})
        vec = src.get("product_embedding")
        cat = src.get("category")
        if not vec or not cat:
            continue
        products.append(
            {
                "_id": str(hit["_id"]),
                "name": src.get("name", ""),
                "category": str(cat),
                "price": is_valid_price(src.get("price")),
                "product_embedding": vec,
            }
        )
    print(f"Loaded {len(products)} valid products from ES.")
    return products


def find_similar_for_eval(
    es: Any,
    index_name: str,
    query_vector: list[float],
    exclude_doc_id: str,
    k: int,
    num_candidates: int = 50,
) -> list[dict[str, Any]]:
    """Find top-k similar products using ES 8.x kNN with pre-filter inside ``knn['filter']``."""
    knn_query = {
        "field": "product_embedding",
        "query_vector": query_vector,
        "k": k,
        "num_candidates": max(num_candidates, k * 10),
        "filter": {
            "bool": {
                "must_not": [
                    {"ids": {"values": [str(exclude_doc_id)]}},
                ]
            }
        },
    }

    res = es.search(
        index=index_name,
        knn=knn_query,
        size=k,
        _source_includes=["category", "price", "product_embedding"],
    )

    results: list[dict[str, Any]] = []
    for hit in res["hits"]["hits"]:
        src = hit.get("_source", {})
        es_score = float(hit.get("_score", 0.0))
        # ES cosine similarity score is (1 + cos) / 2 in [0, 1]
        cosine_sim = max(-1.0, min(1.0, (es_score * 2.0) - 1.0))
        results.append(
            {
                "_id": str(hit["_id"]),
                "category": src.get("category"),
                "price": is_valid_price(src.get("price")),
                "cosine": cosine_sim,
                "product_embedding": src.get("product_embedding"),
            }
        )
    return results


def _unit_vecs_from_recos(recos: list[dict[str, Any]]) -> np.ndarray | None:
    vecs = [r["product_embedding"] for r in recos if isinstance(r.get("product_embedding"), list) and r["product_embedding"]]
    if len(vecs) < 2:
        return None
    return normalize_vectors(np.asarray(vecs, dtype=np.float32))


def run_es_eval(
    *,
    es_host: str,
    index_name: str,
    k: int,
    limit: int | None,
    price_tolerance: float,
    diversify: bool,
    mmr_lambda: float,
    seed: int,
) -> list[dict[str, Any]]:
    """Run recommendation evaluation against live Elasticsearch 8.x index."""
    es = connect_es(es_host)
    products = get_all_products_with_embedding(es, index_name)
    if not products:
        raise RuntimeError(f"No valid products found in ES index '{index_name}'.")

    cat_index = build_category_index(products)
    price_index = build_price_tier_index(products)
    sample_indices = stratified_sample_indices(products, limit, seed)
    pool_size = max(k * 5, 25) if diversify else k

    acc_base = _new_accumulator()
    acc_mmr = _new_accumulator() if diversify else None

    print(
        f"Evaluating Top-{k} via ES 8.x kNN for {len(sample_indices)} products "
        f"(price tolerance=±{int(price_tolerance * 100)}%)..."
    )

    for idx in tqdm(sample_indices, desc="ES kNN eval"):
        product = products[idx]
        q_id = product["_id"]
        q_cat = product["category"]
        q_price = product["price"]
        q_vec = product["product_embedding"]

        try:
            pool_recos = find_similar_for_eval(
                es,
                index_name,
                q_vec,
                exclude_doc_id=q_id,
                k=pool_size,
                num_candidates=max(50, pool_size * 4),
            )
        except Exception as exc:  # noqa: BLE001 - continue evaluating remaining items on ES query error
            print(f"Warning: ES kNN query failed for {q_id}: {exc}")
            pool_recos = []

        base_recos = pool_recos[:k]
        base_metrics = score_single_query(
            query_id=q_id,
            query_cat=q_cat,
            query_price=q_price,
            recommendations=base_recos,
            reco_vectors=_unit_vecs_from_recos(base_recos),
            cat_index=cat_index,
            price_index=price_index,
            k=k,
            price_tolerance=price_tolerance,
        )
        _accumulate(acc_base, base_metrics)

        if acc_mmr is not None:
            pool_unit = _unit_vecs_from_recos(pool_recos)
            if pool_unit is not None and len(pool_recos) == pool_unit.shape[0]:
                cand_idxs = list(range(len(pool_recos)))
                cand_scores = {i: pool_recos[i]["cosine"] for i in cand_idxs}
                mmr_idxs = select_mmr(cand_idxs, cand_scores, pool_unit, k, mmr_lambda)
                mmr_recos = [pool_recos[i] for i in mmr_idxs]
                mmr_vecs = pool_unit[mmr_idxs]
            else:
                mmr_recos = base_recos
                mmr_vecs = _unit_vecs_from_recos(mmr_recos)

            mmr_metrics = score_single_query(
                query_id=q_id,
                query_cat=q_cat,
                query_price=q_price,
                recommendations=mmr_recos,
                reco_vectors=mmr_vecs,
                cat_index=cat_index,
                price_index=price_index,
                k=k,
                price_tolerance=price_tolerance,
            )
            _accumulate(acc_mmr, mmr_metrics)

    reports = [
        finalize_metrics(
            label="ES 8.x kNN Top-K",
            k=k,
            price_tolerance=price_tolerance,
            catalog_size=len(products),
            **acc_base,
            extra={"mode": "es", "es_host": es_host, "index": index_name},
        )
    ]
    if acc_mmr is not None:
        reports.append(
            finalize_metrics(
                label=f"ES 8.x kNN + MMR (lambda={mmr_lambda:.2f})",
                k=k,
                price_tolerance=price_tolerance,
                catalog_size=len(products),
                **acc_mmr,
                extra={
                    "mode": "es",
                    "es_host": es_host,
                    "index": index_name,
                    "mmr_lambda": mmr_lambda,
                    "candidate_pool": pool_size,
                },
            )
        )
    return reports


# ---------------------------------------------------------------------------
# Reporting & CLI
# ---------------------------------------------------------------------------

def print_report(reports: list[dict[str, Any]]) -> None:
    """Print a structured console summary (with comparison table if multiple runs)."""
    k = reports[0]["k"]
    tol_pct = round(reports[0]["price_tier"]["tolerance"] * 100)

    print("\n" + "=" * 78)
    print(f"SIMILARITY / RECOMMENDATION EVALUATION REPORT (K={k})")
    print("=" * 78)
    print(f"Note: {CATEGORY_LEAKAGE_NOTE}")
    print("-" * 78)

    header = (
        f"{'Method':<32} {'Cosine':>7} {'Cat P@K':>8} {'Cat mAP':>8} "
        f"{'Price P@K':>9} {'Price mAP':>9} {'ILD@K':>7} {'Cov%':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in reports:
        print(
            f"{r['method']:<32} "
            f"{r['avg_cosine']:>7.4f} "
            f"{r['category_baseline']['precision_at_k']:>8.4f} "
            f"{r['category_baseline']['map_at_k']:>8.4f} "
            f"{r['price_tier']['precision_at_k']:>9.4f} "
            f"{r['price_tier']['map_at_k']:>9.4f} "
            f"{r['diversity']['avg_ild_at_k']:>7.4f} "
            f"{r['coverage']['catalog_coverage'] * 100:>6.2f}%"
        )

    print("-" * 78)
    first = reports[0]
    print(
        f"Evaluated items: {first['evaluated_count']} / {first['catalog_size']} catalog "
        f"| Price-tier eligible (±{tol_pct}%): {first['price_tier']['eligible_count']}"
    )
    for r in reports:
        cov = r["coverage"]
        print(
            f"  - {r['method']}: {cov['unique_recommended']}/{cov['catalog_size']} "
            f"unique items recommended ({cov['catalog_coverage'] * 100:.2f}%)"
        )
    print("=" * 78)


def save_report_json(output_path: Path, reports: list[dict[str, Any]]) -> None:
    """Persist evaluation metrics to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "note": CATEGORY_LEAKAGE_NOTE,
        "results": reports,
    }
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    print(f"Saved JSON report to: {output_path}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate product recommendation quality (Offline NumPy or ES 8.x kNN)."
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--offline-json",
        type=Path,
        default=None,
        help="Path to JSON containing product embeddings for offline NumPy cosine evaluation.",
    )
    mode_group.add_argument(
        "--es",
        action="store_true",
        help="Evaluate against live Elasticsearch 8.x index (default if --offline-json omitted).",
    )
    parser.add_argument("--es-host", default=DEFAULT_ES_HOST, help="Elasticsearch host URL.")
    parser.add_argument("--index", default=DEFAULT_INDEX_NAME, help="Elasticsearch index name.")
    parser.add_argument("--k", type=int, default=DEFAULT_TOP_K, help="Top-K recommendations.")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate a deterministic stratified sample of N products (default: all).",
    )
    parser.add_argument(
        "--price-tolerance",
        type=float,
        default=DEFAULT_PRICE_TOLERANCE,
        help="Relative price tolerance for Price-Tier Relevance (default: 0.35 = ±35%%).",
    )
    parser.add_argument(
        "--diversify",
        action="store_true",
        help="Also evaluate MMR diversification and print a side-by-side comparison.",
    )
    parser.add_argument(
        "--mmr-lambda",
        type=float,
        default=DEFAULT_MMR_LAMBDA,
        help="MMR relevance/diversity trade-off in [0, 1] (default: 0.7).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed for deterministic stratified sampling (default: 42).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to save evaluation report JSON.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_stdout()
    args = parse_args(argv)

    if args.k <= 0:
        print("Error: --k must be >= 1", file=sys.stderr)
        return 2
    if not (0.0 <= args.mmr_lambda <= 1.0):
        print("Error: --mmr-lambda must be between 0.0 and 1.0", file=sys.stderr)
        return 2
    if args.price_tolerance <= 0.0:
        print("Error: --price-tolerance must be > 0.0", file=sys.stderr)
        return 2

    try:
        if args.offline_json is not None:
            reports = run_offline_eval(
                json_path=args.offline_json,
                k=args.k,
                limit=args.limit,
                price_tolerance=args.price_tolerance,
                diversify=args.diversify,
                mmr_lambda=args.mmr_lambda,
                seed=args.seed,
            )
        else:
            reports = run_es_eval(
                es_host=args.es_host,
                index_name=args.index,
                k=args.k,
                limit=args.limit,
                price_tolerance=args.price_tolerance,
                diversify=args.diversify,
                mmr_lambda=args.mmr_lambda,
                seed=args.seed,
            )
    except (OSError, RuntimeError, ValueError, TypeError, ConnectionError) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1

    print_report(reports)
    if args.output_json is not None:
        save_report_json(args.output_json, reports)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
