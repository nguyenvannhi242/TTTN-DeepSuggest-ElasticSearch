"""Automated IR evaluation, ablation study, and latency benchmark runner.

Computes standard Information Retrieval metrics from scratch (zero exotic deps):
- Precision@K, Recall@K, MRR@K, nDCG@K (graded relevance 0/1/2)
- Price Compliance Rate (for price-constrained queries)
- Latency p50 / p95 (ms)

Supports two modes:
1. ``--mode offline`` (default): runs a reproducible local ablation on
   ``data/mock_products.json`` (plus ``data/mock_products_with_embedding.json``
   when available and ``--fast`` is not set). Compares:
     - BM25 (Raw / No Fold): un-folded Vietnamese text, no price stripping, post-filter
     - BM25 (VI Fold + Pre-Filter): folded tokens + NLP price pre-filter
     - Dense Cosine (Bi-Encoder from local cache, or TF-IDF word+char proxy with --fast)
     - Hybrid RRF (VI BM25 + Dense)
     - Hybrid Linear (VI BM25 + Dense)
2. ``--mode live --api-url http://localhost:8001``: benchmarks live FastAPI endpoints
   (``/search-keyword``, ``/search-semantic-suggestions``, ``/search-hybrid``).

Examples:
    python eval/run_benchmark.py --mode offline --fast
    python eval/run_benchmark.py --mode offline --output-md eval/results/ablation.md --output-json eval/results/ablation.json
    python eval/run_benchmark.py --mode live --api-url http://localhost:8001 --include-rerank
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

# Allow importing backend/app helpers cleanly when running as a script.
REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.query_parser import parse_query
from app.text_utils import prepare_text_for_model

QUERY_TYPES = ("exact_keyword", "semantic_intent", "price_constrained", "no_diacritics_typo")
TOKEN_RE = re.compile(r"\w+", re.UNICODE)
DEFAULT_MODEL_NAME = os.getenv("MODEL_NAME", "bkai-foundation-models/vietnamese-bi-encoder")


def _configure_utf8_stdout() -> None:
    """Avoid UnicodeEncodeError on Windows cp1252 terminals."""
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError, ValueError):
            return


# ---------------------------------------------------------------------------
# Standard IR Metrics (pure Python)
# ---------------------------------------------------------------------------

def precision_at_k(
    retrieved_ids: list[str],
    relevant_ids: dict[str, int],
    k: int,
) -> float:
    """Fraction of top-K retrieved docs with relevance grade > 0."""
    if k <= 0:
        return 0.0
    hits = sum(1 for doc_id in retrieved_ids[:k] if relevant_ids.get(doc_id, 0) > 0)
    return hits / k


def recall_at_k(
    retrieved_ids: list[str],
    relevant_ids: dict[str, int],
    k: int,
) -> float:
    """Fraction of all relevant docs retrieved in top-K."""
    total_rel = sum(1 for grade in relevant_ids.values() if grade > 0)
    if total_rel == 0:
        return 0.0
    hits = sum(1 for doc_id in retrieved_ids[:k] if relevant_ids.get(doc_id, 0) > 0)
    return hits / total_rel


def mrr_at_k(
    retrieved_ids: list[str],
    relevant_ids: dict[str, int],
    k: int,
) -> float:
    """Reciprocal rank of the first relevant document in top-K."""
    for idx, doc_id in enumerate(retrieved_ids[:k]):
        if relevant_ids.get(doc_id, 0) > 0:
            return 1.0 / (idx + 1)
    return 0.0


def ndcg_at_k(
    retrieved_ids: list[str],
    relevant_ids: dict[str, int],
    k: int,
) -> float:
    """Normalized Discounted Cumulative Gain at K using graded relevance (0/1/2)."""
    if k <= 0 or not relevant_ids:
        return 0.0

    dcg = 0.0
    for idx, doc_id in enumerate(retrieved_ids[:k]):
        rel = max(0, int(relevant_ids.get(doc_id, 0)))
        if rel > 0:
            dcg += (2**rel - 1) / math.log2(idx + 2)

    ideal_grades = sorted((max(0, int(g)) for g in relevant_ids.values() if g > 0), reverse=True)
    idcg = sum((2**rel - 1) / math.log2(idx + 2) for idx, rel in enumerate(ideal_grades[:k]))
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def _valid_price(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        price = float(val)
    except (TypeError, ValueError):
        return None
    return price if math.isfinite(price) and price > 0 else None


def price_matches(price: Any, price_min: int | None, price_max: int | None) -> bool:
    """Return True if ``price`` satisfies inclusive ``[price_min, price_max]``."""
    p = _valid_price(price)
    if p is None:
        return False
    if price_min is not None and p < price_min:
        return False
    return not (price_max is not None and p > price_max)


def _extract_doc_price(doc: dict[str, Any]) -> Any:
    """Extract price from either a flat product dict or a nested ``{'product': {...}}`` hit."""
    if doc.get("price") is not None:
        return doc.get("price")
    if doc.get("price_value") is not None:
        return doc.get("price_value")
    nested = doc.get("product")
    if isinstance(nested, dict):
        return nested.get("price") if nested.get("price") is not None else nested.get("price_value")
    return None


def _extract_doc_id(doc: dict[str, Any]) -> str:
    """Extract document ID from either a flat product dict or a nested hit."""
    top_id = doc.get("id") or doc.get("_id")
    if top_id:
        return str(top_id)
    nested = doc.get("product")
    if isinstance(nested, dict):
        nested_id = nested.get("id") or nested.get("_id")
        if nested_id:
            return str(nested_id)
    return ""


def price_compliance_rate(
    retrieved_docs: list[dict[str, Any]],
    price_min: int | None,
    price_max: int | None,
    k: int,
) -> float | None:
    """Share of returned top-K docs satisfying a query's price constraint.

    Returns ``None`` if the query has no price bounds, and ``0.0`` if a
    price-constrained query returns zero documents.
    """
    if price_min is None and price_max is None:
        return None
    top_docs = retrieved_docs[:k]
    if not top_docs:
        return 0.0
    compliant = sum(
        1
        for doc in top_docs
        if price_matches(_extract_doc_price(doc), price_min, price_max)
    )
    return compliant / len(top_docs)


def percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0 <= pct <= 100)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = min(low + 1, len(ordered) - 1)
    weight = rank - low
    return ordered[low] + weight * (ordered[high] - ordered[low])


# ---------------------------------------------------------------------------
# Vietnamese Text Normalization & Local BM25
# ---------------------------------------------------------------------------

def fold_vietnamese(text: str) -> str:
    """Strip Vietnamese diacritics (including đ/Đ -> d/D) and lowercase."""
    if not text:
        return ""
    s = text.replace("đ", "d").replace("Đ", "D")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return " ".join(s.lower().split())


def tokenize_raw(text: str) -> list[str]:
    """Lowercase tokenization preserving Vietnamese diacritics."""
    return TOKEN_RE.findall((text or "").lower())


def tokenize_folded(text: str) -> list[str]:
    """Tokenization with Vietnamese diacritic folding."""
    return TOKEN_RE.findall(fold_vietnamese(text))


def _product_text_for_bm25(product: dict[str, Any]) -> str:
    """Field-boosted product text (name^3, category^2, description^1)."""
    name = str(product.get("name") or "")
    cat = str(product.get("category") or "")
    desc = str(product.get("description") or "")
    return f"{name} {name} {name} {cat} {cat} {desc}"


class LocalBM25:
    """Lightweight Okapi BM25 inverted index supporting optional pre-filtering."""

    def __init__(
        self,
        corpus_tokens: list[list[str]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.n_docs = len(corpus_tokens)
        self.k1 = k1
        self.b = b
        self.doc_lens = np.array([len(toks) for toks in corpus_tokens], dtype=np.float32)
        self.avgdl = float(np.mean(self.doc_lens)) if self.n_docs else 1.0
        self.postings: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)
        self.idf: dict[str, float] = {}

        for doc_idx, toks in enumerate(corpus_tokens):
            if not toks:
                continue
            tf_counts = collections.Counter(toks)
            for term, tf in tf_counts.items():
                self.postings[term].append((doc_idx, tf))

        for term, plist in self.postings.items():
            df = len(plist)
            self.idf[term] = math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)

    def score_all(
        self,
        query_tokens: list[str],
        allowed_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute BM25 scores for every document (masked to -inf when disallowed)."""
        scores = np.zeros(self.n_docs, dtype=np.float32)
        if not query_tokens:
            if allowed_mask is not None:
                scores[~allowed_mask] = -np.inf
            return scores

        for term in query_tokens:
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = self.idf[term]
            for doc_idx, tf in plist:
                if allowed_mask is not None and not allowed_mask[doc_idx]:
                    continue
                dl = float(self.doc_lens[doc_idx])
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                scores[doc_idx] += idf * (tf * (self.k1 + 1.0)) / denom

        if allowed_mask is not None:
            scores[~allowed_mask] = -np.inf
        return scores


# ---------------------------------------------------------------------------
# Offline Dense Cosine Backends (Bi-Encoder or TF-IDF Proxy)
# ---------------------------------------------------------------------------

class TfIdfDenseProxy:
    """Fast word+char n-gram TF-IDF cosine retriever (handles typos & no-diacritics)."""

    label = "Dense Cosine (TF-IDF Proxy)"

    def __init__(self, products: list[dict[str, Any]]) -> None:
        self._use_sklearn = False
        corpus = [
            fold_vietnamese(
                f"{p.get('name', '')} {p.get('name', '')} {p.get('category', '')} "
                f"{str(p.get('description', ''))[:600]}"
            )
            for p in products
        ]
        try:
            from scipy.sparse import hstack  # type: ignore[import-untyped]
            from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore[import-untyped]

            self._word_vec = TfidfVectorizer(
                ngram_range=(1, 2),
                sublinear_tf=True,
                min_df=1,
            )
            self._char_vec = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                sublinear_tf=True,
                min_df=2,
            )
            xw = self._word_vec.fit_transform(corpus)
            xc = self._char_vec.fit_transform(corpus)
            self._hstack = hstack
            self._doc_matrix = hstack([xw, xc * 0.85]).tocsr()
            # Row-wise L2 normalize sparse matrix
            norms = np.sqrt(np.asarray(self._doc_matrix.power(2).sum(axis=1)).ravel())
            norms[norms < 1e-12] = 1.0
            self._inv_norms = 1.0 / norms
            self._use_sklearn = True
        except ImportError:
            self._fallback_docs = [tokenize_folded(text) for text in corpus]
            df: dict[str, int] = collections.Counter()
            for toks in self._fallback_docs:
                df.update(set(toks))
            n = len(self._fallback_docs)
            self._fb_idf = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}

    def score_all(self, query_text: str, allowed_mask: np.ndarray | None = None) -> np.ndarray:
        qf = fold_vietnamese(query_text)
        if self._use_sklearn:
            qw = self._word_vec.transform([qf])
            qc = self._char_vec.transform([qf])
            qvec = self._hstack([qw, qc * 0.85]).tocsr()
            qnorm = float(np.sqrt(qvec.power(2).sum()))
            if qnorm < 1e-12:
                scores = np.zeros(self._doc_matrix.shape[0], dtype=np.float32)
            else:
                raw = np.asarray((self._doc_matrix @ qvec.T).todense()).ravel()
                scores = (raw * self._inv_norms / qnorm).astype(np.float32)
        else:
            qtoks = collections.Counter(tokenize_folded(qf))
            scores = np.zeros(len(self._fallback_docs), dtype=np.float32)
            q_weights = {t: (1.0 + math.log(tf)) * self._fb_idf.get(t, 0.0) for t, tf in qtoks.items()}
            qnorm = math.sqrt(sum(w * w for w in q_weights.values())) or 1.0
            for idx, toks in enumerate(self._fallback_docs):
                if allowed_mask is not None and not allowed_mask[idx]:
                    continue
                dtf = collections.Counter(toks)
                dot = sum(q_weights[t] * (1.0 + math.log(dtf[t])) * self._fb_idf.get(t, 0.0) for t in q_weights if t in dtf)
                dnorm = math.sqrt(sum(((1.0 + math.log(c)) * self._fb_idf.get(t, 0.0)) ** 2 for t, c in dtf.items())) or 1.0
                scores[idx] = dot / (qnorm * dnorm)

        if allowed_mask is not None:
            scores[~allowed_mask] = -np.inf
        return scores


class BiEncoderDenseRetriever:
    """Offline dense retriever using precomputed doc vectors + local cached encoder."""

    def __init__(
        self,
        products: list[dict[str, Any]],
        embeddings_path: Path,
        model_name: str = DEFAULT_MODEL_NAME,
    ) -> None:
        from sentence_transformers import SentenceTransformer  # type: ignore[import-untyped]

        # Try strictly local cache first so offline benchmark never hangs downloading.
        self._model_name = model_name
        self._model = SentenceTransformer(
            model_name,
            device="cpu",
            local_files_only=True,
        )
        self.label = f"Dense Cosine ({model_name.split('/')[-1]})"

        with embeddings_path.open("r", encoding="utf-8") as fh:
            emb_items = json.load(fh)
        emb_by_id = {
            str(item.get("id") or item.get("_id")): item.get("product_embedding")
            for item in emb_items
            if isinstance(item.get("product_embedding"), list)
        }

        dim = len(next(iter(emb_by_id.values())))
        matrix = np.zeros((len(products), dim), dtype=np.float32)
        self._has_vec = np.zeros(len(products), dtype=bool)
        for idx, p in enumerate(products):
            vec = emb_by_id.get(str(p.get("id")))
            if vec and len(vec) == dim:
                matrix[idx] = vec
                self._has_vec[idx] = True

        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms < 1e-12] = 1.0
        self._doc_matrix = matrix / norms

        # Warm-up query encode once to check everything works before timing.
        _ = self._encode_query("laptop")

    def _encode_query(self, query_text: str) -> np.ndarray:
        prepared = prepare_text_for_model(
            query_text,
            self._model_name,
            use_segmentation=True,
            is_query=True,
        )
        if not prepared:
            prepared = query_text
        vec = np.asarray(self._model.encode(prepared), dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-12 else vec

    def score_all(self, query_text: str, allowed_mask: np.ndarray | None = None) -> np.ndarray:
        qvec = self._encode_query(query_text)
        scores = self._doc_matrix @ qvec
        scores[~self._has_vec] = -np.inf
        if allowed_mask is not None:
            scores[~allowed_mask] = -np.inf
        return scores


# ---------------------------------------------------------------------------
# Rank Fusion Helpers
# ---------------------------------------------------------------------------

def _top_indices(scores: np.ndarray, top_n: int) -> list[int]:
    """Return top_n valid (finite, > -inf) document indices sorted descending."""
    valid_idxs = np.flatnonzero(np.isfinite(scores))
    if valid_idxs.size == 0 or top_n <= 0:
        return []
    valid_scores = scores[valid_idxs]
    # Filter out exact zero scores from pure-BM25 misses when ranking lexical legs
    if valid_idxs.size > top_n:
        part = np.argpartition(valid_scores, -top_n)[-top_n:]
        ordered = part[np.argsort(-valid_scores[part])]
        return [int(valid_idxs[i]) for i in ordered]
    ordered = np.argsort(-valid_scores)
    return [int(valid_idxs[i]) for i in ordered]


def fuse_rrf(
    bm25_scores: np.ndarray,
    dense_scores: np.ndarray,
    k: int,
    rrf_k: int = 60,
) -> list[int]:
    """Reciprocal Rank Fusion over two score vectors."""
    pool_size = max(k * 10, 50)
    lex_ranks = [i for i in _top_indices(bm25_scores, pool_size) if bm25_scores[i] > 0]
    sem_ranks = _top_indices(dense_scores, pool_size)

    rrf_scores: dict[int, float] = collections.defaultdict(float)
    for rank, idx in enumerate(lex_ranks, start=1):
        rrf_scores[idx] += 1.0 / (rrf_k + rank)
    for rank, idx in enumerate(sem_ranks, start=1):
        rrf_scores[idx] += 1.0 / (rrf_k + rank)

    ranked = sorted(rrf_scores.items(), key=lambda item: -item[1])
    return [idx for idx, _ in ranked[:k]]


def fuse_linear(
    bm25_scores: np.ndarray,
    dense_scores: np.ndarray,
    k: int,
    alpha: float = 0.5,
) -> list[int]:
    """Min-max normalized linear blend: ``alpha * bm25_norm + (1 - alpha) * dense_norm``."""
    pool_size = max(k * 10, 50)
    lex_cands = [i for i in _top_indices(bm25_scores, pool_size) if bm25_scores[i] > 0]
    sem_cands = _top_indices(dense_scores, pool_size)
    candidates = sorted(set(lex_cands) | set(sem_cands))
    if not candidates:
        return []

    def _minmax(raw_scores: np.ndarray, cands: list[int]) -> dict[int, float]:
        vals = [float(raw_scores[i]) for i in cands if math.isfinite(float(raw_scores[i]))]
        if not vals:
            return {i: 0.0 for i in cands}
        lo, hi = min(vals), max(vals)
        span = hi - lo
        if span < 1e-12:
            return {i: (1.0 if math.isfinite(float(raw_scores[i])) and raw_scores[i] > 0 else 0.0) for i in cands}
        return {
            i: (float(raw_scores[i]) - lo) / span if math.isfinite(float(raw_scores[i])) else 0.0
            for i in cands
        }

    bm25_norm = _minmax(bm25_scores, candidates)
    dense_norm = _minmax(dense_scores, candidates)
    blended = [
        (i, alpha * bm25_norm[i] + (1.0 - alpha) * dense_norm[i])
        for i in candidates
    ]
    blended.sort(key=lambda item: -item[1])
    return [idx for idx, _ in blended[:k]]


# ---------------------------------------------------------------------------
# Evaluation Runner & Aggregation
# ---------------------------------------------------------------------------

def _empty_bucket() -> dict[str, list[float]]:
    return {
        "precision": [],
        "recall": [],
        "mrr": [],
        "ndcg": [],
        "price_compliance": [],
        "latency_ms": [],
    }


def _summarize_bucket(bucket: dict[str, list[float]]) -> dict[str, Any]:
    def _mean(vals: list[float]) -> float | None:
        return round(sum(vals) / len(vals), 4) if vals else None

    return {
        "count": len(bucket["precision"]),
        "precision_at_k": _mean(bucket["precision"]),
        "recall_at_k": _mean(bucket["recall"]),
        "mrr_at_k": _mean(bucket["mrr"]),
        "ndcg_at_k": _mean(bucket["ndcg"]),
        "price_compliance": _mean(bucket["price_compliance"]),
        "latency_p50_ms": round(percentile(bucket["latency_ms"], 50.0), 2),
        "latency_p95_ms": round(percentile(bucket["latency_ms"], 95.0), 2),
    }


def evaluate_method(
    name: str,
    queries: list[dict[str, Any]],
    search_fn: Callable[[str], list[dict[str, Any]]],
    k: int,
) -> dict[str, Any]:
    """Evaluate a single search function across all benchmark queries."""
    overall = _empty_bucket()
    by_type: dict[str, dict[str, list[float]]] = collections.defaultdict(_empty_bucket)

    for entry in queries:
        qtext = entry["query"]
        qtype = entry["type"]
        rel_ids = {str(pid): int(grade) for pid, grade in entry["relevant_ids"].items()}
        pmin = entry.get("expected_price_min")
        pmax = entry.get("expected_price_max")

        t0 = time.perf_counter()
        docs = search_fn(qtext)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        retrieved_ids = [_extract_doc_id(d) for d in docs[:k]]
        p_val = precision_at_k(retrieved_ids, rel_ids, k)
        r_val = recall_at_k(retrieved_ids, rel_ids, k)
        mrr_val = mrr_at_k(retrieved_ids, rel_ids, k)
        ndcg_val = ndcg_at_k(retrieved_ids, rel_ids, k)
        comp_val = price_compliance_rate(docs, pmin, pmax, k)

        for bucket in (overall, by_type[qtype]):
            bucket["precision"].append(p_val)
            bucket["recall"].append(r_val)
            bucket["mrr"].append(mrr_val)
            bucket["ndcg"].append(ndcg_val)
            bucket["latency_ms"].append(elapsed_ms)
            if comp_val is not None:
                bucket["price_compliance"].append(comp_val)

    return {
        "method": name,
        "k": k,
        "overall": _summarize_bucket(overall),
        "by_type": {qt: _summarize_bucket(by_type[qt]) for qt in QUERY_TYPES if qt in by_type},
    }


# ---------------------------------------------------------------------------
# Offline Mode
# ---------------------------------------------------------------------------

def run_offline_benchmark(
    *,
    products_path: Path,
    embeddings_path: Path | None,
    queries: list[dict[str, Any]],
    k: int,
    fast: bool,
    alpha: float,
    rrf_k: int,
    model_name: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    print(f"Loading catalog from: {products_path}")
    with products_path.open("r", encoding="utf-8") as fh:
        products: list[dict[str, Any]] = json.load(fh)
    print(f"Loaded {len(products)} products and {len(queries)} benchmark queries (K={k}).")

    # Build BM25 indices (raw un-folded vs Vietnamese folded)
    raw_texts = [_product_text_for_bm25(p) for p in products]
    raw_bm25 = LocalBM25([tokenize_raw(t) for t in raw_texts])
    folded_bm25 = LocalBM25([tokenize_folded(t) for t in raw_texts])

    # Precompute product price array for fast boolean pre-filtering
    prices = np.array(
        [_valid_price(p.get("price")) if _valid_price(p.get("price")) is not None else -1.0 for p in products],
        dtype=np.float64,
    )

    def _price_mask(pmin: int | None, pmax: int | None) -> np.ndarray | None:
        if pmin is None and pmax is None:
            return None
        mask = prices > 0
        if pmin is not None:
            mask &= prices >= float(pmin)
        if pmax is not None:
            mask &= prices <= float(pmax)
        return mask

    # Select dense backend
    dense_backend: TfIdfDenseProxy | BiEncoderDenseRetriever
    dense_mode = "tfidf_proxy"
    if not fast and embeddings_path is not None and embeddings_path.exists():
        try:
            print(f"Attempting offline Bi-Encoder '{model_name}' (local cache only)...")
            dense_backend = BiEncoderDenseRetriever(products, embeddings_path, model_name=model_name)
            dense_mode = f"bi_encoder:{model_name}"
            print(f"Using cached Bi-Encoder: {dense_backend.label}")
        except (ImportError, OSError, RuntimeError, ValueError, StopIteration) as exc:
            print(f"Warning: could not load local Bi-Encoder ({exc}). Falling back to TF-IDF proxy.")
            dense_backend = TfIdfDenseProxy(products)
    else:
        if fast:
            print("Fast mode enabled: using TF-IDF word+char n-gram cosine proxy.")
        else:
            print("Embeddings JSON not found: using TF-IDF word+char n-gram cosine proxy.")
        dense_backend = TfIdfDenseProxy(products)

    # 1. Raw BM25 (old system: no folding, no price stripping, naive post-filter)
    def search_raw_bm25(query: str) -> list[dict[str, Any]]:
        parsed = parse_query(query)
        scores = raw_bm25.score_all(tokenize_raw(query))
        top_idxs = [i for i in _top_indices(scores, k) if scores[i] > 0]
        docs = [products[i] for i in top_idxs]
        if parsed.price_min is not None or parsed.price_max is not None:
            docs = [
                d for d in docs if price_matches(d.get("price"), parsed.price_min, parsed.price_max)
            ]
        return docs

    # 2. VI Folded BM25 + Pre-filtered Price
    def search_vi_bm25(query: str) -> list[dict[str, Any]]:
        parsed = parse_query(query)
        q_clean = parsed.clean_query or query
        mask = _price_mask(parsed.price_min, parsed.price_max)
        scores = folded_bm25.score_all(tokenize_folded(q_clean), allowed_mask=mask)
        top_idxs = [i for i in _top_indices(scores, k) if scores[i] > 0]
        return [products[i] for i in top_idxs]

    # 3. Dense Cosine + Pre-filtered Price
    def search_dense(query: str) -> list[dict[str, Any]]:
        parsed = parse_query(query)
        q_clean = parsed.clean_query or query
        mask = _price_mask(parsed.price_min, parsed.price_max)
        scores = dense_backend.score_all(q_clean, allowed_mask=mask)
        top_idxs = _top_indices(scores, k)
        return [products[i] for i in top_idxs]

    # 4. Hybrid RRF (VI BM25 + Dense)
    def search_hybrid_rrf(query: str) -> list[dict[str, Any]]:
        parsed = parse_query(query)
        q_clean = parsed.clean_query or query
        mask = _price_mask(parsed.price_min, parsed.price_max)
        bm25_s = folded_bm25.score_all(tokenize_folded(q_clean), allowed_mask=mask)
        dense_s = dense_backend.score_all(q_clean, allowed_mask=mask)
        return [products[i] for i in fuse_rrf(bm25_s, dense_s, k=k, rrf_k=rrf_k)]

    # 5. Hybrid Linear (VI BM25 + Dense)
    def search_hybrid_linear(query: str) -> list[dict[str, Any]]:
        parsed = parse_query(query)
        q_clean = parsed.clean_query or query
        mask = _price_mask(parsed.price_min, parsed.price_max)
        bm25_s = folded_bm25.score_all(tokenize_folded(q_clean), allowed_mask=mask)
        dense_s = dense_backend.score_all(q_clean, allowed_mask=mask)
        return [products[i] for i in fuse_linear(bm25_s, dense_s, k=k, alpha=alpha)]

    pipelines: list[tuple[str, Callable[[str], list[dict[str, Any]]]]] = [
        ("BM25 (Raw / No Fold)", search_raw_bm25),
        ("BM25 (VI Fold + Pre-Filter)", search_vi_bm25),
        (dense_backend.label, search_dense),
        (f"Hybrid RRF (k={rrf_k})", search_hybrid_rrf),
        (f"Hybrid Linear (alpha={alpha:.2f})", search_hybrid_linear),
    ]

    results = [evaluate_method(name, queries, fn, k) for name, fn in pipelines]
    meta = {
        "mode": "offline",
        "catalog_size": len(products),
        "num_queries": len(queries),
        "k": k,
        "dense_backend": dense_mode,
        "rrf_k": rrf_k,
        "alpha": alpha,
    }
    return results, meta


# ---------------------------------------------------------------------------
# Live API / ES Mode
# ---------------------------------------------------------------------------

def _http_get_json(url: str, timeout: float = 30.0) -> Any:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _extract_docs(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("results", "hits", "items", "products"):
            val = payload.get(key)
            if isinstance(val, list):
                return val
    return []


def run_live_benchmark(
    *,
    api_url: str,
    queries: list[dict[str, Any]],
    k: int,
    alpha: float,
    include_rerank: bool,
    timeout: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    base = api_url.rstrip("/")
    endpoints: list[tuple[str, Callable[[str], str]]] = [
        (
            "BM25 (/search-keyword)",
            lambda q: f"{base}/search-keyword?{urllib.parse.urlencode({'query': q, 'size': k})}",
        ),
        (
            "Semantic (/search-semantic-suggestions)",
            lambda q: f"{base}/search-semantic-suggestions?{urllib.parse.urlencode({'query': q, 'size': k})}",
        ),
        (
            "Hybrid RRF (/search-hybrid?fusion=rrf)",
            lambda q: f"{base}/search-hybrid?{urllib.parse.urlencode({'query': q, 'size': k, 'fusion': 'rrf'})}",
        ),
        (
            f"Hybrid Linear (/search-hybrid?fusion=linear&alpha={alpha:.2f})",
            lambda q: f"{base}/search-hybrid?{urllib.parse.urlencode({'query': q, 'size': k, 'fusion': 'linear', 'alpha': alpha})}",
        ),
    ]
    if include_rerank:
        endpoints.append(
            (
                "Hybrid RRF + Rerank",
                lambda q: f"{base}/search-hybrid?{urllib.parse.urlencode({'query': q, 'size': k, 'fusion': 'rrf', 'rerank': 'true'})}",
            )
        )

    results: list[dict[str, Any]] = []
    skipped: list[str] = []

    for name, url_builder in endpoints:
        probe_url = url_builder(queries[0]["query"])
        try:
            _http_get_json(probe_url, timeout=timeout)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                print(f"Skipping '{name}': endpoint returned HTTP 404.")
                skipped.append(name)
                continue
            print(f"Warning: probe for '{name}' returned HTTP {exc.code}; continuing anyway.")
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            print(f"Skipping '{name}': unable to reach endpoint ({exc}).")
            skipped.append(name)
            continue

        def _call(q: str, _builder: Callable[[str], str] = url_builder) -> list[dict[str, Any]]:
            payload = _http_get_json(_builder(q), timeout=timeout)
            return _extract_docs(payload)

        print(f"Benchmarking {name} across {len(queries)} queries...")
        results.append(evaluate_method(name, queries, _call, k))

    if not results:
        raise RuntimeError(f"No live endpoints responded at {base}.")

    meta = {
        "mode": "live",
        "api_url": base,
        "num_queries": len(queries),
        "k": k,
        "skipped_endpoints": skipped,
    }
    return results, meta


# ---------------------------------------------------------------------------
# Markdown & JSON Reporting
# ---------------------------------------------------------------------------

def _fmt_metric(val: float | None, percent: bool = False) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100:.1f}%" if percent else f"{val:.4f}"


def render_markdown_report(results: list[dict[str, Any]], meta: dict[str, Any]) -> str:
    k = meta["k"]
    lines: list[str] = [
        f"# Search IR Benchmark Report (mode={meta['mode']}, K={k}, queries={meta['num_queries']})",
        "",
    ]
    if meta.get("dense_backend"):
        lines.append(f"- **Dense backend:** `{meta['dense_backend']}`")
    if meta.get("catalog_size"):
        lines.append(f"- **Catalog size:** {meta['catalog_size']} products")
    if meta.get("api_url"):
        lines.append(f"- **API URL:** `{meta['api_url']}`")
    lines.append("")

    # Overall table
    lines.extend(
        [
            "## Overall Metrics",
            "",
            f"| Method | P@{k} | R@{k} | MRR@{k} | nDCG@{k} | Price Compl. | p50 (ms) | p95 (ms) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for res in results:
        ov = res["overall"]
        lines.append(
            f"| {res['method']} "
            f"| {_fmt_metric(ov['precision_at_k'])} "
            f"| {_fmt_metric(ov['recall_at_k'])} "
            f"| {_fmt_metric(ov['mrr_at_k'])} "
            f"| {_fmt_metric(ov['ndcg_at_k'])} "
            f"| {_fmt_metric(ov['price_compliance'], percent=True)} "
            f"| {ov['latency_p50_ms']:.2f} "
            f"| {ov['latency_p95_ms']:.2f} |"
        )

    # Breakdown by query type
    lines.extend(["", "## Breakdown by Query Type", ""])
    for qtype in QUERY_TYPES:
        sample = next((r["by_type"].get(qtype) for r in results if qtype in r["by_type"]), None)
        if not sample:
            continue
        lines.extend(
            [
                f"### `{qtype}` ({sample['count']} queries)",
                "",
                f"| Method | P@{k} | R@{k} | MRR@{k} | nDCG@{k} | Price Compl. | p50 (ms) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for res in results:
            bt = res["by_type"].get(qtype)
            if not bt:
                continue
            lines.append(
                f"| {res['method']} "
                f"| {_fmt_metric(bt['precision_at_k'])} "
                f"| {_fmt_metric(bt['recall_at_k'])} "
                f"| {_fmt_metric(bt['mrr_at_k'])} "
                f"| {_fmt_metric(bt['ndcg_at_k'])} "
                f"| {_fmt_metric(bt['price_compliance'], percent=True)} "
                f"| {bt['latency_p50_ms']:.2f} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Vietnamese e-commerce IR benchmark (offline ablation or live API)."
    )
    parser.add_argument(
        "--mode",
        choices=("offline", "live"),
        default="offline",
        help="Execution mode (default: offline).",
    )
    parser.add_argument(
        "--api-url",
        default="http://localhost:8001",
        help="Base URL of FastAPI backend for --mode live.",
    )
    parser.add_argument(
        "--queries",
        type=Path,
        default=REPO_ROOT / "eval" / "benchmark_queries.json",
        help="Path to benchmark queries JSON.",
    )
    parser.add_argument(
        "--products",
        type=Path,
        default=REPO_ROOT / "data" / "mock_products.json",
        help="Path to catalog products JSON (offline mode).",
    )
    parser.add_argument(
        "--embeddings",
        type=Path,
        default=REPO_ROOT / "data" / "mock_products_with_embedding.json",
        help="Path to precomputed embeddings JSON (offline mode, ignored with --fast).",
    )
    parser.add_argument(
        "--model-name",
        default=DEFAULT_MODEL_NAME,
        help="Local cached SentenceTransformer model name for full offline mode.",
    )
    parser.add_argument("--k", type=int, default=5, help="Evaluation cutoff K (default: 5).")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use lightweight TF-IDF word+char cosine proxy in offline mode.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="BM25 weight for linear hybrid fusion in [0, 1] (default: 0.5).",
    )
    parser.add_argument(
        "--rrf-k",
        type=int,
        default=60,
        help="Smoothing constant for Reciprocal Rank Fusion (default: 60).",
    )
    parser.add_argument(
        "--include-rerank",
        action="store_true",
        help="Also benchmark /search-hybrid?fusion=rrf&rerank=true in live mode.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="HTTP timeout (seconds) for live mode requests.",
    )
    parser.add_argument("--output-md", type=Path, default=None, help="Optional Markdown report path.")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional JSON report path.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_stdout()
    args = parse_args(argv)

    if args.k <= 0:
        print("Error: --k must be >= 1", file=sys.stderr)
        return 2
    if not (0.0 <= args.alpha <= 1.0):
        print("Error: --alpha must be between 0.0 and 1.0", file=sys.stderr)
        return 2
    if not args.queries.exists():
        print(f"Error: queries file not found: {args.queries}", file=sys.stderr)
        return 2

    with args.queries.open("r", encoding="utf-8") as fh:
        queries: list[dict[str, Any]] = json.load(fh)

    try:
        if args.mode == "offline":
            results, meta = run_offline_benchmark(
                products_path=args.products,
                embeddings_path=args.embeddings,
                queries=queries,
                k=args.k,
                fast=args.fast,
                alpha=args.alpha,
                rrf_k=args.rrf_k,
                model_name=args.model_name,
            )
        else:
            results, meta = run_live_benchmark(
                api_url=args.api_url,
                queries=queries,
                k=args.k,
                alpha=args.alpha,
                include_rerank=args.include_rerank,
                timeout=args.timeout,
            )
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as exc:
        print(f"Benchmark failed: {exc}", file=sys.stderr)
        return 1

    md_report = render_markdown_report(results, meta)
    print("\n" + md_report)

    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md_report, encoding="utf-8")
        print(f"Saved Markdown report to: {args.output_md}")

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {"metadata": meta, "results": results}
        with args.output_json.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
        print(f"Saved JSON report to: {args.output_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
