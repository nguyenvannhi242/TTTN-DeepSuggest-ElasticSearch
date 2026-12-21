# Copilot Instructions for DeepSuggest v2.0 (`TTTN-DeepSuggest-ElasticSearch`)

**Purpose**: Give AI coding assistants an accurate, up-to-date map of the v2.0 architecture, conventions, workflows, and verification commands.

## Architecture Overview
- **Backend (`backend/app/`)**: FastAPI v2.0 service exposed on host port **`8001`** (`8001:8000` in `docker-compose.yml`).
  - `config.py`: Centralized configuration via `pydantic-settings` (`get_settings()`, `.env` at repo root then CWD).
  - `schemas.py`: Pydantic v2 request/response contracts (`ClickLogRequest`, `ParsedFilters`, `HybridSearchResponse`, `RecommendationResponse`, `HealthResponse`).
  - `query_parser.py`: Pure-Python Vietnamese NLP price parser (`parse_query`, `merge_price_bounds`, `ParsedQuery`). Handles decimals/thousand-separators, units (`triệu/trieu/tr/củ/cu`, `nghìn/nghin/ngàn/ngan/k`, `đ/đồng/dong/vnd/vnđ`), 4 precedence tiers, `None` for open upper bounds (never `float('inf')`), adaptive `±15%` (min `200,000` VND) around bands, false-positive guards (`iPhone 15`, `4K`, `16GB`, `5G`, `củ sạc 65W`), and `clean_query` stripping.
  - `text_utils.py`: Scrape noise cleaning (`clean_product_text`), priority key-spec extraction (`extract_key_specs`), 256-token PhoBERT-friendly text builder (`build_embedding_text`), and optional `pyvi` word segmentation (`prepare_text_for_model`).
  - `fusion.py`: Zero-ES-dependency ranking utilities — `reciprocal_rank_fusion`, `weighted_linear_fusion`, `mmr_diversify`, `cosine_similarity`, and Vietnamese explainability builders.
  - `reranker.py`: Optional lazy-loaded `CrossEncoderReranker` (`BAAI/bge-reranker-v2-m3`) with graceful fallback.
  - `es_client.py`: Thread-safe `ESClient` facade supporting dependency injection (`settings`, `client`, `embedding_model`, `reranker`). Implements native ES 8.11 `bool.filter` / `knn.filter` pre-filtering, `product_embedding` stripping from payloads, MMR recommendations, and TTL-based click deduplication (`refresh=False`).
  - `main.py`: Uses FastAPI **`lifespan`** context manager (never import-time model loading). Stores `ESClient` on `app.state.es_client` and injects it via `Depends(get_es_client)`. Sync route functions run automatically on FastAPI's threadpool.
- **Data Pipeline (`scripts/`)**:
  - `build_dataset.py`: Reproducible ETL replacing manual notebook preprocessing (schema harmonization, price normalization, text cleanup, ID dedup, optional TGDD review enrichment).
  - `preprocess_csv.py`: Single-file CSV/Excel preprocessor reusing `clean_product_text` and `normalize_price`.
  - `embed_to_json.py`: Generates dense vectors via `text_utils` + `SentenceTransformer`. Smart MD5 `data_hash` covers `id`, `name`, `description`, optional `category`, `model_name`, `use_segmentation`, `include_category` — **excluding `price` and `image_url`**.
  - `import_to_elasticsearch.py`: Validates IDs, vector dimensions, and finite values **before** mutating any index. Creates `products` with `vi_search_analyzer` (`lowercase`, `asciifolding`, Vietnamese electronics synonyms), `price: double`, and `dense_vector` HNSW (`VECTOR_DIM=768` default). `--recreate` rebuilds `products` while preserving `click_logs`.
- **Evaluation & Testing**:
  - `eval/benchmark_queries.json` & `eval/run_benchmark.py`: 60 Vietnamese queries across 4 types (`exact_keyword`, `semantic_intent`, `price_constrained`, `no_diacritics_typo`); computes P@K, R@K, MRR@K, nDCG@K, Price Compliance, and latency p50/p95 in `--mode offline` (`--fast` TF-IDF proxy or cached Bi-Encoder) or `--mode live`.
  - `scripts/evaluate_similarity.py`: Recommendation evaluator (ES 8.x `knn.filter` exclusion, Category-Only baseline flagged for leakage risk, Price-Tier P@K/mAP@K ±35%, ILD@K, Catalog Coverage, optional MMR).
  - `tests/`: Pytest unit test suite.
- **Frontend (`frontend/`)**: Static HTML/CSS/JS calling `http://localhost:8001` (override via `window.DEEPSUGGEST_API_URL`). Supports Hybrid Mode vs Compare Mode, interactive price presets, detected filter chips, click deduplication (`client_id` in localStorage), and XSS protection (`escapeHtml`, `sanitizeUrl`).

## Important Environment Variables (`.env`)
- `ELASTICSEARCH_HOST` (default `http://localhost:9200`)
- `INDEX_NAME` (default `products`), `CLICK_LOG_INDEX` (default `click_logs`)
- `MODEL_NAME` (default `bkai-foundation-models/vietnamese-bi-encoder`)
- `VECTOR_DIM` (default `768`, must match `MODEL_NAME` output dimension)
- `USE_VI_WORD_SEGMENTATION` (default `true`)
- `HYBRID_RRF_K` (`60`), `HYBRID_BM25_WEIGHT` (`0.45`), `HYBRID_KNN_WEIGHT` (`0.55`)
- `RERANKER_ENABLED` (`false`), `RERANKER_MODEL` (`BAAI/bge-reranker-v2-m3`)
- `CORS_ORIGINS` (comma-separated origins)
- Pipeline file paths: `RAW_CSV_FILE`, `PREPROCESSED_CSV_FILE`, `PREPROCESSED_JSON_FILE`, `EMBEDDED_JSON_FILE`

## Key API Endpoints (Port `8001`)
- `GET /` — API metadata & version (`2.0.0`).
- `GET /health` — ES, embedding model, and reranker readiness (`200` / `503`).
- `GET /products?category=&page=1&size=20` — paginated catalog with `rating_count`.
- `GET /categories` — sorted unique category names.
- `GET /search-hybrid?query=&category=&size=20&price_min=&price_max=&fusion=rrf&alpha=&rerank=false` — primary hybrid search with `parsed_filters`, `fusion_method`, `latency_ms`, and explanations.
- `GET /search-keyword?query=&category=&size=20&price_min=&price_max=` — backward-compatible BM25 search with native pre-filtering.
- `GET /search-semantic-suggestions?query=&category=&size=5&price_min=&price_max=` — backward-compatible kNN suggestions with `knn.filter`.
- `GET /recommend/{product_doc_id}?k=5&diversify=true` — product details (no embedding) + MMR-diversified similar items with explanations.
- `POST /log-click` — `{ "product_id": "...", "client_id": "..." }` with cooldown deduplication (`refresh=False`).

## Common Commands
- **Full stack + pipeline**: `python run_all.py --wait-backend` (supports `--no-docker`, `--skip-build`, `--skip-preprocess`, `--only-preprocess`, `--skip-embed`, `--only-embed`, `--force-embed`, `--stop-after down|down-v`, `--prune-docker`, `--timeout-es`, `--timeout-backend`).
- **Docker Compose**: `docker compose up -d --build` / `docker compose logs -f backend`.
- **Reindex with v2.0 analyzer**: `python scripts/import_to_elasticsearch.py --recreate`.
- **Tests & lint**: `pytest -v` and `ruff check .`.
- **Benchmarks**:
  - `python eval/run_benchmark.py --mode offline --fast`
  - `python eval/run_benchmark.py --mode live --api-url http://localhost:8001`
  - `python scripts/evaluate_similarity.py --offline-json data/mock_products_with_embedding.json --limit 200 --diversify`

## Conventions & Pitfalls
- **No import-time side effects**: Keep `ESClient.__init__` free of network calls and model downloads; initialize inside FastAPI `lifespan` so tests can inject mocks cleanly.
- **Keep pure modules ES-free**: Do not add Elasticsearch imports to `query_parser.py`, `text_utils.py`, or `fusion.py`.
- **Strip embeddings from API responses**: Always use `_source={"excludes": ["product_embedding"]}` or `.pop("product_embedding", None)` before returning documents to clients.
- **ES 8.x pre-filtering**: Always place category, price `range`, and self-exclusion `must_not: [{"ids": ...}]` inside `knn["filter"]` (and `bool.filter` for BM25). Never reintroduce Python post-filtering for price.
- **ID & vector invariants**: Product `_id` is always `str(product["id"]).strip()`. `VECTOR_DIM` must match the embedding model output length (`768` for `vietnamese-bi-encoder`).
- **Shell note on Windows**: PowerShell 5.1 uses `;` instead of `&&`.
- **Safe reindexing**: `import_to_elasticsearch.py --recreate` deletes only the `products` index; it never deletes `click_logs`.
