# Work Handoff Brief — DeepSuggest v2.0 (Chuyển sang PC làm tiếp)

- **Repository:** `https://github.com/nguyenvannhi242/TTTN-DeepSuggest-ElasticSearch`
- **Branch:** `main`
- **Tác giả / Người thực hiện:** Nguyễn Văn Nhi
- **Mục tiêu:** Hoàn thiện & mở rộng hệ thống Tìm kiếm Lai (Hybrid Search) và Gợi ý Sản phẩm Tiếng Việt chuẩn kỹ thuật (kết hợp rèn luyện kỹ năng IR/NLP, Elasticsearch 8.x, FastAPI, Docker, QA & Evaluation).

---

## 1. Tóm Tắt Những Gì Đã Hoàn Tất

Toàn bộ kiến trúc đã được nâng cấp từ bản demo ban đầu lên **DeepSuggest v2.0** với các commit atomic rõ ràng trên `main`:

1. **Hạ tầng & DevOps (`389bb4c`, `a78849f`):**
   - Khôi phục `backend/Dockerfile` (multi-stage Python 3.11 + PyTorch CPU wheel + non-root `appuser` + `/health`) và `backend/requirements.txt` (trước đây rỗng 0 byte).
   - Nâng cấp `docker-compose.yml` (volume cache `hf-cache`, healthcheck backend, chuyển mặc định image ES/Kibana sang Elastic CDN `docker.elastic.co` để tải nhanh hơn từ Việt Nam), `.env.example`, `run_all.py`.
   - Thêm `scripts/e2e_smoke_test.py` (18 bài kiểm thử live E2E thuần Python stdlib).

2. **Lõi NLP, Hybrid Search & Recommendation (`389bb4c`, `3b91656`, `92102ff`, `0e9e1a0`):**
   - `backend/app/config.py`: cấu hình tập trung qua `pydantic-settings` (sửa lỗi gọi `load_dotenv()` sau khi nạp model).
   - `backend/app/query_parser.py`: phân tích khoảng giá tiếng Việt đa dạng (thập phân, `triệu/tr/củ/k/nghìn/ngàn/đ/vnđ`, 4 tầng ưu tiên, cận trên mở dùng `None` thay `inf`, tự strip chuỗi giá khỏi `clean_query`, chống nhận diện nhầm `iPhone 15`, `4K`, `16GB`, `5G`, `củ sạc 65W`).
   - `backend/app/text_utils.py`: làm sạch rác scrape, xử lý đồng nhất cả `;`/`:` và `|`/`::` (vá lỗi mất thông số của 472 SP thuộc 4 danh mục Máy giặt/Máy lạnh/Sạc dự phòng/Chuột), lọc key rác `name_N`/`value_N`, rút gọn vừa cửa sổ 256 token của PhoBERT, hỗ trợ tách từ `pyvi`.
   - `backend/app/fusion.py` & `backend/app/reranker.py`: Reciprocal Rank Fusion (RRF), Weighted Linear Fusion, Maximal Marginal Relevance (MMR) kết hợp phân khúc giá, nhãn giải thích tiếng Việt, Cross-Encoder Reranker tùy chọn (`BAAI/bge-reranker-v2-m3`).
   - `backend/app/es_client.py` & `backend/app/main.py`: `lifespan` + DI (không nạp model lúc import), route đồng bộ chạy trên threadpool (không chặn event loop), pre-filter gốc trên Elasticsearch 8.11 (`bool.filter` & `knn.filter`), loại `product_embedding` khỏi payload API, chống spam click theo cooldown (`refresh=False`), thêm `/health`, `/search-hybrid`, `/brands`, `/suggest`, lọc `brand` và `sort_by` (`relevance`, `price_asc`, `price_desc`, `popular`).

3. **Pipeline Dữ liệu, Làm sạch Catalog & Tái tạo Vector (`d86fb2c`, `3d0f065`, `332ee29`):**
   - `scripts/build_dataset.py` (ETL tái lập thay notebook), `scripts/clean_catalog.py` (idempotent), `backend/app/brand_extractor.py` (phủ **100% — 1.487/1.487 SP**, có guard chống nhầm `2.5 HP` máy lạnh thành hãng `HP`).
   - Làm sạch `data/mock_products.json` (`1.491 → 1.487` SP sau khi khử 4 trùng lặp; 0 rác crawl/lệch cột chuột/nhiễu `Comment:`; chuẩn hóa danh mục `"PC - Máy tính chơi game, Làm việc"`; gắn cờ `price_suspect: true` cho 55 SP gồm 7 null + 48 PC giá giả `25.68M`).
   - Nâng cấp `scripts/embed_to_json.py` (MD5 cache loại `price`/`image_url`) và `scripts/import_to_elasticsearch.py` (`vi_search_analyzer`, `vi_autocomplete_analyzer`, `price: double`, `VECTOR_DIM=768`, `--recreate` giữ nguyên `click_logs`).
   - Tái tạo xong 1.487 vector sạch 768 chiều trong `data/mock_products_with_embedding.json`.

4. **Frontend, Đánh giá Thực nghiệm, QA & Tài liệu (`ea53f2a`, `92dba25`, `ea32f7b`, `601d91b`, `b9ba608`, `7872585`):**
   - `frontend/`: vá sạch XSS (`escapeHtml`, `sanitizeUrl`), bỏ DOM leak `fakeBtn`, thêm Hybrid vs. Compare Mode, filter chips tự nhận diện, lọc hãng `#brand-select`, sắp xếp `#sort-select`, live autocomplete `#suggest-dropdown` (ARIA + ↑/↓/Enter/Esc), badge hãng & `"Giá tham khảo"`.
   - `eval/benchmark_queries.json` (60 truy vấn tiếng Việt 4 nhóm khớp ID thật), `eval/run_benchmark.py`, `scripts/evaluate_similarity.py` (sửa `knn.filter`, thêm Price-Tier P@K, ILD@K, Coverage, MMR).
   - `tests/` (**137 unit tests `pytest`** chạy offline 100%) + `pyproject.toml` + `.github/workflows/ci.yml`.
   - Đồng bộ `README.md`, `docs/PRICE_FILTERING_LOGIC.md`, `.github/copilot-instructions.md`.

---

## 2. Trạng Thái Kiểm Chứng Hiện Tại

- `pytest -v`: **137 passed** (0 fail)
- `ruff check backend scripts eval tests run_all.py`: **All checks passed!**
- `node --check frontend/app.js`: **OK**
- `docker compose config --quiet`: **OK**
- **Kết quả Ablation Study (60 truy vấn, K=5, `vietnamese-bi-encoder` cục bộ chưa cài `pyvi`):**
  - Co cụm vector `cos > 0.99`: **`106 → 53` (-50%)**; `cos > 0.999`: **`18 → 4` (-77.8%)**
  - `Hybrid Linear (α=0.50)`: P@5 **`0.8433 → 0.8767`**, MRR@5 **`0.8728 → 0.9125`**, nDCG@5 **`0.7617 → 0.7842`**
  - `Hybrid RRF (k=60)`: P@5 **`0.8167 → 0.8433`**, MRR@5 **`0.8792 → 0.9139`**, nDCG@5 **`0.7477 → 0.7691`**
  - Recommendation `MMR (λ=0.70)`: ILD@5 **`0.1222 → 0.1755` (+43.6% vs gốc)**, Coverage **`48.96%` (728/1.487)**

---

## 3. Tiến Độ Tiếp Nối Trên PC (Cập Nhật)

### ✅ Bước 1 — Live End-to-End Docker + Elasticsearch + Tối Ưu BM25 (ĐÃ HOÀN TẤT)
- Đã khởi chạy `elasticsearch:8.11.4` + `backend-api` qua Docker Compose và nạp đủ **1.487 sản phẩm** (`768-dim`).
- **18/18 bài kiểm thử Live E2E (`scripts/e2e_smoke_test.py`) PASS hoàn toàn.**
- Phát hiện & vá 2 lỗi thực tế qua Live Benchmark:
  1. `eval/run_benchmark.py`: mở lớp lồng `doc["product"]["price"]` trong `price_compliance_rate` (sửa lỗi báo nhầm `0.0%` cho `/search-hybrid` & `/search-semantic-suggestions`).
  2. `scripts/import_to_elasticsearch.py` & `backend/app/es_client.py`: tách `vi_index_analyzer` + `synonym_graph` (search-time), bổ sung `category.text` và `brand.text` vào truy vấn BM25 `cross_fields`, giới hạn fuzzy `AUTO:5,8` tránh khớp nhầm âm tiết ngắn tiếng Việt → nâng Live BM25 `P@5` từ **`0.6333 → 0.9000`**, `MRR@5` từ **`0.7367 → 0.9750`**, `Price Compl.` **`100.0%`**.

### ✅ Bước 2 — Tái Tạo Embedding Có `pyvi`, Tinh Chỉnh Trọng Số & Đo Cross-Encoder (ĐÃ HOÀN TẤT)
- Đã tái tạo toàn bộ 1.487 vector trong `data/mock_products_with_embedding.json` **có tách từ `pyvi`** và re-index Elasticsearch (`--recreate`):
  - `Hybrid RRF` tăng `P@5: 0.8433 → 0.8600`, `MRR@5: 0.8986 → 0.9172`, `nDCG@5: 0.7829 → 0.7901`.
  - Gợi ý `MMR (λ=0.70)` đạt **Catalog Coverage `50.71%` (754/1.487 SP)**; `Cosine Top-K` tăng `Price-Tier P@5` từ `0.5788 → 0.5990`.
- Đã quét trọng số Hybrid và cập nhật mặc định **`HYBRID_BM25_WEIGHT=0.65` / `HYBRID_KNN_WEIGHT=0.35`**:
  - **`Hybrid Linear (α=0.35)`** đạt đỉnh toàn hệ thống: **`P@5 = 0.9133`**, **`R@5 = 0.2477`**, **`MRR@5 = 0.9783`**, **`nDCG@5 = 0.8472`**, **`Price Compl. = 100.0%`**, latency p50 **`63.3 ms`** (vượt cả BM25 và Semantic đơn lẻ).
- Đã đo thực nghiệm **Cross-Encoder Reranker (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`)** ở chế độ Live: tăng mạnh `semantic_intent` (`MRR@5: 0.7689 → 0.8667`, `nDCG@5: 0.6266 → 0.6683`) nhưng tăng latency CPU lên `1217.6 ms` — xác nhận nên giữ mặc định `RERANKER_ENABLED=false` trên CPU và bật qua `rerank=true` khi cần.

### ✅ Bước 3 — Mở Rộng Catalog, Structured Facets & So Sánh Embedding Model (ĐÃ HOÀN TẤT)
1. **Gộp thêm 4 danh mục (+347 SP) qua `scripts/merge_extra_categories.py`:**
   - Mở rộng từ **1.487 → 1.834 sản phẩm** trên **14 danh mục** (`Adapter sạc`: 150, `Ổ cứng SSD`: 74, `Bàn phím`: 71, `RAM`: 52), **104 hãng**, giữ **100.00% brand coverage (1.834/1.834 SP)** và `0` rác scrape.
   - Đã sinh tăng cường embedding `pyvi` cho 347 SP mới (tận dụng cache MD5 cho 1.487 SP cũ) và re-index Elasticsearch 8.11 (`18/18` Live E2E PASS; `Hybrid Linear α=0.35` đạt `P@5 = 0.8900`, `MRR@5 = 0.9583`, `nDCG@5 = 0.8238`, `59.54 ms` p50).
2. **Structured Facets (`backend/app/spec_extractor.py`, ES mapping, `GET /facets`, UI badges):**
   - Trích xuất có kiểm soát theo danh mục: `ram_gb` (629 SP), `storage_gb` (650 SP), `screen_inch` (512 SP), `has_inverter` (349/349 Máy lạnh & Máy giặt).
   - Bổ sung lọc `ram_gb`, `storage_gb`, `has_inverter`, `min_screen_inch`, `max_screen_inch` trên `/search-hybrid` & `/products`, thêm `GET /facets`, hiển thị badge thông số trên `frontend/app.js`, và nâng bộ test lên **149/149 `pytest` PASS**.
3. **So sánh Embedding Model trên RTX 5070 (`intfloat/multilingual-e5-base` vs. `vietnamese-bi-encoder`):**
   - `intfloat/multilingual-e5-base` (768-dim, `query:`/`passage:`) vượt trội về truy xuất ngữ nghĩa: Dense `nDCG@5` **`0.7435` vs `0.6424` (+0.1011)**, đặc biệt nhóm `no_diacritics_typo` **`0.5826` vs `0.4224` (+0.1602)**; Hybrid Linear `nDCG@5` **`0.8226` vs `0.7934`**.
   - `vietnamese-bi-encoder` nhẹ hơn và giữ độ phân tán cosine cho MMR cao hơn (`ILD@5 = 0.1699` vs `0.0637`).

### ⏭️ Tùy Chọn Nâng Cấp Tiếp Theo (Nếu Cần)
1. **Xử lý giá giả & dữ liệu khuyết:** 48/49 SP nhóm `PC - Máy tính chơi game, Làm việc` mang giá giả `25,680,000` (đã gắn `price_suspect: true`); 7 SP `price: null`; 165 SP thiếu `image_url` (gồm 150 `Adapter sạc`).
2. **Repo Hygiene:** cân nhắc chuyển `data/mock_products_with_embedding.json` và các `.xlsx` sang **Git LFS** hoặc release assets.

---

## 4. Lưu Ý Kỹ Thuật Khi Tiếp Tục Trên PC

- **Cổng dịch vụ:** Backend trên host là **`http://localhost:8001`** (`8001:8000` trong container), Elasticsearch **`9200`**, Kibana **`5601`**.
- **An toàn dữ liệu click:** `import_to_elasticsearch.py --recreate` chỉ xóa/tạo lại index `products`, **không bao giờ xóa `click_logs`**.
- **Không commit `.env`:** file `.env` đã nằm trong `.gitignore`; chỉ cập nhật `.env.example` khi thêm biến mới.
- **Kiểm tra trước khi commit mới:** luôn chạy `ruff check backend scripts eval tests run_all.py`, `pytest -v`, và `node --check frontend/app.js`.
