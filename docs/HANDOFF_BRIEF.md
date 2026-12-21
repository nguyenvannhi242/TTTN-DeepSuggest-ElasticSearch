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

## 3. Việc Cần Làm Tiếp Trên PC (Theo Thứ Tự Ưu Tiên)

### Bước 1 — Chạy Live End-to-End với Docker + Elasticsearch (Ưu tiên số 1)
*(Trên laptop trước đó tạm dừng do mạng kéo `elasticsearch:8.11.4` chậm; `docker-compose.yml` đã đổi mặc định sang `docker.elastic.co`.)*

```powershell
# 1. Kéo code mới nhất và tạo .env
git pull origin main
Copy-Item .env.example .env

# 2. Build & khởi động Elasticsearch + Backend (và Kibana nếu muốn xem Dev Tools)
docker compose up -d --build elasticsearch backend

# 3. Chờ Backend sẵn sàng (lần đầu sẽ tải vietnamese-bi-encoder vào volume hf-cache)
curl http://localhost:8001/health

# 4. Nạp 1.487 sản phẩm sạch + mapping v2.0 (vi_search_analyzer & vi_autocomplete_analyzer)
docker cp scripts/import_to_elasticsearch.py backend-api:/tmp/import_to_elasticsearch.py
docker cp data/mock_products_with_embedding.json backend-api:/tmp/mock_products_with_embedding.json
docker exec backend-api python /tmp/import_to_elasticsearch.py --host http://elasticsearch:9200 --input /tmp/mock_products_with_embedding.json --recreate

# 5. Chạy 18 bài kiểm thử Live E2E + Live 60-Query Benchmark
python scripts/e2e_smoke_test.py --api-url http://localhost:8001 --es-url http://localhost:9200
python eval/run_benchmark.py --mode live --api-url http://localhost:8001 --k 5

# 6. Mở UI kiểm thử trực quan (Hybrid, Compare, Brand, Sort, Autocomplete, MMR Modal)
python -m http.server 3000 --directory frontend
# Truy cập http://localhost:3000
```

### Bước 2 — Tái tạo Embedding CÓ Tách Từ `pyvi` & Thử Nghiệm Model/Reranker
- Trên laptop lúc tái tạo vector chưa có `pyvi` (đã fallback unsegmented). Trên PC:
  - Cài `pyvi` (hoặc chạy `scripts/embed_to_json.py --force` bằng môi trường container `backend` vốn đã cài sẵn `pyvi`), sau đó re-index (`--recreate`) và chạy lại `eval/run_benchmark.py` để so sánh **có `pyvi` vs. không `pyvi`**.
  - Thử nghiệm so sánh thêm các model embedding context dài hơn & chịu lỗi không dấu tốt hơn: `intfloat/multilingual-e5-base` (768-dim, đã có sẵn routing `query:`/`passage:` trong `text_utils.py`) hoặc `BAAI/bge-m3` (1024-dim, nhớ đổi `VECTOR_DIM=1024` trong `.env` và `--recreate`).
  - Thử bật `RERANKER_ENABLED=true` (`BAAI/bge-reranker-v2-m3` hoặc model nhẹ hơn) và chạy `python eval/run_benchmark.py --mode live --include-rerank` để đo thực tế mức tăng `nDCG@5` đổi lấy latency (ms).

### Bước 3 — Mở Rộng & Nâng Cao Chất Lượng Dữ Liệu (Tùy chọn)
1. **Gộp thêm 4 danh mục đang có sẵn trong `notebook-preprocess/` (+347 SP):**
   - `adaptersac.xlsx` (150 SP), `ssd.xlsx` (74 SP), `banphim.xlsx` (71 SP), `ram.xlsx` (52 SP) — cài `openpyxl` rồi dùng `scripts/build_dataset.py` + `scripts/clean_catalog.py`.
2. **Xử lý giá giả & dữ liệu khuyết:**
   - 48/49 SP nhóm `PC - Máy tính chơi game, Làm việc` đang mang giá giả `25,680,000` (đã gắn `price_suspect: true`).
   - 7 SP có `price: null` (4 Máy giặt, 3 Máy lạnh) và 15 SP thiếu `image_url`.
3. **Faceted Search nâng cao:**
   - Trích thêm thuộc tính có cấu trúc (`ram_gb`, `storage_gb`, `screen_inch`, `has_inverter`) vào mapping ES để lọc sâu hơn ngoài `category` và `brand`.
4. **Repo Hygiene (nếu muốn làm gọn Git lâu dài):**
   - Chuyển `data/mock_products_with_embedding.json` (~45 MB) và các `.xlsx` sang **Git LFS** hoặc release assets.

---

## 4. Lưu Ý Kỹ Thuật Khi Tiếp Tục Trên PC

- **Cổng dịch vụ:** Backend trên host là **`http://localhost:8001`** (`8001:8000` trong container), Elasticsearch **`9200`**, Kibana **`5601`**.
- **An toàn dữ liệu click:** `import_to_elasticsearch.py --recreate` chỉ xóa/tạo lại index `products`, **không bao giờ xóa `click_logs`**.
- **Không commit `.env`:** file `.env` đã nằm trong `.gitignore`; chỉ cập nhật `.env.example` khi thêm biến mới.
- **Kiểm tra trước khi commit mới:** luôn chạy `ruff check backend scripts eval tests run_all.py`, `pytest -v`, và `node --check frontend/app.js`.
