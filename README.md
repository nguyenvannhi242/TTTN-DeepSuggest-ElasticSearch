# 🧠 DeepSuggest v2.0 — Hệ Thống Tìm Kiếm Lai (Hybrid Search) & Gợi Ý Sản Phẩm Tiếng Việt

<p align="center">
  <img src="https://img.shields.io/badge/Version-2.0.0-4F46E5?style=for-the-badge" alt="Version 2.0.0" />
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/FastAPI-Lifespan_DI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Elasticsearch-8.11.4-005571?style=for-the-badge&logo=elasticsearch&logoColor=white" alt="Elasticsearch" />
  <img src="https://img.shields.io/badge/Docker-Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white" alt="Docker" />
  <img src="https://img.shields.io/badge/PyTorch-CPU_Optimized-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/HuggingFace-Vietnamese_Bi--Encoder-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="HuggingFace" />
</p>

> **DeepSuggest v2.0** là hệ thống tìm kiếm lai (**True Hybrid Search: BM25 + HNSW kNN**) và gợi ý sản phẩm dựa trên nội dung (**Content-Based Recommendation with MMR**) dành cho dữ liệu thương mại điện tử tiếng Việt. Phiên bản v2.0 nâng cấp toàn diện từ pipeline xử lý ngôn ngữ tiếng Việt, bộ phân tích câu truy vấn giá tự nhiên, hợp nhất xếp hạng **Reciprocal Rank Fusion (RRF) / Weighted Linear Fusion**, Cross-Encoder reranking tùy chọn, đến bộ đánh giá thực nghiệm chuẩn IR.

---

## 📑 Mục Lục
- [🌟 Tính Năng Nổi Bật (v2.0)](#-tính-năng-nổi-bật-v20)
- [🏛️ Kiến Trúc Hệ Thống](#️-kiến-trúc-hệ-thống)
- [📊 Kết Quả Đánh Giá Thực Nghiệm (Evaluation & Ablation Study)](#-kết-quả-đánh-giá-thực-nghiệm-evaluation--ablation-study)
- [📁 Cấu Trúc Thư Mục](#-cấu-trúc-thư-mục)
- [🚀 Hướng Dẫn Khởi Chạy Nhanh (Quick Start)](#-hướng-dẫn-khởi-chạy-nhanh-quick-start)
- [🤖 Sử Dụng Orchestrator (`run_all.py`)](#-sử-dụng-orchestrator-run_allpy)
- [🧪 Kiểm Thử, Lint & Đánh Giá](#-kiểm-thử-lint--đánh-giá)
- [🔌 Đặc Tả API Endpoints](#-đặc-tả-api-endpoints)
- [💻 Công Nghệ Sử Dụng](#-công-nghệ-sử-dụng)
- [📚 Tài Liệu Kỹ Thuật Bổ Sung](#-tài-liệu-kỹ-thuật-bổ-sung)
- [👤 Tác Giả & Bảo Trì](#-tác-giả--bảo-trì)

---

## 🌟 Tính Năng Nổi Bật (v2.0)

* **🧠 Hiểu Truy Vấn Tiếng Việt (`backend/app/query_parser.py`):**
  * Trích xuất chính xác khoảng giá tự nhiên với số thập phân/phân tách hàng nghìn và đầy đủ đơn vị: `triệu`, `trieu`, `tr`, `củ`, `cu`, `nghìn`, `nghin`, `ngàn`, `ngan`, `k`, `đ`, `đồng`, `dong`, `vnd`, `vnđ`.
  * Hỗ trợ 4 tầng ưu tiên: khoảng giá (`5-10 triệu`, `500k đến 2tr`), cận trên (`dưới 15 triệu`, `<= 10tr`, `15tr trở xuống`), cận dưới mở (`trên 10 củ`, `>= 15tr`, `từ 20 triệu` với `price_max = None`), và ngân sách xấp xỉ/đứng riêng (`khoảng 10 triệu` với dải thích ứng `±15%`, tối thiểu `200,000` VND).
  * Tự động loại bỏ cụm giá và từ nối dư thừa (`giá`, `tầm giá`, `trong khoảng`) khỏi `clean_query`, đồng thời **chống nhận diện nhầm thông số kỹ thuật** (`iPhone 15`, `4K`, `16GB`, `5000mAh`, `15.6 inch`, `RTX 4060`, `5G`, `củ sạc 65W`).
* **🔍 Tìm Kiếm Lai Thực Thụ (`GET /search-hybrid`):**
  * Kết hợp **BM25 pre-filter** trên Elasticsearch 8.11 với custom analyzer `vi_search_analyzer` (`standard` tokenizer + `lowercase` + `asciifolding` + từ điển đồng nghĩa điện máy/công nghệ tiếng Việt + `fuzziness: AUTO`, ưu tiên `name^3`) và **HNSW kNN pre-filter** (`knn.filter`).
  * Hợp nhất xếp hạng bằng **Reciprocal Rank Fusion (RRF)** hoặc **Weighted Linear Fusion** (Min-Max normalized) trong `backend/app/fusion.py`, kèm nhãn giải thích tiếng Việt (`Khớp từ khóa (#1) & ngữ nghĩa (#2)`).
  * Hỗ trợ tùy chọn Stage-2 **Cross-Encoder Reranking** (`BAAI/bge-reranker-v2-m3`, bật qua `RERANKER_ENABLED=true` và tham số `rerank=true`).
* **📝 Pipeline NLP Tiếng Việt & MD5 Cache Thông Minh:**
  * `scripts/build_dataset.py` thay thế bước xử lý thủ công bằng ETL tái lập hoàn toàn (chuẩn hóa schema, giá, text và khử trùng lặp ID).
  * `backend/app/text_utils.py` làm sạch nhiễu crawl (`"Xem thông tin hãng"`, lỗi dính câu), trích xuất ưu tiên thông số kỹ thuật quan trọng để vừa vặn cửa sổ **256 token** của PhoBERT/`vietnamese-bi-encoder`, hỗ trợ tách từ tiếng Việt bằng `pyvi`.
  * `scripts/embed_to_json.py` dùng **MD5 hash thông minh** chỉ băm các trường ảnh hưởng ngữ nghĩa (`id`, `name`, `description`, tùy chọn `category`, `model_name`, `use_segmentation`, `include_category`) — **loại trừ `price` và `image_url`** để cập nhật giá/ảnh không phải tính lại embedding.
* **🎯 Gợi Ý Đa Dạng Hóa MMR (`GET /recommend/{product_doc_id}`):**
  * Loại trừ chính sản phẩm đang xem ngay trong `knn.filter` của Elasticsearch 8.x.
  * Áp dụng **Maximal Marginal Relevance (MMR)** kết hợp độ tương đồng phân khúc giá (`price_weight=0.15`) và sinh nhãn giải thích tiếng Việt (*"Rất tương đồng ngữ nghĩa · cùng danh mục · cùng tầm giá"*).
  * Tự động loại trường `product_embedding` khỏi mọi payload trả về API để giảm băng thông và độ trễ.
* **🛡️ Backend & Frontend Đã Gia Cố (Hardened v2.0):**
  * FastAPI quản lý vòng đời bằng `lifespan` (không nạp model lúc import), Dependency Injection `ESClient`, cấu hình tập trung bằng `pydantic-settings` (`config.py`), schema Pydantic v2 (`schemas.py`), các route đồng bộ chạy trên threadpool không chặn event loop.
  * Endpoint `GET /health` báo cáo trạng thái Elasticsearch, embedding model và reranker; `POST /log-click` chống spam click theo cooldown (`client_id`, `refresh=False`).
  * Giao diện `frontend/` chống XSS (`escapeHtml`, `sanitizeUrl`), có bộ lọc giá tương tác, chip hiển thị bộ lọc đã nhận diện (`parsed_filters`), và nút chuyển đổi **Hybrid Mode vs. Compare Mode** (so sánh song song Keyword BM25 và Semantic kNN).

---

## 🏛️ Kiến Trúc Hệ Thống

```mermaid
flowchart TD
    subgraph ETL["Offline Data & NLP Pipeline"]
        Raw["Raw Excel / CSV Catalog"] --> Build["scripts/build_dataset.py or preprocess_csv.py"]
        Build --> CleanJSON["data/mock_products.json"]
        CleanJSON --> TextUtils["backend/app/text_utils.py (Clean, Key Specs, pyvi)"]
        TextUtils --> Embed["scripts/embed_to_json.py (Bi-Encoder + Smart MD5 Cache)"]
        Embed --> VectorJSON["data/mock_products_with_embedding.json (768-dim)"]
        VectorJSON --> Import["scripts/import_to_elasticsearch.py (Validate & Bulk)"]
    end

    subgraph ES["Elasticsearch 8.11.4 Cluster"]
        Import --> ProductsIdx[("products Index (vi_search_analyzer, double price, HNSW 768-dim)")]
        API -->|"Pre-filtered BM25 + kNN.filter"| ProductsIdx
        API -->|"Click Logs & Rating Aggs"| ClickIdx[("click_logs Index (refresh=False)")]
    end

    subgraph Backend["FastAPI Service v2.0 (Host Port 8001)"]
        API["main.py (lifespan + DI + /health)"] --> Parser["query_parser.py (VI Price Extraction & clean_query)"]
        API --> Client["es_client.py (Hybrid, kNN, MMR, Deduplication)"]
        Client --> Fusion["fusion.py (RRF, Linear, MMR, Explainability)"]
        Client --> Rerank["reranker.py (Optional Cross-Encoder)"]
    end

    subgraph UI["Frontend Web Client"]
        Web["frontend/ (XSS-safe, Filter Chips, Hybrid & Compare Mode)"] <-->|"REST API Calls"| API
    end

    subgraph Eval["Evaluation & Testing"]
        Bench["eval/run_benchmark.py (60 VI Queries, Ablation)"] -.->|"Offline or Live"| Backend
        SimEval["scripts/evaluate_similarity.py (Price-Tier, ILD, Coverage)"] -.->|"Offline or ES 8.x"| ProductsIdx
    end
```

---

## 📊 Kết Quả Đánh Giá Thực Nghiệm (Evaluation & Ablation Study)

Tất cả số liệu dưới đây được đo trực tiếp trên danh mục **1,487 sản phẩm sạch** thực tế (`data/mock_products.json` & `data/mock_products_with_embedding.json`), đảm bảo khả năng tái lập hoàn toàn qua `eval/run_benchmark.py` và `scripts/evaluate_similarity.py`.

### 1. Search Benchmark (60 truy vấn tiếng Việt, `K=5`)

Bộ truy vấn `eval/benchmark_queries.json` bao gồm **4 nhóm**: `exact_keyword`, `semantic_intent`, `price_constrained`, và `no_diacritics_typo`.

#### a) Fast Offline Ablation (TF-IDF word+char proxy)

| Phương pháp | P@5 | R@5 | MRR@5 | nDCG@5 | Price Compl. |
|---|---:|---:|---:|---:|---:|
| `BM25 (Raw / No Fold)` | 0.6267 | 0.1893 | 0.7417 | 0.6144 | 66.7% |
| `BM25 (VI Fold + Pre-Filter)` | 0.8667 | 0.2377 | 0.9172 | 0.8206 | 100.0% |
| `Dense Cosine (TF-IDF Proxy)` | 0.8633 | 0.2338 | 0.8603 | 0.8074 | 100.0% |
| **`Hybrid RRF (k=60)`** | **0.9067** | **0.2438** | **0.9325** | **0.8431** | **100.0%** |
| `Hybrid Linear (alpha=0.50)` | 0.8833 | 0.2437 | 0.8833 | 0.8189 | 100.0% |

> **Nhận xét:** Chỉ riêng việc bổ sung **bỏ dấu tiếng Việt (`asciifolding`) + NLP price pre-filter** đã nâng `BM25` từ `P@5 = 0.6267` lên `0.8667` và **Price Compliance từ `66.7%` lên `100.0%`**. Hợp nhất **`Hybrid RRF (k=60)`** đạt kết quả tốt nhất trên toàn bộ các chỉ số IR (`P@5 = 0.9067`, `MRR@5 = 0.9325`, `nDCG@5 = 0.8431`).

#### b) Full Offline Bi-Encoder Ablation (`vietnamese-bi-encoder` — So sánh Trước vs. Sau làm sạch dữ liệu)

| Phương pháp (1,487 SP sạch) | P@5 | R@5 | MRR@5 | nDCG@5 | Price Compl. | Latency p50 |
|---|---:|---:|---:|---:|---:|---:|
| `Dense Cosine` *(trước làm sạch)* | 0.7433 | 0.1823 | 0.8333 | 0.6639 | 100.0% | 38.98 ms |
| `Dense Cosine` *(sau làm sạch)* | **0.7533** | **0.1926** | **0.8339** | **0.6704** | 100.0% | 39.61 ms |
| `Hybrid RRF (k=60)` *(trước → sau)* | 0.8167 → **0.8433** | 0.2039 → **0.2298** | 0.8792 → **0.9139** | 0.7477 → **0.7691** | 100.0% | 47.12 ms |
| `Hybrid Linear (α=0.50)` *(trước → sau)* | 0.8433 → **0.8767** | 0.2245 → **0.2396** | 0.8728 → **0.9125** | 0.7617 → **0.7842** | 100.0% | 36.18 ms |

> **Phát hiện quan trọng:** Làm sạch nhiễu crawl (`clean_catalog.py` + `text_utils.py` hỗ trợ cả `;` và `|`/`::`) và tái tạo embedding giúp **giảm 50% hiện tượng co cụm vector (`cos > 0.99`: `106 → 53`; `cos > 0.999`: `18 → 4`)**, tăng mạnh `Hybrid Linear` (**P@5 +0.0334**, **MRR@5 +0.0397**, **nDCG@5 +0.0225**) và tăng `Dense Cosine` ở nhóm không dấu/sai chính tả (`0.4896 → 0.5304`).

#### c) Live Elasticsearch 8.11 + FastAPI Benchmark (`vietnamese-bi-encoder` + tách từ `pyvi`, 1,487 SP)

| Phương pháp (Live API, `K=5`) | P@5 | R@5 | MRR@5 | nDCG@5 | Price Compl. | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `BM25 (/search-keyword)` *(vi_index + synonym_graph + cross_fields)* | 0.9000 | 0.2364 | 0.9750 | 0.8364 | 100.0% | **18.52** | **35.60** |
| `Semantic (/search-semantic-suggestions)` *(pyvi HNSW kNN)* | 0.7367 | 0.1859 | 0.8422 | 0.6714 | 100.0% | 46.95 | 66.56 |
| `Hybrid RRF (0.65 / 0.35)` | 0.8833 | 0.2387 | 0.9214 | 0.8221 | 100.0% | 63.12 | 77.70 |
| **`Hybrid Linear (α=0.35 — 65% BM25 / 35% kNN)`** | **0.9133** | **0.2477** | **0.9783** | **0.8472** | **100.0%** | **63.31** | **77.31** |
| `Hybrid RRF + Rerank (mmarco-mMiniLMv2-L12)` | 0.8567 | 0.2362 | 0.9222 | 0.8035 | 100.0% | 1217.64 | 1597.19 |

> **Tổng kết Live Ablation:**
> - **Tối ưu Elasticsearch BM25** (tách `vi_index_analyzer` + `synonym_graph`, thêm `category.text`/`brand.text` vào `cross_fields` và giới hạn fuzzy `AUTO:5,8`) nâng BM25 Live từ `P@5 = 0.6333` lên **`0.9000`** (`MRR@5 = 0.9750`, `Price Compl. = 100.0%`).
> - **Tái tạo vector có tách từ `pyvi`** đồng bộ hóa token giữa index và truy vấn, nâng `Hybrid RRF` (`P@5: 0.8433 → 0.8600`, `MRR@5: 0.8986 → 0.9172`) và đưa độ phủ gợi ý MMR vượt mốc 50%.
> - **`Hybrid Linear (α=0.35)`** vượt trội cả BM25 đơn lẻ lẫn Semantic đơn lẻ trên mọi chỉ số tổng thể (`P@5 = 0.9133`, `R@5 = 0.2477`, `MRR@5 = 0.9783`, `nDCG@5 = 0.8472`, đặc biệt `no_diacritics_typo` đạt `nDCG@5 = 0.8306`) với độ trễ chỉ `63.3 ms`.
> - **Cross-Encoder Reranker (`mmarco-mMiniLMv2`)** cải thiện mạnh nhóm `semantic_intent` (`MRR@5: 0.7689 → 0.8667`, `nDCG@5: 0.6266 → 0.6683`) nhưng tăng latency CPU lên `~1.22 s` và nhạy với truy vấn không dấu — nên giữ `RERANKER_ENABLED=false` mặc định trên CPU và bật theo nhu cầu (`rerank=true`).

#### d) Mở Rộng Catalog (1,834 SP / 14 Danh Mục) & So Sánh Embedding Model (`vietnamese-bi-encoder` vs. `multilingual-e5-base`)

Sau khi gộp thêm 4 danh mục (`Adapter sạc`, `Ổ cứng SSD`, `Bàn phím`, `RAM` — `+347 SP`, tổng **1,834 SP**, **104 hãng**, **100% brand coverage**):
- **Live API (`vietnamese-bi-encoder` + `pyvi`, `K=5`):** `Hybrid Linear (α=0.35)` tiếp tục dẫn đầu với **`P@5 = 0.8900`**, **`R@5 = 0.2437`**, **`MRR@5 = 0.9583`**, **`nDCG@5 = 0.8238`**, **`Price Compl. = 100.0%`**, p50 **`59.54 ms`** (vượt BM25 đơn lẻ `0.8867 / 0.8203`).

| Model (768-dim, 1,834 SP, Offline Ablation `K=5`) | Dense P@5 | Dense MRR@5 | Dense nDCG@5 | Dense `no_diacritics_typo` | Hybrid Linear P@5 | Hybrid Linear nDCG@5 | Reco Price-Tier P@5 | Reco MMR ILD@5 | Reco MMR Cov% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bkai-foundation-models/vietnamese-bi-encoder` *(+ `pyvi`)* | 0.7033 | 0.8047 | 0.6424 | 0.4224 | 0.8600 | 0.7934 | 0.5769 | **0.1699** | 41.82% (767) |
| **`intfloat/multilingual-e5-base`** *(`query:`/`passage:`)* | **0.7767** | **0.8831** | **0.7435** | **0.5826** | **0.8833** | **0.8226** | **0.6100** | 0.0637 | **42.15% (773)** |

> **So sánh hai model (cùng 768-dim, đổi qua `.env` không cần sửa code):** `intfloat/multilingual-e5-base` vượt trội rõ rệt về truy xuất ngữ nghĩa trên cả 4 nhóm truy vấn (`+0.1011 nDCG@5` tổng thể, **`+0.1602`** ở nhóm không dấu/sai chính tả, không cần `pyvi`), trong khi `vietnamese-bi-encoder` nhẹ hơn (~540 MB) và có phân tán cosine rộng hơn (`ILD@5 = 0.1699` vs. `0.0637`).

### 2. Recommendation Quality (200 sản phẩm phân tầng / 10 danh mục, `K=5`)

| Phương pháp | Cat P@5 *(baseline)* | Price-Tier P@5 (±35%) | ILD@5 (Đa dạng) | Catalog Coverage |
|---|---:|---:|---:|---:|
| `Cosine Top-K` *(trước làm sạch)* | 0.9950 | 0.5840 | 0.1222 | 46.81% (698/1,491) |
| `Cosine Top-K` *(sau làm sạch, chưa `pyvi`)* | 0.9960 | 0.5788 | 0.1437 (+17.6%) | 47.41% (705/1,487) |
| `Cosine Top-K` *(sau làm sạch + `pyvi`)* | **0.9970** | **0.5990** | 0.1332 | 48.69% (724/1,487) |
| `MMR Top-K (lambda=0.70)` *(chưa `pyvi`)* | 0.9950 | 0.5879 | **0.1755 (+43.6% vs gốc)** | 48.96% (728/1,487) |
| **`MMR Top-K (lambda=0.70)` *(+ `pyvi`)*** | 0.9950 | **0.5899** | 0.1577 (+29.1% vs gốc) | **50.71% (754/1,487)** |

> *Lưu ý:* `Cat P@5` được giữ làm baseline tham khảo vì có nguy cơ rò rỉ nhãn danh mục khi tên danh mục được đưa vào vector embedding. Kết hợp **làm sạch dữ liệu + tách từ `pyvi` + MMR Top-K** đạt **Catalog Coverage `50.71%` (754/1,487 SP)** và tăng mạnh `Price-Tier P@5` của Cosine lên **`0.5990`**.

---

## 📁 Cấu Trúc Thư Mục

```bash
TTTN-DeepSuggest-ElasticSearch/
├── .github/
│   └── copilot-instructions.md       # Hướng dẫn kiến trúc & quy ước cho AI assistant
├── backend/                          # Dịch vụ FastAPI v2.0
│   ├── app/
│   │   ├── __init__.py
│   │   ├── config.py                 # Quản lý cấu hình qua pydantic-settings (.env)
│   │   ├── schemas.py                # Pydantic v2 request/response schemas
│   │   ├── query_parser.py           # Phân tích truy vấn & trích xuất giá tiếng Việt
│   │   ├── brand_extractor.py        # Trích xuất thương hiệu chuẩn hóa (phủ 100% catalog)
│   │   ├── spec_extractor.py         # Trích xuất thuộc tính có cấu trúc (RAM, SSD, màn hình, Inverter)
│   │   ├── text_utils.py             # Làm sạch nhiễu crawl, trích specs, tách từ pyvi
│   │   ├── fusion.py                 # RRF, Weighted Linear Fusion, MMR & giải thích
│   │   ├── reranker.py               # Cross-Encoder reranker tùy chọn
│   │   ├── es_client.py              # ESClient DI, pre-filtered BM25/kNN, facets & suggest
│   │   └── main.py                   # Lifespan, routes, CORS & /health
│   ├── Dockerfile                    # Docker image tối ưu PyTorch CPU
│   └── requirements.txt
├── data/                             # Dữ liệu sản phẩm & vector cache
│   ├── mock_products.json            # Danh mục 1,834 sản phẩm (14 danh mục, 100% brand & specs)
│   ├── mock_products_with_embedding.json # Sản phẩm kèm vector 768 chiều (pyvi)
│   └── sample_products.json          # Mẫu phân tầng 56 SP (14 danh mục) cho CI/test
├── docs/
│   └── PRICE_FILTERING_LOGIC.md      # Chi tiết logic bóc tách giá & pre-filter ES 8.11
├── eval/                             # Bộ benchmark & ablation study chuẩn IR
│   ├── benchmark_queries.json        # 60 truy vấn tiếng Việt (4 nhóm)
│   └── run_benchmark.py              # Runner đánh giá offline & live API
├── frontend/                         # Giao diện web tĩnh (Vanilla HTML/CSS/JS)
│   ├── index.html
│   ├── style.css
│   └── app.js                        # Hybrid/Compare, facets, sort, autocomplete, XSS-safe
├── scripts/                          # Pipeline ETL, embedding & import offline
│   ├── build_dataset.py              # ETL tái lập thay thế notebook thủ công
│   ├── merge_extra_categories.py     # Gộp thêm 4 danh mục mở rộng (Adapter, SSD, Bàn phím, RAM)
│   ├── clean_catalog.py              # Làm sạch catalog, khử trùng lặp, gán brand/specs/price_suspect
│   ├── preprocess_csv.py             # Tiền xử lý CSV/Excel đơn lẻ
│   ├── embed_to_json.py              # Sinh embedding 768 chiều + MD5 cache thông minh
│   ├── import_to_elasticsearch.py    # Tạo index vi_index/vi_search/vi_autocomplete + facets, bulk
│   ├── evaluate_similarity.py        # Đánh giá gợi ý (Price-Tier, ILD, Coverage, MMR)
│   ├── e2e_smoke_test.py             # 18 kiểm thử live E2E thuần stdlib
│   └── requirements.txt
├── tests/                            # 149 unit tests pytest (offline, zero ES dep)
├── .env.example                      # Mẫu cấu hình môi trường chuẩn v2.0
├── docker-compose.yml                # Elasticsearch 8.11.4, Kibana, Backend (port 8001)
├── run_all.py                        # Orchestrator tự động Docker + Data Pipeline
└── README.md
```

---

## 🚀 Hướng Dẫn Khởi Chạy Nhanh (Quick Start)

### Yêu Cầu Hệ Thống
- **Docker Desktop** (đang khởi động).
- **Python 3.10+** (nếu chạy script ETL/import/eval trực tiếp trên máy host).

### Bước 1: Tạo file cấu hình `.env`
```powershell
# Windows PowerShell:
Copy-Item .env.example .env

# macOS / Linux:
cp .env.example .env
```

### Bước 2: Khởi động cụm Docker
```powershell
docker compose up -d --build
```
*(Nếu máy dùng Compose v1, thay `docker compose` bằng `docker-compose`.)*
Backend API lắng nghe tại `http://localhost:8001` (ánh xạ `8001:8000` trong container), Elasticsearch tại `http://localhost:9200`, Kibana tại `http://localhost:5601`.

### Bước 3: Kiểm tra trạng thái sẵn sàng của Backend
```powershell
curl http://localhost:8001/health
```

### Bước 4: Nạp dữ liệu & mapping v2.0 vào Elasticsearch
```powershell
pip install elasticsearch==8.11.1 python-dotenv
python scripts/import_to_elasticsearch.py --recreate
```
> *Cờ `--recreate` xóa và tạo lại index `products` với `vi_search_analyzer`, kiểu `price: double` và `dense_vector` 768 chiều, đồng thời **giữ nguyên** index `click_logs`. Nếu muốn tạo lại embedding tiếng Việt đã làm sạch + tách từ `pyvi` trước khi nạp, hãy chạy `python scripts/embed_to_json.py --force`.*

### Bước 5: Mở giao diện người dùng
```powershell
python -m http.server 3000 --directory frontend
```
Truy cập `http://localhost:3000` (hoặc mở trực tiếp `frontend/index.html`) để trải nghiệm tìm kiếm **Hybrid Mode**, **Compare Mode**, bộ lọc giá và modal gợi ý MMR.

---

## 🤖 Sử Dụng Orchestrator (`run_all.py`)

Chạy toàn bộ quy trình Docker + Data Pipeline bằng một lệnh duy nhất:

```powershell
python run_all.py --wait-backend
```

| Cờ lệnh | Ý nghĩa |
|---|---|
| `--skip-build` | Bỏ qua `docker compose build` nếu image đã tồn tại |
| `--wait-backend` | Chờ `GET /health` của Backend trả về HTTP 200 |
| `--skip-preprocess` | Bỏ qua bước dựng lại catalog (tiền xử lý Excel + gộp 4 danh mục mở rộng + làm sạch) |
| `--only-preprocess` | Chỉ chạy bước tiền xử lý |
| `--skip-embed` | Bỏ qua bước tạo vector embedding |
| `--only-embed` | Chỉ chạy bước tạo vector embedding |
| `--force-embed` | Xóa cache embedding và ép tính lại toàn bộ |
| `--no-docker` | Chỉ chạy pipeline dữ liệu, không can thiệp Docker |
| `--stop-after down` / `down-v` | Tự động tắt container (hoặc kèm volumes) sau khi hoàn tất |
| `--prune-docker` | Dọn dẹp dangling image thừa (`docker image prune -f`, không xóa image dự án khác) |
| `--timeout-es` / `--timeout-backend` | Thời gian chờ ES / Backend (mặc định `180` giây) |

---

## 🧪 Kiểm Thử, Lint & Đánh Giá

```powershell
# 1. Chạy unit tests
pytest -v

# 2. Kiểm tra code style & lint
ruff check .

# 3. Benchmark tìm kiếm offline nhanh (TF-IDF proxy, không cần ES / GPU)
python eval/run_benchmark.py --mode offline --fast

# 4. Benchmark tìm kiếm live API (khi Docker đang chạy)
python eval/run_benchmark.py --mode live --api-url http://localhost:8001

# 5. Đánh giá chất lượng gợi ý & đa dạng hóa MMR (200 sản phẩm phân tầng)
python scripts/evaluate_similarity.py --offline-json data/mock_products_with_embedding.json --limit 200 --diversify

# 6. Kiểm thử live E2E toàn hệ thống (18 checks, chạy khi Docker đang mở)
python scripts/e2e_smoke_test.py --api-url http://localhost:8001 --es-url http://localhost:9200
```

---

## 🔌 Đặc Tả API Endpoints

Backend FastAPI chạy tại cổng **8001**:
* Swagger UI tương tác: `http://localhost:8001/docs`

| Phương Thức | Endpoint | Tham Số Truy Vấn / Body | Mô Tả |
|:---:|---|---|---|
| `GET` | `/` | *(Không)* | Thông tin metadata API, phiên bản `2.0.0` và đường dẫn `/docs` |
| `GET` | `/health` | *(Không)* | Kiểm tra trạng thái Elasticsearch, embedding model và reranker (`200` hoặc `503`) |
| `GET` | `/products` | `category`, `brand`, `ram_gb`, `storage_gb`, `has_inverter`, `min_screen_inch`, `max_screen_inch`, `page` (`>=1`), `size` (`1–100`) | Phân trang danh sách sản phẩm kèm `rating_count` |
| `GET` | `/categories` | *(Không)* | Danh sách danh mục sản phẩm duy nhất (đã sắp xếp) |
| `GET` | `/brands` | `category` *(tùy chọn)* | Danh sách thương hiệu duy nhất (có thể lọc theo danh mục) |
| `GET` | `/facets` | `category`, `brand` *(tùy chọn)* | Trả về các giá trị lọc thông số khả dụng (`ram_gb`, `storage_gb`, `has_inverter_available`) |
| `GET` | `/suggest` | `q`, `category`, `size` (`1–20`) | Gợi ý autocomplete thời gian thực dùng `vi_autocomplete_analyzer` |
| `GET` | `/search-hybrid` | `query`, `category`, `brand`, `ram_gb`, `storage_gb`, `has_inverter`, `min_screen_inch`, `max_screen_inch`, `sort_by` (`relevance` \| `price_asc` \| `price_desc` \| `popular`), `size` (`1–100`), `price_min`, `price_max`, `fusion` (`rrf` \| `linear`), `alpha` (`0.0–1.0`), `rerank` (`bool`) | Tìm kiếm lai BM25 + HNSW kNN, trả về `parsed_filters`, `fusion_method`, `latency_ms` và nhãn giải thích |
| `GET` | `/search-keyword` | `query`, `category`, `brand`, `size` (`1–100`), `price_min`, `price_max` | Tìm kiếm từ khóa BM25 tương thích ngược với pre-filter giá một chiều/hai chiều |
| `GET` | `/search-semantic-suggestions` | `query`, `category`, `brand`, `size` (`1–50`), `price_min`, `price_max` | Gợi ý ngữ nghĩa vector kNN với pre-filter trong `knn.filter` |
| `GET` | `/recommend/{product_doc_id}` | `product_doc_id` *(path)*, `k` (`1–20`), `diversify` (`bool`, mặc định `true`) | Trả về `original_product` (đã loại vector) và Top-`k` gợi ý đa dạng hóa MMR kèm giải thích |
| `POST` | `/log-click` | `{ "product_id": "string", "client_id": "string \| null" }` | Ghi nhận click vào `click_logs` (`refresh=False`) có chống spam theo cooldown |

---

## 💻 Công Nghệ Sử Dụng

| Thành Phần | Công Nghệ / Thư Viện | Vai Trò |
|---|---|---|
| **Search Engine** | [Elasticsearch 8.11.4](https://www.elastic.co/) | Inverted index (`vi_search_analyzer`), HNSW dense vector kNN pre-filter |
| **Backend** | [FastAPI](https://fastapi.tiangolo.com/), Uvicorn, Pydantic v2, `pydantic-settings` | RESTful API hiệu năng cao, `lifespan`, DI, validation chặt chẽ |
| **Embedding Model** | [BKAI Vietnamese Bi-Encoder](https://huggingface.co/bkai-foundation-models/vietnamese-bi-encoder) | Transformer sinh vector 768 chiều cho tiếng Việt |
| **Reranker (Tùy chọn)** | `BAAI/bge-reranker-v2-m3` (`CrossEncoder`) | Stage-2 reranking nâng cao độ chính xác top-K |
| **Vietnamese NLP** | `pyvi`, custom `text_utils.py`, `query_parser.py` | Làm sạch text, trích key specs, tách từ & bóc tách giá tiếng Việt |
| **Data Processing** | Pandas, OpenpyXL, NumPy | ETL tái lập (`build_dataset.py`), tính toán MMR & đánh giá IR |
| **Frontend** | HTML5, CSS3, Vanilla JavaScript | Hybrid/Compare UI, filter chips, XSS-safe rendering |
| **Containerization** | Docker, Docker Compose | Cô lập dịch vụ ES, Kibana và FastAPI CPU-optimized |

---

## 📚 Tài Liệu Kỹ Thuật Bổ Sung

* 💰 **[Logic Nhận Diện, Làm Sạch & Pre-Filter Giá Tiếng Việt (docs/PRICE_FILTERING_LOGIC.md)](docs/PRICE_FILTERING_LOGIC.md):** Đặc tả chi tiết 4 tầng ưu tiên trong `query_parser.py`, quy tắc chống nhầm thông số phần cứng, ngữ nghĩa `merge_price_bounds` và pre-filter gốc trên Elasticsearch 8.11.
* 🤖 **[Hướng Dẫn Kiến Trúc & Quy Ước (.github/copilot-instructions.md)](.github/copilot-instructions.md):** Tóm tắt nhanh cho lập trình viên và AI coding assistants.

---

## 🛠️ Lệnh Tiện Ích

```powershell
# Kiểm tra cluster Elasticsearch
curl http://localhost:9200/_cluster/health?pretty

# Kiểm tra danh sách index
curl "http://localhost:9200/_cat/indices?v"

# Xem log thời gian thực của backend
docker compose logs -f backend
```

---

## 👤 Tác Giả & Bảo Trì

* **Nguyễn Văn Nhi** — [GitHub Repository (`TTTN-DeepSuggest-ElasticSearch`)](https://github.com/nguyenvannhi242/TTTN-DeepSuggest-ElasticSearch)

<p align="center">
  DeepSuggest v2.0 — Tìm kiếm lai & gợi ý sản phẩm tiếng Việt trên Elasticsearch 8.x.
</p>
