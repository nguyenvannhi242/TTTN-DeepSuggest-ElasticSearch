"""Import embedded product JSON into Elasticsearch with Vietnamese analysis.

Configures a custom ``vi_search_analyzer`` (lowercase + asciifolding + Vietnamese
electronics synonyms), stores prices as ``double`` for exact VND precision, sets
``dense_vector`` HNSW mapping defaulting to 768 dimensions (matching
``vietnamese-bi-encoder``), validates every embedding before bulk indexing, and
logs detailed error information for any failed bulk items.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env")
load_dotenv()

# --- Cấu hình mặc định từ .env ---
ES_HOST = os.getenv("ELASTICSEARCH_HOST", "http://localhost:9200")
PRODUCT_INDEX_NAME = os.getenv("INDEX_NAME", "products")
LOG_INDEX_NAME = os.getenv("CLICK_LOG_INDEX", "click_logs")
INPUT_JSON = os.getenv("EMBEDDED_JSON_FILE", "data/mock_products_with_embedding.json")

try:
    VECTOR_DIM = int(os.getenv("VECTOR_DIM", "768"))
except ValueError:
    print("❌ Lỗi: VECTOR_DIM trong .env phải là số nguyên.")
    sys.exit(1)

VI_SYNONYMS: list[str] = [
    "laptop, may tinh xach tay",
    "dien thoai, smartphone, dt",
    "tai nghe, headphone, earphone, headset",
    "chuot may tinh, chuot, mouse",
    "sac du phong, pin du phong, powerbank",
    "card do hoa, vga, gpu",
    "may lanh, dieu hoa",
    "may tinh bang, tablet",
    "ban phim, keyboard",
    "o cung ssd, ssd",
    "bo nho ram, ram",
    "adapter sac, cu sac, bo sac",
]
# ---------------------------------


def get_es_product_settings() -> dict[str, Any]:
    """Return Elasticsearch index settings with Vietnamese search and autocomplete analyzers."""
    return {
        "analysis": {
            "filter": {
                "vi_synonyms": {
                    "type": "synonym_graph",
                    "lenient": True,
                    "synonyms": list(VI_SYNONYMS),
                },
                "vi_edge_ngram": {
                    "type": "edge_ngram",
                    "min_gram": 2,
                    "max_gram": 20,
                },
            },
            "analyzer": {
                "vi_index_analyzer": {
                    "type": "custom",
                    "tokenizer": "standard",
                    "filter": ["lowercase", "asciifolding"],
                },
                "vi_search_analyzer": {
                    "type": "custom",
                    "tokenizer": "standard",
                    "filter": ["lowercase", "asciifolding", "vi_synonyms"],
                },
                "vi_autocomplete_analyzer": {
                    "type": "custom",
                    "tokenizer": "standard",
                    "filter": ["lowercase", "asciifolding", "vi_edge_ngram"],
                },
                "vi_autocomplete_search_analyzer": {
                    "type": "custom",
                    "tokenizer": "standard",
                    "filter": ["lowercase", "asciifolding"],
                },
            },
        }
    }


def get_es_product_mapping(vector_dim: int = VECTOR_DIM) -> dict[str, Any]:
    """Return Elasticsearch mapping for the ``products`` index."""
    return {
        "properties": {
            "id": {"type": "keyword"},
            "name": {
                "type": "text",
                "analyzer": "vi_index_analyzer",
                "search_analyzer": "vi_search_analyzer",
                "fields": {
                    "keyword": {
                        "type": "keyword",
                        "ignore_above": 256,
                    },
                    "autocomplete": {
                        "type": "text",
                        "analyzer": "vi_autocomplete_analyzer",
                        "search_analyzer": "vi_autocomplete_search_analyzer",
                    },
                },
            },
            "description": {
                "type": "text",
                "analyzer": "vi_index_analyzer",
                "search_analyzer": "vi_search_analyzer",
            },
            "category": {
                "type": "keyword",
                "fields": {
                    "text": {
                        "type": "text",
                        "analyzer": "vi_index_analyzer",
                        "search_analyzer": "vi_search_analyzer",
                    }
                },
            },
            "brand": {
                "type": "keyword",
                "fields": {
                    "text": {
                        "type": "text",
                        "analyzer": "vi_index_analyzer",
                        "search_analyzer": "vi_search_analyzer",
                    }
                },
            },
            "price": {"type": "double"},
            "price_suspect": {"type": "boolean"},
            "ram_gb": {"type": "integer"},
            "storage_gb": {"type": "integer"},
            "screen_inch": {"type": "float"},
            "has_inverter": {"type": "boolean"},
            "image_url": {"type": "keyword", "index": False},
            "data_hash": {"type": "keyword", "index": False},
            "product_embedding": {
                "type": "dense_vector",
                "dims": vector_dim,
                "index": True,
                "similarity": "cosine",
                "index_options": {
                    "type": "hnsw",
                    "m": 16,
                    "ef_construction": 100,
                },
            },
        }
    }


def get_es_log_mapping() -> dict[str, Any]:
    """Return Elasticsearch mapping for the ``click_logs`` index."""
    return {
        "properties": {
            "product_id": {"type": "keyword"},
            "client_id": {"type": "keyword"},
            "timestamp": {"type": "date"},
        }
    }


def validate_products_for_import(
    products: list[dict[str, Any]],
    expected_dim: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Validate product IDs and ``product_embedding`` dimensions before bulk indexing.

    Returns ``(valid_products, errors)``.
    """
    valid_products: list[dict[str, Any]] = []
    errors: list[str] = []

    for idx, product in enumerate(products):
        if not isinstance(product, dict):
            errors.append(f"Row {idx}: bản ghi không phải object JSON.")
            continue

        raw_id = product.get("id")
        if raw_id is None or not str(raw_id).strip():
            errors.append(f"Row {idx} ({product.get('name', 'Không tên')}): thiếu 'id'.")
            continue

        doc_id = str(raw_id).strip()
        vector = product.get("product_embedding")
        if not isinstance(vector, list) or not vector:
            errors.append(f"ID={doc_id}: thiếu hoặc rỗng 'product_embedding'.")
            continue

        if len(vector) != expected_dim:
            errors.append(
                f"ID={doc_id}: lệch số chiều embedding ({len(vector)} != {expected_dim})."
            )
            continue

        if not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
            for v in vector
        ):
            errors.append(f"ID={doc_id}: 'product_embedding' chứa giá trị NaN/Inf/không hợp lệ.")
            continue

        valid_products.append(product)

    return valid_products, errors


def connect_es(es_host: str) -> Any:
    """Create and ping an Elasticsearch client connection."""
    try:
        from elasticsearch import Elasticsearch
    except ImportError as exc:
        print("❌ Lỗi: Thiếu thư viện 'elasticsearch'. Cài đặt: pip install elasticsearch==8.11.1")
        raise SystemExit(1) from exc

    try:
        es = Elasticsearch(
            hosts=[es_host],
            verify_certs=False,
            ssl_show_warn=False,
            request_timeout=30,
        )
        if not es.ping():
            raise ConnectionError("Ping tới Elasticsearch thất bại.")
        print(f"✅ Kết nối thành công tới Elasticsearch tại {es_host}")
        return es
    except Exception as exc:
        print(f"❌ Lỗi kết nối Elasticsearch ({es_host}): {exc}")
        raise SystemExit(1) from exc


def load_json_data(file_path: str | Path, encoding: str = "utf-8-sig") -> list[dict[str, Any]]:
    """Load product list JSON from ``file_path``."""
    path = Path(file_path)
    if not path.exists():
        print(f"❌ Lỗi: Không tìm thấy file dữ liệu '{path}'.")
        raise SystemExit(1)
    try:
        with path.open("r", encoding=encoding) as fh:
            data = json.load(fh)
            if not isinstance(data, list):
                print(f"❌ Lỗi: File JSON '{path}' không phải danh sách.")
                raise SystemExit(1)
            return data
    except SystemExit:
        raise
    except Exception as exc:
        print(f"❌ Lỗi đọc file '{path}': {exc}")
        raise SystemExit(1) from exc


def generate_bulk_actions(
    products: list[dict[str, Any]],
    index_name: str,
) -> Iterator[dict[str, Any]]:
    """Yield Elasticsearch bulk index actions using ``product['id']`` as ``_id``."""
    for product in products:
        doc_id = str(product["id"]).strip()
        yield {
            "_op_type": "index",
            "_index": index_name,
            "_id": doc_id,
            "_source": product,
        }


def _print_failed_items(failed_items: list[dict[str, Any]], max_show: int = 20) -> None:
    """Print detailed diagnostics for failed Elasticsearch bulk actions."""
    for item in failed_items[:max_show]:
        op_name, info = next(iter(item.items()))
        doc_id = info.get("_id", "<unknown>")
        status = info.get("status", "?")
        error = info.get("error", {})
        if isinstance(error, dict):
            err_type = error.get("type", "unknown_error")
            err_reason = error.get("reason", str(error))
        else:
            err_type = "error"
            err_reason = str(error)
        print(f"   - [{op_name}] ID={doc_id} (status={status}): {err_type} - {err_reason}")

    if len(failed_items) > max_show:
        print(f"   ... và {len(failed_items) - max_show} lỗi khác.")


def ensure_product_index(
    es: Any,
    index_name: str,
    vector_dim: int,
    recreate: bool = False,
) -> None:
    """Create (or optionally recreate) the ``products`` index without touching ``click_logs``."""
    settings = get_es_product_settings()
    mappings = get_es_product_mapping(vector_dim=vector_dim)
    exists = bool(es.indices.exists(index=index_name))

    if exists and recreate:
        print(f"♻️  Đang xóa và tạo lại index '{index_name}' (--recreate; giữ nguyên click logs)...")
        es.indices.delete(index=index_name)
        exists = False

    if exists:
        print(f"ℹ️  Index '{index_name}' đã tồn tại. (Dùng --recreate để áp dụng mapping mới.)")
        return

    print(f"⏳ Đang tạo index '{index_name}' (vector_dim={vector_dim}, vi_search_analyzer)...")
    es.indices.create(index=index_name, settings=settings, mappings=mappings)
    print(f"✅ Tạo index '{index_name}' thành công.")


def ensure_log_index(es: Any, log_index_name: str) -> None:
    """Ensure the ``click_logs`` index exists with explicit mappings."""
    if es.indices.exists(index=log_index_name):
        print(f"ℹ️  Index '{log_index_name}' đã tồn tại.")
        return

    print(f"⏳ Đang tạo index '{log_index_name}'...")
    es.indices.create(index=log_index_name, mappings=get_es_log_mapping())
    print(f"✅ Tạo index '{log_index_name}' thành công.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments while keeping zero-arg execution compatible with ``run_all.py``."""
    parser = argparse.ArgumentParser(
        description="Import embedded products JSON into Elasticsearch."
    )
    parser.add_argument(
        "--input",
        default=INPUT_JSON,
        help="Input JSON file with product_embedding vectors (default: $EMBEDDED_JSON_FILE).",
    )
    parser.add_argument(
        "--index",
        default=PRODUCT_INDEX_NAME,
        help="Target Elasticsearch product index name (default: $INDEX_NAME or 'products').",
    )
    parser.add_argument(
        "--log-index",
        default=LOG_INDEX_NAME,
        help="Click log index name (default: $CLICK_LOG_INDEX or 'click_logs').",
    )
    parser.add_argument(
        "--host",
        default=ES_HOST,
        help="Elasticsearch host URL (default: $ELASTICSEARCH_HOST).",
    )
    parser.add_argument(
        "--vector-dim",
        type=int,
        default=VECTOR_DIM,
        help=f"Expected embedding vector dimension (default: {VECTOR_DIM}).",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete and recreate the products index (never deletes click_logs).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=200,
        help="Bulk indexing chunk size (default: 200).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the Elasticsearch import CLI and return a process exit code."""
    args = parse_args(argv)
    print("\n--- Bắt đầu quy trình nạp dữ liệu vào Elasticsearch ---")

    # Load and validate products BEFORE mutating/recreating any index.
    products = load_json_data(args.input)
    if not products:
        print("⚠️ Không có sản phẩm nào để nạp.")
        return 0

    valid_products, validation_errors = validate_products_for_import(
        products,
        expected_dim=args.vector_dim,
    )
    if validation_errors:
        print(
            f"❌ Phát hiện {len(validation_errors)} sản phẩm không hợp lệ "
            f"(expected vector_dim={args.vector_dim}):"
        )
        for err in validation_errors[:20]:
            print(f"   - {err}")
        if len(validation_errors) > 20:
            print(f"   ... và {len(validation_errors) - 20} lỗi khác.")
        if not valid_products:
            print("❌ Không có sản phẩm hợp lệ nào để nạp. Hủy thao tác (không xóa index cũ).")
            return 1
        print(
            f"⚠️  Tiếp tục nạp {len(valid_products)}/{len(products)} sản phẩm hợp lệ "
            f"(bỏ qua {len(validation_errors)} bản ghi lỗi)."
        )
    else:
        print(
            f"✅ Validation thành công: {len(valid_products)} sản phẩm "
            f"(vector_dim={args.vector_dim})."
        )

    es = connect_es(args.host)

    try:
        ensure_product_index(
            es,
            index_name=args.index,
            vector_dim=args.vector_dim,
            recreate=args.recreate,
        )
    except Exception as exc:  # noqa: BLE001 - Elasticsearch client error surface varies
        print(f"❌ Lỗi khi thiết lập index '{args.index}': {exc}")
        return 1

    try:
        ensure_log_index(es, log_index_name=args.log_index)
    except Exception as exc:  # noqa: BLE001 - Elasticsearch client error surface varies
        print(f"⚠️ Cảnh báo: Lỗi khi thiết lập index '{args.log_index}': {exc}")

    from elasticsearch import helpers

    print(f"⏳ Chuẩn bị nạp/cập nhật {len(valid_products)} sản phẩm vào '{args.index}'...")
    actions = generate_bulk_actions(valid_products, args.index)

    try:
        success_count, failed_items = helpers.bulk(
            es,
            actions,
            chunk_size=args.chunk_size,
            raise_on_error=False,
            raise_on_exception=False,
            request_timeout=60,
        )
    except Exception as exc:  # noqa: BLE001 - Elasticsearch bulk error surface varies
        print(f"❌ Lỗi nghiêm trọng khi thực hiện bulk import: {exc}")
        return 1

    fail_count = len(failed_items)
    print("\n--- ✅ HOÀN TẤT ---")
    print(f"📥 Nạp thành công: {success_count} sản phẩm.")
    if fail_count > 0:
        print(f"❌ Thất bại: {fail_count} sản phẩm:")
        _print_failed_items(failed_items)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
