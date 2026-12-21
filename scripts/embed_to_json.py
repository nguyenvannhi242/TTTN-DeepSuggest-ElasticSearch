"""Generate dense vector embeddings for preprocessed products with smart caching.

Uses ``build_embedding_text`` and ``prepare_text_for_model`` from
``backend.app.text_utils`` so Vietnamese bi-encoders (e.g. PhoBERT-based
``vietnamese-bi-encoder``) receive clean, concise, word-segmented text that fits
within the 256-token window.

The MD5 cache key hashes only embedding-relevant inputs (``id``, ``name``,
``description``, optional ``category``, ``model_name``, ``use_segmentation``,
``include_category``). Non-semantic updates like ``price`` or ``image_url``
refresh metadata in place without triggering wasteful re-embedding.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.text_utils import build_embedding_text, prepare_text_for_model

load_dotenv(REPO_ROOT / ".env")
load_dotenv()

# --- Cấu hình mặc định từ .env ---
RAW_FILE_PATH = os.getenv("PREPROCESSED_JSON_FILE", "data/mock_products.json")
EMBED_FILE_PATH = os.getenv("EMBEDDED_JSON_FILE", "data/mock_products_with_embedding.json")
MODEL_NAME = os.getenv("MODEL_NAME", "bkai-foundation-models/vietnamese-bi-encoder")
DEFAULT_USE_SEGMENTATION = os.getenv("USE_VI_WORD_SEGMENTATION", "true").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
DEFAULT_MAX_CHARS = 900
# ---------------------------------


def create_product_hash(
    product: dict[str, Any],
    model_name: str,
    use_segmentation: bool = True,
    include_category: bool = True,
) -> str:
    """Compute a deterministic MD5 hash over embedding-relevant product fields.

    Excludes ``price`` and ``image_url`` so price/image edits do not invalidate
    embeddings, while switching ``model_name``, toggling ``use_segmentation``,
    or toggling ``include_category`` cleanly invalidates stale vectors.
    """
    payload: dict[str, Any] = {
        "id": str(product.get("id") or ""),
        "name": str(product.get("name") or ""),
        "description": str(product.get("description") or ""),
        "model_name": str(model_name or ""),
        "use_segmentation": bool(use_segmentation),
        "include_category": bool(include_category),
    }
    if include_category:
        payload["category"] = str(product.get("category") or "")

    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.md5(canonical.encode("utf-8")).hexdigest()


# Backward-compatible alias.
_create_product_hash = create_product_hash


def is_valid_vector(vector: Any) -> bool:
    """Return True if ``vector`` is a non-empty list of finite numeric values."""
    if not isinstance(vector, list) or not vector:
        return False
    return all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
        for v in vector
    )


def validate_embeddings(products: list[dict[str, Any]]) -> tuple[bool, int | None, list[str]]:
    """Validate that all products contain consistent, finite, non-empty embeddings.

    Returns ``(is_ok, embedding_dim, errors)``.
    """
    errors: list[str] = []
    expected_dim: int | None = None

    for product in products:
        pid = product.get("id", "<missing-id>")
        vector = product.get("product_embedding")
        if not is_valid_vector(vector):
            errors.append(f"ID={pid}: embedding rỗng hoặc chứa giá trị không hữu hạn.")
            continue
        dim = len(vector)
        if expected_dim is None:
            expected_dim = dim
        elif dim != expected_dim:
            errors.append(
                f"ID={pid}: lệch số chiều embedding ({dim} != {expected_dim})."
            )

    return len(errors) == 0, expected_dim, errors


def load_json_data(file_path: str | Path, encoding: str = "utf-8-sig") -> list[dict[str, Any]]:
    """Load a JSON list from ``file_path``, returning ``[]`` on missing/corrupt input."""
    path = Path(file_path)
    if not path.exists():
        return []
    try:
        with path.open("r", encoding=encoding) as fh:
            data = json.load(fh)
            if not isinstance(data, list):
                print(f"⚠️ Cảnh báo: File {path} không phải danh sách JSON. Coi như rỗng.")
                return []
            return data
    except json.JSONDecodeError:
        print(f"⚠️ Cảnh báo: File {path} lỗi JSON. Coi như rỗng.")
        return []
    except OSError as exc:
        print(f"❌ Lỗi đọc file {path}: {exc}")
        return []


def resolve_device(device_arg: str) -> str:
    """Resolve ``auto|cpu|cuda`` into a concrete Torch device name."""
    if device_arg != "auto":
        return device_arg
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def load_model(model_name: str, device: str = "cpu") -> Any | None:
    """Load a ``SentenceTransformer`` model lazily on the requested device."""
    print(f"⏳ Đang tải mô hình '{model_name}' trên thiết bị '{device}'...")
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name, device=device)
        print("✅ Tải mô hình thành công.")
        return model
    except Exception as exc:  # noqa: BLE001 - model loading may raise HF/Torch errors
        print(f"❌ LỖI NGHIÊM TRỌNG: Không tải được mô hình '{model_name}': {exc}")
        return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments while keeping zero-arg execution compatible with ``run_all.py``."""
    parser = argparse.ArgumentParser(
        description="Generate product embeddings with smart MD5 caching."
    )
    parser.add_argument(
        "--input",
        default=RAW_FILE_PATH,
        help="Input preprocessed JSON path (default: $PREPROCESSED_JSON_FILE).",
    )
    parser.add_argument(
        "--output",
        default=EMBED_FILE_PATH,
        help="Output embedded JSON path (default: $EMBEDDED_JSON_FILE).",
    )
    parser.add_argument(
        "--model",
        default=MODEL_NAME,
        help="SentenceTransformer model name (default: $MODEL_NAME).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for model.encode (default: 32).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Inference device: auto, cpu, or cuda (default: auto).",
    )
    parser.add_argument(
        "--no-category-in-text",
        action="store_true",
        help="Exclude category from embedding text and cache hash.",
    )
    parser.add_argument(
        "--no-segmentation",
        action="store_true",
        help="Disable Vietnamese word segmentation (pyvi) even if enabled in .env.",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=DEFAULT_MAX_CHARS,
        help=f"Maximum characters per embedding input text (default: {DEFAULT_MAX_CHARS}).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore existing embedding cache and recompute all embeddings.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the embedding generation pipeline and return a process exit code."""
    args = parse_args(argv)
    input_path = Path(args.input)
    output_path = Path(args.output)
    model_name = args.model
    include_category = not args.no_category_in_text
    use_segmentation = DEFAULT_USE_SEGMENTATION and not args.no_segmentation
    device = resolve_device(args.device)

    print("\n--- Bắt đầu quy trình tạo Embedding ---")
    print(
        f"⚙️  Model: {model_name} | Device: {device} | Batch: {args.batch_size} | "
        f"Segmentation: {use_segmentation} | IncludeCategory: {include_category}"
    )

    raw_products = load_json_data(input_path)
    if not raw_products:
        print(f"❌ Lỗi: Không tìm thấy hoặc không đọc được dữ liệu thô '{input_path}'.")
        return 1

    cached_products = [] if args.force else load_json_data(output_path)
    cached_map = {
        str(p.get("id")): p for p in cached_products if p.get("id") is not None and str(p.get("id")).strip()
    }

    products_to_keep: list[dict[str, Any]] = []
    products_to_embed: list[dict[str, Any]] = []
    texts_to_embed: list[str] = []
    stats = {"kept": 0, "metadata_refreshed": 0, "updated": 0, "new": 0}
    processed_ids: set[str] = set()

    print(
        f"🔍 So sánh {len(raw_products)} sản phẩm thô với {len(cached_map)} sản phẩm đã cache"
        + (" (--force: bỏ qua cache)" if args.force else "")
        + "..."
    )

    for raw_product in tqdm(raw_products, desc="🔎 So sánh dữ liệu"):
        raw_id = raw_product.get("id")
        if raw_id is None or not str(raw_id).strip():
            print(f"⚠️ Cảnh báo: Bỏ qua sản phẩm thiếu ID: {raw_product.get('name', 'Không tên')}")
            continue
        product_id = str(raw_id).strip()
        if product_id in processed_ids:
            print(f"⚠️ Cảnh báo: Bỏ qua ID sản phẩm trùng lặp trong file thô: {product_id}")
            continue
        processed_ids.add(product_id)

        product = dict(raw_product)
        product["id"] = product_id

        current_hash = create_product_hash(
            product,
            model_name=model_name,
            use_segmentation=use_segmentation,
            include_category=include_category,
        )
        cached_product = cached_map.get(product_id)
        cache_hit = (
            cached_product is not None
            and cached_product.get("data_hash") == current_hash
            and is_valid_vector(cached_product.get("product_embedding"))
        )

        if cache_hit and cached_product is not None:
            # Refresh non-embedding fields (e.g. price, image_url) without re-embedding.
            if (
                cached_product.get("price") != product.get("price")
                or cached_product.get("image_url") != product.get("image_url")
            ):
                stats["metadata_refreshed"] += 1
            product["data_hash"] = current_hash
            product["product_embedding"] = cached_product["product_embedding"]
            products_to_keep.append(product)
            stats["kept"] += 1
        else:
            raw_text = build_embedding_text(
                product,
                max_chars=args.max_chars,
                include_category=include_category,
            )
            prepared_text = prepare_text_for_model(
                raw_text,
                model_name=model_name,
                use_segmentation=use_segmentation,
                is_query=False,
            )
            product["data_hash"] = current_hash
            products_to_embed.append(product)
            texts_to_embed.append(prepared_text)
            stats["updated" if cached_product is not None else "new"] += 1

    final_product_list = list(products_to_keep)

    if products_to_embed:
        print(f"\n⏳ Phát hiện {len(products_to_embed)} sản phẩm cần tạo/cập nhật embedding.")
        model = load_model(model_name, device=device)
        if model is None:
            print("❌ Không thể tiếp tục vì không tải được model.")
            return 1

        print("🧠 Bắt đầu tạo embedding...")
        try:
            embeddings = model.encode(
                texts_to_embed,
                batch_size=args.batch_size,
                show_progress_bar=True,
                device=device,
                convert_to_numpy=True,
            )
            print("✅ Tạo embedding hoàn tất.")
        except Exception as exc:  # noqa: BLE001 - Torch/SentenceTransformer runtime failure
            print(f"❌ Lỗi nghiêm trọng khi tạo embedding: {exc}")
            return 1

        for idx, product in enumerate(products_to_embed):
            vector = embeddings[idx].tolist()
            product["product_embedding"] = vector
            final_product_list.append(product)
    else:
        print("\n✅ Không có sản phẩm nào cần tạo embedding mới.")

    is_ok, emb_dim, errors = validate_embeddings(final_product_list)
    if not is_ok:
        print(f"❌ Phát hiện {len(errors)} lỗi validation embedding:")
        for err in errors[:10]:
            print(f"   - {err}")
        if len(errors) > 10:
            print(f"   ... và {len(errors) - 10} lỗi khác.")
        return 1

    final_product_list.sort(key=lambda p: str(p.get("id", "")))

    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as fh:
            json.dump(final_product_list, fh, indent=2, ensure_ascii=False)
    except (OSError, TypeError, ValueError) as exc:
        print(f"❌ Lỗi nghiêm trọng khi lưu file '{output_path}': {exc}")
        return 1

    print("\n--- ✅ HOÀN TẤT ---")
    print(f"💾 Đã lưu {len(final_product_list)} sản phẩm vào '{output_path}'")
    print(f"📐 Số chiều embedding: {emb_dim}")
    print(
        f"📊 Thống kê cache: Giữ nguyên={stats['kept']} "
        f"(cập nhật metadata={stats['metadata_refreshed']}) | "
        f"Cập nhật vector={stats['updated']} | Mới={stats['new']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
