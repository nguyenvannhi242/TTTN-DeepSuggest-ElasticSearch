"""Preprocess raw CSV/Excel product catalogs into clean JSON and normalized copies.

Preserves backward compatibility with zero-argument execution and ``.env``
variables (``RAW_CSV_FILE``, ``PREPROCESSED_CSV_FILE``, ``PREPROCESSED_JSON_FILE``)
while fixing missing-ID filtering, noisy scraped text cleanup, price normalization,
and ``.csv`` vs ``.xlsx`` output handling.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.text_utils import clean_product_text
from scripts.build_dataset import normalize_price

load_dotenv(REPO_ROOT / ".env")
load_dotenv()

INPUT_FILE_PATH = os.getenv("RAW_CSV_FILE", "data/raw_products.csv")
OUTPUT_CSV_UTF8 = os.getenv("PREPROCESSED_CSV_FILE", "data/raw_products_utf8.csv")
OUTPUT_JSON = os.getenv("PREPROCESSED_JSON_FILE", "data/mock_products.json")

REQUIRED_COLUMNS = ["id", "name", "description", "price", "image_url", "category"]
_TRAILING_DOT_ZERO_RE = re.compile(r"\.0$")
_INVALID_ID_LITERALS = {"", "nan", "none", "null", "nat"}


def read_input_table(input_path: Path) -> pd.DataFrame:
    """Read raw product input from a UTF-8 CSV or Excel workbook."""
    suffix = input_path.suffix.lower()
    if suffix == ".csv":
        print("ℹ️  Phát hiện file .csv. Đang thử đọc (UTF-8)...")
        for enc in ("utf-8-sig", "utf-8"):
            try:
                df = pd.read_csv(input_path, encoding=enc)
                print(f"✅ Đọc file CSV thành công với encoding='{enc}'")
                return df
            except UnicodeDecodeError:
                print(f"   (Thử encoding '{enc}' thất bại)")
        raise UnicodeDecodeError(
            "utf-8", b"", 0, 1, f"Không thể giải mã CSV '{input_path}' bằng UTF-8/UTF-8-SIG."
        )

    if suffix in {".xlsx", ".xls"}:
        print(f"ℹ️  Phát hiện file {suffix}. Đang thử đọc...")
        try:
            df = pd.read_excel(input_path, engine="openpyxl")
            print("✅ Đọc file Excel thành công.")
            return df
        except ImportError as exc:
            raise RuntimeError(
                "Cần cài đặt thư viện 'openpyxl'. Chạy lệnh: pip install openpyxl"
            ) from exc

    raise ValueError(
        f"Định dạng file '{suffix}' không được hỗ trợ. Vui lòng cung cấp file .csv hoặc .xlsx."
    )


def write_normalized_copy(df: pd.DataFrame, output_path: Path) -> None:
    """Write a normalized backup copy respecting the file extension.

    Writes UTF-8-SIG CSV for ``.csv`` paths and real Excel workbooks for
    ``.xlsx``/``.xls`` paths (falling back to a ``.csv`` sibling with a warning
    if ``openpyxl`` is unavailable, rather than writing CSV text into ``.xlsx``).
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower()

    if suffix == ".csv":
        df.to_csv(output_path, index=False, encoding="utf-8-sig")
        print(f"💾 Đã lưu bản sao CSV chuẩn UTF-8-SIG tại: {output_path}")
        return

    if suffix in {".xlsx", ".xls"}:
        try:
            df.to_excel(output_path, index=False, engine="openpyxl")
            print(f"💾 Đã lưu bản sao Excel chuẩn tại: {output_path}")
        except ImportError:
            fallback_csv = output_path.with_suffix(".csv")
            df.to_csv(fallback_csv, index=False, encoding="utf-8-sig")
            print(
                f"⚠️ Cảnh báo: Thiếu 'openpyxl', không thể ghi file Excel '{output_path}'. "
                f"Đã ghi bản sao CSV UTF-8-SIG tại: {fallback_csv}"
            )
        return

    print(
        f"⚠️ Cảnh báo: Phần mở rộng '{suffix}' của '{output_path}' không phải .csv/.xlsx. "
        "Bỏ qua việc ghi bản sao bảng."
    )


def preprocess_dataframe(
    df: pd.DataFrame,
    clean_text: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate, clean, normalize prices, and deduplicate a product DataFrame."""
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"File đầu vào thiếu các cột bắt buộc: {', '.join(missing_cols)}"
        )

    working = df.copy()
    total_input_rows = len(working)

    # Drop actual NaN/None IDs BEFORE string conversion so NaN never becomes literal "nan".
    not_null_mask = working["id"].notna()
    working = working.loc[not_null_mask].copy()
    working["id"] = (
        working["id"]
        .astype(str)
        .str.replace(_TRAILING_DOT_ZERO_RE, "", regex=True)
        .str.strip()
    )
    valid_id_mask = ~working["id"].str.lower().isin(_INVALID_ID_LITERALS)
    working = working.loc[valid_id_mask].copy()
    dropped_invalid_ids = total_input_rows - len(working)

    # Deduplicate IDs while keeping the first occurrence.
    duplicated_mask = working.duplicated("id", keep=False)
    duplicated_ids = working.loc[duplicated_mask, "id"].unique().tolist()
    before_dedup = len(working)
    if duplicated_ids:
        preview = ", ".join(duplicated_ids[:10])
        suffix = f" (+{len(duplicated_ids) - 10} nữa)" if len(duplicated_ids) > 10 else ""
        print(f"⚠️ Cảnh báo: Tìm thấy {len(duplicated_ids)} ID trùng lặp: {preview}{suffix}")
        print("ℹ️  Xóa các dòng trùng lặp ID, chỉ giữ lại dòng đầu tiên.")
        working.drop_duplicates(subset=["id"], keep="first", inplace=True)
    duplicates_removed = before_dedup - len(working)

    # Clean text columns and measure description length delta.
    raw_names = working["name"].fillna("Không có tên").astype(str)
    raw_descriptions = working["description"].fillna("").astype(str)
    raw_desc_chars = int(raw_descriptions.str.len().sum())

    if clean_text:
        cleaned_names = raw_names.apply(
            lambda value: clean_product_text(value) or "Không có tên"
        )
        cleaned_descriptions = raw_descriptions.apply(clean_product_text)
    else:
        cleaned_names = raw_names.str.strip().replace("", "Không có tên")
        cleaned_descriptions = raw_descriptions.str.strip()

    cleaned_desc_chars = int(cleaned_descriptions.str.len().sum())

    working["name"] = cleaned_names
    working["description"] = cleaned_descriptions
    working["category"] = (
        working["category"].fillna("Chưa phân loại").astype(str).str.strip().replace("", "Chưa phân loại")
    )
    working["image_url"] = working["image_url"].fillna("").astype(str).str.strip()
    working["price"] = working["price"].apply(normalize_price)

    working.reset_index(drop=True, inplace=True)

    null_prices = int(working["price"].isna().sum())
    category_counts = working["category"].value_counts().to_dict()
    valid_count = len(working)
    metrics: dict[str, Any] = {
        "total_input_rows": total_input_rows,
        "dropped_invalid_ids": dropped_invalid_ids,
        "duplicates_removed": duplicates_removed,
        "final_rows": valid_count,
        "null_prices": null_prices,
        "category_counts": category_counts,
        "avg_desc_len_before": (raw_desc_chars / valid_count) if valid_count else 0.0,
        "avg_desc_len_after": (cleaned_desc_chars / valid_count) if valid_count else 0.0,
    }
    return working, metrics


def dataframe_to_json_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert DataFrame rows into JSON-safe dictionaries with ``None`` for nulls."""
    cleaned_df = df.where(pd.notna(df), None)
    records: list[dict[str, Any]] = []
    for row in cleaned_df.to_dict(orient="records"):
        record: dict[str, Any] = {}
        for key, value in row.items():
            if key == "price":
                record[key] = normalize_price(value)
            elif isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
                record[key] = None
            else:
                record[key] = value
        records.append(record)
    return records


def print_quality_summary(metrics: dict[str, Any]) -> None:
    """Print concise data quality summary metrics."""
    total = metrics["final_rows"]
    null_prices = metrics["null_prices"]
    null_pct = (null_prices / total * 100) if total else 0.0
    print("\n--- 📊 Tóm tắt chất lượng dữ liệu ---")
    print(f"• Tổng dòng đầu vào:       {metrics['total_input_rows']}")
    print(f"• ID thiếu/không hợp lệ:   {metrics['dropped_invalid_ids']}")
    print(f"• ID trùng lặp đã xóa:     {metrics['duplicates_removed']}")
    print(f"• Tổng sản phẩm đầu ra:    {total}")
    print(f"• Số lượng price = null:   {null_prices} ({null_pct:.1f}%)")
    print(
        f"• Độ dài mô tả TB:         "
        f"{metrics['avg_desc_len_before']:.1f} -> {metrics['avg_desc_len_after']:.1f} ký tự"
    )
    if metrics["category_counts"]:
        print("• Phân bố danh mục:")
        for cat, count in metrics["category_counts"].items():
            print(f"   - {cat}: {count}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments with backward-compatible ``.env`` defaults."""
    parser = argparse.ArgumentParser(
        description="Preprocess raw CSV/Excel product catalog into clean JSON."
    )
    parser.add_argument(
        "--input",
        default=INPUT_FILE_PATH,
        help="Input .csv or .xlsx file path (default: $RAW_CSV_FILE).",
    )
    parser.add_argument(
        "--output-copy",
        default=OUTPUT_CSV_UTF8,
        help="Normalized backup copy path (.csv or .xlsx; default: $PREPROCESSED_CSV_FILE).",
    )
    parser.add_argument(
        "--output-json",
        default=OUTPUT_JSON,
        help="Output JSON file path (default: $PREPROCESSED_JSON_FILE).",
    )
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="Disable clean_product_text normalization for name and description.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Execute the preprocessing CLI and return an exit code."""
    args = parse_args(argv)
    input_path = Path(args.input)
    output_copy_path = Path(args.output_copy) if args.output_copy else None
    output_json_path = Path(args.output_json)

    print("\n--- Bắt đầu quy trình tiền xử lý ---")
    print(f"⏳ Đang đọc file: {input_path}...")

    if not input_path.exists():
        print(f"❌ Lỗi: Không tìm thấy file {input_path}.")
        print(
            "ℹ️  Hãy chắc chắn biến RAW_CSV_FILE trong file .env trỏ đúng file (có thể là .csv hoặc .xlsx)"
        )
        return 1

    try:
        raw_df = read_input_table(input_path)
    except (OSError, RuntimeError, ValueError, UnicodeDecodeError, pd.errors.ParserError) as exc:
        print(f"❌ Lỗi khi đọc file '{input_path}': {exc}")
        return 1

    try:
        processed_df, metrics = preprocess_dataframe(
            raw_df,
            clean_text=not args.no_clean,
        )
    except ValueError as exc:
        print(f"❌ Lỗi schema: {exc}")
        return 1

    if output_copy_path is not None:
        try:
            write_normalized_copy(processed_df, output_copy_path)
        except (OSError, ValueError) as exc:
            print(f"⚠️ Cảnh báo: Không thể ghi bản sao '{output_copy_path}': {exc}")

    products = dataframe_to_json_records(processed_df)
    try:
        output_json_path.parent.mkdir(parents=True, exist_ok=True)
        with output_json_path.open("w", encoding="utf-8") as fh:
            json.dump(products, fh, ensure_ascii=False, indent=2)
    except (OSError, TypeError, ValueError) as exc:
        print(f"❌ Lỗi khi ghi file JSON '{output_json_path}': {exc}")
        return 1

    print_quality_summary(metrics)
    print(f"\n✅ Tiền xử lý thành công! Đã lưu {len(products)} sản phẩm vào {output_json_path}")
    print("--- Kết thúc quy trình tiền xử lý ---")
    return 0


if __name__ == "__main__":
    sys.exit(main())
