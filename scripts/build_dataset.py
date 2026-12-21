"""Reproducible offline ETL script replacing manual notebook preprocessing.

Reads raw or pre-processed product spreadsheets/CSVs from an input directory,
harmonizes the canonical schema (``id``, ``name``, ``price``, ``image_url``,
``category``, ``description``), normalizes Vietnamese prices, cleans scraped
product text via ``backend.app.text_utils.clean_product_text``, deduplicates IDs,
optionally enriches products with TGDD review/comment summaries, and writes
consolidated Excel and/or JSON output with data quality statistics.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.text_utils import clean_product_text

load_dotenv(REPO_ROOT / ".env")
load_dotenv()

STANDARD_COLUMNS = ["id", "name", "price", "image_url", "category", "description"]
KEEP_COLUMNS = ["id", "name", "price", "image_url", "category"]

# Mapping from known notebook raw/preprocessed file stems to canonical categories.
DEFAULT_CATEGORY_MAP: dict[str, str] = {
    "phone_data": "Điện thoại",
    "laptop_data": "Laptop",
    "tggd_tablet": "Máy tính bảng",
    "ttg_pc": "PC - Máy tính chơi game , Làm việc",
    "tainghe": "Tai nghe",
    "vga": "Card đồ họa",
    "chuotmaytinh": "Chuột máy tính",
    "maygiat": "Máy giặt",
    "sacduphong": "Sạc dự phòng",
    "maylanh": "Máy lạnh",
}

_UNAVAILABLE_PRICE_TOKENS = (
    "liên hệ",
    "lien he",
    "đang cập nhật",
    "dang cap nhat",
    "call",
    "contact",
    "n/a",
    "none",
    "null",
)

_MILLION_PRICE_RE = re.compile(r"([\d.,]+)\s*triệu", re.IGNORECASE)
_TRAILING_DOT_ZERO_RE = re.compile(r"\.0$")
_INVALID_ID_LITERALS = {"", "nan", "none", "null", "nat"}

_POSITIVE_KEYWORDS = (
    "tốt",
    "tot",
    "đẹp",
    "dep",
    "mượt",
    "muot",
    "nhanh",
    "ổn định",
    "on dinh",
    "hài lòng",
    "hai long",
    "ngon",
    "êm",
    "em",
    "bền",
    "ben",
    "đáng tiền",
    "dang tien",
    "xuất sắc",
    "xuat sac",
)

_NEGATIVE_KEYWORDS = (
    "lỗi",
    "loi",
    "chậm",
    "cham",
    "nóng",
    "nong",
    "ồn",
    "on",
    "tệ",
    "te",
    "kém",
    "kem",
    "hỏng",
    "hong",
    "hao pin",
    "lag",
    "thất vọng",
    "that vong",
    "đắt",
    "dat",
)


def normalize_price(value: Any) -> int | None:
    """Normalize Vietnamese price strings and numeric values to integer VND.

    Examples:
        - ``"19.990.000₫"`` -> ``19990000``
        - ``"12,9 triệu"`` -> ``12900000``
        - ``19990000.0`` -> ``19990000``
        - ``"Liên hệ"`` / ``NaN`` / ``None`` -> ``None``
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            return None
        int_val = round(value)
        return int_val if int_val >= 0 else None

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    text = str(value).strip().lower()
    if not text or any(token in text for token in _UNAVAILABLE_PRICE_TOKENS):
        return None

    million_match = _MILLION_PRICE_RE.search(text)
    if million_match:
        raw_num = million_match.group(1).replace(",", ".")
        try:
            return round(float(raw_num) * 1_000_000)
        except ValueError:
            return None

    # Handle plain decimal numeric strings like "19990000.0" safely without 10x shift.
    if re.fullmatch(r"\d+\.\d+", text):
        try:
            return round(float(text))
        except ValueError:
            return None

    digits = re.sub(r"[^\d]", "", text)
    if not digits:
        return None
    return int(digits)


def _clean_id_series(series: pd.Series) -> tuple[pd.Series, int]:
    """Drop missing/empty IDs BEFORE string conversion and normalize valid IDs."""
    raw_len = len(series)
    not_null_mask = series.notna()
    cleaned = series[not_null_mask].astype(str).str.replace(_TRAILING_DOT_ZERO_RE, "", regex=True)
    cleaned = cleaned.str.strip()
    valid_mask = ~cleaned.str.lower().isin(_INVALID_ID_LITERALS)
    cleaned = cleaned[valid_mask]
    dropped = raw_len - len(cleaned)
    return cleaned, dropped


def read_table_file(path: Path) -> pd.DataFrame:
    """Read an Excel (``.xlsx``/``.xls``) or CSV file with encoding/delimiter fallback."""
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        try:
            return pd.read_excel(path, engine="openpyxl")
        except ImportError as exc:
            raise RuntimeError(
                "Missing dependency 'openpyxl'. Install it with: pip install openpyxl"
            ) from exc

    if suffix == ".csv":
        last_error: Exception | None = None
        for encoding in ("utf-8-sig", "utf-8", "cp1258", "cp1252"):
            try:
                return pd.read_csv(path, encoding=encoding, sep=None, engine="python")
            except (UnicodeDecodeError, pd.errors.ParserError) as exc:
                last_error = exc
        raise RuntimeError(f"Could not decode CSV file '{path}': {last_error}")

    raise ValueError(f"Unsupported file format '{suffix}' for '{path}'.")


def _normalize_column_label(col: str) -> str:
    """Trim whitespace and trailing colons from scraped spec column names."""
    return str(col).strip().rstrip(":").strip()


def _should_skip_spec_column(col: str) -> bool:
    """Ignore spreadsheet index/comment artifacts when concatenating specs."""
    lowered = col.strip().lower()
    return (
        not lowered
        or lowered.startswith("unnamed:")
        or lowered in {"comment", "bình luận", "comments"}
    )


def harmonize_product_dataframe(
    df: pd.DataFrame,
    category_value: str | None = None,
    clean_text: bool = True,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Harmonize a product DataFrame into the canonical 6-column schema.

    Returns the harmonized DataFrame and a metrics dictionary containing
    ``raw_rows``, ``dropped_invalid_id``, ``raw_desc_chars``, and
    ``cleaned_desc_chars``.
    """
    working = df.copy()
    raw_rows = len(working)

    if "id" not in working.columns:
        raise ValueError("Input table is missing required column 'id'.")
    if "name" not in working.columns:
        raise ValueError("Input table is missing required column 'name'.")

    valid_ids, dropped_invalid_id = _clean_id_series(working["id"])
    working = working.loc[valid_ids.index].copy()
    working["id"] = valid_ids

    if category_value:
        working["category"] = category_value
    elif "category" in working.columns:
        working["category"] = working["category"].fillna("Chưa phân loại").astype(str).str.strip()
        working.loc[working["category"] == "", "category"] = "Chưa phân loại"
    else:
        working["category"] = "Chưa phân loại"

    if "price" in working.columns:
        working["price"] = working["price"].apply(normalize_price)
    else:
        working["price"] = None

    if "image_url" in working.columns:
        working["image_url"] = working["image_url"].fillna("").astype(str).str.strip()
    else:
        working["image_url"] = ""

    # Determine whether to reuse existing 'description' or concatenate extra spec columns.
    extra_cols = [
        col
        for col in working.columns
        if col not in KEEP_COLUMNS and col != "description" and not _should_skip_spec_column(col)
    ]

    if "description" in working.columns and not extra_cols:
        raw_descriptions = working["description"].fillna("").astype(str).tolist()
    else:
        cols_to_merge = list(extra_cols)
        if "description" in working.columns:
            cols_to_merge.append("description")
        raw_descriptions = []
        for _, row in working[cols_to_merge].iterrows():
            parts: list[str] = []
            for col in cols_to_merge:
                val = row[col]
                if pd.isna(val):
                    continue
                val_str = str(val).strip()
                if not val_str:
                    continue
                if col == "description":
                    parts.append(val_str)
                else:
                    label = _normalize_column_label(col)
                    if label:
                        parts.append(f"{label}: {val_str}")
            raw_descriptions.append(" ; ".join(parts))

    raw_desc_chars = sum(len(d) for d in raw_descriptions)
    if clean_text:
        cleaned_descriptions = [clean_product_text(d) for d in raw_descriptions]
        cleaned_names = [
            clean_product_text(str(v)) if pd.notna(v) and str(v).strip() else "Không có tên"
            for v in working["name"]
        ]
    else:
        cleaned_descriptions = [d.strip() for d in raw_descriptions]
        cleaned_names = [
            str(v).strip() if pd.notna(v) and str(v).strip() else "Không có tên"
            for v in working["name"]
        ]

    working["name"] = cleaned_names
    working["description"] = cleaned_descriptions
    cleaned_desc_chars = sum(len(d) for d in cleaned_descriptions)

    stats = {
        "raw_rows": raw_rows,
        "dropped_invalid_id": dropped_invalid_id,
        "raw_desc_chars": raw_desc_chars,
        "cleaned_desc_chars": cleaned_desc_chars,
    }
    return working[STANDARD_COLUMNS].copy(), stats


def discover_source_files(
    input_dir: Path,
    prefer_raw: bool = False,
) -> list[tuple[Path, str]]:
    """Discover per-category source files in ``input_dir`` matching known stems.

    By default, prefers ``*_preprocessed.{xlsx,csv}`` files when present and
    falls back to the raw ``<stem>.{xlsx,csv}`` files. Passing ``prefer_raw=True``
    inverts that preference.
    """
    discovered: list[tuple[Path, str]] = []
    for stem, category in DEFAULT_CATEGORY_MAP.items():
        preprocessed_candidates = [
            input_dir / f"{stem}_preprocessed.xlsx",
            input_dir / f"{stem}_preprocessed.csv",
        ]
        raw_candidates = [
            input_dir / f"{stem}.xlsx",
            input_dir / f"{stem}.csv",
        ]
        groups = (
            (raw_candidates, preprocessed_candidates)
            if prefer_raw
            else (preprocessed_candidates, raw_candidates)
        )
        chosen: Path | None = None
        for group in groups:
            for candidate in group:
                if candidate.exists():
                    chosen = candidate
                    break
            if chosen is not None:
                break
        if chosen is not None:
            discovered.append((chosen, category))
    return discovered


def _find_comment_file(input_dir: Path) -> Path | None:
    """Locate an optional ``tgddcomment_preprocessed*.csv/xlsx`` file."""
    for pattern in ("tgddcomment_preprocessed*.xlsx", "tgddcomment_preprocessed*.csv"):
        matches = sorted(input_dir.glob(pattern))
        if matches:
            return matches[0]
    return None


def _normalize_match_key(name: str) -> str:
    """Normalize a product name for case/whitespace-insensitive matching."""
    return re.sub(r"\s+", " ", clean_product_text(name).lower()).strip()


def _extract_sentiment_summary(texts: list[str]) -> dict[str, Any]:
    """Extract lightweight keyword-based sentiment counts and summary from comments."""
    pos_hits: Counter[str] = Counter()
    neg_hits: Counter[str] = Counter()

    for raw in texts:
        lowered = raw.lower()
        for kw in _POSITIVE_KEYWORDS:
            if kw in lowered:
                pos_hits[kw] += 1
        for kw in _NEGATIVE_KEYWORDS:
            if kw in lowered:
                neg_hits[kw] += 1

    pos_total = sum(pos_hits.values())
    neg_total = sum(neg_hits.values())
    if pos_total > neg_total:
        label = "positive"
    elif neg_total > pos_total:
        label = "negative"
    else:
        label = "neutral"

    top_pos = [kw for kw, _ in pos_hits.most_common(3)]
    top_neg = [kw for kw, _ in neg_hits.most_common(3)]
    parts: list[str] = []
    if top_pos:
        parts.append(f"Ưu điểm: {', '.join(top_pos)}")
    if top_neg:
        parts.append(f"Lưu ý: {', '.join(top_neg)}")

    return {
        "review_count": len(texts),
        "sentiment_label": label,
        "positive_mentions": pos_total,
        "negative_mentions": neg_total,
        "review_summary": "; ".join(parts) if parts else "",
    }


def enrich_with_comments(
    df: pd.DataFrame,
    input_dir: Path,
) -> tuple[pd.DataFrame, int]:
    """Optionally enrich products with TGDD review summaries when available.

    Never raises if the comment file is missing or malformed; logs a warning
    and returns the original DataFrame with 0 enriched rows.
    """
    comment_file = _find_comment_file(input_dir)
    if comment_file is None:
        print(
            f"⚠️  Không tìm thấy file tgddcomment_preprocessed*.csv/xlsx trong '{input_dir}'. "
            "Bỏ qua bước làm giàu bình luận."
        )
        return df, 0

    try:
        comments_df = read_table_file(comment_file)
    except (OSError, RuntimeError, ValueError, pd.errors.ParserError) as exc:
        print(f"⚠️  Không thể đọc file bình luận '{comment_file}': {exc}. Bỏ qua.")
        return df, 0

    name_col = next((c for c in ("name", "product_name", "ten") if c in comments_df.columns), None)
    text_col = next(
        (c for c in ("comment", "Comment", "description", "review", "content") if c in comments_df.columns),
        None,
    )
    if name_col is None or text_col is None:
        print(
            f"⚠️  File bình luận '{comment_file.name}' thiếu cột tên/nội dung "
            f"(hiện có: {list(comments_df.columns)}). Bỏ qua."
        )
        return df, 0

    grouped_comments: dict[str, list[str]] = {}
    for _, row in comments_df[[name_col, text_col]].iterrows():
        raw_name = row[name_col]
        raw_text = row[text_col]
        if pd.isna(raw_name) or pd.isna(raw_text):
            continue
        key = _normalize_match_key(str(raw_name))
        text = clean_product_text(str(raw_text))
        if key and text:
            grouped_comments.setdefault(key, []).append(text)

    if not grouped_comments:
        print(f"ℹ️  File bình luận '{comment_file.name}' không có bình luận hợp lệ để gộp.")
        return df, 0

    enriched = df.copy()
    summaries = []
    matched_count = 0
    for name in enriched["name"]:
        key = _normalize_match_key(str(name))
        comments = grouped_comments.get(key)
        if comments:
            matched_count += 1
            summaries.append(_extract_sentiment_summary(comments))
        else:
            summaries.append(None)

    enriched["review_count"] = [s["review_count"] if s else 0 for s in summaries]
    enriched["sentiment_label"] = [s["sentiment_label"] if s else None for s in summaries]
    enriched["review_summary"] = [s["review_summary"] if s else "" for s in summaries]
    print(
        f"💬 Đã làm giàu {matched_count}/{len(enriched)} sản phẩm từ '{comment_file.name}'."
    )
    return enriched, matched_count


def _to_json_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert DataFrame to JSON-safe list of dicts with ``None`` for missing values."""
    clean_df = df.where(pd.notna(df), None)
    records: list[dict[str, Any]] = []
    for row in clean_df.to_dict(orient="records"):
        normalized_row: dict[str, Any] = {}
        for key, value in row.items():
            if key == "price":
                normalized_row[key] = normalize_price(value)
            elif isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
                normalized_row[key] = None
            else:
                normalized_row[key] = value
        records.append(normalized_row)
    return records


def print_quality_report(
    df: pd.DataFrame,
    raw_rows: int,
    dropped_invalid_ids: int,
    duplicates_removed: int,
    raw_desc_chars: int,
    cleaned_desc_chars: int,
) -> None:
    """Print dataset quality and category distribution statistics."""
    total = len(df)
    null_prices = int(df["price"].isna().sum()) if "price" in df.columns else 0
    null_pct = (null_prices / total * 100) if total else 0.0
    valid_before_dedup = max(raw_rows - dropped_invalid_ids, 0)
    avg_raw = (raw_desc_chars / valid_before_dedup) if valid_before_dedup else 0.0
    avg_clean = (cleaned_desc_chars / valid_before_dedup) if valid_before_dedup else 0.0
    reduction = ((raw_desc_chars - cleaned_desc_chars) / raw_desc_chars * 100) if raw_desc_chars else 0.0

    print("\n--- 📊 BÁO CÁO CHẤT LƯỢNG DỮ LIỆU ---")
    print(f"• Tổng dòng đầu vào:      {raw_rows}")
    print(f"• Dòng thiếu/sai ID bị bỏ:{dropped_invalid_ids:>6}")
    print(f"• Dòng trùng ID bị bỏ:    {duplicates_removed}")
    print(f"• Tổng sản phẩm cuối:     {total}")
    print(f"• Giá trị price bị null:  {null_prices} ({null_pct:.1f}%)")
    print(
        f"• Độ dài mô tả TB:        {avg_raw:.1f} -> {avg_clean:.1f} ký tự "
        f"(giảm {reduction:.1f}%)"
    )

    if total > 0 and "category" in df.columns:
        print("• Phân bố theo danh mục:")
        counts = df["category"].value_counts()
        for category, count in counts.items():
            cat_null = int(df.loc[df["category"] == category, "price"].isna().sum())
            suffix = f" (null price: {cat_null})" if cat_null else ""
            print(f"   - {category}: {count}{suffix}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the ETL dataset builder."""
    parser = argparse.ArgumentParser(
        description="Build harmonized DeepSuggest product dataset from raw/preprocessed files."
    )
    parser.add_argument(
        "--input-dir",
        default="notebook-preprocess",
        help="Directory containing category spreadsheets/CSVs (default: notebook-preprocess).",
    )
    parser.add_argument(
        "--output-xlsx",
        default=os.getenv("RAW_CSV_FILE", "data/raw_products.xlsx"),
        help="Destination Excel (.xlsx) path (default: $RAW_CSV_FILE or data/raw_products.xlsx).",
    )
    parser.add_argument(
        "--output-json",
        default=None,
        help="Optional destination JSON path for the cleaned product dataset.",
    )
    parser.add_argument(
        "--enrich-comments",
        action="store_true",
        help="Optionally enrich products using tgddcomment_preprocessed*.csv/xlsx if present.",
    )
    parser.add_argument(
        "--prefer-raw",
        action="store_true",
        help="Prefer raw category files over *_preprocessed.* files when both exist.",
    )
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="Disable clean_product_text normalization on names and descriptions.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the dataset build ETL pipeline and return a process exit code."""
    args = parse_args(argv)
    input_dir = Path(args.input_dir)

    print("\n--- 🚀 BẮT ĐẦU XÂY DỰNG DATASET (build_dataset.py) ---")
    if not input_dir.exists() or not input_dir.is_dir():
        print(f"❌ Lỗi: Không tìm thấy thư mục đầu vào '{input_dir}'.")
        return 1

    sources = discover_source_files(input_dir, prefer_raw=args.prefer_raw)
    if not sources:
        print(
            f"❌ Lỗi: Không tìm thấy file dữ liệu danh mục phù hợp trong '{input_dir}'."
        )
        return 1

    print(f"📂 Phát hiện {len(sources)} file nguồn trong '{input_dir}':")
    dfs: list[pd.DataFrame] = []
    total_raw_rows = 0
    total_dropped_invalid = 0
    total_raw_chars = 0
    total_clean_chars = 0

    for file_path, category in sources:
        try:
            raw_df = read_table_file(file_path)
            harmonized_df, stats = harmonize_product_dataframe(
                raw_df,
                category_value=category,
                clean_text=not args.no_clean,
            )
            dfs.append(harmonized_df)
            total_raw_rows += stats["raw_rows"]
            total_dropped_invalid += stats["dropped_invalid_id"]
            total_raw_chars += stats["raw_desc_chars"]
            total_clean_chars += stats["cleaned_desc_chars"]
            print(
                f"   ✅ {file_path.name} -> {category}: "
                f"{len(harmonized_df)} sản phẩm (bỏ {stats['dropped_invalid_id']} ID lỗi)"
            )
        except (OSError, RuntimeError, ValueError, pd.errors.ParserError) as exc:
            print(f"   ⚠️  Bỏ qua '{file_path.name}': {exc}")

    if not dfs:
        print("❌ Lỗi: Không đọc được file nguồn hợp lệ nào.")
        return 1

    merged_df = pd.concat(dfs, ignore_index=True)
    before_dedup = len(merged_df)
    merged_df.drop_duplicates(subset=["id"], keep="first", inplace=True)
    merged_df.reset_index(drop=True, inplace=True)
    duplicates_removed = before_dedup - len(merged_df)

    if args.enrich_comments:
        merged_df, _ = enrich_with_comments(merged_df, input_dir)

    print_quality_report(
        merged_df,
        raw_rows=total_raw_rows,
        dropped_invalid_ids=total_dropped_invalid,
        duplicates_removed=duplicates_removed,
        raw_desc_chars=total_raw_chars,
        cleaned_desc_chars=total_clean_chars,
    )

    if args.output_xlsx:
        out_xlsx = Path(args.output_xlsx)
        out_xlsx.parent.mkdir(parents=True, exist_ok=True)
        try:
            if out_xlsx.suffix.lower() == ".csv":
                merged_df.to_csv(out_xlsx, index=False, encoding="utf-8-sig")
                print(f"\n💾 Đã xuất CSV UTF-8-SIG: {out_xlsx}")
            else:
                merged_df.to_excel(out_xlsx, index=False, engine="openpyxl")
                print(f"\n💾 Đã xuất Excel: {out_xlsx}")
        except ImportError:
            print(
                f"❌ Lỗi: Cần cài 'openpyxl' để xuất file '{out_xlsx}' "
                "(hoặc dùng --output-xlsx *.csv)."
            )
            return 1
        except (OSError, ValueError) as exc:
            print(f"❌ Lỗi ghi file '{out_xlsx}': {exc}")
            return 1

    if args.output_json:
        out_json = Path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        records = _to_json_records(merged_df)
        try:
            with out_json.open("w", encoding="utf-8") as fh:
                json.dump(records, fh, ensure_ascii=False, indent=2)
            print(f"💾 Đã xuất JSON: {out_json} ({len(records)} sản phẩm)")
        except (OSError, TypeError, ValueError) as exc:
            print(f"❌ Lỗi ghi file JSON '{out_json}': {exc}")
            return 1

    print("--- ✅ HOÀN TẤT XÂY DỰNG DATASET ---")
    return 0


if __name__ == "__main__":
    sys.exit(main())
