"""Merge 4 additional category spreadsheets into the cleaned product catalog.

Extracts clean records from the 4 extra raw Excel files in ``notebook-preprocess/``:
- ``adaptersac.xlsx`` -> ``Adapter sạc`` (150 products)
- ``ssd.xlsx`` -> ``Ổ cứng SSD`` (74 products)
- ``banphim.xlsx`` -> ``Bàn phím`` (71 products)
- ``ram.xlsx`` -> ``RAM`` (52 products)

Appends non-colliding records to ``data/mock_products.json`` (preserving all
existing IDs so ``eval/benchmark_queries.json`` remains 100% synced), then runs
``clean_catalog.py`` to unify formatting, extract brands (100% coverage),
extract structured specs (``ram_gb``, ``storage_gb``, ``screen_inch``,
``has_inverter``), and regenerate ``data/sample_products.json``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_dataset import normalize_price  # noqa: E402
from scripts.clean_catalog import (  # noqa: E402
    build_stratified_sample,
    clean_catalog,
    collect_quality_metrics,
    sync_benchmark_queries,
)

_BRAND_PREFIX_RE = re.compile(r"^M\d+[a-z]?\.", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")


def _clean_cell(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(value).replace("\xa0", " ").replace("\u200b", "")
    return _WS_RE.sub(" ", text).strip()


def _parse_adaptersac(path: Path) -> list[dict[str, Any]]:
    df = pd.read_excel(path, engine="openpyxl")
    spec_cols = ["Model", "Đầu vào", "Đầu ra", "Dòng sạc tối đa", "Kích thước", "Công nghệ", "Bảo hành", "Mô tả"]
    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        pid = _clean_cell(row.get("id"))
        name = _clean_cell(row.get("name"))
        if not pid or not name:
            continue
        parts: list[str] = []
        for col in spec_cols:
            val = _clean_cell(row.get(col))
            if val:
                parts.append(f"{col}: {val}")
        records.append(
            {
                "id": pid,
                "name": name,
                "price": normalize_price(row.get("price")),
                "image_url": "",
                "category": "Adapter sạc",
                "description": " ; ".join(parts),
            }
        )
    return records


def _parse_ssd(path: Path) -> list[dict[str, Any]]:
    df = pd.read_excel(path, engine="openpyxl")
    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        pid = _clean_cell(row.get("web_scraper_order"))
        name = _clean_cell(row.get("name_0") or row.get("name_1"))
        if not pid or not name:
            continue

        parts: list[str] = []
        raw_brand = _clean_cell(row.get("brand_0"))
        if raw_brand:
            brand_clean = _BRAND_PREFIX_RE.sub("", raw_brand).strip()
            if brand_clean and brand_clean.lower() not in {"khác", "ssd.dauco"}:
                parts.append(f"Thương hiệu: {brand_clean}")

        for col, label in (
            ("Interface_0", "Giao tiếp"),
            ("Read_Write_Speed_0", "Tốc độ đọc/ghi"),
            ("metadescription_0", "Mô tả"),
        ):
            val = _clean_cell(row.get(col))
            if val:
                if ":" in val and col in {"Interface_0", "Read_Write_Speed_0"}:
                    parts.append(val)
                else:
                    parts.append(f"{label}: {val}")

        tags: list[str] = []
        for idx in range(5):
            tag = _clean_cell(row.get(f"tags_{idx}"))
            if tag and not tag.lower().startswith("xem thêm"):
                tags.append(tag)
        if tags:
            parts.append(f"Đặc điểm: {', '.join(tags)}")

        price = normalize_price(row.get("price_0")) or normalize_price(row.get("price_1"))
        image_url = _clean_cell(row.get("image_0") or row.get("image_39"))
        records.append(
            {
                "id": pid,
                "name": name,
                "price": price,
                "image_url": image_url,
                "category": "Ổ cứng SSD",
                "description": " ; ".join(parts),
            }
        )
    return records


def _parse_banphim(path: Path) -> list[dict[str, Any]]:
    df = pd.read_excel(path, engine="openpyxl")
    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        pid = _clean_cell(row.get("web_scraper_order"))
        name = _clean_cell(row.get("name_16"))
        if not pid or not name:
            continue

        parts: list[str] = []
        conn = _clean_cell(row.get("Cách_kết_nối_0"))
        if conn:
            parts.append(f"Cách kết nối: {conn}")

        # Pair TGDD scraped spec labels (name_k) with their values (value_k).
        for idx in range(16):
            label = _clean_cell(row.get(f"name_{idx}")).rstrip(":").strip()
            val = _clean_cell(row.get(f"value_{idx}"))
            if not label or not val:
                continue
            if label.lower() == "cách kết nối" and conn:
                continue
            parts.append(f"{label}: {val}")

        warranty = _clean_cell(row.get("Bảo_hành_chính_hãng_bàn_phím_0") or row.get("Cam_kết_bảo_hành_0"))
        if warranty:
            parts.append(f"Bảo hành: {warranty}")

        desc_extra = _clean_cell(row.get("Product_Description_0"))
        if desc_extra:
            parts.append(f"Mô tả: {desc_extra}")

        price = normalize_price(row.get("price_1")) or normalize_price(row.get("price_0"))
        image_url = _clean_cell(row.get("image_55"))
        records.append(
            {
                "id": pid,
                "name": name,
                "price": price,
                "image_url": image_url,
                "category": "Bàn phím",
                "description": " ; ".join(parts),
            }
        )
    return records


def _parse_ram(path: Path) -> list[dict[str, Any]]:
    df = pd.read_excel(path, engine="openpyxl")
    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        pid = _clean_cell(row.get("web_scraper_order"))
        name = _clean_cell(row.get("name_2") or row.get("name_0"))
        if not pid or not name:
            continue

        parts: list[str] = []
        raw_brand = _clean_cell(row.get("brand_0"))
        if raw_brand:
            brand_clean = _BRAND_PREFIX_RE.sub("", raw_brand).strip()
            if brand_clean and brand_clean.lower() not in {"no vendor", "ramlt", "rampc.cao", "khác"}:
                parts.append(f"Thương hiệu: {brand_clean}")

        for col, label in (
            ("type_0", "Loại RAM"),
            ("Capacity_0", "Dung lượng"),
            ("RAM_Speed_0", "Tốc độ bus"),
            ("Number_of_RAM_sticks_0", "Số thanh"),
            ("Heatsink_0", "Tản nhiệt"),
            ("Warranty_0", "Bảo hành"),
            ("Condition_0", "Tình trạng"),
        ):
            val = _clean_cell(row.get(col))
            if val:
                parts.append(f"{label}: {val}")

        price = normalize_price(row.get("price_0")) or normalize_price(row.get("price_1"))
        image_url = _clean_cell(row.get("image_0"))
        records.append(
            {
                "id": pid,
                "name": name,
                "price": price,
                "image_url": image_url,
                "category": "RAM",
                "description": " ; ".join(parts),
            }
        )
    return records


def load_extra_category_records(notebook_dir: Path) -> list[dict[str, Any]]:
    """Load and parse all 4 extra category spreadsheets from ``notebook_dir``."""
    parsers = (
        ("adaptersac.xlsx", _parse_adaptersac),
        ("ssd.xlsx", _parse_ssd),
        ("banphim.xlsx", _parse_banphim),
        ("ram.xlsx", _parse_ram),
    )
    all_records: list[dict[str, Any]] = []
    for filename, parser_fn in parsers:
        fpath = notebook_dir / filename
        if not fpath.exists():
            print(f"⚠️  Bỏ qua '{fpath}' (không tồn tại).")
            continue
        items = parser_fn(fpath)
        print(f"   ✅ {filename}: {len(items)} sản phẩm")
        all_records.extend(items)
    return all_records


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Merge 4 extra Excel categories into mock_products.json.")
    parser.add_argument("--catalog", type=Path, default=Path("data/mock_products.json"))
    parser.add_argument("--notebook-dir", type=Path, default=Path("notebook-preprocess"))
    parser.add_argument("--sample-output", type=Path, default=Path("data/sample_products.json"))
    parser.add_argument("--benchmark-json", type=Path, default=Path("eval/benchmark_queries.json"))
    parser.add_argument("--sample-size", type=int, default=56)
    args = parser.parse_args(argv)

    with args.catalog.open("r", encoding="utf-8") as fh:
        existing: list[dict[str, Any]] = json.load(fh)

    existing_ids = {str(item.get("id")) for item in existing}
    print(f"📦 Catalog hiện có: {len(existing)} sản phẩm.")
    extra = load_extra_category_records(args.notebook_dir)

    added = [item for item in extra if str(item.get("id")) not in existing_ids]
    print(f"➕ Thêm mới {len(added)}/{len(extra)} bản ghi chưa có ID trong catalog.")

    merged = existing + added
    cleaned, removed_ids, mouse_fixed = clean_catalog(merged)
    metrics = collect_quality_metrics(cleaned)

    # Sync benchmark to verify zero broken IDs
    with args.benchmark_json.open("r", encoding="utf-8") as fh:
        bench_queries = json.load(fh)
    synced_bench, bench_info = sync_benchmark_queries(
        bench_queries,
        cleaned,
        set(removed_ids),
        min_relevant_ids=2,
    )

    sample = build_stratified_sample(cleaned, sample_size=args.sample_size, seed=42)

    for path, payload in (
        (args.catalog, cleaned),
        (args.sample_output, sample),
        (args.benchmark_json, synced_bench),
    ):
        with path.open("w", encoding="utf-8", newline="\n") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.write("\n")

    ram_cnt = sum(1 for p in cleaned if p.get("ram_gb") is not None)
    storage_cnt = sum(1 for p in cleaned if p.get("storage_gb") is not None)
    screen_cnt = sum(1 for p in cleaned if p.get("screen_inch") is not None)
    inv_cnt = sum(1 for p in cleaned if p.get("has_inverter") is not None)

    print("\n" + "=" * 72)
    print("MERGED 14-CATEGORY CATALOG SUMMARY")
    print("=" * 72)
    print(f"Total products : {len(cleaned)} (duplicates removed: {len(removed_ids)}, mouse fixed: {mouse_fixed})")
    print(f"Categories     : {len(metrics['categories'])}")
    for cat, cnt in sorted(metrics["categories"].items()):
        print(f"  - {cat:<38s}: {cnt:4d}")
    print(
        f"Brand coverage : {metrics['known_brand_count']}/{metrics['total']} "
        f"({metrics['brand_coverage_pct']:.2f}%) | fallback 'Khác': {metrics['brands'].get('Khác', 0)}"
    )
    print(
        f"Structured specs: ram_gb={ram_cnt}, storage_gb={storage_cnt}, "
        f"screen_inch={screen_cnt}, has_inverter={inv_cnt}"
    )
    print(f"Sample size    : {len(sample)} ({len({p['category'] for p in sample})} categories)")
    print(f"Benchmark sync : {bench_info['total_queries']} queries OK (min_rel={bench_info['min_relevant_ids']})")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
