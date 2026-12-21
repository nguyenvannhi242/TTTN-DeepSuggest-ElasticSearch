"""Idempotent catalog cleaning, brand enrichment, and benchmark sync CLI.

Cleans scraped product JSON files:
1. Normalizes category punctuation/spacing (e.g. ``"PC - Máy tính chơi game , Làm việc"``
   -> ``"PC - Máy tính chơi game, Làm việc"``).
2. Deduplicates exact ``(name.strip().lower(), price)`` records, keeping the first occurrence.
3. Repairs known scraper defects in ``description`` and unifies all categories to the
   ``Key: Value ; Key2: Value2`` format.
4. Adds structured ``brand`` and ``price_suspect`` fields.
5. Optionally regenerates a stratified sample JSON and keeps ``eval/benchmark_queries.json``
   100% synced with normalized categories and deduplicated product IDs.

Example:
    python scripts/clean_catalog.py \
        --input data/mock_products.json \
        --output data/mock_products.json \
        --sample-output data/sample_products.json \
        --benchmark-json eval/benchmark_queries.json
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.brand_extractor import UNKNOWN_BRAND, extract_brand  # noqa: E402
from backend.app.spec_extractor import extract_specs  # noqa: E402

PC_CATEGORY_CANONICAL = "PC - Máy tính chơi game, Làm việc"
PC_SUSPECT_PLACEHOLDER_PRICE = 25_680_000

_WHITESPACE_RE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")
_COMMA_SPACING_RE = re.compile(r"\s*,\s*")
_DOUBLE_COLON_RE = re.compile(r"\s*:{2,}\s*")
_NOISE_PHRASES_RE = re.compile(
    r"(?:\.\s*)?(?:Xem thông tin hãng|Xem thêm|Thu gọn)\.?",
    re.IGNORECASE,
)
_MISSING_SENTENCE_SPACE_RE = re.compile(
    r"([.!?])([A-ZÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚĂĐĨŨƠƯ"
    r"ẠẢẤẦẨẪẬẮẰẲẴẶẸẺẼẾỀỂỄỆỈỊỌỎỐỒỔỖỘỚỜỞỠỢỤỦỨỪỬỮỰỲỴÝỶỸ]"
    r"[a-zàáâãèéêìíòóôõùúăđĩũơư"
    r"ạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵýỷỹ])"
)
_SCRAPER_ARTIFACT_KEY_RE = re.compile(
    r"^(?:name|value|col|field|unnamed)[_\s]*\d+$",
    re.IGNORECASE,
)
_COMMENT_KEY_RE = re.compile(r"^comment$", re.IGNORECASE)
_EXCESSIVE_NEWLINE_INDENT_RE = re.compile(r"\n\s{4,}")
_PIPE_DELIM_RE = re.compile(r"\s*\|\s*")
_SEMI_DELIM_RE = re.compile(r"\s*;\s*")
_SPACED_SEMI_DELIM_RE = re.compile(r"\s+;\s+")
_DIGITS_ONLY_RE = re.compile(r"^\d+$")
_LED_VALUE_RE = re.compile(r"^(?:rgb|led|có|không|đơn\s*sắc|chroma|argb).*$", re.IGNORECASE)


def normalize_category(category: str) -> str:
    """Normalize punctuation and whitespace in category names."""
    if not category:
        return ""
    text = category.replace("\xa0", " ").replace("\u200b", "")
    text = _WHITESPACE_RE.sub(" ", text).strip()
    text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    text = _COMMA_SPACING_RE.sub(", ", text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def _clean_text_fragment(text: str) -> str:
    """Remove scraper boilerplate and normalize whitespace/punctuation in text."""
    if not text:
        return ""
    cleaned = text.replace("\xa0", " ").replace("\u200b", "")
    cleaned = _NOISE_PHRASES_RE.sub(" ", cleaned)
    cleaned = _MISSING_SENTENCE_SPACE_RE.sub(r"\1 \2", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned)
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    cleaned = re.sub(r"\.{2,}", ".", cleaned)
    return cleaned.strip(" ;\t\r\n")


def _is_pipe_delimited_specs(description: str) -> bool:
    """Return True when ``|`` acts as the top-level spec delimiter.

    Protects narrative/spec values that legitimately contain ``|`` inside
    semicolon-delimited descriptions (e.g. ``"6 Nhân 12 Luồng | Up To 4.4GHz"``).
    """
    if "|" not in description:
        return False
    if "::" in description:
        return True
    pipe_parts = [part.strip() for part in _PIPE_DELIM_RE.split(description) if part.strip()]
    keyed_pipe_parts = sum(1 for part in pipe_parts if ":" in part)
    if ";" not in description and keyed_pipe_parts >= 2:
        return True
    # Only treat | as delimiter when it splits substantially more keyed specs than ;.
    semi_parts = [part.strip() for part in _SEMI_DELIM_RE.split(description) if part.strip()]
    keyed_semi_parts = sum(1 for part in semi_parts if ":" in part)
    return keyed_pipe_parts >= 3 and keyed_pipe_parts > keyed_semi_parts


def _repair_mouse_shifted_specs(entries: list[tuple[str | None, str]]) -> tuple[list[tuple[str | None, str]], int]:
    """Fix the ``Chuột máy tính`` shifted-column scraper defect.

    Some scraped mouse rows shift button count into ``Độ dài dây/Khoảng cách kết nối``
    and LED indicator into ``Số nút bấm`` (e.g. ``Độ dài dây/Khoảng cách kết nối: 6 ;
    Số nút bấm: RGB ; RGB: Hãng không công bố`` -> ``Số nút bấm: 6 ; LED: RGB``).
    """
    has_digit_cable = any(
        key is not None
        and key.lower() == "độ dài dây/khoảng cách kết nối"
        and _DIGITS_ONLY_RE.match(value.strip())
        for key, value in entries
    )
    has_led_in_buttons = any(
        key is not None
        and key.lower() == "số nút bấm"
        and bool(_LED_VALUE_RE.match(value.strip()))
        for key, value in entries
    )
    if not (has_digit_cable and has_led_in_buttons):
        return entries, 0

    repaired: list[tuple[str | None, str]] = []
    has_placeholder_battery = any(
        key is not None
        and key.lower() == "loại pin"
        and value.strip().lower() == "hãng không công bố"
        for key, value in entries
    )
    remapped_rgb_to_battery = False
    for key, value in entries:
        if key is None:
            repaired.append((None, value))
            continue
        key_lower = key.lower()
        val_stripped = value.strip()
        if key_lower == "độ dài dây/khoảng cách kết nối" and _DIGITS_ONLY_RE.match(val_stripped):
            repaired.append(("Số nút bấm", val_stripped))
        elif key_lower == "số nút bấm" and _LED_VALUE_RE.match(val_stripped):
            repaired.append(("LED", val_stripped))
        elif key_lower == "rgb" and val_stripped.lower() == "hãng không công bố":
            # Redundant placeholder left behind by the shifted column.
            continue
        elif (
            key_lower == "rgb"
            and has_placeholder_battery
            and re.match(r"^(?:pin|dùng\s+\d+)\b", val_stripped, re.IGNORECASE)
        ):
            repaired.append(("Loại pin", val_stripped))
            remapped_rgb_to_battery = True
        elif (
            key_lower == "loại pin"
            and remapped_rgb_to_battery
            and val_stripped.lower() == "hãng không công bố"
        ):
            continue
        else:
            repaired.append((key, value))

    return repaired, 1


def clean_description(description: str, category: str) -> tuple[str, int]:
    """Clean scraper artifacts and unify specs to ``Key: Value ; Key2: Value2``.

    Returns ``(cleaned_description, mouse_shift_fixed_flag)``.
    """
    if not description:
        return "", 0

    raw = description.replace("\xa0", " ").replace("\u200b", "")
    pipe_delimited = _is_pipe_delimited_specs(raw)
    if pipe_delimited:
        raw_parts = _PIPE_DELIM_RE.split(raw)
    elif " ; " in raw:
        # Our canonical delimiter uses spaces on both sides, so narrative prose
        # semicolons like "mạnh mẽ; đồng thời" remain intact across re-runs.
        raw_parts = _SPACED_SEMI_DELIM_RE.split(raw)
    else:
        raw_parts = _SEMI_DELIM_RE.split(raw)

    entries: list[tuple[str | None, str]] = []
    for part in raw_parts:
        chunk = part.strip()
        if not chunk:
            continue

        if ":" not in chunk:
            cleaned_narrative = _clean_text_fragment(chunk)
            if cleaned_narrative:
                entries.append((None, cleaned_narrative))
            continue

        normalized_chunk = _DOUBLE_COLON_RE.sub(": ", chunk, count=1)
        raw_key, raw_value = normalized_chunk.split(":", 1)
        key = _clean_text_fragment(raw_key).strip(" :")
        key_lower = key.lower()

        if _COMMENT_KEY_RE.match(key_lower) or _SCRAPER_ARTIFACT_KEY_RE.match(key_lower):
            continue

        # Replace any stray double-colons inside a fragment as well.
        value = _clean_text_fragment(_DOUBLE_COLON_RE.sub(": ", raw_value))
        # Preserve entries whose key is clean even if value was emptied by noise stripping.
        if key and value:
            entries.append((key, value))
        elif not key and value:
            entries.append((None, value))

    mouse_fixed = 0
    if category == "Chuột máy tính":
        entries, mouse_fixed = _repair_mouse_shifted_specs(entries)

    formatted_parts = [
        f"{key}: {value}" if key is not None else value
        for key, value in entries
    ]
    return " ; ".join(formatted_parts), mouse_fixed


def clean_name(name: str) -> str:
    """Normalize whitespace and invisible characters in a product name."""
    if not name:
        return ""
    cleaned = name.replace("\xa0", " ").replace("\u200b", "")
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def is_price_suspect(price: Any, category: str) -> bool:
    """Return True if a product's price is missing, non-positive, or a known placeholder."""
    if price is None:
        return True
    try:
        numeric_price = float(price)
    except (TypeError, ValueError):
        return True
    if numeric_price <= 0:
        return True
    if category == PC_CATEGORY_CANONICAL and numeric_price == PC_SUSPECT_PLACEHOLDER_PRICE:
        return True
    return False


def collect_quality_metrics(products: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute data-quality metrics for before/after reporting."""
    categories: collections.Counter[str] = collections.Counter()
    brands: collections.Counter[str] = collections.Counter()
    seen_keys: set[tuple[str, Any]] = set()
    dup_count = 0
    noise = collections.Counter(
        xem_thong_tin_hang=0,
        xem_them=0,
        thu_gon=0,
        comment_section=0,
        nbsp=0,
        zwsp=0,
        double_colon=0,
        pipe_delimited=0,
        artifact_key=0,
        newline_indent=0,
        missing_sentence_space=0,
        shifted_mouse=0,
    )
    null_or_zero_price = 0
    suspect_price = 0

    for item in products:
        name = str(item.get("name") or "")
        desc = str(item.get("description") or "")
        category = str(item.get("category") or "")
        price = item.get("price")

        categories[category] += 1
        brand = item.get("brand")
        if brand:
            brands[str(brand)] += 1

        dedup_key = (name.strip().lower(), price)
        if dedup_key in seen_keys:
            dup_count += 1
        else:
            seen_keys.add(dedup_key)

        if price is None or (isinstance(price, (int, float)) and price <= 0):
            null_or_zero_price += 1
        if item.get("price_suspect") if "price_suspect" in item else is_price_suspect(price, normalize_category(category)):
            suspect_price += 1

        desc_lower = desc.lower()
        if "xem thông tin hãng" in desc_lower:
            noise["xem_thong_tin_hang"] += 1
        if "xem thêm" in desc_lower:
            noise["xem_them"] += 1
        if "thu gọn" in desc_lower:
            noise["thu_gon"] += 1
        if re.search(r"(?:^|[;|])\s*comment\s*:", desc, re.IGNORECASE):
            noise["comment_section"] += 1
        if "\xa0" in desc or "\xa0" in name or "\xa0" in category:
            noise["nbsp"] += 1
        if "\u200b" in desc or "\u200b" in name or "\u200b" in category:
            noise["zwsp"] += 1
        if "::" in desc:
            noise["double_colon"] += 1
        if _is_pipe_delimited_specs(desc):
            noise["pipe_delimited"] += 1
        if any(
            _SCRAPER_ARTIFACT_KEY_RE.match(
                part.split(":", 1)[0].strip()
            )
            for part in re.split(r"[;|]", desc)
            if ":" in part
        ):
            noise["artifact_key"] += 1
        if _EXCESSIVE_NEWLINE_INDENT_RE.search(desc):
            noise["newline_indent"] += 1
        if _MISSING_SENTENCE_SPACE_RE.search(desc):
            noise["missing_sentence_space"] += 1
        if category == "Chuột máy tính" and re.search(
            r"độ dài dây/khoảng cách kết nối\s*:{1,2}\s*\d+\s*(?:[;|]|$)",
            desc,
            re.IGNORECASE,
        ):
            noise["shifted_mouse"] += 1

    known_brand_count = sum(count for brand, count in brands.items() if brand != UNKNOWN_BRAND)
    total = len(products)
    return {
        "total": total,
        "dup_count": dup_count,
        "null_or_zero_price": null_or_zero_price,
        "suspect_price": suspect_price,
        "categories": categories,
        "brands": brands,
        "known_brand_count": known_brand_count,
        "brand_coverage_pct": (known_brand_count / total * 100.0) if total else 0.0,
        "noise": noise,
    }


def clean_catalog(
    products: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str], int]:
    """Clean, deduplicate, and enrich catalog records.

    Returns ``(cleaned_products, removed_duplicate_ids, mouse_shifts_fixed)``.
    """
    cleaned: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, Any]] = set()
    removed_ids: list[str] = []
    mouse_shifts_fixed = 0

    for item in products:
        raw_name = str(item.get("name") or "")
        price = item.get("price")
        dedup_key = (raw_name.strip().lower(), price)
        if dedup_key in seen_keys:
            removed_ids.append(str(item.get("id")))
            continue
        seen_keys.add(dedup_key)

        category = normalize_category(str(item.get("category") or ""))
        name = clean_name(raw_name)
        description, fixed_flag = clean_description(str(item.get("description") or ""), category)
        mouse_shifts_fixed += fixed_flag

        record: dict[str, Any] = {
            "id": item.get("id"),
            "name": name,
            "price": price,
            "image_url": item.get("image_url"),
            "category": category,
            "brand": "",
            "price_suspect": is_price_suspect(price, category),
            "ram_gb": None,
            "storage_gb": None,
            "screen_inch": None,
            "has_inverter": None,
            "description": description,
        }
        # Preserve any unexpected extra fields (e.g. embedding) without dropping them.
        for key, value in item.items():
            if key not in record:
                record[key] = value

        record["brand"] = extract_brand(record)
        specs = extract_specs(record)
        record.update(specs)
        cleaned.append(record)

    return cleaned, removed_ids, mouse_shifts_fixed


def build_stratified_sample(
    products: list[dict[str, Any]],
    sample_size: int = 50,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build a deterministic stratified sample across all categories.

    Guarantees at least one ``price: null`` product when available in the catalog.
    """
    if sample_size <= 0 or not products:
        return []
    if len(products) <= sample_size:
        return list(products)

    rng = random.Random(seed)
    by_category: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for item in products:
        by_category[str(item.get("category") or "")].append(item)

    sorted_categories = sorted(by_category)
    num_cats = len(sorted_categories)
    base_quota, remainder = divmod(sample_size, num_cats)

    selected_ids: set[str] = set()
    selected: list[dict[str, Any]] = []

    for idx, cat in enumerate(sorted_categories):
        quota = base_quota + (1 if idx < remainder else 0)
        pool = list(by_category[cat])
        rng.shuffle(pool)
        chosen = pool[:quota]
        for item in chosen:
            selected.append(item)
            selected_ids.add(str(item.get("id")))

    # Ensure at least one null-price record is included if the catalog has any.
    if not any(item.get("price") is None for item in selected):
        null_candidates = [item for item in products if item.get("price") is None]
        if null_candidates:
            replacement = rng.choice(null_candidates)
            rep_cat = str(replacement.get("category") or "")
            for idx, item in enumerate(selected):
                if str(item.get("category") or "") == rep_cat:
                    selected_ids.discard(str(item.get("id")))
                    selected[idx] = replacement
                    selected_ids.add(str(replacement.get("id")))
                    break

    # Preserve catalog order for stable diffs.
    return [item for item in products if str(item.get("id")) in selected_ids]


def sync_benchmark_queries(
    queries: list[dict[str, Any]],
    cleaned_products: list[dict[str, Any]],
    removed_ids: set[str],
    min_relevant_ids: int = 2,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Sync category names and remove dropped duplicate IDs in benchmark queries."""
    valid_ids = {str(item.get("id")) for item in cleaned_products}
    categories_updated = 0
    dropped_id_refs: list[tuple[str, str]] = []
    synced: list[dict[str, Any]] = []

    for entry in queries:
        item = json.loads(json.dumps(entry, ensure_ascii=False))
        qid = str(item.get("id") or "")

        expected_cat = item.get("expected_category")
        if isinstance(expected_cat, str):
            norm_cat = normalize_category(expected_cat)
            if norm_cat != expected_cat:
                item["expected_category"] = norm_cat
                categories_updated += 1

        rules = item.get("relevance_rules")
        if isinstance(rules, dict) and isinstance(rules.get("expected_categories"), list):
            new_cats: list[str] = []
            for cat in rules["expected_categories"]:
                if isinstance(cat, str):
                    norm_cat = normalize_category(cat)
                    if norm_cat != cat:
                        categories_updated += 1
                    new_cats.append(norm_cat)
                else:
                    new_cats.append(cat)
            rules["expected_categories"] = new_cats

        rel_ids = item.get("relevant_ids")
        if isinstance(rel_ids, dict):
            new_rel_ids: dict[str, Any] = {}
            for rid, grade in rel_ids.items():
                rid_str = str(rid)
                if rid_str in removed_ids:
                    dropped_id_refs.append((qid, rid_str))
                    continue
                if rid_str not in valid_ids:
                    raise ValueError(
                        f"Benchmark query {qid} references unknown product ID {rid_str!r} "
                        "that is neither in the cleaned catalog nor in removed duplicates."
                    )
                new_rel_ids[rid_str] = grade
            item["relevant_ids"] = new_rel_ids
            if len(new_rel_ids) < min_relevant_ids:
                raise ValueError(
                    f"Benchmark query {qid} has only {len(new_rel_ids)} valid relevant_ids "
                    f"(minimum required: {min_relevant_ids})."
                )

        synced.append(item)

    min_found = min(
        (len(q.get("relevant_ids", {})) for q in synced),
        default=0,
    )
    return synced, {
        "total_queries": len(synced),
        "categories_updated": categories_updated,
        "dropped_id_refs": dropped_id_refs,
        "min_relevant_ids": min_found,
    }


def _print_report(
    before: dict[str, Any],
    after: dict[str, Any],
    removed_ids: list[str],
    mouse_shifts_fixed: int,
    sample_info: dict[str, Any] | None,
    bench_info: dict[str, Any] | None,
    dry_run: bool,
) -> None:
    """Print a crisp Before/After Data Quality Report to stdout."""
    mode = " [DRY RUN]" if dry_run else ""
    print("=" * 72)
    print(f"CATALOG CLEANING DATA QUALITY REPORT{mode}")
    print("=" * 72)
    print(f"Total products       : {before['total']} -> {after['total']}")
    print(f"Duplicates removed   : {len(removed_ids)} ({', '.join(removed_ids) if removed_ids else 'none'})")
    print(f"Null/zero prices     : {before['null_or_zero_price']} -> {after['null_or_zero_price']}")
    print(f"Suspect prices       : {before['suspect_price']} -> {after['suspect_price']}")
    print(
        f"Brand coverage       : {after['known_brand_count']}/{after['total']} "
        f"({after['brand_coverage_pct']:.2f}%) | fallback '{UNKNOWN_BRAND}': "
        f"{after['brands'].get(UNKNOWN_BRAND, 0)}"
    )
    print(f"Mouse shifts repaired: {mouse_shifts_fixed}")

    print("\nTop 15 Brands:")
    for brand, count in after["brands"].most_common(15):
        print(f"  - {brand:<20s} {count:4d}")

    print("\nNoise Counts (Before -> After):")
    labels = (
        ("xem_thong_tin_hang", "Xem thông tin hãng"),
        ("xem_them", "Xem thêm"),
        ("thu_gon", "Thu gọn"),
        ("comment_section", "Comment: section"),
        ("nbsp", "Non-breaking space (\\xa0)"),
        ("zwsp", "Zero-width space (\\u200b)"),
        ("double_colon", "Double colon (::)"),
        ("pipe_delimited", "Pipe-delimited specs (|)"),
        ("artifact_key", "Scraper keys (name_N/value_N)"),
        ("newline_indent", "Excessive \\n    indent"),
        ("missing_sentence_space", "Missing space after .!?"),
        ("shifted_mouse", "Shifted Chuột máy tính rows"),
    )
    for key, label in labels:
        print(f"  - {label:<30s}: {before['noise'][key]:4d} -> {after['noise'][key]:4d}")

    print("\nCategory Distribution (Before -> After):")
    all_cats = sorted(set(before["categories"]) | set(after["categories"]))
    for cat in all_cats:
        print(f"  - {cat:<38s}: {before['categories'].get(cat, 0):4d} -> {after['categories'].get(cat, 0):4d}")

    if sample_info is not None:
        print(
            f"\nSample regenerated   : {sample_info['count']} items "
            f"(seed={sample_info['seed']}, null_price={sample_info['null_price']}, "
            f"categories={sample_info['num_categories']})"
        )

    if bench_info is not None:
        print(
            f"Benchmark synced     : {bench_info['total_queries']} queries | "
            f"category refs updated: {bench_info['categories_updated']} | "
            f"duplicate ID refs dropped: {len(bench_info['dropped_id_refs'])} | "
            f"min relevant_ids: {bench_info['min_relevant_ids']}"
        )
        if bench_info["dropped_id_refs"]:
            print(f"  Dropped refs       : {bench_info['dropped_id_refs']}")
    print("=" * 72)


def _write_json(path: Path, payload: Any) -> None:
    """Write UTF-8 JSON with consistent formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Clean scraped product catalog, enrich brands, and sync sample/benchmark JSONs.",
    )
    parser.add_argument("--input", type=Path, default=Path("data/mock_products.json"))
    parser.add_argument("--output", type=Path, default=Path("data/mock_products.json"))
    parser.add_argument("--sample-output", type=Path, default=None)
    parser.add_argument("--benchmark-json", type=Path, default=None)
    parser.add_argument("--sample-size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)

    with args.input.open("r", encoding="utf-8") as handle:
        raw_products: list[dict[str, Any]] = json.load(handle)

    before_metrics = collect_quality_metrics(raw_products)
    cleaned_products, removed_ids, mouse_shifts_fixed = clean_catalog(raw_products)
    after_metrics = collect_quality_metrics(cleaned_products)

    sample_products: list[dict[str, Any]] | None = None
    sample_info: dict[str, Any] | None = None
    if args.sample_output is not None:
        sample_products = build_stratified_sample(
            cleaned_products,
            sample_size=args.sample_size,
            seed=args.seed,
        )
        sample_info = {
            "count": len(sample_products),
            "seed": args.seed,
            "null_price": sum(1 for item in sample_products if item.get("price") is None),
            "num_categories": len({item.get("category") for item in sample_products}),
        }

    synced_benchmark: list[dict[str, Any]] | None = None
    bench_info: dict[str, Any] | None = None
    if args.benchmark_json is not None:
        with args.benchmark_json.open("r", encoding="utf-8") as handle:
            raw_queries: list[dict[str, Any]] = json.load(handle)
        synced_benchmark, bench_info = sync_benchmark_queries(
            raw_queries,
            cleaned_products,
            set(removed_ids),
            min_relevant_ids=2,
        )

    if not args.dry_run:
        _write_json(args.output, cleaned_products)
        if args.sample_output is not None and sample_products is not None:
            _write_json(args.sample_output, sample_products)
        if args.benchmark_json is not None and synced_benchmark is not None:
            _write_json(args.benchmark_json, synced_benchmark)

    _print_report(
        before=before_metrics,
        after=after_metrics,
        removed_ids=removed_ids,
        mouse_shifts_fixed=mouse_shifts_fixed,
        sample_info=sample_info,
        bench_info=bench_info,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
