"""Unit tests for brand extraction and idempotent catalog cleaning."""

from __future__ import annotations

from typing import Any

import pytest

from backend.app.brand_extractor import UNKNOWN_BRAND, extract_brand
from scripts.clean_catalog import (
    PC_CATEGORY_CANONICAL,
    PC_SUSPECT_PLACEHOLDER_PRICE,
    clean_catalog,
    clean_description,
    is_price_suspect,
    normalize_category,
)


@pytest.mark.parametrize(
    ("product", "expected"),
    [
        (
            {
                "name": "Điện thoại mẫu",
                "description": "Hãng: OPPO. Xem thông tin hãng ; RAM: 8GB",
            },
            "OPPO",
        ),
        (
            {
                "name": "Card đồ họa RTX",
                "description": "Hãng sản xuất:: Leadtek | Bộ nhớ:: 8GB",
            },
            "Leadtek",
        ),
        (
            {
                "name": "Sản phẩm không rõ tên",
                "description": "Thương hiệu: Samsung ; Bảo hành: 12 tháng",
            },
            "Samsung",
        ),
        (
            {
                "name": "VGA gaming",
                "description": "Hãng sản xuất:: VGA Zotac | Bảo hành:: 36 tháng",
            },
            "Zotac",
        ),
        (
            {
                "name": "Laptop văn phòng",
                "description": "Hãng: Hãng không công bố ; RAM: 16GB",
            },
            UNKNOWN_BRAND,
        ),
        (
            {
                "name": "Chuột không dây",
                "description": "Hãng: Đang cập nhật ; Màu: Đen ; Hãng sản xuất: Logitech",
            },
            "Logitech",
        ),
    ],
)
def test_extract_brand_explicit_specs(product: dict[str, Any], expected: str) -> None:
    """Explicit Hãng / Hãng sản xuất / Thương hiệu specs resolve cleanly and strip noise."""
    assert extract_brand(product) == expected


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("iPhone 16 Pro Max 256GB", "Apple"),
        ("MacBook Air M3 13 inch", "Apple"),
        ("Galaxy S24 Ultra 5G", "Samsung"),
        ("ROG Strix G16 Gaming Laptop", "Asus"),
        ("Victus 15 Gaming", "HP"),
        ("ThinkPad X1 Carbon Gen 12", "Lenovo"),
        ("Redmi Note 13 Pro", "Xiaomi"),
        ("Soundcore Life Q30", "Anker"),
    ],
)
def test_extract_brand_name_alias_mapping(name: str, expected: str) -> None:
    """Product-line aliases in the product name map to canonical brands."""
    assert extract_brand({"name": name, "description": ""}) == expected


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Máy lạnh AUX Inverter 2.5 HP", "AUX"),
        ("Máy lạnh Daikin 1.5HP", "Daikin"),
        ("Điều hòa không khí 1 HP tiết kiệm điện", UNKNOWN_BRAND),
        ("Máy lạnh Inverter 2.5HP", UNKNOWN_BRAND),
    ],
)
def test_extract_brand_hp_horsepower_guard(name: str, expected: str) -> None:
    """AC horsepower ratings like '2.5 HP' or '1.5HP' must never resolve to brand 'HP'."""
    result = extract_brand({"name": name, "description": ""})
    assert result != "HP"
    assert result == expected


def test_extract_brand_unknown_returns_khac() -> None:
    """Products without any recognizable brand metadata fall back to 'Khác'."""
    product = {
        "name": "Phụ kiện đa năng không nhãn hiệu",
        "description": "Chất liệu: Nhựa ABS ; Màu sắc: Trắng",
    }
    assert extract_brand(product) == UNKNOWN_BRAND


def test_sample_products_full_brand_coverage_and_price_suspect(
    sample_products: list[dict[str, Any]],
) -> None:
    """All sample products across all categories have known brands and boolean price_suspect flags."""
    assert len(sample_products) >= 50
    assert len({item.get("category") for item in sample_products}) >= 10
    for item in sample_products:
        brand = item.get("brand")
        assert isinstance(brand, str) and brand.strip(), f"Missing brand on id={item.get('id')}"
        assert brand != UNKNOWN_BRAND, f"Fallback brand '{UNKNOWN_BRAND}' on id={item.get('id')}"
        assert extract_brand(item) == brand, f"Inconsistent brand on id={item.get('id')}"
        assert isinstance(item.get("price_suspect"), bool), (
            f"price_suspect must be bool on id={item.get('id')}"
        )


def test_clean_catalog_normalizes_category_punctuation() -> None:
    """Category spacing around commas is normalized consistently."""
    raw = [
        {
            "id": "pc-1",
            "name": "PC Gaming Intel i5",
            "price": 18_500_000,
            "image_url": "https://example.com/pc.jpg",
            "category": "PC - Máy tính chơi game , Làm việc",
            "description": "CPU: Core i5 ; Hãng: Intel",
        }
    ]
    assert normalize_category("PC - Máy tính chơi game , Làm việc") == PC_CATEGORY_CANONICAL
    cleaned, removed_ids, mouse_fixed = clean_catalog(raw)
    assert removed_ids == []
    assert mouse_fixed == 0
    assert cleaned[0]["category"] == PC_CATEGORY_CANONICAL
    assert cleaned[0]["brand"] == "Intel"


def test_clean_catalog_deduplicates_exact_name_and_price_keeping_first() -> None:
    """Exact (name.lower(), price) duplicates are removed, retaining the first occurrence."""
    raw = [
        {
            "id": "dup-1",
            "name": "Laptop Asus Vivobook 15",
            "price": 14_990_000,
            "image_url": "https://example.com/first.jpg",
            "category": "Laptop",
            "description": "RAM: 16GB ; Phiên bản: Đầu tiên",
        },
        {
            "id": "dup-2",
            "name": "  laptop asus vivobook 15  ",
            "price": 14_990_000,
            "image_url": "https://example.com/second.jpg",
            "category": "Laptop",
            "description": "RAM: 16GB ; Phiên bản: Trùng lặp",
        },
        {
            "id": "dup-3",
            "name": "Laptop Asus Vivobook 15",
            "price": 15_990_000,
            "image_url": "https://example.com/diff-price.jpg",
            "category": "Laptop",
            "description": "RAM: 16GB ; Phiên bản: Khác giá",
        },
    ]
    cleaned, removed_ids, _ = clean_catalog(raw)
    assert [item["id"] for item in cleaned] == ["dup-1", "dup-3"]
    assert removed_ids == ["dup-2"]
    assert cleaned[0]["image_url"] == "https://example.com/first.jpg"


def test_clean_description_normalizes_pipes_double_colons_and_drops_artifacts() -> None:
    """Pipe/double-colon specs unify to 'Key: Value ; Key2: Value2' and drop name_N keys."""
    raw_desc = "Loại máy:: 1 chiều | name_3: foo | Inverter:: Có"
    cleaned_desc, mouse_fixed = clean_description(raw_desc, "Máy lạnh")
    assert mouse_fixed == 0
    assert cleaned_desc == "Loại máy: 1 chiều ; Inverter: Có"
    assert "|" not in cleaned_desc
    assert "::" not in cleaned_desc
    assert "name_3" not in cleaned_desc


def test_clean_description_repairs_shifted_mouse_columns() -> None:
    """Shifted 'Chuột máy tính' columns map button count and LED indicator back properly."""
    raw_desc = (
        "Độ dài dây/Khoảng cách kết nối:: 6 | Số nút bấm:: RGB | "
        "RGB:: Hãng không công bố | Thương hiệu:: Logitech"
    )
    cleaned_desc, mouse_fixed = clean_description(raw_desc, "Chuột máy tính")
    assert mouse_fixed == 1
    assert "Số nút bấm: 6" in cleaned_desc
    assert "LED: RGB" in cleaned_desc
    assert "RGB: Hãng không công bố" not in cleaned_desc
    assert "Thương hiệu: Logitech" in cleaned_desc


def test_clean_description_drops_comment_without_losing_description_prose() -> None:
    """Scraper 'Comment:' sections are dropped while subsequent 'Mô tả:' prose is kept."""
    raw_desc = (
        "Hãng: Apple ; Comment: Đánh giá người dùng tốt ; "
        "Mô tả: Màn hình OLED sắc nét.Pin bền cả ngày"
    )
    cleaned_desc, _ = clean_description(raw_desc, "Điện thoại")
    assert "Comment:" not in cleaned_desc
    assert "Đánh giá người dùng tốt" not in cleaned_desc
    assert "Mô tả: Màn hình OLED sắc nét. Pin bền cả ngày" in cleaned_desc
    assert "Hãng: Apple" in cleaned_desc


@pytest.mark.parametrize(
    ("price", "category", "expected"),
    [
        (None, "Laptop", True),
        (0, "Laptop", True),
        (-500_000, "Điện thoại", True),
        (PC_SUSPECT_PLACEHOLDER_PRICE, PC_CATEGORY_CANONICAL, True),
        (PC_SUSPECT_PLACEHOLDER_PRICE, "Laptop", False),
        (19_990_000, "Laptop", False),
        (12_500_000, PC_CATEGORY_CANONICAL, False),
    ],
)
def test_price_suspect_flags_invalid_and_placeholder_prices(
    price: Any,
    category: str,
    expected: bool,
) -> None:
    """is_price_suspect flags None, <= 0, and PC placeholder price while sparing real prices."""
    assert is_price_suspect(price, category) is expected


def test_clean_catalog_is_idempotent(sample_products: list[dict[str, Any]]) -> None:
    """Running clean_catalog twice produces identical records with zero further fixes."""
    messy_batch = [
        {
            "id": "m-1",
            "name": "Chuột\xa0Logitech\u200b G102",
            "price": 450_000,
            "image_url": "https://example.com/g102.jpg",
            "category": "Chuột máy tính",
            "description": (
                "Độ dài dây/Khoảng cách kết nối:: 6 | Số nút bấm:: RGB | "
                "name_2: artifact | Comment: spam | Mô tả: Cảm biến chính xác.Xem thêm"
            ),
        },
        {
            "id": "m-2",
            "name": "PC Gaming Placeholder",
            "price": PC_SUSPECT_PLACEHOLDER_PRICE,
            "image_url": "https://example.com/pc.jpg",
            "category": "PC - Máy tính chơi game , Làm việc",
            "description": "Hãng:: Asus | Loại:: Gaming.Xem thông tin hãng",
        },
        {
            "id": "m-3",
            "name": "Máy lạnh Daikin Inverter 1.5HP",
            "price": None,
            "image_url": "https://example.com/ac.jpg",
            "category": "Máy lạnh",
            "description": "Loại máy:: 1 chiều | Inverter:: Có",
        },
        *sample_products,
    ]

    first_pass, first_removed, first_mouse = clean_catalog(messy_batch)
    second_pass, second_removed, second_mouse = clean_catalog(first_pass)

    assert first_mouse == 1
    assert second_pass == first_pass
    assert second_removed == []
    assert second_mouse == 0
    assert first_removed == []
