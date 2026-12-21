"""Comprehensive unit tests for Vietnamese natural-language query parsing."""

from __future__ import annotations

import json

import pytest

from backend.app.query_parser import ParsedQuery, merge_price_bounds, parse_query


@pytest.mark.parametrize(
    ("raw_query", "expected_min", "expected_max", "expected_clean"),
    [
        ("laptop 5-10 triệu", 5_000_000, 10_000_000, "laptop"),
        ("laptop 5.5 - 10.5tr", 5_500_000, 10_500_000, "laptop"),
        ("từ 5 đến 10 củ", 5_000_000, 10_000_000, ""),
        ("tai nghe 500k - 1.5tr", 500_000, 1_500_000, "tai nghe"),
        ("laptop 10-5 triệu", 5_000_000, 10_000_000, "laptop"),
        ("chuột từ 1,5tr tới 500k", 500_000, 1_500_000, "chuột"),
        ("điện thoại 7 den 12 trieu", 7_000_000, 12_000_000, "điện thoại"),
    ],
)
def test_range_patterns(
    raw_query: str,
    expected_min: int,
    expected_max: int,
    expected_clean: str,
) -> None:
    parsed = parse_query(raw_query)
    assert parsed.price_min == expected_min
    assert parsed.price_max == expected_max
    assert parsed.clean_query == expected_clean
    assert parsed.detected_price_text is not None


@pytest.mark.parametrize(
    ("raw_query", "expected_max", "expected_clean"),
    [
        ("dưới 15 triệu", 15_000_000, ""),
        ("laptop <= 10tr", 10_000_000, "laptop"),
        ("tai nghe 500k trở xuống", 500_000, "tai nghe"),
        ("điện thoại không quá 8 củ", 8_000_000, "điện thoại"),
        ("sạc dự phòng duoi 700k", 700_000, "sạc dự phòng"),
        ("laptop dưới 15tr", 15_000_000, "laptop"),
    ],
)
def test_upper_bound_patterns(raw_query: str, expected_max: int, expected_clean: str) -> None:
    parsed = parse_query(raw_query)
    assert parsed.price_min == 0
    assert parsed.price_max == expected_max
    assert parsed.clean_query == expected_clean


@pytest.mark.parametrize(
    ("raw_query", "expected_min", "expected_clean"),
    [
        ("trên 10 triệu", 10_000_000, ""),
        ("pc >= 5tr", 5_000_000, "pc"),
        ("laptop từ 10 triệu trở lên", 10_000_000, "laptop"),
        ("từ 15 triệu", 15_000_000, ""),
        ("card đồ họa tren 12 cu", 12_000_000, "card đồ họa"),
    ],
)
def test_lower_bound_patterns_are_json_serializable(
    raw_query: str,
    expected_min: int,
    expected_clean: str,
) -> None:
    parsed = parse_query(raw_query)
    assert parsed.price_min == expected_min
    assert parsed.price_max is None
    assert parsed.clean_query == expected_clean

    serialized = json.dumps(parsed.to_dict(), ensure_ascii=False)
    round_trip = json.loads(serialized)
    assert round_trip["price_min"] == expected_min
    assert round_trip["price_max"] is None


@pytest.mark.parametrize(
    ("raw_query", "expected_min", "expected_max", "expected_clean"),
    [
        ("khoảng 10 triệu", 8_500_000, 11_500_000, ""),
        ("tai nghe tầm 500k", 300_000, 700_000, "tai nghe"),
        ("laptop 15 triệu", 12_750_000, 17_250_000, "laptop"),
        ("chuột 500.000đ", 300_000, 700_000, "chuột"),
        ("điện thoại giá khoảng 20tr", 17_000_000, 23_000_000, "điện thoại"),
    ],
)
def test_around_and_standalone_price_patterns(
    raw_query: str,
    expected_min: int,
    expected_max: int,
    expected_clean: str,
) -> None:
    parsed = parse_query(raw_query)
    assert parsed.price_min == expected_min
    assert parsed.price_max == expected_max
    assert parsed.clean_query == expected_clean


@pytest.mark.parametrize(
    ("raw_query", "expected_clean"),
    [
        ("laptop gaming giá dưới 20 triệu", "laptop gaming"),
        ("dưới 5 triệu", ""),
        ("  tai nghe bluetooth trong tầm giá 1 triệu  ", "tai nghe bluetooth"),
        ("", ""),
        ("   ", ""),
    ],
)
def test_clean_query_stripping(raw_query: str, expected_clean: str) -> None:
    parsed = parse_query(raw_query)
    assert parsed.clean_query == expected_clean


@pytest.mark.parametrize(
    "spec_query",
    [
        "iPhone 15",
        "laptop 16GB",
        "pin 5000mAh",
        "15.6 inch",
        "RTX 4060",
        "5G",
        "màn hình 4K",
        "củ sạc nhanh 65W",
    ],
)
def test_non_price_specs_do_not_trigger_price_bounds(spec_query: str) -> None:
    parsed = parse_query(spec_query)
    assert parsed.price_min is None
    assert parsed.price_max is None
    assert parsed.detected_price_text is None
    assert parsed.clean_query == spec_query


def test_merge_price_bounds_single_sided_overrides() -> None:
    parsed = ParsedQuery(
        original_query="laptop 5-10 triệu",
        clean_query="laptop",
        price_min=5_000_000,
        price_max=10_000_000,
        detected_price_text="5-10 triệu",
    )
    assert merge_price_bounds(parsed, 7_000_000, None) == (7_000_000, 10_000_000)
    assert merge_price_bounds(parsed, None, 12_000_000) == (5_000_000, 12_000_000)
    assert merge_price_bounds(parsed, None, None) == (5_000_000, 10_000_000)


def test_merge_price_bounds_conflict_drops_opposing_parsed_bound() -> None:
    parsed = ParsedQuery(
        original_query="laptop 5-10 triệu",
        clean_query="laptop",
        price_min=5_000_000,
        price_max=10_000_000,
        detected_price_text="5-10 triệu",
    )
    assert merge_price_bounds(parsed, 15_000_000, None) == (15_000_000, None)
    assert merge_price_bounds(parsed, None, 3_000_000) == (None, 3_000_000)


def test_merge_price_bounds_swaps_inverted_manual_pair() -> None:
    parsed = parse_query("laptop")
    assert merge_price_bounds(parsed, 20_000_000, 10_000_000) == (10_000_000, 20_000_000)
