"""Unit tests for Vietnamese product text cleaning and embedding preparation."""

from __future__ import annotations

from typing import Any

import pytest

from backend.app.text_utils import (
    build_embedding_text,
    clean_product_text,
    extract_key_specs,
    prepare_text_for_model,
    segment_vietnamese,
)


def test_clean_product_text_removes_noise_and_fixes_spacing() -> None:
    noisy = "Hiệu năng vượt trội\xa0bỏ qua.Thiết kế\u200bmỏng nhẹ. Xem thông tin hãng ; ; Xem thêm"
    cleaned = clean_product_text(noisy)
    assert "\xa0" not in cleaned
    assert "\u200b" not in cleaned
    assert "Xem thông tin hãng" not in cleaned
    assert "Xem thêm" not in cleaned
    assert "bỏ qua. Thiết kế" in cleaned
    assert "; ;" not in cleaned


def test_clean_product_text_empty_string() -> None:
    assert clean_product_text("") == ""


def test_extract_key_specs_prioritizes_signal_and_drops_verbose_keys() -> None:
    desc = (
        "Comment: Giao hàng rất nhanh và đóng gói cẩn thận ; "
        "Quay video: 4K@60fps, FullHD@120fps, HD@30fps ; "
        "RAM: 16 GB DDR5 ; "
        "CPU: Intel Core i7-13620H ; "
        "Bảo hành: 24 tháng ; "
        "Màn hình: 15.6 inch OLED 120Hz"
    )
    specs = extract_key_specs(desc, max_specs=3)
    assert "Comment" not in specs
    assert "Quay video" not in specs
    assert "Bảo hành" not in specs
    assert "CPU: Intel Core i7-13620H" in specs
    assert "RAM: 16 GB DDR5" in specs
    assert "Màn hình: 15.6 inch OLED 120Hz" in specs
    # CPU has higher priority than RAM and Màn hình in _PRIORITY_SPEC_KEYS.
    assert specs.index("CPU:") < specs.index("RAM:") < specs.index("Màn hình:")


def test_extract_key_specs_handles_narrative_only_and_zero_limit() -> None:
    assert extract_key_specs("", max_specs=5) == ""
    assert extract_key_specs("RAM: 8GB", max_specs=0) == ""
    narrative_only = "Sản phẩm phù hợp cho học tập và văn phòng hằng ngày."
    assert extract_key_specs(narrative_only, max_specs=5) == narrative_only


def test_build_embedding_text_respects_max_chars_across_sample_products(
    sample_products: list[dict[str, Any]],
) -> None:
    for product in sample_products:
        text = build_embedding_text(product, max_chars=900, include_category=True)
        assert isinstance(text, str)
        assert len(text) <= 900
        assert len(text) > 0
        assert "Danh mục:" in text

        compact = build_embedding_text(product, max_chars=250, include_category=False)
        assert len(compact) <= 250
        assert "Danh mục:" not in compact


@pytest.mark.parametrize(
    ("model_name", "is_query", "expected_prefix"),
    [
        ("intfloat/multilingual-e5-base", True, "query: "),
        ("intfloat/multilingual-e5-base", False, "passage: "),
        ("sentence-transformers/all-MiniLM-L6-v2", True, ""),
        ("sentence-transformers/all-MiniLM-L6-v2", False, ""),
    ],
)
def test_prepare_text_for_model_routing_prefixes(
    model_name: str,
    is_query: bool,
    expected_prefix: str,
) -> None:
    result = prepare_text_for_model(
        "Laptop gaming\xa0màn hình đẹp",
        model_name=model_name,
        use_segmentation=False,
        is_query=is_query,
    )
    assert result.startswith(expected_prefix)
    assert "\xa0" not in result
    assert "Laptop gaming màn hình đẹp" in result


def test_prepare_text_for_model_vietnamese_bi_encoder_calls_segmentation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_segment(text: str, enabled: bool = True) -> str:
        captured["text"] = text
        captured["enabled"] = enabled
        return f"SEG[{text}]"

    monkeypatch.setattr("backend.app.text_utils.segment_vietnamese", fake_segment)
    out = prepare_text_for_model(
        "Điện thoại pin trâu",
        model_name="bkai-foundation-models/vietnamese-bi-encoder",
        use_segmentation=True,
        is_query=True,
    )
    assert out == "SEG[Điện thoại pin trâu]"
    assert captured == {"text": "Điện thoại pin trâu", "enabled": True}


def test_prepare_text_for_model_empty_and_segment_disabled() -> None:
    assert prepare_text_for_model("", model_name="intfloat/multilingual-e5-base") == ""
    assert segment_vietnamese("Laptop văn phòng", enabled=False) == "Laptop văn phòng"


def test_extract_key_specs_handles_pipe_double_colon_and_scraper_artifacts() -> None:
    desc = (
        "Loại máy:: 1 chiều (chỉ làm lạnh) | Inverter:: Có Inverter | "
        "Công suất làm lạnh:: Công suất 2.5 HP | "
        "name_3: Dàn tản nhiệt mạ vàng | value_5: 2025 | "
        "RGB:: Hãng không công bố | "
        "Phạm vi làm lạnh hiệu quả:: Từ 30 - 40m²"
    )
    specs = extract_key_specs(desc, max_specs=10)
    assert "Loại máy: 1 chiều (chỉ làm lạnh)" in specs
    assert "Inverter: Có Inverter" in specs
    assert "Công suất làm lạnh: Công suất 2.5 HP" in specs
    assert "Phạm vi làm lạnh hiệu quả: Từ 30 - 40m²" in specs
    assert "name_3" not in specs
    assert "value_5" not in specs
    assert "Hãng không công bố" not in specs
    assert "::" not in specs
