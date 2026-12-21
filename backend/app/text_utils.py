"""Vietnamese product text cleaning, spec extraction, and embedding preparation."""

from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

_pyvi_warning_logged = False

_WHITESPACE_RE = re.compile(r"\s+")
_SEMICOLON_NOISE_RE = re.compile(r"(?:\s*;\s*){2,}")
_MISSING_SENTENCE_SPACE_RE = re.compile(
    r"([.!?])([A-ZÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚĂĐĨŨƠƯ"
    r"ẠẢẤẦẨẪẬẮẰẲẴẶẸẺẼẾỀỂỄỆỈỊỌỎỐỒỔỖỘỚỜỞỠỢỤỦỨỪỬỮỰỲỴÝỶỸ]"
    r"[a-zàáâãèéêìíòóôõùúăđĩũơư"
    r"ạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵýỷỹ])"
)
_NOISE_PHRASES_RE = re.compile(
    r"(?:\.\s*)?(?:Xem thông tin hãng|Xem thêm|Thu gọn)\.?",
    re.IGNORECASE,
)

# Low-signal or overly verbose keys commonly seen in scraped product specs.
_IGNORED_SPEC_KEYS = {
    "comment",
    "bình luận",
    "đánh giá",
    "quay video",
    "quay phim",
    "bảo hành",
    "cổng sạc",
    "sim",
    "loại pin",
    "kích thước",
    "kích thước và khối lượng",
    "chất liệu",
    "thông số",
    "phím điều khiển",
    "bộ sản phẩm",
}
_SCRAPER_ARTIFACT_KEY_RE = re.compile(r"^(?:name|value|col|field|unnamed)[_\s]*\d+$", re.IGNORECASE)
_DOUBLE_COLON_RE = re.compile(r"\s*:{2,}\s*")
_SPEC_DELIM_RE = re.compile(r"\s*(?:;|\|)\s*")

# Higher priority keys are kept first when building compact embedding text.
_PRIORITY_SPEC_KEYS = (
    "hãng",
    "hãng sản xuất",
    "loại máy giặt",
    "loại máy",
    "inverter",
    "khối lượng giặt",
    "công suất làm lạnh",
    "phạm vi làm lạnh hiệu quả",
    "loại chuột",
    "cảm biến",
    "độ phân giải tối đa",
    "cpu",
    "chip",
    "vi xử lí",
    "vi xử lý",
    "card đồ họa",
    "vga",
    "ram",
    "memory",
    "bộ nhớ",
    "ssd",
    "màn hình",
    "kích thước màn hình",
    "độ phân giải",
    "thông số màn hình",
    "tốc độ cpu",
    "số nhân",
    "dung lượng pin",
    "thông tin pin",
    "sạc nhanh",
    "hiệu suất sạc",
    "nguồn ra",
    "camera",
    "hệ điều hành",
    "kết nối",
    "cách kết nối",
    "công nghệ âm thanh",
    "công nghệ - tiện ích",
    "tính năng",
    "tính năng đặc biệt",
    "tiện ích",
    "mainboard",
    "psu",
    "tản nhiệt",
    "chống nước",
)


def _truncate_at_word(text: str, max_chars: int) -> str:
    """Truncate ``text`` cleanly on a word boundary."""
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars].rsplit(" ", 1)[0]
    return cut.strip(" ,;:-") if cut else text[:max_chars].strip()


def clean_product_text(text: str) -> str:
    """Normalize noisy scraped Vietnamese product text.

    Removes scrape boilerplate (e.g. ``"Xem thông tin hãng"``), normalizes
    newlines and repeated whitespace/semicolons, and restores missing spaces
    after sentence boundaries (e.g. ``"bỏ qua.Thiết kế"`` -> ``"bỏ qua. Thiết kế"``).
    """
    if not text:
        return ""

    cleaned = text.replace("\xa0", " ").replace("\u200b", "")
    cleaned = _NOISE_PHRASES_RE.sub(" ", cleaned)
    cleaned = _MISSING_SENTENCE_SPACE_RE.sub(r"\1 \2", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned)
    cleaned = _SEMICOLON_NOISE_RE.sub(" ; ", cleaned)
    cleaned = re.sub(r"\s*;\s*", "; ", cleaned)
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"\.{2,}", ".", cleaned)
    cleaned = cleaned.strip(" ;\n\t")
    return cleaned


def _parse_spec_entries(description: str) -> tuple[list[tuple[str, str]], str]:
    """Split ``Key: Value ; Key2: Value2`` or ``Key:: Value | Key2:: Value2`` into specs and prose."""
    if not description:
        return [], ""

    raw_parts = _SPEC_DELIM_RE.split(description)
    specs: list[tuple[str, str]] = []
    narrative_parts: list[str] = []

    for part in raw_parts:
        chunk = part.strip()
        if not chunk:
            continue
        if ":" not in chunk:
            cleaned_chunk = clean_product_text(chunk)
            if cleaned_chunk:
                narrative_parts.append(cleaned_chunk)
            continue

        normalized_chunk = _DOUBLE_COLON_RE.sub(": ", chunk, count=1)
        key, value = normalized_chunk.split(":", 1)
        key_clean = clean_product_text(key).strip(" :")
        key_lower = key_clean.lower()

        if key_lower in ("mô tả", "mo ta", "mô tả sản phẩm", "giới thiệu"):
            cleaned_val = clean_product_text(value)
            if cleaned_val:
                narrative_parts.append(cleaned_val)
            continue

        if key_lower in _IGNORED_SPEC_KEYS or _SCRAPER_ARTIFACT_KEY_RE.match(key_lower):
            continue

        # Convert multiline bullet lists inside spec values into comma-separated items.
        lines = [line.strip() for line in re.split(r"[\r\n]+", value) if line.strip()]
        if len(lines) > 1:
            value_clean = ", ".join(clean_product_text(line) for line in lines if line.strip())
        else:
            value_clean = clean_product_text(value)

        if key_clean and value_clean and value_clean.lower() != "hãng không công bố":
            specs.append((key_clean, value_clean))

    return specs, " ".join(narrative_parts).strip()


def _spec_priority(key: str) -> int:
    key_lower = key.lower()
    for idx, candidate in enumerate(_PRIORITY_SPEC_KEYS):
        if key_lower == candidate:
            return idx
    for idx, candidate in enumerate(_PRIORITY_SPEC_KEYS):
        if candidate in key_lower:
            return idx + len(_PRIORITY_SPEC_KEYS)
    return len(_PRIORITY_SPEC_KEYS) * 2


def extract_key_specs(description: str, max_specs: int = 10) -> str:
    """Extract concise, high-signal product specifications from description text.

    Handles ``Key: Value ; Key2: Value2`` scraped descriptions, filters verbose
    boilerplate (e.g. long video resolution lists and user comments), and caps
    both the number of specs and individual spec value lengths.
    """
    if not description or max_specs <= 0:
        return ""

    specs, narrative = _parse_spec_entries(description)
    if not specs:
        return _truncate_at_word(narrative or clean_product_text(description), 350)

    # Sort stably by priority so high-signal specs come first while preserving order on ties.
    indexed_specs = list(enumerate(specs))
    indexed_specs.sort(key=lambda item: (_spec_priority(item[1][0]), item[0]))

    selected: list[str] = []
    seen_keys: set[str] = set()
    for _, (key, value) in indexed_specs:
        key_lower = key.lower()
        if key_lower in seen_keys:
            continue
        seen_keys.add(key_lower)
        compact_value = _truncate_at_word(value, 100)
        if compact_value:
            selected.append(f"{key}: {compact_value}")
        if len(selected) >= max_specs:
            break

    return "; ".join(selected)


def build_embedding_text(
    product: dict[str, Any],
    max_chars: int = 900,
    include_category: bool = True,
) -> str:
    """Build concise, high-signal text optimized for ~256-token Vietnamese encoders.

    Combines product name, optional category, key technical specs, and a trimmed
    semantic description snippet without losing relevance to spec clutter.
    """
    name = clean_product_text(str(product.get("name") or ""))
    category = clean_product_text(str(product.get("category") or ""))
    raw_description = str(product.get("description") or "")

    specs_text = extract_key_specs(raw_description, max_specs=10)
    _, narrative = _parse_spec_entries(raw_description)

    segments: list[str] = []
    if name:
        segments.append(name)
    if include_category and category:
        segments.append(f"Danh mục: {category}")
    if specs_text:
        segments.append(specs_text)

    base_text = ". ".join(segments)
    if len(base_text) >= max_chars:
        return _truncate_at_word(base_text, max_chars)

    if narrative:
        remaining = max_chars - len(base_text) - (2 if base_text else 0)
        if remaining > 40:
            snippet = _truncate_at_word(narrative, remaining)
            if snippet:
                base_text = f"{base_text}. {snippet}" if base_text else snippet

    return _truncate_at_word(base_text, max_chars)


def segment_vietnamese(text: str, enabled: bool = True) -> str:
    """Tokenize Vietnamese compound words with ``pyvi`` when available.

    Falls back safely to the original text if ``pyvi`` is not installed or
    raises an error, logging the fallback warning only once.
    """
    global _pyvi_warning_logged

    if not enabled or not text or not text.strip():
        return text

    try:
        from pyvi import ViTokenizer  # type: ignore[import-untyped]
    except ImportError:
        if not _pyvi_warning_logged:
            logger.warning(
                "pyvi is not installed; falling back to unsegmented Vietnamese text."
            )
            _pyvi_warning_logged = True
        return text

    try:
        return ViTokenizer.tokenize(text)
    except Exception as exc:  # pragma: no cover - defensive runtime guard
        if not _pyvi_warning_logged:
            logger.warning("pyvi tokenization failed (%s); falling back to raw text.", exc)
            _pyvi_warning_logged = True
        return text


def prepare_text_for_model(
    text: str,
    model_name: str,
    use_segmentation: bool = True,
    is_query: bool = False,
) -> str:
    """Format cleaned text according to the target embedding model's conventions.

    - ``vietnamese-bi-encoder`` / ``phobert``: applies Vietnamese word segmentation.
    - ``e5`` family (e.g. ``multilingual-e5``): prepends ``"query: "`` or ``"passage: "``.
    - Other models: returns cleaned text unchanged.
    """
    cleaned = clean_product_text(text)
    if not cleaned:
        return ""

    model_lower = (model_name or "").lower()
    if "vietnamese-bi-encoder" in model_lower or "phobert" in model_lower:
        return segment_vietnamese(cleaned, enabled=use_segmentation)

    if "e5" in model_lower:
        prefix = "query: " if is_query else "passage: "
        return f"{prefix}{cleaned}"

    return cleaned
