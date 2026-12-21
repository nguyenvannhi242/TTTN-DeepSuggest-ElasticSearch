"""Natural-language Vietnamese query parser for price-range extraction.

Extracts structured VND price bounds from queries such as:
- ``"laptop 5-10 triệu"`` -> ``(5_000_000, 10_000_000)``
- ``"tai nghe 500k đến 2tr"`` -> ``(500_000, 2_000_000)``
- ``"điện thoại dưới 15 triệu"`` -> ``(0, 15_000_000)``
- ``"pc trên 10 củ"`` -> ``(10_000_000, None)``
- ``"laptop khoảng 10 triệu"`` -> ``(8_500_000, 11_500_000)``

For around/standalone budgets, an adaptive band of ``±15%`` around the center
value (with a minimum half-width of ``200_000`` VND) is applied and clamped at 0.
Upper-unbounded queries always use ``None`` (never ``float('inf')``) so results
serialize cleanly to JSON and map directly to Elasticsearch ``range`` filters.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

_MILLION_UNITS = {"triệu", "trieu", "tr", "củ", "cu"}
_THOUSAND_UNITS = {"nghìn", "nghin", "ngàn", "ngan", "k"}
_VND_UNITS = {"đ", "đồng", "dong", "vnd", "vnđ"}

_UNIT_MULTIPLIER: dict[str, int] = {
    **{unit: 1_000_000 for unit in _MILLION_UNITS},
    **{unit: 1_000 for unit in _THOUSAND_UNITS},
    **{unit: 1 for unit in _VND_UNITS},
}

# Longest-first alternation so e.g. "vnđ" wins over "đ" and "triệu" over "tr".
_NUM_PATTERN = r"\d+(?:[.,]\d+)*"
_UNIT_PATTERN = (
    r"(?:"
    r"triệu|trieu|tr|"
    r"củ(?!\s+sạc\b)|cu(?!\s+sac\b)|"
    r"nghìn|nghin|ngàn|ngan|k|"
    r"vnđ|vnd|đồng|dong|đ"
    r")"
)
_NO_WORD_AFTER = r"(?!\w)"
_NO_WORD_BEFORE = r"(?<!\w)"

# 1. Range patterns: "từ 5 đến 10 triệu", "5-10 triệu", "500k - 1.5tr"
_RANGE_RE = re.compile(
    rf"{_NO_WORD_BEFORE}"
    rf"(?:(?:từ|tu)\s+)?"
    rf"(?P<n1>{_NUM_PATTERN})\s*(?P<u1>{_UNIT_PATTERN})?"
    rf"\s*(?:[-–—~]|đến|den|tới|toi)\s*"
    rf"(?P<n2>{_NUM_PATTERN})\s*(?P<u2>{_UNIT_PATTERN})"
    rf"{_NO_WORD_AFTER}",
    re.IGNORECASE,
)

# 2. Upper bound patterns: "dưới 15 triệu", "<= 10tr", "15 triệu trở xuống"
_UPPER_PREFIX_RE = re.compile(
    rf"(?:{_NO_WORD_BEFORE}"
    rf"(?:dưới|duoi|ít\s+hơn|it\s+hon|nhỏ\s+hơn|nho\s+hon|"
    rf"thấp\s+hơn|thap\s+hon|tối\s+đa|toi\s+da|"
    rf"không\s+quá|khong\s+qua|ko\s+quá|k\s+quá)|<=|<)"
    rf"\s*(?P<n>{_NUM_PATTERN})\s*(?P<u>{_UNIT_PATTERN})"
    rf"{_NO_WORD_AFTER}",
    re.IGNORECASE,
)

_UPPER_SUFFIX_RE = re.compile(
    rf"{_NO_WORD_BEFORE}"
    rf"(?P<n>{_NUM_PATTERN})\s*(?P<u>{_UNIT_PATTERN})"
    rf"\s*(?:trở\s+xuống|tro\s+xuong|đổ\s+xuống|do\s+xuong|đổ\s+lại|do\s+lai|quay\s+đầu|quay\s+dau)"
    rf"{_NO_WORD_AFTER}",
    re.IGNORECASE,
)

# 3. Lower bound patterns: "trên 10 triệu", ">= 10tr", "từ 10 triệu trở lên", "từ 15 triệu"
_LOWER_SUFFIX_RE = re.compile(
    rf"{_NO_WORD_BEFORE}"
    rf"(?:(?:từ|tu)\s+)?"
    rf"(?P<n>{_NUM_PATTERN})\s*(?P<u>{_UNIT_PATTERN})"
    rf"\s*(?:trở\s+lên|tro\s+len|đổ\s+lên|do\s+len)"
    rf"{_NO_WORD_AFTER}",
    re.IGNORECASE,
)

_LOWER_PREFIX_RE = re.compile(
    rf"(?:{_NO_WORD_BEFORE}"
    rf"(?:trên|tren|hơn|hon|lớn\s+hơn|lon\s+hon|"
    rf"cao\s+hơn|cao\s+hon|tối\s+thiểu|toi\s+thieu|"
    rf"ít\s+nhất|it\s+nhat|từ|tu)|>=|>)"
    rf"\s*(?P<n>{_NUM_PATTERN})\s*(?P<u>{_UNIT_PATTERN})"
    rf"{_NO_WORD_AFTER}",
    re.IGNORECASE,
)

# 4. Around / exact budget patterns: "khoảng 10 triệu", "tầm 15tr", "laptop 15 triệu"
_AROUND_CUE_RE = re.compile(
    rf"{_NO_WORD_BEFORE}"
    rf"(?:khoảng|khoang|tầm|tam|chừng|chung|cỡ|co|gần|gan|xấp\s+xỉ|xap\s+xi|quanh|giá|gia)"
    rf"\s*(?P<n>{_NUM_PATTERN})\s*(?P<u>{_UNIT_PATTERN})"
    rf"{_NO_WORD_AFTER}",
    re.IGNORECASE,
)

_STANDALONE_PRICE_RE = re.compile(
    rf"{_NO_WORD_BEFORE}"
    rf"(?P<n>{_NUM_PATTERN})\s*(?P<u>{_UNIT_PATTERN})"
    rf"{_NO_WORD_AFTER}",
    re.IGNORECASE,
)

# Orphan price cue phrases immediately preceding a matched price expression.
_ORPHAN_CUE_PREFIX_RE = re.compile(
    r"(?<!\w)(?:"
    r"trong\s+(?:tầm|khoảng|tam|khoang)\s+giá|"
    r"trong\s+(?:tầm|khoảng|tam|khoang)|"
    r"(?:tầm|mức|khoảng|tam|muc|khoang)\s+(?:giá|gia)|"
    r"(?:giá|gia)\s+(?:khoảng|tầm|bán|khoang|tam|ban)|"
    r"tầm|tam|khoảng|khoang|giá|gia"
    r")\s*$",
    re.IGNORECASE,
)

_THOUSAND_SEP_RE = re.compile(r"^\d{1,3}(?:[.,]\d{3})+$")
_WHITESPACE_RE = re.compile(r"\s+")
_EDGE_PUNCT_RE = re.compile(r"^[\s,.;:\-–—]+|[\s,.;:\-–—]+$")


@dataclass(frozen=True)
class ParsedQuery:
    """Structured representation of a parsed user search query."""

    original_query: str
    clean_query: str
    price_min: int | None
    price_max: int | None
    detected_price_text: str | None

    def to_dict(self) -> dict[str, int | str | None]:
        """Serialize this parsed query into a plain dictionary."""
        return asdict(self)


def _normalize_unit(unit: str) -> str:
    return unit.strip().lower()


def _parse_amount(num_str: str, unit: str) -> int | None:
    """Convert a numeric string and Vietnamese currency unit into integer VND."""
    unit_norm = _normalize_unit(unit)
    multiplier = _UNIT_MULTIPLIER.get(unit_norm)
    if multiplier is None:
        return None

    raw = num_str.strip()
    try:
        if unit_norm in _VND_UNITS:
            if _THOUSAND_SEP_RE.match(raw):
                value = int(raw.replace(".", "").replace(",", ""))
            else:
                value = round(float(raw.replace(",", ".")))
            return value if value >= 0 else None

        if unit_norm in _THOUSAND_UNITS and _THOUSAND_SEP_RE.match(raw):
            value = int(raw.replace(".", "").replace(",", ""))
            return value * multiplier

        # Handle decimal formats like "5.5" or "10,5".
        if raw.count(",") == 1 and "." not in raw:
            normalized = raw.replace(",", ".")
        elif raw.count(".") == 1 and "," not in raw:
            normalized = raw
        elif "," in raw and "." in raw:
            # Assume standard separator order: last separator is decimal if <=2 digits follow.
            last_sep = max(raw.rfind("."), raw.rfind(","))
            if len(raw) - last_sep - 1 <= 2:
                int_part = raw[:last_sep].replace(".", "").replace(",", "")
                frac_part = raw[last_sep + 1 :]
                normalized = f"{int_part}.{frac_part}"
            else:
                normalized = raw.replace(".", "").replace(",", "")
        else:
            normalized = raw.replace(".", "").replace(",", "")

        return round(float(normalized) * multiplier)
    except ValueError:
        return None


def _strip_span_and_normalize(text: str, start: int, end: int) -> tuple[str, str]:
    """Remove matched price span plus any orphan price cue right before it."""
    before = text[:start]
    cue_match = _ORPHAN_CUE_PREFIX_RE.search(before)
    actual_start = cue_match.start() if cue_match else start

    detected_text = text[actual_start:end].strip()
    remaining = f"{text[:actual_start]} {text[end:]}"
    remaining = _WHITESPACE_RE.sub(" ", remaining).strip()
    # Collapse leftover punctuation pairs around the removed expression.
    remaining = re.sub(r"\s+([,.;:!?])", r"\1", remaining)
    remaining = _EDGE_PUNCT_RE.sub("", remaining)
    remaining = _WHITESPACE_RE.sub(" ", remaining).strip()
    return remaining, detected_text


def _around_band(center: int) -> tuple[int, int]:
    """Compute an adaptive inclusive price band around ``center`` VND.

    Uses ``±15%`` of ``center``, clamped to a minimum half-width of ``200_000`` VND.
    """
    delta = max(200_000, round(center * 0.15))
    return (max(0, center - delta), center + delta)


def _is_resolution_token(num_str: str, unit: str) -> bool:
    """Avoid misclassifying display/video tokens like ``2K``, ``4K``, ``8K`` as prices."""
    if _normalize_unit(unit) != "k":
        return False
    amount = _parse_amount(num_str, unit)
    return amount is not None and amount < 10_000


def parse_query(query_text: str) -> ParsedQuery:
    """Parse a Vietnamese product search query and extract optional price bounds.

    Non-price numeric specs (e.g. ``"iPhone 15"``, ``"16GB"``, ``"5000mAh"``,
    ``"15.6 inch"``, ``"RTX 4060"``, ``"5G"``) are preserved untouched with
    ``price_min=None`` and ``price_max=None``.
    """
    original = query_text or ""
    text = _WHITESPACE_RE.sub(" ", original).strip()
    if not text:
        return ParsedQuery(
            original_query=original,
            clean_query="",
            price_min=None,
            price_max=None,
            detected_price_text=None,
        )

    # 1. Range patterns (most specific)
    match = _RANGE_RE.search(text)
    if match:
        u2 = match.group("u2")
        u1 = match.group("u1") or u2
        low = _parse_amount(match.group("n1"), u1)
        high = _parse_amount(match.group("n2"), u2)
        if low is not None and high is not None:
            if low > high:
                low, high = high, low
            clean, detected = _strip_span_and_normalize(text, match.start(), match.end())
            return ParsedQuery(
                original_query=original,
                clean_query=clean,
                price_min=low,
                price_max=high,
                detected_price_text=detected,
            )

    # 2. Upper bound patterns
    for pattern in (_UPPER_PREFIX_RE, _UPPER_SUFFIX_RE):
        match = pattern.search(text)
        if match:
            max_val = _parse_amount(match.group("n"), match.group("u"))
            if max_val is not None:
                clean, detected = _strip_span_and_normalize(text, match.start(), match.end())
                return ParsedQuery(
                    original_query=original,
                    clean_query=clean,
                    price_min=0,
                    price_max=max_val,
                    detected_price_text=detected,
                )

    # 3. Lower bound patterns (upper bound is None for JSON & ES range compatibility)
    for pattern in (_LOWER_SUFFIX_RE, _LOWER_PREFIX_RE):
        match = pattern.search(text)
        if match:
            min_val = _parse_amount(match.group("n"), match.group("u"))
            if min_val is not None:
                clean, detected = _strip_span_and_normalize(text, match.start(), match.end())
                return ParsedQuery(
                    original_query=original,
                    clean_query=clean,
                    price_min=min_val,
                    price_max=None,
                    detected_price_text=detected,
                )

    # 4a. Around / budget patterns with explicit cue word
    match = _AROUND_CUE_RE.search(text)
    if match:
        center = _parse_amount(match.group("n"), match.group("u"))
        if center is not None:
            low, high = _around_band(center)
            clean, detected = _strip_span_and_normalize(text, match.start(), match.end())
            return ParsedQuery(
                original_query=original,
                clean_query=clean,
                price_min=low,
                price_max=high,
                detected_price_text=detected,
            )

    # 4b. Standalone price value with currency unit (skipping tokens like "4K")
    for match in _STANDALONE_PRICE_RE.finditer(text):
        num_str = match.group("n")
        unit = match.group("u")
        if _is_resolution_token(num_str, unit):
            continue
        center = _parse_amount(num_str, unit)
        if center is not None:
            low, high = _around_band(center)
            clean, detected = _strip_span_and_normalize(text, match.start(), match.end())
            return ParsedQuery(
                original_query=original,
                clean_query=clean,
                price_min=low,
                price_max=high,
                detected_price_text=detected,
            )

    return ParsedQuery(
        original_query=original,
        clean_query=text,
        price_min=None,
        price_max=None,
        detected_price_text=None,
    )


def merge_price_bounds(
    parsed: ParsedQuery,
    manual_min: int | None,
    manual_max: int | None,
) -> tuple[int | None, int | None]:
    """Combine NLP-parsed price bounds with optional manual filter bounds.

    Manual bounds take precedence independently on each side (single-sided
    overrides are supported). If a single manual bound conflicts with the
    remaining parsed bound, the parsed bound on the opposite side is dropped.
    If both manual bounds are provided with ``manual_min > manual_max``, they
    are swapped gracefully.
    """
    if manual_min is not None and manual_max is not None:
        return (manual_min, manual_max) if manual_min <= manual_max else (manual_max, manual_min)

    final_min = manual_min if manual_min is not None else parsed.price_min
    final_max = manual_max if manual_max is not None else parsed.price_max

    if final_min is not None and final_max is not None and final_min > final_max:
        if manual_min is not None:
            return (manual_min, None)
        if manual_max is not None:
            return (None, manual_max)
        return (final_max, final_min)

    return (final_min, final_max)
