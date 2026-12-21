"""Structured hardware attribute extraction for faceted Elasticsearch search.

Extracts four clean, typed product attributes from Vietnamese e-commerce names
and semi-structured ``Key: Value ; ...`` descriptions:

- ``ram_gb`` (``int | None``): system/module RAM capacity in GB.
- ``storage_gb`` (``int | None``): internal SSD/ROM storage capacity in GB (1 TB = 1024 GB).
- ``screen_inch`` (``float | None``): display diagonal in inches (e.g. ``15.6``, ``6.7``).
- ``has_inverter`` (``bool | None``): Inverter energy-saving support for appliances.

Category guards prevent cross-domain false positives (e.g. GPU VRAM is not
system RAM, 2.5-inch SSD form factor is not a screen size, and non-appliances
leave ``has_inverter`` as ``None``).
"""

from __future__ import annotations

import re
from typing import Any

_SPEC_DELIM_RE = re.compile(r"\s*(?:;|\|)\s*")

_RAM_CATEGORIES = {
    "Điện thoại",
    "Máy tính bảng",
    "Laptop",
    "PC - Máy tính chơi game, Làm việc",
    "RAM",
}
_STORAGE_CATEGORIES = {
    "Điện thoại",
    "Máy tính bảng",
    "Laptop",
    "PC - Máy tính chơi game, Làm việc",
    "Ổ cứng SSD",
}
_SCREEN_CATEGORIES = {
    "Điện thoại",
    "Máy tính bảng",
    "Laptop",
}
_INVERTER_CATEGORIES = {
    "Máy lạnh",
    "Máy giặt",
}

_VALID_RAM_GB = {2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 256}
_VALID_STORAGE_GB = {16, 32, 64, 120, 128, 240, 250, 256, 480, 500, 512, 960, 1000, 1024, 2000, 2048, 4000, 4096, 8000, 8192}

# Slash pair common in phone/tablet/laptop names: "16GB/512GB", "8GB/256GB", "16GB/1TB"
_RAM_STORAGE_PAIR_RE = re.compile(
    r"(?<![A-Za-z0-9])(\d{1,3})\s*GB\s*/\s*(\d{1,4})\s*(GB|TB)(?![A-Za-z0-9])",
    re.IGNORECASE,
)

# Explicit RAM patterns (guards against VRAM / RTX / RX prefixes)
_RAM_KEY_RE = re.compile(r"^(?:ram|dung\s*lượng\s*ram)$", re.IGNORECASE)
_RAM_MODULE_CAP_KEY_RE = re.compile(r"^(?:dung\s*lượng|capacity)$", re.IGNORECASE)
_RAM_INLINE_RE = re.compile(
    r"\bram\s*(?:ddr[345]\s*(?:pc|laptop)?\s*)?(?:\d\s+)?(?:laptop\s+)?(\d{1,3})\s*G(?:B)?\b",
    re.IGNORECASE,
)
_RAM_DDR_INLINE_RE = re.compile(
    r"\b(?:ddr[345]|ram\s*[345])\b[^,;/]{0,20}?\b(\d{1,3})\s*G(?:B)?\b",
    re.IGNORECASE,
)
_LAPTOP_TUPLE_RE = re.compile(
    r"\(([^)]*)\)",
)
_GB_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])(\d{1,4})\s*(GB|TB)(?![A-Za-z0-9])", re.IGNORECASE)
_GPU_VRAM_RE = re.compile(
    r"\b(?:rtx|gtx|rx|gt|arc|radeon|geforce|mx\d+|quadro)\s*[a-z0-9\s-]{0,18}?\d{1,2}\s*GB\b",
    re.IGNORECASE,
)

# Storage patterns
_STORAGE_KEY_RE = re.compile(
    r"^(?:dung\s*lượng\s*lưu\s*trữ|ổ\s*cứng|bộ\s*nhớ\s*trong|ssd|hdd|rom|dung\s*lượng)$",
    re.IGNORECASE,
)
_STORAGE_INLINE_RE = re.compile(
    r"\b(?:ssd|nvme|hdd|ổ\s*cứng|rom)\b[^,;/]{0,28}?\b(\d{1,4})\s*(GB|TB)\b",
    re.IGNORECASE,
)
_SSD_NAME_CAP_RE = re.compile(r"(?<![A-Za-z0-9])(\d{1,4})\s*(G(?:B)?|TB)(?![A-Za-z0-9])", re.IGNORECASE)

# Screen patterns
_SCREEN_KEY_RE = re.compile(r"^(?:màn\s*hình|kích\s*thước\s*màn\s*hình)$", re.IGNORECASE)
_INCH_RE = re.compile(r"(?<!\d)(\d{1,2}(?:[.,]\d{1,2})?)\s*(?:inch(?:es)?|\")", re.IGNORECASE)

# Inverter patterns
_NON_INVERTER_RE = re.compile(r"\b(?:không|non|no)[\s-]*inverter\b", re.IGNORECASE)
_INVERTER_RE = re.compile(r"\binverter\b", re.IGNORECASE)


def _parse_specs(description: str) -> list[tuple[str, str]]:
    """Parse ``Key: Value`` pairs from a cleaned description string."""
    if not description:
        return []
    pairs: list[tuple[str, str]] = []
    for part in _SPEC_DELIM_RE.split(description):
        chunk = part.strip()
        if ":" not in chunk:
            continue
        key, val = chunk.split(":", 1)
        k = key.strip()
        v = val.strip()
        if k and v:
            pairs.append((k, v))
    return pairs


def _to_gb(num_str: str, unit: str) -> int | None:
    try:
        val = int(num_str)
    except ValueError:
        return None
    if unit.upper() == "TB":
        return val * 1024
    return val


def _extract_ram_gb(name: str, description: str, category: str, specs: list[tuple[str, str]]) -> int | None:
    if category not in _RAM_CATEGORIES:
        return None

    # 1. Explicit spec key ("RAM: 16 GB" or "Dung lượng: 16 GB" for RAM modules)
    for key, val in specs:
        is_ram_key = bool(_RAM_KEY_RE.match(key)) or (
            category == "RAM" and bool(_RAM_MODULE_CAP_KEY_RE.match(key))
        )
        if not is_ram_key:
            continue
        m = _GB_TOKEN_RE.search(val)
        if m:
            gb = _to_gb(m.group(1), m.group(2))
            if gb in _VALID_RAM_GB:
                return gb

    # 2. Slash pair in name ("16GB/512GB", "8GB/256GB")
    m_pair = _RAM_STORAGE_PAIR_RE.search(name)
    if m_pair:
        gb = _to_gb(m_pair.group(1), "GB")
        if gb in _VALID_RAM_GB:
            return gb

    # 3. RAM-specific inline pattern in name/description
    cleaned_name = _GPU_VRAM_RE.sub(" ", name)
    for regex in (_RAM_INLINE_RE, _RAM_DDR_INLINE_RE):
        m = regex.search(cleaned_name)
        if m:
            gb = int(m.group(1))
            if gb in _VALID_RAM_GB:
                return gb

    # 4. Parenthesized laptop spec tuple: "(i5 1334U, 16GB, 512GB, Full HD)"
    if category in {"Laptop", "PC - Máy tính chơi game, Làm việc"}:
        for paren in _LAPTOP_TUPLE_RE.findall(cleaned_name):
            tokens = _GB_TOKEN_RE.findall(paren)
            gb_vals = [v for n, u in tokens if (v := _to_gb(n, u)) is not None]
            ram_cands = [v for v in gb_vals if v in _VALID_RAM_GB and v <= 128]
            if ram_cands:
                # If two GB tokens appear (e.g. 16GB, 512GB), the smaller valid RAM value is RAM.
                return min(ram_cands)

    # 5. RAM category fallback: any GB token in name (e.g. "Ram 4 16G Bus 3200")
    if category == "RAM":
        m_g = re.search(r"(?<![A-Za-z0-9])(\d{1,3})\s*G(?:B)?(?![A-Za-z0-9])", name, re.IGNORECASE)
        if m_g:
            gb = int(m_g.group(1))
            if gb in _VALID_RAM_GB:
                return gb

    # 6. Fallback in description (after stripping GPU VRAM mentions)
    cleaned_desc = _GPU_VRAM_RE.sub(" ", description)
    m_desc = _RAM_INLINE_RE.search(cleaned_desc)
    if m_desc:
        gb = int(m_desc.group(1))
        if gb in _VALID_RAM_GB:
            return gb

    return None


def _extract_storage_gb(
    name: str,
    description: str,
    category: str,
    specs: list[tuple[str, str]],
) -> int | None:
    if category not in _STORAGE_CATEGORIES:
        return None

    # 1. Explicit spec key ("Dung lượng lưu trữ: 256 GB", "Ổ cứng: 512 GB SSD NVMe")
    for key, val in specs:
        if not _STORAGE_KEY_RE.match(key):
            continue
        m = _GB_TOKEN_RE.search(val)
        if m:
            gb = _to_gb(m.group(1), m.group(2))
            if gb in _VALID_STORAGE_GB:
                return gb

    # 2. Slash pair in name ("16GB/512GB", "8GB/128GB", "16GB/1TB")
    m_pair = _RAM_STORAGE_PAIR_RE.search(name)
    if m_pair:
        gb = _to_gb(m_pair.group(2), m_pair.group(3))
        if gb in _VALID_STORAGE_GB:
            return gb

    # 3. For SSD category, any storage capacity token in name ("256GB", "960GB", "1TB", "2TB")
    if category == "Ổ cứng SSD":
        for num_str, unit in _SSD_NAME_CAP_RE.findall(name):
            gb = _to_gb(num_str, unit)
            if gb in _VALID_STORAGE_GB and gb >= 120:
                return gb

    # 4. Inline storage keyword in name or description ("SSD 512GB", "NVMe 1TB")
    for text in (name, description):
        m = _STORAGE_INLINE_RE.search(text)
        if m:
            gb = _to_gb(m.group(1), m.group(2))
            if gb in _VALID_STORAGE_GB:
                return gb

    # 5. Parenthesized laptop tuple: "(i5 1334U, 16GB, 512GB, ...)"
    cleaned_name = _GPU_VRAM_RE.sub(" ", name)
    for paren in _LAPTOP_TUPLE_RE.findall(cleaned_name):
        tokens = _GB_TOKEN_RE.findall(paren)
        gb_vals = [v for n, u in tokens if (v := _to_gb(n, u)) is not None]
        storage_cands = [v for v in gb_vals if v in _VALID_STORAGE_GB and v >= 128]
        if storage_cands:
            return max(storage_cands)

    # 6. Phone/Tablet name with standalone storage ("iPad Pro 256GB", "iPhone 16 128GB")
    if category in {"Điện thoại", "Máy tính bảng"}:
        for num_str, unit in _GB_TOKEN_RE.findall(name):
            gb = _to_gb(num_str, unit)
            if gb in _VALID_STORAGE_GB and gb >= 64:
                return gb

    return None


def _extract_screen_inch(
    name: str,
    description: str,
    category: str,
    specs: list[tuple[str, str]],
) -> float | None:
    if category not in _SCREEN_CATEGORIES:
        return None

    def _parse_inch(text: str) -> float | None:
        for m in _INCH_RE.finditer(text):
            val_str = m.group(1).replace(",", ".")
            try:
                val = float(val_str)
            except ValueError:
                continue
            if 4.0 <= val <= 35.0:
                return round(val, 2)
        return None

    # 1. Explicit screen spec key
    for key, val in specs:
        if _SCREEN_KEY_RE.match(key):
            inch = _parse_inch(val)
            if inch is not None:
                return inch

    # 2. Product name ("MacBook Air 13 inch", "iPad Pro 11 inch")
    inch = _parse_inch(name)
    if inch is not None:
        return inch

    # 3. Fallback anywhere in description
    return _parse_inch(description)


def _extract_has_inverter(name: str, description: str, category: str) -> bool | None:
    if category not in _INVERTER_CATEGORIES:
        return None
    combined = f"{name} {description}"
    if _NON_INVERTER_RE.search(combined):
        return False
    return bool(_INVERTER_RE.search(combined))


def extract_specs(product: dict[str, Any]) -> dict[str, Any]:
    """Extract structured faceted attributes from a product dictionary.

    Returns a dictionary containing ``ram_gb``, ``storage_gb``, ``screen_inch``,
    and ``has_inverter``.
    """
    name = str(product.get("name") or "")
    description = str(product.get("description") or "")
    category = str(product.get("category") or "")
    specs = _parse_specs(description)

    return {
        "ram_gb": _extract_ram_gb(name, description, category, specs),
        "storage_gb": _extract_storage_gb(name, description, category, specs),
        "screen_inch": _extract_screen_inch(name, description, category, specs),
        "has_inverter": _extract_has_inverter(name, description, category),
    }
