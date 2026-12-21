"""Canonical Vietnamese electronics brand extraction from product metadata."""

from __future__ import annotations

import re
from typing import Any

UNKNOWN_BRAND = "Khác"

_SPEC_DELIM_RE = re.compile(r"\s*(?:;|\|)\s*")
_EXPLICIT_BRAND_RE = re.compile(
    r"^\s*(?:hãng\s*sản\s*xuất|hãng|thương\s*hiệu)\s*:{1,2}\s*(.+?)\s*$",
    re.IGNORECASE,
)
_NOISE_PHRASES_RE = re.compile(
    r"(?:\.\s*)?(?:Xem thông tin hãng|Xem thêm|Thu gọn)\.?",
    re.IGNORECASE,
)
_EXPLICIT_VALUE_PREFIX_RE = re.compile(
    r"^(?:vga|máy\s*giặt|máy\s*lạnh|điều\s*hòa|điện\s*thoại|laptop|"
    r"máy\s*tính\s*bảng|tai\s*nghe|chuột|sạc\s*dự\s*phòng)\s+",
    re.IGNORECASE,
)
_PLACEHOLDER_BRANDS = {
    "",
    "hãng không công bố",
    "đang cập nhật",
    "không rõ",
    "chưa xác định",
    "n/a",
    "none",
    "khác",
    "no vendor",
    "ssd.dauco",
    "ramlt",
    "rampc.cao",
}

# Canonical brand display name -> regex aliases (word-boundary matched).
_BRAND_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    # Smartphones / tablets / ecosystem
    ("Apple", (r"apple", r"iphone", r"macbook", r"ipad", r"airpods", r"earpods")),
    ("Samsung", (r"samsung", r"galaxy")),
    ("OPPO", (r"oppo",)),
    ("Xiaomi", (r"xiaomi", r"redmi", r"poco")),
    ("Vivo", (r"vivo",)),
    ("Realme", (r"realme",)),
    ("Honor", (r"honor",)),
    ("Nokia", (r"nokia",)),
    ("Tecno", (r"tecno",)),
    ("Infinix", (r"infinix",)),
    ("Motorola", (r"motorola",)),
    ("Nothing", (r"nothing",)),
    ("Masstel", (r"masstel",)),
    ("Mobell", (r"mobell",)),
    ("Benco", (r"benco",)),
    ("Itel", (r"itel",)),
    ("TCL", (r"tcl",)),
    ("Viettel", (r"viettel",)),
    ("Huawei", (r"huawei",)),
    # Laptops / PC / Monitors
    ("Asus", (r"asus", r"rog", r"tuf", r"zenbook", r"vivobook")),
    ("Dell", (r"dell", r"inspiron", r"latitude", r"vostro", r"xps")),
    ("HP", (r"hp", r"victus", r"omen", r"pavilion", r"envy", r"probook")),
    ("Lenovo", (r"lenovo", r"thinkpad", r"ideapad", r"loq", r"legion", r"yoga")),
    ("Acer", (r"acer", r"nitro", r"predator", r"aspire", r"swift")),
    ("MSI", (r"msi",)),
    ("Gigabyte", (r"gigabyte", r"aorus")),
    ("Machenike", (r"machenike",)),
    ("LG", (r"lg",)),
    # Audio / Peripherals / Powerbanks
    ("Sony", (r"sony",)),
    ("JBL", (r"jbl",)),
    ("Marshall", (r"marshall",)),
    ("Bose", (r"bose",)),
    ("Sennheiser", (r"sennheiser",)),
    ("Audio-Technica", (r"audio[\s-]*technica",)),
    ("SoundPEATS", (r"soundpeats",)),
    ("Edifier", (r"edifier",)),
    ("Shokz", (r"shokz",)),
    ("Havit", (r"havit",)),
    ("Alpha Works", (r"alpha[\s-]*works",)),
    ("Bowers & Wilkins", (r"bowers\s*(?:&|and)\s*wilkins",)),
    ("Denon", (r"denon",)),
    ("Beats", (r"beats",)),
    ("Sounarc", (r"sounarc",)),
    ("Monster", (r"monster",)),
    ("Rezo", (r"rezo",)),
    ("Baseus", (r"baseus",)),
    ("Anker", (r"anker", r"soundcore")),
    ("Ugreen", (r"ugreen",)),
    ("Logitech", (r"logitech",)),
    ("Razer", (r"razer",)),
    ("Corsair", (r"corsair",)),
    ("HyperX", (r"hyperx",)),
    ("SteelSeries", (r"steelseries",)),
    ("DareU", (r"dareu",)),
    ("Rapoo", (r"rapoo",)),
    ("Zadez", (r"zadez",)),
    ("E-Dra", (r"e[\s-]*dra",)),
    ("Pulsar", (r"pulsar",)),
    ("Lamzu", (r"lamzu",)),
    ("Keychron", (r"keychron",)),
    ("Akko", (r"akko",)),
    ("Xmobile", (r"xmobile",)),
    ("AVA+", (r"ava\+", r"ava")),
    ("Aukey", (r"aukey",)),
    ("Mazer", (r"mazer",)),
    ("Energizer", (r"energizer",)),
    ("Belkin", (r"belkin",)),
    ("Innostyle", (r"innostyle",)),
    ("Mophie", (r"mophie",)),
    ("Hydrus", (r"hydrus",)),
    ("Mozard", (r"mozard",)),
    ("Soul", (r"soul",)),
    # Home appliances
    ("Daikin", (r"daikin",)),
    ("Panasonic", (r"panasonic",)),
    ("Toshiba", (r"toshiba",)),
    ("Aqua", (r"aqua",)),
    ("Casper", (r"casper",)),
    ("Electrolux", (r"electrolux",)),
    ("Sharp", (r"sharp",)),
    ("Hitachi", (r"hitachi",)),
    ("Beko", (r"beko",)),
    ("Gree", (r"gree",)),
    ("Comfee", (r"comfee",)),
    ("Nagakawa", (r"nagakawa",)),
    ("Midea", (r"midea",)),
    ("Funiki", (r"funiki",)),
    ("AUX", (r"aux",)),
    ("Sunhouse", (r"sunhouse",)),
    ("Whirlpool", (r"whirlpool",)),
    ("Bosch", (r"bosch",)),
    ("Kangaroo", (r"kangaroo",)),
    ("Haier", (r"haier",)),
    ("Hisense", (r"hisense",)),
    # GPU / PC components
    ("Leadtek", (r"leadtek",)),
    ("Colorful", (r"colorful",)),
    ("Zotac", (r"zotac",)),
    ("PNY", (r"pny",)),
    ("Galax", (r"galax",)),
    ("Inno3D", (r"inno3d",)),
    ("Palit", (r"palit",)),
    ("Sapphire", (r"sapphire",)),
    ("PowerColor", (r"powercolor",)),
    ("ASRock", (r"asrock",)),
    ("NVIDIA", (r"nvidia",)),
    ("AMD", (r"amd",)),
    ("Intel", (r"intel",)),
    ("TTG", (r"ttg",)),
    # Storage & Memory (SSD / RAM)
    ("Kingston", (r"kingston", r"fury\s*beast")),
    ("Crucial", (r"crucial",)),
    ("WD", (r"western\s*digital", r"western\s*(?:black|blue|green|red)", r"wd")),
    ("Kioxia", (r"kioxia",)),
    ("ADATA", (r"adata",)),
    ("Lexar", (r"lexar",)),
    ("SSTC", (r"sstc",)),
    ("Hiksemi", (r"hiksemi",)),
    ("Patriot", (r"patriot",)),
    ("NeoForza", (r"neoforza",)),
    ("GeIL", (r"geil",)),
    ("TeamGroup", (r"teamgroup", r"team\s*group", r"t[\s-]*force")),
    ("Kingmax", (r"kingmax",)),
    ("KingSpec", (r"kingspec",)),
    ("Kingbank", (r"kingbank",)),
    ("Silicon Power", (r"silicon\s*power",)),
    ("BIWIN", (r"biwin",)),
    ("Simorchip", (r"simorchip",)),
)


def _compile_brand_patterns() -> tuple[tuple[int, str, re.Pattern[str]], ...]:
    """Compile word-boundary brand regexes ordered longest-first."""
    compiled: list[tuple[int, str, re.Pattern[str]]] = []
    for canonical, aliases in _BRAND_ALIASES:
        for alias in aliases:
            if alias == r"hp":
                # Avoid matching AC horsepower ratings such as "1 HP" or "2.5 HP".
                pattern = r"(?<!\d)(?<!\d\s)(?<![A-Za-z0-9])hp(?![A-Za-z0-9])"
            else:
                pattern = rf"(?<![A-Za-z0-9]){alias}(?![A-Za-z0-9])"
            compiled.append((len(alias), canonical, re.compile(pattern, re.IGNORECASE)))
    compiled.sort(key=lambda item: -item[0])
    return tuple(compiled)


_COMPILED_BRAND_PATTERNS = _compile_brand_patterns()


def list_known_brands() -> list[str]:
    """Return sorted canonical brand names supported by this extractor."""
    return sorted(canonical for canonical, _ in _BRAND_ALIASES)


def extract_brand_from_text(text: str) -> str | None:
    """Match a canonical brand from free text using word-boundary regexes.

    When multiple brands appear (e.g. ``"Laptop HP ... Intel Core i5"`` or
    ``"Tai nghe TWS Beats ... iPhone"``), selects the earliest occurrence,
    breaking ties by the longest/most specific alias.
    """
    if not text:
        return None

    normalized = text.replace("\xa0", " ").replace("\u200b", "")
    best: tuple[tuple[int, int], str] | None = None
    for alias_len, canonical, regex in _COMPILED_BRAND_PATTERNS:
        match = regex.search(normalized)
        if not match:
            continue
        rank = (match.start(), -alias_len)
        if best is None or rank < best[0]:
            best = (rank, canonical)

    return best[1] if best is not None else None


def _extract_explicit_brand(description: str) -> str | None:
    """Extract and canonicalize explicit brand specs from a product description."""
    if not description:
        return None

    for part in _SPEC_DELIM_RE.split(description):
        match = _EXPLICIT_BRAND_RE.match(part)
        if not match:
            continue

        raw_value = match.group(1).replace("\xa0", " ").replace("\u200b", "")
        raw_value = _NOISE_PHRASES_RE.sub("", raw_value)
        raw_value = re.sub(r"\s+", " ", raw_value).strip(" .,:;")
        if raw_value.lower() in _PLACEHOLDER_BRANDS:
            continue

        canonical = extract_brand_from_text(raw_value)
        if canonical:
            return canonical

        stripped = _EXPLICIT_VALUE_PREFIX_RE.sub("", raw_value).strip(" .,:;")
        if stripped and stripped.lower() not in _PLACEHOLDER_BRANDS:
            return stripped

    return None


def extract_brand(product: dict[str, Any]) -> str:
    """Extract a canonical brand display name for a product dictionary.

    Resolution order:
    1. Explicit spec key in ``description`` (``Hãng``, ``Hãng sản xuất``, ``Thương hiệu``),
       supporting both ``;``/``|`` delimiters and ``:``/``::`` separators.
    2. Word-boundary match against ``product["name"]``.
    3. Fallback word-boundary match against ``product["description"]``.
    4. ``"Khác"`` if no brand can be determined.
    """
    description = str(product.get("description") or "")
    name = str(product.get("name") or "")

    explicit = _extract_explicit_brand(description)
    if explicit:
        return explicit

    from_name = extract_brand_from_text(name)
    if from_name:
        return from_name

    from_description = extract_brand_from_text(description)
    if from_description:
        return from_description

    return UNKNOWN_BRAND
