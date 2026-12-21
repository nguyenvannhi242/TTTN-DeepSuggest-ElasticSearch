# Logic Phân Tích & Lọc Giá Tự Nhiên (Price Filtering Logic — v2.0)

## 1. Tổng Quan

Trong **DeepSuggest v2.0**, toàn bộ logic phân tích giá tự nhiên được tách riêng thành module thuần Python không phụ thuộc Elasticsearch tại [`backend/app/query_parser.py`](../backend/app/query_parser.py). Khi người dùng nhập câu truy vấn như `"laptop dưới 15 triệu"` hoặc `"tai nghe 500k đến 2tr"`, hệ thống thực hiện:

1. **Phân tích & bóc tách (`parse_query`)**: nhận diện mẫu giá theo 4 tầng ưu tiên và chuyển về khoảng số nguyên VND `(price_min, price_max)`.
2. **Làm sạch truy vấn (`clean_query`)**: xóa cụm giá và các từ nối dư thừa (`giá`, `tầm giá`, `trong khoảng`, ...) để BM25 và mô hình Embedding không bị nhiễu bởi từ chỉ giá.
3. **Hợp nhất với bộ lọc thủ công (`merge_price_bounds`)**: hỗ trợ ghi đè độc lập từng đầu mút (`price_min` hoặc `price_max`).
4. **Áp dụng Native Pre-Filter trên Elasticsearch 8.11**: đưa trực tiếp điều kiện `range.price` vào `bool.filter` (cho BM25) và `knn.filter` (cho HNSW kNN) trong [`backend/app/es_client.py`](../backend/app/es_client.py).

> **Nguyên tắc thiết kế quan trọng:** Cận trên không giới hạn luôn được biểu diễn là `None` (tuyệt đối không dùng `float('inf')`) để tương thích hoàn toàn với JSON serialization, Pydantic v2 (`int | None`) và mệnh đề `range` của Elasticsearch.

---

## 2. Cấu Trúc Dữ Liệu `ParsedQuery`

```python
@dataclass(frozen=True)
class ParsedQuery:
    original_query: str
    clean_query: str
    price_min: int | None
    price_max: int | None
    detected_price_text: str | None
```

Khi API `GET /search-hybrid` phản hồi, thông tin này được trả về trong trường `parsed_filters` (`ParsedFilters` trong `backend/app/schemas.py`) để Frontend hiển thị thành các filter chip trực quan.

---

## 3. Đơn Vị Tiền Tệ & Phân Tích Số (`_parse_amount`)

| Nhóm đơn vị | Các biến thể hỗ trợ (không phân biệt hoa/thường) | Hệ số nhân (VND) |
|---|---|---:|
| **Triệu** | `triệu`, `trieu`, `tr`, `củ`, `cu` | `1,000,000` |
| **Nghìn** | `nghìn`, `nghin`, `ngàn`, `ngan`, `k` | `1,000` |
| **Đồng** | `vnđ`, `vnd`, `đồng`, `dong`, `đ` | `1` |

Regex khớp đơn vị được sắp xếp **từ dài đến ngắn** (`triệu|trieu|tr|...|vnđ|vnd|đồng|dong|đ`) để tránh khớp nhầm tiền tố ngắn (ví dụ: ưu tiên `vnđ` hơn `đ`, ưu tiên `triệu` hơn `tr`).

### Xử lý số thập phân & dấu phân tách hàng nghìn

- **Dấu phân tách hàng nghìn** (`^\d{1,3}(?:[.,]\d{3})+$`):
  - Với đơn vị `đ/đồng/vnd/vnđ`: `"15.000.000đ"` → `15,000,000` VND; `"500,000 vnđ"` → `500,000` VND.
  - Với đơn vị `k/nghìn/ngàn`: `"1.500k"` → `1,500 * 1,000 = 1,500,000` VND.
- **Số thập phân đơn** (chỉ có 1 dấu `.` hoặc `,`):
  - `"5,5 triệu"` → `5,500,000` VND.
  - `"1.5tr"` → `1,500,000` VND.
- **Số chứa cả `.` và `,`**: nếu sau dấu phân tách cuối cùng có `<= 2` chữ số thì xem đó là dấu thập phân; ngược lại xem cả hai là dấu hàng nghìn.

---

## 4. Bốn Tầng Ưu Tiên Nhận Diện (Precedence Tiers)

`parse_query()` kiểm tra lần lượt từ mẫu cụ thể nhất đến tổng quát nhất và dừng ở tầng khớp đầu tiên:

| Thứ tự | Tầng | Regex / Từ khóa tiêu biểu | Kết quả `(price_min, price_max)` | Ví dụ |
|:---:|---|---|---|---|
| **1** | **Range (Khoảng giá)** | `(từ/tu)? n1 [u1]? (- \| – \| — \| ~ \| đến \| den \| tới \| toi) n2 u2` | `(low, high)` (tự động hoán đổi nếu `low > high`; `u1` kế thừa `u2` nếu bỏ trống) | `"tai nghe 500k đến 2tr"` → `(500_000, 2_000_000)` / `"laptop 15-10 triệu"` → `(10_000_000, 15_000_000)` |
| **2** | **Upper Bound (Cận trên)** | Tiền tố: `dưới`, `duoi`, `ít hơn`, `nhỏ hơn`, `thấp hơn`, `tối đa`, `không quá`, `ko quá`, `k quá`, `<=`, `<` · Hậu tố: `trở xuống`, `đổ xuống`, `đổ lại`, `quay đầu` | `(0, max_val)` | `"điện thoại dưới 15 triệu"` → `(0, 15_000_000)` / `"chuột 500k trở xuống"` → `(0, 500_000)` |
| **3** | **Lower Bound (Cận dưới mở)** | Hậu tố: `(từ)? n u (trở lên \| đổ lên)` · Tiền tố: `trên`, `hơn`, `lớn hơn`, `cao hơn`, `tối thiểu`, `ít nhất`, `từ`, `>=`, `>` | `(min_val, None)` | `"pc trên 10 củ"` → `(10_000_000, None)` / `"màn hình từ 5tr trở lên"` → `(5_000_000, None)` |
| **4a** | **Around Cue (Xấp xỉ có từ khóa)** | `khoảng`, `tầm`, `chừng`, `cỡ`, `gần`, `xấp xỉ`, `quanh`, `giá` + `n u` | Dải thích ứng `±15%` (tối thiểu `±200,000` VND, kẹp `>= 0`) | `"laptop khoảng 10 triệu"` → `(8_500_000, 11_500_000)` / `"chuột tầm 500k"` → `(300_000, 700_000)` |
| **4b** | **Standalone Price (Đứng riêng có đơn vị)** | `n u` không kèm từ khóa so sánh (bỏ qua token độ phân giải `2K/4K/8K`) | Dải thích ứng `±15%` (tối thiểu `±200,000` VND, kẹp `>= 0`) | `"laptop 15 triệu"` → `(12_750_000, 17_250_000)` |

### Công thức dải giá thích ứng (`_around_band`)

```python
def _around_band(center: int) -> tuple[int, int]:
    delta = max(200_000, round(center * 0.15))
    return (max(0, center - delta), center + delta)
```

---

## 5. Bảo Vệ Chống Nhận Diện Nhầm Thông Số Kỹ Thuật (False-Positive Protection)

Mọi truy vấn chỉ có số gắn với thông số phần cứng đều được giữ nguyên (`price_min=None`, `price_max=None`):

| Truy vấn | Lý do không khớp giá | Kết quả |
|---|---|---|
| `"iPhone 15"` | Không có đơn vị tiền tệ | `clean_query="iPhone 15"`, `(None, None)` |
| `"RAM 16GB"` | `GB` không nằm trong `_UNIT_PATTERN` | `clean_query="RAM 16GB"`, `(None, None)` |
| `"pin 5000mAh"` | `mAh` không nằm trong `_UNIT_PATTERN` | `clean_query="pin 5000mAh"`, `(None, None)` |
| `"màn hình 15.6 inch"` | `inch` không nằm trong `_UNIT_PATTERN` | `clean_query="màn hình 15.6 inch"`, `(None, None)` |
| `"card đồ họa RTX 4060"` | Không có đơn vị tiền tệ | `clean_query="card đồ họa RTX 4060"`, `(None, None)` |
| `"điện thoại 5G"` | `G` không nằm trong `_UNIT_PATTERN` | `clean_query="điện thoại 5G"`, `(None, None)` |
| `"màn hình 2K"`, `"TV 4K"`, `"camera 8K"` | `_is_resolution_token()` loại đơn vị `k` có giá trị `< 10,000` VND | `clean_query` giữ nguyên, `(None, None)` |
| `"củ sạc 65W"` | Negative lookahead `củ(?!\s+sạc\b)` / `cu(?!\s+sac\b)` | `clean_query="củ sạc 65W"`, `(None, None)` |

Ngoài ra, biên từ Unicode `(?<!\w)` và `(?!\w)` ngăn đơn vị ngắn như `tr`, `k`, `cu` khớp bên trong một từ khác.

---

## 6. Làm Sạch `clean_query` & Loại Bỏ Từ Nối Dư Thừa

Hàm `_strip_span_and_normalize()` xóa toàn bộ đoạn khớp mẫu giá và quét ngược ngay phía trước để loại bỏ các cụm từ dẫn giá mồ côi (`_ORPHAN_CUE_PREFIX_RE`):

- `trong tầm giá`, `trong khoảng giá`, `trong tầm`, `trong khoảng`
- `tầm giá`, `mức giá`, `khoảng giá`
- `giá khoảng`, `giá tầm`, `giá bán`
- `tầm`, `khoảng`, `giá`

Sau khi xóa, khoảng trắng thừa và dấu câu sát biên (` ,.;:-–—`) được chuẩn hóa gọn gàng.

| Truy vấn gốc | `clean_query` | `detected_price_text` | `(price_min, price_max)` |
|---|---|---|---|
| `"laptop văn phòng trong khoảng 12-18 triệu"` | `"laptop văn phòng"` | `"trong khoảng 12-18 triệu"` | `(12_000_000, 18_000_000)` |
| `"điện thoại tầm giá dưới 10tr"` | `"điện thoại"` | `"tầm giá dưới 10tr"` | `(0, 10_000_000)` |
| `"dưới 5 triệu"` | `""` | `"dưới 5 triệu"` | `(0, 5_000_000)` |

---

## 7. Hợp Nhất Bộ Lọc Thủ Công (`merge_price_bounds`)

Người dùng có thể truyền thêm `price_min` và/hoặc `price_max` thủ công từ UI/API. `merge_price_bounds(parsed, manual_min, manual_max)` xử lý theo quy tắc ưu tiên độc lập từng chiều (single-sided override):

1. **Cả hai `manual_min` và `manual_max` đều có giá trị**: dùng hoàn toàn giá trị thủ công; tự động hoán đổi nếu `manual_min > manual_max`.
2. **Chỉ có một đầu mút thủ công**: đầu mút có giá trị sẽ ghi đè lên giá trị NLP ở cùng phía, đầu mút còn lại giữ giá trị từ NLP.
3. **Xung đột sau khi ghép một chiều** (`final_min > final_max`): loại bỏ đầu mút đến từ NLP ở phía đối diện để không tạo ra khoảng rỗng vô nghĩa:
   - Nếu `manual_min` gây xung đột → trả `(manual_min, None)`.
   - Nếu `manual_max` gây xung đột → trả `(None, manual_max)`.

---

## 8. Elasticsearch 8.11 Native Pre-Filtering

### Vì sao loại bỏ lọc hậu kỳ bằng Python (post-filtering)?

Trong thiết kế cũ, Elasticsearch tìm top-`N` sản phẩm trước rồi Python mới duyệt và loại bỏ sản phẩm ngoài khoảng giá. Cách này gây ra hai lỗi nghiêm trọng:
- **Kết quả rỗng giả tạo (Zero-Recall Collapse):** Khi 40 sản phẩm giống nhất đều đắt hơn ngân sách (ví dụ `"laptop dưới 10 triệu"`), bộ lọc hậu kỳ loại bỏ toàn bộ và trả về rỗng dù danh mục vẫn còn sản phẩm phù hợp.
- **Lỗi runtime với `price: null`:** Dữ liệu sản phẩm chưa có giá (`"Liên hệ"`) được lưu `null`, dễ gây lỗi so sánh kiểu dữ liệu (`TypeError`) nếu code lọc không kiểm tra chặt.

### Triển khai chuẩn trong `ESClient._build_es_filters()`

```python
@staticmethod
def _build_es_filters(
    category_filter: str | None,
    price_min: int | None,
    price_max: int | None,
) -> list[dict[str, Any]]:
    filters: list[dict[str, Any]] = []
    if category_filter and category_filter.strip():
        filters.append({"term": {"category": category_filter.strip()}})

    range_spec: dict[str, int] = {}
    if price_min is not None:
        range_spec["gte"] = int(price_min)
    if price_max is not None:
        range_spec["lte"] = int(price_max)
    if range_spec:
        filters.append({"range": {"price": range_spec}})

    return filters
```

Mệnh đề `filters` được nhúng trực tiếp vào:
- **BM25 search (`_bm25_candidates` & `keyword_search`)**:
  ```json
  {
    "bool": {
      "must": [
        {
          "multi_match": {
            "query": "laptop văn phòng",
            "fields": ["name^3", "description"],
            "type": "best_fields",
            "fuzziness": "AUTO",
            "operator": "or"
          }
        }
      ],
      "filter": [
        { "range": { "price": { "gte": 0, "lte": 15000000 } } }
      ]
    }
  }
  ```
- **HNSW kNN search (`_knn_candidates`)**:
  ```json
  {
    "field": "product_embedding",
    "query_vector": [0.01, -0.02, "..."],
    "k": 60,
    "num_candidates": 100,
    "filter": {
      "bool": {
        "filter": [
          { "range": { "price": { "gte": 0, "lte": 15000000 } } }
        ]
      }
    }
  }
  ```

Nhờ index mapping lưu trường `price` với kiểu `"double"`, các document có `price: null` được Elasticsearch tự động loại khỏi `range` filter an toàn và **100%** kết quả trong cả 60 truy vấn benchmark có ràng buộc giá đều tuân thủ ngân sách (`Price Compliance = 100.0%`).

Trường hợp `clean_query` rỗng sau khi bóc giá (ví dụ user chỉ gõ `"dưới 5 triệu"`), `hybrid_search` chuyển sang chế độ `filter_only` (`match_all` + `filter` + sắp xếp `price asc, missing: _last`).

---

## 9. Ví Dụ Gọi API (Port 8001)

```bash
# Hybrid Search tự động bóc tách khoảng giá từ tiếng Việt tự nhiên
curl "http://localhost:8001/search-hybrid?query=laptop%20v%C4%83n%20ph%C3%B2ng%20d%C6%B0%E1%BB%9Bi%2015%20tri%E1%BB%87u&fusion=rrf&size=10"

# Ghi đè một đầu mút giá thủ công (giữ cận trên NLP hoặc ngược lại)
curl "http://localhost:8001/search-hybrid?query=laptop%20d%C6%B0%E1%BB%9Bi%2015%20tri%E1%BB%87u&price_min=10000000"

# Các endpoint tương thích ngược
curl "http://localhost:8001/search-keyword?query=tai%20nghe%20500k%20%C4%91%E1%BA%BFn%202tr&size=10"
curl "http://localhost:8001/search-semantic-suggestions?query=pc%20tr%C3%AAn%2010%20c%E1%BB%A7&size=5"
```

Ví dụ `parsed_filters` trả về từ `/search-hybrid`:

```json
{
  "query": "laptop văn phòng dưới 15 triệu",
  "parsed_filters": {
    "clean_query": "laptop văn phòng",
    "price_min": 0,
    "price_max": 15000000,
    "detected_price_text": "dưới 15 triệu"
  },
  "fusion_method": "rrf",
  "reranked": false
}
```
