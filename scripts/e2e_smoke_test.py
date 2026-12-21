"""End-to-end live smoke test for DeepSuggest Elasticsearch & FastAPI backend.

Uses only Python standard library modules (``urllib.request``) so it can be run
in any environment without installing extra dependencies.

Usage:
    python scripts/e2e_smoke_test.py
    python scripts/e2e_smoke_test.py --api-url http://localhost:8001 --es-url http://localhost:9200
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass
class CheckResult:
    """Outcome of a single smoke-test check."""

    name: str
    passed: bool
    detail: str


class SmokeTestRunner:
    """HTTP helper and sequential runner for E2E smoke checks."""

    def __init__(self, api_url: str, es_url: str, index_name: str, timeout: float) -> None:
        self.api_url = api_url.rstrip("/")
        self.es_url = es_url.rstrip("/")
        self.index_name = index_name
        self.timeout = timeout
        self.results: list[CheckResult] = []
        self.sample_product_id: str | None = None

    def _request(
        self,
        method: str,
        url: str,
        payload: dict[str, Any] | None = None,
    ) -> tuple[int, Any, str]:
        """Execute an HTTP request and return ``(status_code, parsed_json_or_none, raw_text)``."""
        headers = {"Accept": "application/json"}
        data: bytes | None = None
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json; charset=utf-8"

        req = urllib.request.Request(url=url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                status = int(resp.getcode())
                raw = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            status = int(exc.code)
            raw = exc.read().decode("utf-8", errors="replace")

        parsed: Any = None
        if raw.strip():
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                parsed = None
        return status, parsed, raw

    def _get(
        self,
        base_url: str,
        path: str,
        params: dict[str, Any] | None = None,
    ) -> tuple[int, Any, str]:
        url = f"{base_url}{path}"
        if params:
            url = f"{url}?{urllib.parse.urlencode(params)}"
        return self._request("GET", url)

    def _post(
        self,
        base_url: str,
        path: str,
        payload: dict[str, Any],
    ) -> tuple[int, Any, str]:
        return self._request("POST", f"{base_url}{path}", payload=payload)

    @staticmethod
    def _short(raw: str, limit: int = 160) -> str:
        snippet = " ".join(raw.split())
        return snippet if len(snippet) <= limit else f"{snippet[:limit]}..."

    @staticmethod
    def _has_embedding(obj: Any) -> bool:
        """Return True if ``product_embedding`` appears in a dict or nested ``product``."""
        if not isinstance(obj, dict):
            return False
        if "product_embedding" in obj:
            return True
        nested = obj.get("product")
        return isinstance(nested, dict) and "product_embedding" in nested

    @staticmethod
    def _extract_product(item: Any) -> dict[str, Any]:
        if isinstance(item, dict) and isinstance(item.get("product"), dict):
            return item["product"]
        return item if isinstance(item, dict) else {}

    @staticmethod
    def _get_price(product: dict[str, Any]) -> float | None:
        raw_price = product.get("price")
        if isinstance(raw_price, bool) or raw_price is None:
            return None
        if isinstance(raw_price, (int, float)):
            return float(raw_price)
        return None

    def run_check(self, name: str, fn: Callable[[], str]) -> None:
        """Run one check function; record ``[PASS]`` or ``[FAIL]`` and print immediately."""
        try:
            detail = fn()
            self.results.append(CheckResult(name=name, passed=True, detail=detail))
            print(f"[PASS] {name} — {detail}")
        except AssertionError as exc:
            msg = str(exc) or "assertion failed"
            self.results.append(CheckResult(name=name, passed=False, detail=msg))
            print(f"[FAIL] {name} — {msg}")
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            msg = f"connection/timeout error: {exc}"
            self.results.append(CheckResult(name=name, passed=False, detail=msg))
            print(f"[FAIL] {name} — {msg}")
        except Exception as exc:
            msg = f"unexpected error ({type(exc).__name__}): {exc}"
            self.results.append(CheckResult(name=name, passed=False, detail=msg))
            print(f"[FAIL] {name} — {msg}")

    # ------------------------------------------------------------------
    # Elasticsearch checks (1-3)
    # ------------------------------------------------------------------

    def check_es_health(self) -> str:
        status, data, raw = self._get(self.es_url, "/_cluster/health")
        assert status == 200, f"HTTP {status}: {self._short(raw)}"
        assert isinstance(data, dict), f"expected JSON object, got: {self._short(raw)}"
        cluster_status = data.get("status")
        assert cluster_status in ("green", "yellow"), f"cluster status={cluster_status!r}"
        return f"status={cluster_status}"

    def check_es_count(self) -> str:
        status, data, raw = self._get(self.es_url, f"/{self.index_name}/_count")
        assert status == 200, f"HTTP {status}: {self._short(raw)}"
        assert isinstance(data, dict), f"expected JSON object, got: {self._short(raw)}"
        count = data.get("count", 0)
        assert isinstance(count, int) and count > 0, f"expected count > 0, got {count!r}"
        return f"index={self.index_name}, count={count}"

    def check_es_vi_analyzer(self) -> str:
        payload = {
            "analyzer": "vi_search_analyzer",
            "text": "Điện thoại đt không dấu",
        }
        status, data, raw = self._post(self.es_url, f"/{self.index_name}/_analyze", payload)
        assert status == 200, f"HTTP {status}: {self._short(raw)}"
        assert isinstance(data, dict), f"expected JSON object, got: {self._short(raw)}"
        tokens = [
            str(tok.get("token", ""))
            for tok in data.get("tokens", [])
            if isinstance(tok, dict)
        ]
        token_set = set(tokens)
        missing = [t for t in ("dien", "smartphone") if t not in token_set]
        assert not missing, f"missing tokens {missing} in {tokens}"
        return f"tokens={tokens}"

    # ------------------------------------------------------------------
    # General & catalog API checks (4-9)
    # ------------------------------------------------------------------

    def check_root(self) -> str:
        status, data, raw = self._get(self.api_url, "/")
        assert status == 200, f"HTTP {status}: {self._short(raw)}"
        assert isinstance(data, dict), f"expected JSON object, got: {self._short(raw)}"
        version = data.get("version")
        assert version == "2.0.0", f"expected version '2.0.0', got {version!r}"
        return f"version={version}"

    def check_health(self) -> str:
        status, data, raw = self._get(self.api_url, "/health")
        assert status == 200, f"HTTP {status}: {self._short(raw)}"
        assert isinstance(data, dict), f"expected JSON object, got: {self._short(raw)}"
        assert data.get("status") == "ok", f"status={data.get('status')!r}"
        assert data.get("elasticsearch") is True, f"elasticsearch={data.get('elasticsearch')!r}"
        assert data.get("embedding_model") is True, (
            f"embedding_model={data.get('embedding_model')!r}"
        )
        return (
            f"status=ok, es=True, emb=True, reranker={data.get('reranker')}, "
            f"index={data.get('index_name')}"
        )

    def check_categories(self) -> str:
        status, data, raw = self._get(self.api_url, "/categories")
        assert status == 200, f"HTTP {status}: {self._short(raw)}"
        assert isinstance(data, list) and len(data) > 0, (
            f"expected non-empty list, got {self._short(raw)}"
        )
        return f"count={len(data)}, sample={data[:3]}"

    def check_brands(self) -> str:
        status, data, raw = self._get(self.api_url, "/brands")
        assert status == 200, f"HTTP {status}: {self._short(raw)}"
        assert isinstance(data, list) and len(data) > 0, (
            f"expected non-empty list, got {self._short(raw)}"
        )
        return f"count={len(data)}, sample={data[:3]}"

    def check_products(self) -> str:
        status, data, raw = self._get(self.api_url, "/products", {"page": 1, "size": 5})
        assert status == 200, f"HTTP {status}: {self._short(raw)}"
        assert isinstance(data, dict), f"expected JSON object, got: {self._short(raw)}"
        total = data.get("total", 0)
        items = data.get("data")
        assert isinstance(total, int) and total > 0, f"expected total > 0, got {total!r}"
        assert isinstance(items, list) and len(items) > 0, "expected non-empty 'data' list"
        for item in items:
            assert not self._has_embedding(item), "product_embedding leaked in /products"
        first_id = items[0].get("_id") or items[0].get("id")
        assert isinstance(first_id, str) and first_id, f"missing _id on first product: {items[0]!r}"
        self.sample_product_id = first_id
        return f"total={total}, returned={len(items)}, sample_id={self.sample_product_id}"

    def check_suggest(self) -> str:
        status, data, raw = self._get(self.api_url, "/suggest", {"q": "lap", "size": 5})
        assert status == 200, f"HTTP {status}: {self._short(raw)}"
        assert isinstance(data, dict), f"expected JSON object, got: {self._short(raw)}"
        suggestions = data.get("suggestions")
        assert isinstance(suggestions, list), f"expected 'suggestions' list, got {suggestions!r}"
        return f"count={len(suggestions)}, sample={suggestions[:3]}"

    # ------------------------------------------------------------------
    # Search checks (10-15)
    # ------------------------------------------------------------------

    def check_hybrid_price_max(self) -> str:
        params = {
            "query": "laptop gaming dưới 20 triệu",
            "size": 5,
            "fusion": "rrf",
        }
        status, data, raw = self._get(self.api_url, "/search-hybrid", params)
        assert status == 200, f"HTTP {status}: {self._short(raw)}"
        assert isinstance(data, dict), f"expected JSON object, got: {self._short(raw)}"
        pf = data.get("parsed_filters") or {}
        assert pf.get("clean_query") == "laptop gaming", (
            f"expected clean_query='laptop gaming', got {pf.get('clean_query')!r}"
        )
        assert pf.get("price_max") == 20_000_000, (
            f"expected price_max=20000000, got {pf.get('price_max')!r}"
        )
        results = data.get("results")
        assert isinstance(results, list), f"expected 'results' list, got {results!r}"
        for hit in results:
            assert not self._has_embedding(hit), "product_embedding leaked in /search-hybrid"
            price = self._get_price(self._extract_product(hit))
            assert price is not None and price <= 20_000_000, (
                f"returned price {price!r} exceeds 20,000,000"
            )
        return (
            f"clean_query={pf.get('clean_query')!r}, price_max={pf.get('price_max')}, "
            f"results={len(results)}, latency_ms={data.get('latency_ms')}"
        )

    def check_hybrid_price_range_sorted(self) -> str:
        params = {
            "query": "dien thoai 5-10 trieu",
            "size": 5,
            "sort_by": "price_asc",
        }
        status, data, raw = self._get(self.api_url, "/search-hybrid", params)
        assert status == 200, f"HTTP {status}: {self._short(raw)}"
        assert isinstance(data, dict), f"expected JSON object, got: {self._short(raw)}"
        results = data.get("results")
        assert isinstance(results, list) and len(results) > 0, (
            f"expected non-empty results, got {len(results) if isinstance(results, list) else results!r}"
        )
        prices: list[float] = []
        for hit in results:
            assert not self._has_embedding(hit), "product_embedding leaked in /search-hybrid"
            price = self._get_price(self._extract_product(hit))
            assert price is not None and 5_000_000 <= price <= 10_000_000, (
                f"price {price!r} outside [5,000,000, 10,000,000]"
            )
            prices.append(price)
        assert prices == sorted(prices), f"prices not sorted ascending: {prices}"
        return f"results={len(results)}, prices={[int(p) for p in prices]}"

    def check_hybrid_filter_only(self) -> str:
        params = {"query": "dưới 500k", "size": 5}
        status, data, raw = self._get(self.api_url, "/search-hybrid", params)
        assert status == 200, f"HTTP {status}: {self._short(raw)}"
        assert isinstance(data, dict), f"expected JSON object, got: {self._short(raw)}"
        fusion_method = data.get("fusion_method")
        assert fusion_method == "filter_only", (
            f"expected fusion_method='filter_only', got {fusion_method!r}"
        )
        results = data.get("results")
        assert isinstance(results, list), f"expected 'results' list, got {results!r}"
        for hit in results:
            assert not self._has_embedding(hit), "product_embedding leaked in /search-hybrid"
            price = self._get_price(self._extract_product(hit))
            assert price is not None and price <= 500_000, (
                f"price {price!r} exceeds 500,000"
            )
        return f"fusion_method={fusion_method}, results={len(results)}"

    def check_hybrid_false_positive_guard(self) -> str:
        params = {"query": "iPhone 15", "size": 5}
        status, data, raw = self._get(self.api_url, "/search-hybrid", params)
        assert status == 200, f"HTTP {status}: {self._short(raw)}"
        assert isinstance(data, dict), f"expected JSON object, got: {self._short(raw)}"
        pf = data.get("parsed_filters") or {}
        assert pf.get("price_min") is None and pf.get("price_max") is None, (
            f"unexpected price bounds extracted for 'iPhone 15': "
            f"min={pf.get('price_min')!r}, max={pf.get('price_max')!r}"
        )
        results = data.get("results")
        assert isinstance(results, list), f"expected 'results' list, got {results!r}"
        return f"price_min=None, price_max=None, results={len(results)}"

    def check_keyword_price_bound(self) -> str:
        params = {
            "query": "may giat inverter",
            "price_max": 10_000_000,
            "size": 5,
        }
        status, data, raw = self._get(self.api_url, "/search-keyword", params)
        assert status == 200, f"HTTP {status}: {self._short(raw)}"
        assert isinstance(data, list), f"expected JSON list, got: {self._short(raw)}"
        for item in data:
            assert not self._has_embedding(item), "product_embedding leaked in /search-keyword"
            price = self._get_price(self._extract_product(item))
            assert price is not None and price <= 10_000_000, (
                f"price {price!r} exceeds 10,000,000"
            )
        return f"results={len(data)}, all <= 10,000,000"

    def check_semantic_suggestions(self) -> str:
        params = {
            "query": "tai nghe chống ồn",
            "category": "Tai nghe",
            "price_max": 3_000_000,
            "size": 5,
        }
        status, data, raw = self._get(self.api_url, "/search-semantic-suggestions", params)
        assert status == 200, f"HTTP {status}: {self._short(raw)}"
        assert isinstance(data, list), f"expected JSON list, got: {self._short(raw)}"
        for item in data:
            assert not self._has_embedding(item), (
                "product_embedding leaked in /search-semantic-suggestions"
            )
            product = self._extract_product(item)
            cat = product.get("category")
            price = self._get_price(product)
            assert cat == "Tai nghe", f"expected category='Tai nghe', got {cat!r}"
            assert price is not None and price <= 3_000_000, (
                f"price {price!r} exceeds 3,000,000"
            )
        return f"results={len(data)}, all category='Tai nghe' & <= 3,000,000"

    # ------------------------------------------------------------------
    # Recommendation, click logging & error-handling checks (16-18)
    # ------------------------------------------------------------------

    def check_recommend_sample(self) -> str:
        assert self.sample_product_id, "no sample_id captured from /products"
        status, data, raw = self._get(
            self.api_url,
            f"/recommend/{urllib.parse.quote(self.sample_product_id, safe='')}",
            {"k": 5, "diversify": "true"},
        )
        assert status == 200, f"HTTP {status}: {self._short(raw)}"
        assert isinstance(data, dict), f"expected JSON object, got: {self._short(raw)}"
        original = data.get("original_product")
        assert isinstance(original, dict), "missing original_product"
        assert not self._has_embedding(original), "product_embedding leaked in original_product"
        recs = data.get("recommendations")
        assert isinstance(recs, list) and len(recs) == 5, (
            f"expected 5 recommendations, got {len(recs) if isinstance(recs, list) else recs!r}"
        )
        for rec in recs:
            rec_id = rec.get("_id") or rec.get("id")
            assert rec_id != self.sample_product_id, f"self product {rec_id!r} not excluded"
            assert not self._has_embedding(rec), "product_embedding leaked in recommendation"
            explanation = rec.get("explanation")
            assert isinstance(explanation, str) and explanation.strip(), (
                f"empty explanation for recommendation {rec_id!r}"
            )
        return f"sample_id={self.sample_product_id}, recs={len(recs)}, self_excluded=True"

    def check_log_click_dedup(self) -> str:
        product_id = self.sample_product_id or "e2e-click-sample"
        client_id = f"e2e-smoke-{uuid.uuid4().hex[:12]}"
        payload = {"product_id": product_id, "client_id": client_id}

        status1, data1, raw1 = self._post(self.api_url, "/log-click", payload)
        assert status1 == 200, f"1st click HTTP {status1}: {self._short(raw1)}"
        assert isinstance(data1, dict) and data1.get("status") == "logged", (
            f"expected 1st status='logged', got {data1!r}"
        )

        status2, data2, raw2 = self._post(self.api_url, "/log-click", payload)
        assert status2 == 200, f"2nd click HTTP {status2}: {self._short(raw2)}"
        assert isinstance(data2, dict) and data2.get("status") == "deduplicated", (
            f"expected 2nd status='deduplicated', got {data2!r}"
        )
        return f"client_id={client_id}, 1st=logged, 2nd=deduplicated"

    def check_recommend_not_found(self) -> str:
        status, _data, raw = self._get(self.api_url, "/recommend/nonexistent-e2e-999999")
        assert status == 404, f"expected HTTP 404, got {status}: {self._short(raw)}"
        return "HTTP 404"

    # ------------------------------------------------------------------
    # Execution & summary
    # ------------------------------------------------------------------

    def run_all(self) -> int:
        checks: list[tuple[str, Callable[[], str]]] = [
            ("1. ES cluster health", self.check_es_health),
            ("2. ES product count", self.check_es_count),
            ("3. ES vi_search_analyzer", self.check_es_vi_analyzer),
            ("4. GET /", self.check_root),
            ("5. GET /health", self.check_health),
            ("6. GET /categories", self.check_categories),
            ("7. GET /brands", self.check_brands),
            ("8. GET /products?page=1&size=5", self.check_products),
            ("9. GET /suggest?q=lap&size=5", self.check_suggest),
            ("10. GET /search-hybrid (laptop gaming dưới 20 triệu)", self.check_hybrid_price_max),
            ("11. GET /search-hybrid (dien thoai 5-10 trieu, price_asc)", self.check_hybrid_price_range_sorted),
            ("12. GET /search-hybrid (dưới 500k filter_only)", self.check_hybrid_filter_only),
            ("13. GET /search-hybrid (iPhone 15 false-positive guard)", self.check_hybrid_false_positive_guard),
            ("14. GET /search-keyword (may giat inverter <= 10M)", self.check_keyword_price_bound),
            ("15. GET /search-semantic-suggestions (tai nghe chống ồn)", self.check_semantic_suggestions),
            ("16. GET /recommend/{sample_id}?k=5&diversify=true", self.check_recommend_sample),
            ("17. POST /log-click deduplication", self.check_log_click_dedup),
            ("18. GET /recommend/nonexistent-e2e-999999 (404)", self.check_recommend_not_found),
        ]

        print(
            f"Running {len(checks)} E2E smoke checks "
            f"(api={self.api_url}, es={self.es_url}, index={self.index_name}, timeout={self.timeout}s)"
        )
        print("-" * 78)
        for name, fn in checks:
            self.run_check(name, fn)

        passed = sum(1 for r in self.results if r.passed)
        failed = len(self.results) - passed
        print("-" * 78)
        print(f"Summary: {passed}/{len(self.results)} passed, {failed} failed.")
        return 0 if failed == 0 else 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run live E2E smoke tests against Elasticsearch and the DeepSuggest FastAPI backend."
    )
    parser.add_argument(
        "--api-url",
        default="http://localhost:8001",
        help="Base URL of the FastAPI backend (default: http://localhost:8001).",
    )
    parser.add_argument(
        "--es-url",
        default="http://localhost:9200",
        help="Base URL of Elasticsearch (default: http://localhost:9200).",
    )
    parser.add_argument(
        "--index",
        default="products",
        help="Elasticsearch product index name (default: products).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Per-request timeout in seconds (default: 30).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    args = parse_args(argv)
    runner = SmokeTestRunner(
        api_url=args.api_url,
        es_url=args.es_url,
        index_name=args.index,
        timeout=args.timeout,
    )
    return runner.run_all()


if __name__ == "__main__":
    raise SystemExit(main())
