"""Regression tests for global sorting, UI fusion defaults, and safe catalog rebuilds."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from backend.app.config import Settings
from backend.app.es_client import ESClient

from .conftest import REPO_ROOT, FakeElasticsearchClient


def _hit(doc_id: str, price: int, category: str = "Laptop", score: float = 1.0) -> dict[str, Any]:
    source = {"name": f"SP {doc_id}", "category": category, "price": price}
    return {"_id": doc_id, "_score": score, "_source": source}


def _response(hits: list[dict[str, Any]]) -> dict[str, Any]:
    return {"hits": {"total": {"value": len(hits)}, "hits": hits}}


def _is_strict_query(kwargs: dict[str, Any]) -> bool:
    return '"operator": "and"' in json.dumps(kwargs.get("query") or {})


def _install_handler(
    es_client: ESClient,
    fake_es: FakeElasticsearchClient,
    relevant: list[dict[str, Any]],
    strict: list[dict[str, Any]],
    clicks: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Serve relevance and strict hits separately; return the captured strict calls."""
    strict_calls: list[dict[str, Any]] = []
    buckets = [{"key": key, "doc_count": count} for key, count in (clicks or {}).items()]

    def handler(**kwargs: Any) -> dict[str, Any]:
        if kwargs.get("index") == es_client.log_index:
            return {"aggregations": {"clicks_per_product": {"buckets": buckets}}}
        if _is_strict_query(kwargs):
            strict_calls.append(kwargs)
            return _response(strict)
        return _response(relevant)

    fake_es.search_handler = handler
    return strict_calls


def test_price_sort_finds_cheapest_match_outside_relevance_hits(
    es_client: ESClient, fake_es: FakeElasticsearchClient
) -> None:
    relevant = [_hit("r1", 20_000_000, score=9.0), _hit("r2", 15_000_000, score=8.0)]
    strict = [_hit("cheapest", 10_000_000), _hit("r2", 15_000_000)]
    calls = _install_handler(es_client, fake_es, relevant, strict)

    res = es_client.hybrid_search("products", "laptop", sort_by="price_asc", size=2)

    assert [item["_id"] for item in res["results"]] == ["cheapest", "r2"]
    assert calls[0]["sort"] == [{"price": {"order": "asc", "missing": "_last"}}]
    assert {"terms": {"category": ["Laptop"]}} in calls[0]["query"]["bool"]["filter"]


def test_price_sort_combines_few_strict_matches_with_main_category_hits(
    es_client: ESClient, fake_es: FakeElasticsearchClient
) -> None:
    relevant = [_hit(f"r{i}", (i + 2) * 1_000_000) for i in range(9)]
    relevant.append(_hit("charger", 100_000, category="Adapter sạc"))
    _install_handler(es_client, fake_es, relevant, [_hit("strict", 1_500_000)])

    res = es_client.hybrid_search("products", "laptop sinh viên", sort_by="price_asc", size=10)

    ids = [item["_id"] for item in res["results"]]
    assert ids == ["strict", *[f"r{i}" for i in range(9)]]


def test_sorted_retrieval_failure_falls_back_to_relevance_hits(
    es_client: ESClient, fake_es: FakeElasticsearchClient
) -> None:
    def handler(**kwargs: Any) -> dict[str, Any]:
        if _is_strict_query(kwargs):
            raise RuntimeError("boom")
        return _response([_hit("a", 2_000_000), _hit("b", 1_000_000)])

    fake_es.search_handler = handler
    res = es_client.hybrid_search("products", "laptop", sort_by="price_asc", size=5)
    assert [item["_id"] for item in res["results"]] == ["b", "a"]


@pytest.mark.parametrize("query", ["", "laptop"])
def test_popular_sort_boosts_clicked_products_in_elasticsearch(
    es_client: ESClient, fake_es: FakeElasticsearchClient, query: str
) -> None:
    _install_handler(es_client, fake_es, [_hit("a", 1)], [_hit("a", 1)], {"x": 3, "y": 3, "z": 1})

    es_client.hybrid_search("products", query, sort_by="popular", size=5)

    clauses = [
        call["query"]["bool"]["should"]
        for call in fake_es.search_calls
        if "constant_score" in json.dumps(call.get("query") or {})
    ]
    assert len(clauses) == 1
    boosts = {
        tuple(clause["constant_score"]["filter"]["ids"]["values"]): clause["constant_score"]["boost"]
        for clause in clauses[0]
    }
    assert boosts == {("x", "y"): 3000.0, ("z",): 1000.0}


@pytest.mark.parametrize("sort_by", ["relevance", "price_asc", "popular"])
@pytest.mark.parametrize("category", [None, "Laptop"])
def test_query_matching_no_catalog_text_returns_nothing(
    es_client: ESClient, fake_es: FakeElasticsearchClient, sort_by: str, category: str | None
) -> None:
    """kNN neighbours alone must not turn a nonsense query into results."""
    fake_es.search_handler = lambda **kwargs: _response(
        [_hit("neighbour", 100_000)] if "knn" in kwargs else []
    )
    res = es_client.hybrid_search(
        "products", "zzzxqw", category_filter=category, sort_by=sort_by, size=5
    )
    assert res["results"] == []
    assert res["total"] == 0


def _category_filters(call: dict[str, Any]) -> list[str] | None:
    clauses = (call.get("query") or call["knn"]["filter"])["bool"].get("filter", [])
    return next((c["terms"]["category"] for c in clauses if "terms" in c), None)


def test_price_filter_does_not_swap_in_other_categories(
    es_client: ESClient, fake_es: FakeElasticsearchClient
) -> None:
    """"laptop dưới 5 triệu" is empty rather than chargers when no laptop is that cheap."""
    catalog = [_hit(f"lap{i}", 15_000_000) for i in range(5)]
    catalog.append(_hit("charger", 100_000, category="Adapter sạc"))

    def handler(**kwargs: Any) -> dict[str, Any]:
        if kwargs.get("index") == es_client.log_index:
            return {"aggregations": {}}
        if '"range"' not in json.dumps(kwargs):
            return _response(catalog[:5])
        allowed = _category_filters(kwargs)
        return _response([catalog[5]] if allowed is None or "Adapter sạc" in allowed else [])

    fake_es.search_handler = handler
    res = es_client.hybrid_search("products", "laptop dưới 5 triệu", size=5)
    assert res["results"] == []
    assert res["parsed_filters"]["price_max"] == 5_000_000


def test_explicit_category_filter_is_not_overridden_by_detected_categories(
    es_client: ESClient, fake_es: FakeElasticsearchClient
) -> None:
    fake_es.search_handler = lambda **_kwargs: _response([_hit("a", 1_000_000)])
    es_client.hybrid_search("products", "laptop", category_filter="RAM", size=5)
    assert '{"terms": {"category"' not in json.dumps(fake_es.search_calls)


def test_frontend_fusion_defaults_match_tuned_backend_weights() -> None:
    script = (REPO_ROOT / "frontend" / "app.js").read_text(encoding="utf-8")
    defaults = dict(re.findall(r"const DEFAULT_(FUSION|ALPHA) = '([^']+)'", script))
    settings = Settings.model_fields
    assert defaults["FUSION"] == "linear"
    assert float(defaults["ALPHA"]) == settings["hybrid_knn_weight"].default


@pytest.fixture
def orchestrator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Provide ``run_all`` pointed at a temporary catalog of products ``1`` and ``2``."""
    import run_all

    catalog = tmp_path / "catalog.json"
    catalog.write_text('[{"id": "1"}, {"id": "2"}]', encoding="utf-8")
    monkeypatch.setattr(run_all, "CATALOG_FILE", str(catalog))
    return run_all


def _fake_steps(merged_ids: list[str], fail_merge: bool = False) -> Any:
    def run_command(command: list[str], description: str, exit_on_error: bool = True) -> bool:
        is_merge = "merge_extra_categories" in command[1]
        if is_merge and fail_merge:
            raise RuntimeError("merge failed")
        ids = merged_ids if is_merge else ["1"]
        Path(command[-1]).write_text(json.dumps([{"id": i} for i in ids]), encoding="utf-8")
        return True

    return run_command


def test_rebuild_catalog_always_merges_extra_categories(
    orchestrator: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(orchestrator, "run_command", _fake_steps(["1", "2", "3"]))
    orchestrator.rebuild_catalog()
    assert orchestrator.load_product_ids(orchestrator.CATALOG_FILE) == {"1", "2", "3"}


@pytest.mark.parametrize(
    ("steps", "message"),
    [(_fake_steps(["1"]), "thiếu 1 sản phẩm"), (_fake_steps([], fail_merge=True), "merge failed")],
)
def test_rebuild_catalog_keeps_existing_file_on_loss_or_failure(
    orchestrator: Any, monkeypatch: pytest.MonkeyPatch, steps: Any, message: str
) -> None:
    monkeypatch.setattr(orchestrator, "run_command", steps)
    with pytest.raises(RuntimeError, match=message):
        orchestrator.rebuild_catalog()
    assert orchestrator.load_product_ids(orchestrator.CATALOG_FILE) == {"1", "2"}
    assert not Path(f"{orchestrator.CATALOG_FILE}.staging").exists()
