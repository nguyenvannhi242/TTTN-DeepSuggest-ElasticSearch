"""Shared pytest fixtures and lightweight fakes for offline testing."""

from __future__ import annotations

import json
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.es_client import ESClient
from backend.app.main import app, get_es_client

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_PRODUCTS_PATH = REPO_ROOT / "data" / "sample_products.json"
BENCHMARK_QUERIES_PATH = REPO_ROOT / "eval" / "benchmark_queries.json"


class FakeElasticsearchClient:
    """In-memory fake Elasticsearch 8.x client that records every call."""

    def __init__(
        self,
        documents: dict[str, dict[str, Any]] | None = None,
        *,
        ping_result: bool = True,
        ping_error: Exception | None = None,
        search_handler: Callable[..., dict[str, Any]] | None = None,
        index_error: Exception | None = None,
    ) -> None:
        self.documents: dict[str, dict[str, Any]] = {
            str(doc_id): dict(src) for doc_id, src in (documents or {}).items()
        }
        self.ping_result = ping_result
        self.ping_error = ping_error
        self.search_handler = search_handler
        self.index_error = index_error

        self.ping_calls: int = 0
        self.search_calls: list[dict[str, Any]] = []
        self.get_calls: list[dict[str, Any]] = []
        self.index_calls: list[dict[str, Any]] = []
        self.closed: bool = False

    def ping(self) -> bool:
        self.ping_calls += 1
        if self.ping_error is not None:
            raise self.ping_error
        return self.ping_result

    def search(self, **kwargs: Any) -> dict[str, Any]:
        self.search_calls.append(kwargs)
        if self.search_handler is not None:
            return self.search_handler(**kwargs)
        return {
            "hits": {
                "total": {"value": 0},
                "hits": [],
            },
            "aggregations": {},
        }

    def get(self, index: str, id: str, **kwargs: Any) -> dict[str, Any]:
        record = {"index": index, "id": id, **kwargs}
        self.get_calls.append(record)
        if str(id) not in self.documents:
            raise KeyError(f"Document '{id}' not found in index '{index}'")

        source = dict(self.documents[str(id)])
        excludes = kwargs.get("_source_excludes")
        if excludes:
            for field in excludes:
                source.pop(field, None)
        return {
            "_index": index,
            "_id": str(id),
            "_source": source,
        }

    def index(
        self,
        *,
        index: str,
        document: dict[str, Any],
        refresh: bool | str = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        self.index_calls.append(
            {
                "index": index,
                "document": dict(document),
                "refresh": refresh,
                **kwargs,
            }
        )
        if self.index_error is not None:
            raise self.index_error
        return {"result": "created", "_index": index}

    def close(self) -> None:
        self.closed = True


class FakeEmbeddingModel:
    """Deterministic lightweight embedding model stub (no model downloads)."""

    def __init__(self, dim: int = 4, fixed_vector: list[float] | None = None) -> None:
        self.dim = dim
        self.fixed_vector = fixed_vector
        self.encode_calls: list[str] = []

    def encode(self, text: str) -> np.ndarray:
        self.encode_calls.append(text)
        if self.fixed_vector is not None:
            return np.asarray(self.fixed_vector, dtype=np.float32)
        vec = np.zeros(self.dim, dtype=np.float32)
        vec[0] = 1.0
        if self.dim > 1:
            vec[1] = 0.25
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec


class FakeCrossEncoder:
    """Mock sentence-transformers CrossEncoder for deterministic reranker tests."""

    def __init__(
        self,
        scores: list[float] | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self.scores = scores
        self.error = error
        self.predict_calls: list[list[tuple[str, str]]] = []

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        self.predict_calls.append(list(pairs))
        if self.error is not None:
            raise self.error
        if self.scores is not None:
            return list(self.scores)
        return [float(len(pairs) - idx) for idx in range(len(pairs))]


@pytest.fixture(scope="session")
def sample_products() -> list[dict[str, Any]]:
    """Load the committed 50-item sample product dataset."""
    with SAMPLE_PRODUCTS_PATH.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    assert isinstance(data, list) and data
    return data


@pytest.fixture
def es_settings() -> Settings:
    """Isolated runtime settings independent of any local .env overrides."""
    return Settings(
        _env_file=None,
        elasticsearch_host="http://fake-es:9200",
        index_name="products_test",
        click_log_index="click_logs_test",
        model_name="bkai-foundation-models/vietnamese-bi-encoder",
        vector_dim=768,
        use_vi_word_segmentation=False,
        reranker_enabled=False,
        hybrid_rrf_k=60,
        hybrid_bm25_weight=0.45,
        hybrid_knn_weight=0.55,
        click_spam_cooldown_seconds=30,
    )


@pytest.fixture
def fake_es() -> FakeElasticsearchClient:
    """Fresh FakeElasticsearchClient instance per test."""
    return FakeElasticsearchClient()


@pytest.fixture
def fake_embedding_model() -> FakeEmbeddingModel:
    """Fresh deterministic embedding model stub per test."""
    return FakeEmbeddingModel(dim=4)


@pytest.fixture
def fake_cross_encoder() -> FakeCrossEncoder:
    """Fresh deterministic Cross-Encoder stub per test."""
    return FakeCrossEncoder()


@pytest.fixture
def es_client(
    es_settings: Settings,
    fake_es: FakeElasticsearchClient,
    fake_embedding_model: FakeEmbeddingModel,
) -> ESClient:
    """ESClient wired with fake ES transport and fake embedding model."""
    return ESClient(
        settings=es_settings,
        client=fake_es,
        embedding_model=fake_embedding_model,
    )


@pytest.fixture
def test_client(es_client: ESClient) -> Generator[TestClient, None, None]:
    """FastAPI TestClient with dependency overrides & app.state cleanly managed.

    Instantiates ``TestClient(app)`` without entering its lifespan context so
    tests never attempt to ping Elasticsearch or download Hugging Face models.
    """
    previous_state = getattr(app.state, "es_client", None)
    had_state = hasattr(app.state, "es_client")
    previous_override = app.dependency_overrides.get(get_es_client)

    app.state.es_client = es_client
    app.dependency_overrides[get_es_client] = lambda: es_client

    client = TestClient(app)
    try:
        yield client
    finally:
        client.close()
        if previous_override is not None:
            app.dependency_overrides[get_es_client] = previous_override
        else:
            app.dependency_overrides.pop(get_es_client, None)
        if had_state:
            app.state.es_client = previous_state
        elif hasattr(app.state, "es_client"):
            delattr(app.state, "es_client")
