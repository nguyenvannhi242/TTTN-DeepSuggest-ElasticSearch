"""Optional Cross-Encoder reranker for two-stage hybrid search."""

from __future__ import annotations

import logging
from typing import Any

from .fusion import build_match_explanation

logger = logging.getLogger(__name__)

_MAX_DESC_CHARS = 400


def _build_document_text(product: dict[str, Any]) -> str:
    """Format a compact text representation of a product for cross-encoding."""
    name = str(product.get("name") or "").strip()
    category = str(product.get("category") or "").strip()
    description = " ".join(str(product.get("description") or "").split())
    short_desc = description[:_MAX_DESC_CHARS].strip()

    parts = [part for part in (name, category, short_desc) if part]
    return ". ".join(parts)


class CrossEncoderReranker:
    """Lazy-loaded Cross-Encoder wrapper with graceful fallback when disabled."""

    def __init__(self, model_name: str, enabled: bool = False, device: str = "cpu") -> None:
        """Configure the reranker without downloading or loading weights yet."""
        self.model_name = model_name
        self.enabled = enabled
        self.device = device
        self.model: Any = None
        self.is_ready: bool = False

    def load(self) -> bool:
        """Load the Cross-Encoder model if ``enabled`` is True.

        Returns ``True`` when the model is ready for inference, ``False`` otherwise.
        """
        if not self.enabled:
            logger.info("Cross-Encoder reranker is disabled; skipping model load.")
            self.is_ready = False
            return False

        try:
            from sentence_transformers import CrossEncoder

            self.model = CrossEncoder(self.model_name, device=self.device)
            self.is_ready = True
            logger.info("Loaded Cross-Encoder reranker '%s' on %s.", self.model_name, self.device)
            return True
        except Exception as exc:
            logger.warning(
                "Failed to load Cross-Encoder reranker '%s': %s. Reranking will be disabled.",
                self.model_name,
                exc,
            )
            self.model = None
            self.is_ready = False
            return False

    def rerank(
        self,
        query: str,
        hits: list[dict[str, Any]],
        top_k: int = 20,
    ) -> list[dict[str, Any]]:
        """Score and re-order candidate hits against ``query``.

        If the reranker is not ready, ``hits[:top_k]`` is returned untouched.
        """
        if top_k <= 0:
            return []
        if not self.is_ready or self.model is None or not hits or not (query or "").strip():
            return list(hits[:top_k])

        pairs = [(query, _build_document_text(hit.get("product") or {})) for hit in hits]
        try:
            raw_scores = self.model.predict(pairs)
        except Exception as exc:
            logger.warning("Cross-Encoder prediction failed: %s. Falling back to fusion order.", exc)
            return list(hits[:top_k])

        reranked_hits: list[dict[str, Any]] = []
        for hit, raw_score in zip(hits, raw_scores, strict=False):
            score_val = float(raw_score)
            updated = dict(hit)
            updated["rerank_score"] = score_val
            updated["score"] = score_val
            updated["explanation"] = build_match_explanation(
                updated.get("bm25_rank"),
                updated.get("knn_rank"),
                rerank_score=score_val,
            )
            reranked_hits.append(updated)

        reranked_hits.sort(key=lambda item: (-item["score"], str(item.get("_id", ""))))
        return reranked_hits[:top_k]
