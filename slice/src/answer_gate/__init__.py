"""Answer-or-abstain gate for a grounded guidance assistant."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from .embed import Embedder, Reranker
from .gate import Action, Decision, Gate, load_policy
from .index import HybridIndex
from .kb import IngestReport, load_kb


def build_gate(
    kb_dir: str | Path,
    today: date | None = None,
    embedder: Embedder | None = None,
    policy_path: str | None = None,
    reranker: Reranker | None | bool = True,
) -> tuple[Gate, IngestReport]:
    """Load the knowledge base, build the index and return a ready gate plus the ingest report.

    `reranker=True` loads the default cross-encoder; pass `None` or `False` to run without one.
    """
    if embedder is None:
        from .embed import MultilingualEmbedder

        embedder = MultilingualEmbedder()
    if reranker is True:
        from .embed import CrossEncoderReranker

        reranker = CrossEncoderReranker()
    chunks, report = load_kb(Path(kb_dir), today or date.today())
    index = HybridIndex(chunks, embedder)
    return Gate(index, load_policy(policy_path), reranker=reranker or None), report


__all__ = ["Action", "Decision", "Gate", "build_gate", "IngestReport"]
