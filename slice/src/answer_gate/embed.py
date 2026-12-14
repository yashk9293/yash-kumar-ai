"""Embedders.

`MultilingualEmbedder` is the real one: a small multilingual sentence model that runs
on CPU through ONNX (no GPU, no PyTorch). `HashingEmbedder` is a dependency-free stand-in
used by the unit tests so they are fast and do not download anything.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Protocol, Sequence

from .text import content_tokens

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class Embedder(Protocol):
    name: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class MultilingualEmbedder:
    """paraphrase-multilingual-MiniLM-L12-v2 via fastembed.

    Chosen for the slice because it is 220 MB, CPU-only, covers 50+ languages in one
    vector space (so a Spanish question can match an English document), and is fast
    enough to re-embed the whole knowledge base in minutes on a laptop. The design doc
    covers the production choice and how we would compare it against bigger models.
    """

    def __init__(self, model: str = DEFAULT_MODEL, cache_dir: str | Path | None = None) -> None:
        from fastembed import TextEmbedding  # imported lazily so tests do not need it

        self.name = model
        cache = cache_dir or Path(__file__).resolve().parents[2] / ".models"
        self._model = TextEmbedding(model, cache_dir=str(cache))

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [list(map(float, v)) for v in self._model.embed(list(texts))]


class HashingEmbedder:
    """Bag-of-words hashed into a fixed vector. Lexical only, but deterministic.

    Good enough for testing the gate's logic, because the tests check *decisions*, not
    ranking quality. Ranking quality is checked by the eval with the real model.
    """

    name = "hashing-bow"

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out = []
        for t in texts:
            v = [0.0] * self.dim
            for tok in content_tokens(t):
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                v[h % self.dim] += 1.0
            out.append(v)
        return out


DEFAULT_RERANKER = "BAAI/bge-reranker-v2-m3-int8"


class Reranker(Protocol):
    name: str

    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


class CrossEncoderReranker:
    """bge-reranker-v2-m3 (int8 ONNX, 570 MB) via fastembed. Returns raw logits.

    A cross-encoder reads the question and the passage together, so it judges relevance
    far better than comparing two separate vectors. It is too slow to run over the whole
    knowledge base, so it only re-scores the top candidates from the hybrid index. Its
    scores are also steadier across questions than cosine similarity, which is why the
    gate's evidence threshold is set on them.
    """

    def __init__(self, model: str = DEFAULT_RERANKER, cache_dir: str | Path | None = None) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.name = model
        cache = cache_dir or Path(__file__).resolve().parents[2] / ".models"
        self._model = TextCrossEncoder(model, cache_dir=str(cache))

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return [float(x) for x in self._model.rerank(query, list(texts))]


class OverlapReranker:
    """Test stand-in: logit grows with the share of question words found in the passage."""

    name = "overlap"

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        q = set(content_tokens(query))
        out = []
        for t in texts:
            share = len(q & set(content_tokens(t))) / (len(q) or 1)
            out.append(12 * share - 6)  # 0% overlap -> -6, 50% -> 0, 100% -> +6
        return out


class BrokenEmbedder:
    """Always fails. Used to test that the gate degrades instead of crashing."""

    name = "broken"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        raise RuntimeError("embedding service unavailable")


class BrokenReranker:
    """Always fails. Used to test the fallback to hybrid scores."""

    name = "broken-reranker"

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        raise RuntimeError("reranker unavailable")
