"""Hybrid index: BM25 (exact words) + dense vectors (meaning), fused with reciprocal rank fusion.

Why both: guidance material is full of exact identifiers (Form R2, HF1, region names) that
dense models blur together, and people describe their situation in words that never appear
in the documents, which BM25 misses. Each catches the other's failures. RRF needs no score
calibration between the two, which matters because BM25 scores are not comparable across
queries.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi

from .embed import Embedder
from .kb import Chunk
from .text import content_tokens

log = logging.getLogger(__name__)

RRF_K = 60  # standard constant from Cormack et al. (2009)


def chunk_index_text(c: Chunk) -> str:
    return f"{c.title}. {c.heading}. {c.text}" if c.heading else f"{c.title}. {c.text}"


@dataclass
class Hit:
    chunk: Chunk
    rrf: float
    dense: float  # cosine similarity, 0 if dense search was unavailable
    bm25: float
    lexical_overlap: int  # number of distinct query content words found in the chunk
    rerank: float | None = None  # cross-encoder logit, set by the gate when the reranker runs


class HybridIndex:
    def __init__(self, chunks: list[Chunk], embedder: Embedder) -> None:
        # Only eligible chunks are searchable. Ineligible ones never reach a user, so there
        # is no reason to rank them; they are kept in `held_back` for staff reports.
        self.chunks = [c for c in chunks if c.eligible]
        self.held_back = [c for c in chunks if not c.eligible]
        self.embedder = embedder
        self._tok = [set(content_tokens(chunk_index_text(c))) for c in self.chunks]
        # An empty knowledge base must not crash the service: crisis replies still have to work.
        self._bm25 = BM25Okapi([content_tokens(chunk_index_text(c)) or ["_"] for c in self.chunks]) if self.chunks else None
        self.vectors: np.ndarray | None
        if not self.chunks:
            self.vectors = None
            return
        try:
            vecs = np.asarray(embedder.embed([chunk_index_text(c) for c in self.chunks]), dtype=np.float32)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            self.vectors = vecs / np.where(norms == 0, 1, norms)
        except Exception as e:  # the index still works lexically
            log.warning("dense index unavailable: %s", e)
            self.vectors = None

    def embed_query(self, query: str) -> np.ndarray | None:
        if self.vectors is None:
            return None
        try:
            q = np.asarray(self.embedder.embed([query])[0], dtype=np.float32)
        except Exception as e:
            log.warning("query embedding failed, falling back to lexical only: %s", e)
            return None
        n = np.linalg.norm(q)
        return q / n if n else q

    def search(self, query: str, k: int = 8) -> tuple[list[Hit], bool]:
        """Return (hits, degraded). `degraded` is True when only BM25 was available."""
        if not self.chunks:
            return [], False
        q_tokens = content_tokens(query)
        bm25 = np.asarray(self._bm25.get_scores(q_tokens)) if q_tokens else np.zeros(len(self.chunks))
        qv = self.embed_query(query)
        degraded = qv is None
        dense = (self.vectors @ qv) if qv is not None else np.zeros(len(self.chunks))

        rrf = np.zeros(len(self.chunks))
        for scores, active in ((bm25, bool(q_tokens)), (dense, not degraded)):
            if not active:
                continue
            order = np.argsort(-scores, kind="stable")
            for rank, idx in enumerate(order):
                if scores[idx] > 0:
                    rrf[idx] += 1.0 / (RRF_K + rank + 1)

        qset = set(q_tokens)
        order = np.argsort(-rrf, kind="stable")[:k]
        hits = [
            Hit(
                chunk=self.chunks[i],
                rrf=float(rrf[i]),
                dense=float(dense[i]),
                bm25=float(bm25[i]),
                lexical_overlap=len(qset & self._tok[i]),
            )
            for i in order
            if rrf[i] > 0
        ]
        return hits, degraded

    def sentence_similarity(self, query: str, sentences: list[str]) -> list[float]:
        """Cosine between the query and each sentence. Lexical fallback if dense is down."""
        if not sentences:
            return []
        qv = self.embed_query(query)
        if qv is not None:
            try:
                sv = np.asarray(self.embedder.embed(sentences), dtype=np.float32)
                sv = sv / np.where(np.linalg.norm(sv, axis=1, keepdims=True) == 0, 1, np.linalg.norm(sv, axis=1, keepdims=True))
                return [float(x) for x in sv @ qv]
            except Exception:
                pass
        q = set(content_tokens(query))
        return [len(q & set(content_tokens(s))) / (len(q) or 1) for s in sentences]

    def pair_similarity(self, a: str, b: str) -> float:
        try:
            va, vb = np.asarray(self.embedder.embed([a, b]), dtype=np.float32)
            return float(va @ vb / ((np.linalg.norm(va) * np.linalg.norm(vb)) or 1))
        except Exception:
            sa, sb = set(content_tokens(a)), set(content_tokens(b))
            return len(sa & sb) / (len(sa | sb) or 1)
