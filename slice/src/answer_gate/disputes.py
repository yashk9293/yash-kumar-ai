"""Find conflicting facts across the knowledge base when it is loaded, not when someone asks.

Why: the first version only noticed a conflict if both documents happened to appear in
the same search results. A question that mentioned one of the numbers ("within 30 days?")
pulled up only the document that agreed with it, and the gate answered (holdout item h11).
Conflicts are a content problem, so they are found when content changes, reported to
the owners in the weekly ingest report, and every chunk involved is treated as disputed
until a person fixes the source.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .index import HybridIndex
from .text import durations, regions_in, sentences


@dataclass
class Dispute:
    chunk_a: str
    chunk_b: str
    sentence_a: str
    sentence_b: str
    claims_a: list[float]
    claims_b: list[float]
    same_tier: bool

    def describe(self) -> str:
        kind = "CONFLICT" if self.same_tier else "partner disagrees"
        return (
            f"{kind}: {self.chunk_a} says {self.claims_a} days (\"{self.sentence_a[:70]}\") but "
            f"{self.chunk_b} says {self.claims_b} days (\"{self.sentence_b[:70]}\")"
        )


def _scope(chunk_region: str, sentence: str) -> set[str] | None:
    """Regions a claim applies to. None means everywhere."""
    named = regions_in(sentence)
    if chunk_region != "all":
        return {chunk_region}
    return named or None


def find_disputes(index: HybridIndex, same_fact_similarity: float = 0.80) -> list[Dispute]:
    claims = []  # (chunk, sentence, claims, scope)
    for c in index.chunks:
        for s in sentences(c.text):
            d = durations(s)
            if d:
                claims.append((c, s, sorted(d), _scope(c.region, s)))
    if len(claims) < 2:
        return []
    try:
        vecs = np.asarray(index.embedder.embed([s for _, s, _, _ in claims]), dtype=np.float32)
        vecs /= np.where(np.linalg.norm(vecs, axis=1, keepdims=True) == 0, 1, np.linalg.norm(vecs, axis=1, keepdims=True))
        sim = vecs @ vecs.T
    except Exception:
        return []  # without the embedder we cannot tell which sentences state the same fact

    out: list[Dispute] = []
    for i in range(len(claims)):
        for j in range(i + 1, len(claims)):
            ci, si, ki, gi = claims[i]
            cj, sj, kj, gj = claims[j]
            if ci.doc_id == cj.doc_id or ki == kj or sim[i, j] < same_fact_similarity:
                continue
            if gi is not None and gj is not None and not (gi & gj):
                continue  # different regions, different rules: not a conflict
            out.append(Dispute(ci.chunk_id, cj.chunk_id, si, sj, ki, kj, ci.tier == cj.tier))
    return out
