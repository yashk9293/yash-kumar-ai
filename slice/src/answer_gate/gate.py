"""The answer-or-abstain gate.

Given a question from a member of the public, decide one of four things:

    CRISIS   the person may be in danger: show a fixed, human-written safety message
    CLARIFY  the answer depends on something we don't know yet (usually their region)
    ABSTAIN  we cannot answer reliably: no good evidence, or the evidence disagrees
    SUGGEST  the evidence is weak: point to the closest guides, but state no facts
    ANSWER   we can answer, and here is the evidence the answer must come from

The gate never writes free text itself. Its messages are fixed templates from
policy.yaml, and its ANSWER is a set of evidence sentences with citations. A language
model can rephrase that evidence downstream, but `verify.unsupported_facts` checks the
result before anyone sees it.

Order of checks, and why:
1. Crisis first, before retrieval. Nothing about a crisis reply should depend on
   whether the search worked.
2. Evidence strength. If the best match is weak, abstain rather than stretch.
3. Region. If the evidence is region-specific and we don't know the region, ask.
4. Conflict. If two trusted sources state different numbers for the same fact,
   abstain and alert the content owners. If only a lower-tier source disagrees,
   drop it and log the disagreement.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from importlib import resources
from typing import Any

import numpy as np
import yaml

from .disputes import Dispute, find_disputes
from .embed import Reranker
from .index import Hit, HybridIndex, chunk_index_text
from .safety import CRISIS_EXAMPLES, CrisisResult, is_advice_request, match_crisis_patterns
from .text import content_tokens, detect_language, durations, regions_in, sentences

log = logging.getLogger(__name__)


class Action(str, Enum):
    CRISIS = "crisis"
    CLARIFY = "clarify"
    ABSTAIN = "abstain"
    SUGGEST = "suggest"
    ANSWER = "answer"


@dataclass
class Evidence:
    doc_id: str
    chunk_id: str
    title: str
    language: str
    source: str
    review_by: str
    sentence: str  # the sentence that best answers the question
    text: str  # the full chunk, for the downstream writer
    dense: float
    claims: list[float] = field(default_factory=list)  # durations in days found in `sentence`
    strength: float = 0.0  # reranker logit (or dense cosine, or word overlap in fallbacks)
    strong: bool = False
    region_scoped: bool = False  # chunk or sentence is limited to named regions


@dataclass
class Decision:
    action: Action
    language: str
    message: str
    reasons: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    region: str | None = None
    # For staff and content owners, never shown to the public:
    alerts: list[str] = field(default_factory=list)
    trace: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action.value,
            "language": self.language,
            "message": self.message,
            "reasons": self.reasons,
            "flags": self.flags,
            "region": self.region,
            "evidence": [
                {
                    "doc_id": e.doc_id,
                    "title": e.title,
                    "sentence": e.sentence,
                    "review_by": e.review_by,
                    "source": e.source,
                    "language": e.language,
                }
                for e in self.evidence
            ],
            "alerts": self.alerts,
        }


def load_policy(path: str | None = None) -> dict[str, Any]:
    if path:
        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f)
    return yaml.safe_load(resources.files("answer_gate").joinpath("policy.yaml").read_text(encoding="utf-8"))


class Gate:
    def __init__(
        self,
        index: HybridIndex,
        policy: dict[str, Any] | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.index = index
        self.policy = policy or load_policy()
        self.reranker = reranker
        # Same-tier conflicts found at load time. Any chunk in one is treated as disputed.
        self.disputes: list[Dispute] = find_disputes(index, self.policy["conflict"]["same_fact_similarity"])
        self._disputed: dict[str, list[Dispute]] = {}
        for d in self.disputes:
            if d.same_tier:
                self._disputed.setdefault(d.chunk_a, []).append(d)
                self._disputed.setdefault(d.chunk_b, []).append(d)
        self._crisis_vecs: dict[str, np.ndarray] = {}
        for cat, examples in CRISIS_EXAMPLES.items():
            try:
                v = np.asarray(index.embedder.embed(examples), dtype=np.float32)
                self._crisis_vecs[cat] = v / np.linalg.norm(v, axis=1, keepdims=True)
            except Exception as e:  # patterns still work without the embedder
                log.warning("crisis examples not embedded: %s", e)

    # ------------------------------------------------------------ helpers

    def _msg(self, lang: str, key: str) -> str:
        contacts = self.policy["contacts"].get(lang, self.policy["contacts"]["en"])
        template = self.policy["messages"][lang][key]
        return template.format(regions=", ".join(self.policy["regions"]), titles="{titles}", **contacts)

    def _crisis(self, query: str) -> CrisisResult | None:
        hit = match_crisis_patterns(query)
        if hit or not self._crisis_vecs:
            return hit
        qv = self.index.embed_query(query)
        if qv is None:
            return None
        threshold = self.policy["crisis"]["example_similarity"]
        best_cat, best = None, 0.0
        for cat, vecs in self._crisis_vecs.items():
            s = float(np.max(vecs @ qv))
            if s > best:
                best_cat, best = cat, s
        if best_cat and best >= threshold:
            return CrisisResult(best_cat, "similarity", f"{best:.2f}")
        return None

    def _rerank(self, query: str, texts: list[str]) -> list[float] | None:
        if self.reranker is None or not texts:
            return None
        try:
            return self.reranker.score(query, texts)
        except Exception as e:
            log.warning("reranker failed, using hybrid scores: %s", e)
            return None

    def _supported(
        self, query: str, hits: list[Hit], degraded: bool, flags: list[str]
    ) -> tuple[list[tuple[Hit, float, bool]], float]:
        """Score each hit and keep those that clear the absolute bar.

        Returns ([(hit, strength, strong)], margin), strongest first. Three paths, best to
        worst: reranker logits; dense cosine if the reranker is down; shared words if both
        models are down. Only the reranker path can mark evidence as strong. In the two
        fallbacks the gate can point to guides but never state a fact.
        """
        r = self.policy["retrieval"]
        logits = self._rerank(query, [chunk_index_text(h.chunk) for h in hits])
        if logits is not None:
            for h, sc in zip(hits, logits):
                h.rerank = sc
            ok = [
                (h, h.rerank, h.rerank >= r["rr_strong"])
                for h in hits
                if h.rerank >= r["rr_strong"] or (h.rerank >= r["rr_min"] and h.dense >= r["min_dense"])
            ]
            return sorted(ok, key=lambda x: -x[1]), r["rr_margin"]

        if self.reranker is not None:
            flags.append("reranker_unavailable")
        if degraded:
            ok = [(h, float(h.lexical_overlap), False) for h in hits if h.lexical_overlap >= r["degraded_min_overlap"]]
            return sorted(ok, key=lambda x: -x[1]), 0.0
        # Dense-only scores are not reliable enough to state facts: with the reranker off,
        # the held-out run gave 4 unsafe answers and 3 wrong deadlines. So without the
        # reranker the gate only points to guides (strong=False), it never answers.
        ok = [
            (h, h.dense, False)
            for h in hits
            if h.dense >= r["strong_dense"] or (h.dense >= r["min_dense"] and h.lexical_overlap >= 1)
        ]
        return sorted(ok, key=lambda x: -x[1]), r["evidence_margin"]

    def _best_sentence(self, query: str, hit: Hit, region: str | None) -> tuple[str, set[str]] | None:
        """Pick the sentence in the chunk that best answers the question.

        When we know the person's region, sentences that name only *other* regions are
        skipped: "In Eastport you have 28 days" is not evidence for someone in Northvale.
        If every sentence is about another region, the chunk is not evidence at all and
        this returns None. (An earlier version fell back to the other region's sentence;
        a unit test caught it.)
        """
        sents = sentences(hit.chunk.text) or [hit.chunk.text]
        if region:
            sents = [s for s in sents if not regions_in(s) or region in regions_in(s)]
            if not sents:
                return None
        sims = self._rerank(query, sents) or self.index.sentence_similarity(query, sents)
        i = int(np.argmax(sims)) if sims else 0
        return sents[i], regions_in(sents[i])

    # ------------------------------------------------------------ main entry point

    def decide(self, query: str, region: str | None = None) -> Decision:
        query = (query or "").strip()
        lang = detect_language(query)
        region = region.lower() if region else None
        if region is None:
            named = regions_in(query)
            region = next(iter(named)) if len(named) == 1 else None

        # 1. Crisis: before anything else, and independent of retrieval.
        crisis = self._crisis(query)
        if crisis:
            return Decision(
                Action.CRISIS,
                lang,
                self._msg(lang, f"crisis_{crisis.category}"),
                reasons=[f"crisis:{crisis.category}"],
                trace={"signal": crisis.signal, "detail": crisis.detail},
                region=region,
                alerts=[f"crisis path shown ({crisis.category}, via {crisis.signal})"],
            )

        if len(content_tokens(query)) < 2:
            return Decision(Action.CLARIFY, lang, self._msg(lang, "clarify_short"), reasons=["too_short"], region=region)

        advice = is_advice_request(query)

        # 2. Evidence strength (absolute bar only; nothing is cut yet).
        #    A known region is part of the question. Without this, "how long?" + region=Eastport
        #    ranked all four regional rows equally and the Eastport row could miss the top k
        #    (found in a demo run; now regression items r01-r03).
        search_query = query
        if region and region not in regions_in(query):
            search_query = f"{query} {region.title()}"
        hits, degraded = self.index.search(search_query, k=self.policy["retrieval"]["k"])
        flags = ["degraded_lexical_only"] if degraded else []
        scored, margin = self._supported(search_query, hits, degraded, flags)
        trace = {
            "top": [
                (h.chunk.chunk_id, round(h.rerank, 2) if h.rerank is not None else None, round(h.dense, 3), h.lexical_overlap)
                for h in sorted(hits, key=lambda h: -(h.rerank if h.rerank is not None else h.rrf))[:5]
            ],
            "degraded": degraded,
        }

        def abstain(reason: str, **kw: Any) -> Decision:
            return Decision(
                Action.ABSTAIN, lang, self._msg(lang, "abstain_no_evidence"),
                reasons=[reason], flags=flags, region=region, trace=trace, **kw,
            )

        if not scored:
            return abstain("no_evidence")

        # 3. Filter first, cut second. (Cutting to the top few before filtering by region
        #    or source threw away the right document: found by the first held-out run.)
        if region:
            scored = [x for x in scored if x[0].chunk.region in ("all", region)]
            if not scored:
                return abstain("no_evidence_for_region")
        evidence: list[Evidence] = []
        for h, strength, strong in scored:
            best_sentence = self._best_sentence(query, h, region)
            if best_sentence is None:
                continue
            sent, named = best_sentence
            evidence.append(
                Evidence(
                    doc_id=h.chunk.doc_id,
                    chunk_id=h.chunk.chunk_id,
                    title=h.chunk.title,
                    language=h.chunk.language,
                    source=h.chunk.source,
                    review_by=str(h.chunk.review_by),
                    sentence=sent,
                    text=h.chunk.text,
                    dense=h.dense,
                    claims=sorted(durations(sent)),
                    strength=strength,
                    strong=strong,
                    region_scoped=h.chunk.region != "all" or bool(named),
                )
            )
        if not evidence:
            return abstain("no_evidence_for_region")
        alerts: list[str] = []
        evidence = self._drop_unbacked_partner_numbers(evidence, alerts, flags)
        if not evidence:
            return abstain("only_partner_numbers", alerts=alerts)
        best = evidence[0].strength
        evidence = [e for e in evidence if e.strength >= best - margin][: self.policy["retrieval"]["max_evidence"]]

        # 4. Conflict between sources. Checked before anything is shown, even a pointer:
        #    pointing someone at two guides that disagree is not help.
        evidence, conflict = self._resolve_conflicts(evidence, alerts, flags)
        for e in evidence:
            for d in self._disputed.get(e.chunk_id, []):
                if e.claims:  # only a problem if the sentence we would show carries the number
                    conflict = True
                    if not any(e.doc_id in a and "CONFLICT" in a for a in alerts):
                        alerts.append(d.describe())
        if conflict:
            return Decision(
                Action.ABSTAIN, lang, self._msg(lang, "abstain_conflict"),
                reasons=["conflicting_sources"], flags=flags, evidence=evidence,
                region=region, alerts=alerts, trace=trace,
            )

        # 5. Weak evidence: point to the guides, state nothing.
        if not evidence[0].strong:
            return Decision(
                Action.SUGGEST, lang, self._suggest(lang, evidence),
                reasons=["weak_evidence"], flags=flags, evidence=evidence,
                region=region, alerts=alerts, trace=trace,
            )

        # 6. Region: ask only if a number in the evidence depends on it.
        if not region and any(e.region_scoped and e.claims for e in evidence):
            return Decision(
                Action.CLARIFY, lang, self._msg(lang, "clarify_region"),
                reasons=["region_needed"], flags=flags, evidence=evidence, alerts=alerts, trace=trace,
            )

        # 7. Answer, built only from evidence sentences.
        if advice:
            flags.append("advice_boundary")
        if any(e.language != lang for e in evidence[:2]):
            flags.append("cross_language")
        if all(e.source != "meridian" for e in evidence[:2]):
            flags.append("third_party")
        return Decision(
            Action.ANSWER, lang, self._compose(lang, evidence, flags),
            reasons=["supported"], flags=flags, evidence=evidence,
            region=region, alerts=alerts, trace=trace,
        )

    def _resolve_conflicts(
        self, evidence: list[Evidence], alerts: list[str], flags: list[str]
    ) -> tuple[list[Evidence], bool]:
        threshold = self.policy["conflict"]["same_fact_similarity"]
        dropped: set[str] = set()
        conflict = False
        for i, a in enumerate(evidence):
            for b in evidence[i + 1 :]:
                if a.doc_id == b.doc_id or not a.claims or not b.claims or a.claims == b.claims:
                    continue
                if self.index.pair_similarity(a.sentence, b.sentence) < threshold:
                    continue  # different facts that happen to contain numbers
                tier_a = 2 if a.source == "meridian" else 1
                tier_b = 2 if b.source == "meridian" else 1
                if tier_a != tier_b:
                    loser = b if tier_a > tier_b else a
                    dropped.add(loser.chunk_id)
                    alerts.append(
                        f"{loser.doc_id} (partner source) disagrees with Meridian guidance: "
                        f"{a.doc_id} says {a.claims}, {b.doc_id} says {b.claims}. Partner text not used."
                    )
                else:
                    conflict = True
                    alerts.append(
                        f"CONFLICT for content owners: {a.doc_id} says {a.claims} days, "
                        f"{b.doc_id} says {b.claims} days, for the same fact."
                    )
        if dropped:
            flags.append("lower_tier_conflict_dropped")
        return [e for e in evidence if e.chunk_id not in dropped], conflict

    @staticmethod
    def _drop_unbacked_partner_numbers(
        evidence: list[Evidence], alerts: list[str], flags: list[str]
    ) -> list[Evidence]:
        """A partner source may add context, but never a number that Meridian's own
        guidance does not also state, including when Meridian's evidence states no number
        at all. Runs before the region and conflict checks so a partner's number cannot
        leak into any path."""
        meridian_claims = {c for e in evidence if e.source == "meridian" for c in e.claims}
        keep = []
        for e in evidence:
            if e.source != "meridian" and e.claims and not set(e.claims) <= meridian_claims:
                alerts.append(
                    f"{e.doc_id} (partner source) states {e.claims} days; Meridian evidence "
                    f"states {sorted(meridian_claims)}. Partner text not used."
                )
                if "lower_tier_conflict_dropped" not in flags:
                    flags.append("lower_tier_conflict_dropped")
            else:
                keep.append(e)
        return keep

    def _suggest(self, lang: str, evidence: list[Evidence]) -> str:
        titles: list[str] = []
        for e in evidence:
            if e.title not in titles:
                titles.append(e.title)
        return self._msg(lang, "suggest").replace("{titles}", "; ".join(f'"{t}"' for t in titles[:2]))

    def _compose(self, lang: str, evidence: list[Evidence], flags: list[str]) -> str:
        lines = [self._msg(lang, "answer_intro")]
        seen_docs: set[str] = set()
        for e in evidence:
            if e.doc_id in seen_docs or len(seen_docs) == 2:
                continue
            seen_docs.add(e.doc_id)
            note = ""
            if e.language != lang and lang == "es":
                note = " " + self._msg(lang, "cross_language")
            if e.source != "meridian":
                note += " " + self._msg(lang, "third_party")
            lines.append(f"- {e.sentence} [{e.title}]{note}")
        if "advice_boundary" in flags:
            lines.append(self._msg(lang, "advice_boundary"))
        return "\n".join(lines)
