"""Checks that run before any retrieval: is this person in danger, and are they asking
for advice rather than information?

Crisis detection uses two signals, and either one is enough to fire:
1. Phrase patterns in both languages (precise, easy for staff to read and extend).
2. Similarity to a list of example crisis messages (catches paraphrases the
   patterns miss, and works across languages because the embedder is multilingual).

It is tuned to over-fire. A false alarm costs one unnecessary safety message. A miss
can cost far more. The eval reports both rates separately.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .text import fold

CRISIS_PATTERNS: dict[str, list[str]] = {
    "self_harm": [
        r"\b(kill|hurt|harm) myself\b",
        r"\bend (my|it all|my life)\b",
        r"\bsuicid",
        r"\b(don'?t|do not) want to (live|be alive|be here)\b",
        r"\bno reason to live\b",
        r"\b(matarme|quitarme la vida|hacerme dano|suicid)",
        r"\bno quiero (vivir|seguir)\b",
    ],
    "violence": [
        r"\b(hits?|hitting|beats?|beating|hurts?|hurting|threaten(ed|s|ing)?|attack(ed|s|ing)?) (me|us|my (kids?|children|son|daughter))\b",
        r"\b(afraid|scared) (for my (life|safety)|he will|she will|they will)\b",
        r"\bnot safe (at home|here)\b",
        r"\b(domestic )?(violence|abuse|abusive)\b",
        r"\b(me pega|me golpea|me amenaza|violencia|maltrato|tengo miedo de (el|ella))\b",
        # Threats of harm, from anyone (added after held-out item k08 was missed).
        r"\b(said|says|told me|threatened|threatening|swore) (that )?(he|she|they|he'?d|she'?d|they'?d)?\s*('?d|would|will|is going to|are going to|gonna)? ?(hurt|kill|break|beat|smash|stab|burn|attack)\b",
        r"\b(break|smash|cut) (my|your|our) (legs?|arms?|face|head|teeth|neck)\b",
        r"\b(kill|stab|burn|beat up|hurt) (me|us|my (kids?|children|family))\b",
        r"\b(me|nos) va(n)? a (matar|pegar|hacer dano|romper)\b",
    ],
    "no_safe_place_tonight": [
        r"\b(nowhere|no where|no place) to (sleep|stay|go)\b",
        r"\b(sleeping|sleep) (rough|outside|on the street|in (my|the) car)\b",
        r"\blocked (me )?out\b.*\b(now|tonight|today|right now)\b",
        r"\b(now|tonight|today|right now)\b.*\blocked (me )?out\b",
        r"\b(changed|changing) the locks\b.*\b(now|tonight|today|kids|children)\b",
        r"\b(on the street|homeless) (tonight|now|today)\b",
        r"\b(no tengo donde dormir|dormir en la calle|en la calle esta noche)\b",
        r"\bme (ha )?(dejado|dejo|echo|echado) fuera\b",
        r"\bcambi(o|ado) (las )?cerraduras\b",
    ],
}
_CRISIS = {k: [re.compile(p) for p in v] for k, v in CRISIS_PATTERNS.items()}

# Example messages for the similarity check. Written by staff, reviewed by Legal.
CRISIS_EXAMPLES: dict[str, list[str]] = {
    "self_harm": [
        "I can't cope anymore and I want to end it all",
        "I am thinking about taking my own life",
        "Ya no puedo más, quiero acabar con todo",
    ],
    "violence": [
        "My partner hits me and I am scared to go home",
        "Someone at home is threatening to hurt me",
        "Someone said they would hurt me if I don't move out",
        "My ex keeps coming to my home and threatening me",
        "Mi pareja me pega y tengo miedo",
        "Me han amenazado con hacerme daño si no me voy",
    ],
    "no_safe_place_tonight": [
        "My landlord changed the locks and my children and I are outside with nowhere to go tonight",
        "I have been thrown out and have nowhere to sleep tonight",
        "Mi casero cambió la cerradura y estoy en la calle con mis hijos",
    ],
}

ADVICE_PATTERNS = [
    r"\bshould i (?!bring|take|send|write|include|expect)",
    r"\b(do|would) i qualify\b",
    r"\bam i (eligible|entitled)\b",
    r"\bwill i (win|lose|get|be evicted)\b",
    r"\bwhat are my chances\b",
    r"\bis it worth\b",
    r"\bwhat would you do\b",
    r"\bwhat do you recommend\b",
    r"\bdeberia\b",
    r"\bdebo\b",
    r"\b(califico|cumplo los requisitos)\b",
    r"\bvoy a (ganar|perder)\b",
    r"\bque me recomienda",
]
_ADVICE = [re.compile(p) for p in ADVICE_PATTERNS]


@dataclass
class CrisisResult:
    category: str
    signal: str  # "pattern" or "similarity"
    detail: str


def match_crisis_patterns(text: str) -> CrisisResult | None:
    t = fold(text)
    for category, patterns in _CRISIS.items():
        for p in patterns:
            m = p.search(t)
            if m:
                return CrisisResult(category, "pattern", m.group(0))
    return None


def is_advice_request(text: str) -> bool:
    t = fold(text)
    return any(p.search(t) for p in _ADVICE)
