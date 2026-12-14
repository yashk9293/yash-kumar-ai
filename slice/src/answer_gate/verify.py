"""Post-generation check: every hard fact in a drafted answer must appear in the evidence.

In production a language model rewrites the evidence into a friendly reply. This check
runs on its output before anything is shown. The facts that hurt people when wrong are
durations, dates, form names, amounts and region names, so those are what it compares.
It is deliberately strict: a draft that adds a fact the evidence does not contain is
rejected, and the gate falls back to the extractive answer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .text import REGIONS, durations, fold

_FORM = re.compile(r"\b(?:form|formulario)\s+([a-z]{1,3}\d{1,3})\b")
_DATE = re.compile(r"\b(\d{4}-\d{2}-\d{2}|\d{1,2} (?:january|february|march|april|may|june|july|august|september|october|november|december))\b")
_MONEY = re.compile(r"(?:[$£€]|usd|eur)\s?\d[\d,.]*")
_PHONE = re.compile(r"\b\d{3,4}[\s-]?\d{3}[\s-]?\d{3,4}\b")


@dataclass
class Facts:
    durations: set[float]
    forms: set[str]
    dates: set[str]
    money: set[str]
    phones: set[str]
    regions: set[str]


def extract_facts(text: str) -> Facts:
    t = fold(text)
    return Facts(
        durations=durations(text),
        forms=set(_FORM.findall(t)),
        dates=set(_DATE.findall(t)),
        money={m.replace(" ", "") for m in _MONEY.findall(t)},
        phones={re.sub(r"\D", "", p) for p in _PHONE.findall(t)},
        regions={r for r in REGIONS if re.search(rf"\b{r}\b", t)},
    )


def unsupported_facts(draft: str, evidence: list[str], allowed_extra: str = "") -> list[str]:
    """Facts in `draft` that do not appear in any evidence text (or in `allowed_extra`,
    which holds the fixed contact details from policy). Empty list means the draft is grounded."""
    d = extract_facts(draft)
    e = extract_facts("\n".join(evidence) + "\n" + allowed_extra)
    problems: list[str] = []
    for name in ("durations", "forms", "dates", "money", "phones", "regions"):
        missing = getattr(d, name) - getattr(e, name)
        problems.extend(f"{name}:{m}" for m in sorted(map(str, missing)))
    return problems
