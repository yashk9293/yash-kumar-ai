"""Small text helpers shared by ingestion, retrieval and the gate.

Everything here is deliberately simple and deterministic. If one of these helpers
gets something wrong, the error should be visible in a test, not hidden inside a model.
"""

from __future__ import annotations

import re
import unicodedata

REGIONS = ("northvale", "southmere", "westbrook", "eastport")

_WORD = re.compile(r"[a-z0-9]+")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z¿¡ÁÉÍÓÚÑ0-9])")

# Small stop-word lists. They do two jobs: language detection, and keeping BM25 from
# matching on "the" or "de". They are not meant to be complete.
EN_STOP = set(
    "a an the and or of to in on for is are was be been it this that i my me you your "
    "we our they their do does did have has had can could will would should what how "
    "when where who why if not no from with by at as about".split()
)
ES_STOP = set(
    "el la los las un una unos unas y o de del al en por para con sin es son fue ser "
    "que qué como cómo cuando cuándo donde dónde quien mi mis me tu su sus nos lo le les "
    "se si no ya hay tengo tiene puedo puede debo".split()
)


def fold(text: str) -> str:
    """Lowercase and strip accents, so 'días' matches 'dias' and 'Formulario' matches 'formulario'."""
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def tokens(text: str) -> list[str]:
    return _WORD.findall(fold(text))


def content_tokens(text: str) -> list[str]:
    stop = EN_STOP | {fold(w) for w in ES_STOP}
    return [t for t in tokens(text) if t not in stop and len(t) > 1]


def detect_language(text: str) -> str:
    """Return 'es' or 'en'. Defaults to 'en' when unsure.

    A stop-word vote is enough for two languages at launch. A third language would
    need a real language-ID model (see design doc, section on languages).
    """
    if any(ch in text for ch in "¿¡ñÑ"):
        return "es"
    toks = tokens(text)
    es_stop = {fold(w) for w in ES_STOP}
    es = sum(t in es_stop for t in toks)
    en = sum(t in EN_STOP for t in toks)
    return "es" if es > en else "en"


def sentences(text: str) -> list[str]:
    out: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = " ".join(para.split())
        if not para:
            continue
        out.extend(s.strip() for s in _SENT_SPLIT.split(para) if s.strip())
    return out


def regions_in(text: str) -> set[str]:
    folded = fold(text)
    return {r for r in REGIONS if re.search(rf"\b{r}\b", folded)}


_DURATION = re.compile(
    r"\b(\d{1,3})\s*(?:working\s+)?(days?|d[ií]as?|hours?|horas?|weeks?|semanas?|months?|mes(?:es)?)\b",
    re.IGNORECASE,
)
# "4 to 8 weeks", "between 4 and 8 weeks", "de 4 a 8 semanas", "entre 4 y 8 semanas": the first number shares the unit.
_RANGE_START = re.compile(r"\b(\d{1,3})\s*(?:to|and|-|–|a|y)\s*(?=\d{1,3}\s*(?:working\s+)?(days?|d[ií]as?|hours?|horas?|weeks?|semanas?|months?|mes(?:es)?)\b)", re.IGNORECASE)
_UNIT_DAYS = {"day": 1, "dia": 1, "hour": 1 / 24, "hora": 1 / 24, "week": 7, "semana": 7, "month": 30, "mes": 30}


def durations(text: str) -> set[float]:
    """Every duration in the text, converted to days. '21 days' -> 21, '24 hours' -> 1, '2 meses' -> 60, '4 to 8 weeks' -> 28 and 56."""
    out: set[float] = set()
    folded = fold(text)
    for num, unit in _RANGE_START.findall(folded) + _DURATION.findall(folded):
        unit = unit.rstrip("s")
        if unit == "mese":
            unit = "mes"
        out.add(float(round(int(num) * _UNIT_DAYS[unit], 3)))
    return out
