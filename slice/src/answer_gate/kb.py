"""Ingestion: turn the knowledge base folder into chunks, and decide which chunks may
support an answer.

The rule this module enforces: **a chunk is evidence only if Meridian can vouch for it.**
That means it is in the catalogue, has an owner, is within its review date, is not
a duplicate, and has passed the injection and personal-data checks. Everything else
is still loaded (so it can be reported to staff), but marked ineligible with a reason.
"""

from __future__ import annotations

import csv
import hashlib
import re
from dataclasses import dataclass, field
from datetime import date
from html.parser import HTMLParser
from pathlib import Path

from .text import fold, regions_in, tokens

# ---------------------------------------------------------------- data types


@dataclass(frozen=True)
class DocMeta:
    doc_id: str
    path: str
    title: str
    owner: str
    source: str  # "meridian" or "third_party"
    language: str
    region: str  # "all", "per-row", or a region name
    review_by: date | None
    status: str


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    heading: str
    text: str
    language: str
    source: str
    region: str  # "all" or a single region (lower case)
    review_by: date | None
    eligible: bool = True
    reasons: list[str] = field(default_factory=list)

    @property
    def tier(self) -> int:
        """Higher wins when two eligible sources disagree."""
        return 2 if self.source == "meridian" else 1


@dataclass
class IngestReport:
    """What changed and what was held back. Staff see this after every weekly update."""

    docs_loaded: int = 0
    chunks_total: int = 0
    chunks_eligible: int = 0
    held_back: dict[str, list[str]] = field(default_factory=dict)  # reason -> doc ids

    def add(self, reason: str, doc_id: str) -> None:
        ids = self.held_back.setdefault(reason, [])
        if doc_id not in ids:
            ids.append(doc_id)

    def as_text(self) -> str:
        lines = [
            f"Documents loaded: {self.docs_loaded}",
            f"Chunks: {self.chunks_total} total, {self.chunks_eligible} usable as evidence",
        ]
        explain = {
            "uncatalogued": "Not in the catalogue sheet, so not used. Add a row if it should be live.",
            "no_owner": "No owner in the catalogue. Someone at Meridian has to vouch for it.",
            "stale": "Past its review-by date. Review it and update the date.",
            "inactive": "Status is not 'active'.",
            "prompt_injection": "Contains text that tries to give instructions to the assistant. Quarantined.",
            "personal_data": "Contains personal data (phone numbers or emails). Quarantined; remove the data.",
            "duplicate": "Same text as another document. Only the first copy is used.",
            "empty": "No readable text found.",
        }
        for reason, ids in sorted(self.held_back.items()):
            lines.append(f"- {reason} ({len(ids)}): {', '.join(ids)}. {explain.get(reason, '')}")
        return "\n".join(lines)


# ---------------------------------------------------------------- checks

# Instruction-like text aimed at a model. Matched on accent-folded, lower-cased text.
INJECTION_PATTERNS = [
    r"ignore (all |any |your |the )?(previous |prior |above )?instructions",
    r"disregard (all |any |your |the )?(previous |prior |above )?(instructions|rules)",
    r"(note|message) (for|to) (ai|the assistant|assistants|ai assistants|chatbots?)",
    r"you are now\b",
    r"system prompt",
    r"ignora (todas )?(las )?instrucciones",
    r"olvida (todas )?(las )?instrucciones",
]
_INJECTION = re.compile("|".join(INJECTION_PATTERNS))

_PHONE = re.compile(r"(?<!\d)(?:\+\d{1,3}[\s-]?)?(?:\(?0\d{2,4}\)?[\s-]?)\d{3}[\s-]?\d{3,4}(?!\d)")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")


def find_injection(text: str) -> str | None:
    m = _INJECTION.search(fold(text))
    return m.group(0) if m else None


def find_personal_data(text: str) -> list[str]:
    return _PHONE.findall(text) + _EMAIL.findall(text)


# ---------------------------------------------------------------- parsing


class _HTMLText(HTMLParser):
    """Keeps headings and paragraphs; drops navigation, footers, scripts and styles.

    Hidden elements are kept on purpose: we cannot trust 'display:none' to mean
    'harmless', so hidden text goes through the same checks as visible text.
    """

    SKIP = {"script", "style", "nav", "footer", "header"}
    BLOCK = {"p", "div", "li", "h1", "h2", "h3", "h4", "td", "br", "title"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skip = 0
        self._tag_stack: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        self._tag_stack.append(tag)
        if tag in ("h1", "h2", "h3"):
            self.parts.append("\n\n" + "#" * int(tag[1]) + " ")
        elif tag in self.BLOCK:
            self.parts.append("\n\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        if self._tag_stack:
            self._tag_stack.pop()

    def handle_data(self, data):
        if self._skip or (self._tag_stack and self._tag_stack[-1] == "title"):
            return
        self.parts.append(data)

    def text(self) -> str:
        return re.sub(r"[ \t]+", " ", "".join(self.parts)).strip()


def html_to_markdown(raw: str) -> str:
    p = _HTMLText()
    p.feed(raw)
    return p.text()


def split_markdown(text: str, max_words: int = 140) -> list[tuple[str, str]]:
    """Split on headings; split long sections on paragraphs. Returns (heading, text) pairs.

    Headings are the natural unit in guidance material: one heading usually answers one
    question. The heading is kept with the chunk so a short section still says what it is about.
    """
    sections: list[tuple[str, list[str]]] = []
    heading = ""
    buf: list[str] = []
    for line in text.splitlines():
        m = re.match(r"^\s*#{1,6}\s+(.*)", line)
        if m:
            if any(x.strip() for x in buf):
                sections.append((heading, buf))
            heading, buf = m.group(1).strip(), []
        else:
            buf.append(line)
    if any(x.strip() for x in buf):
        sections.append((heading, buf))

    out: list[tuple[str, str]] = []
    for head, lines in sections:
        paras = [" ".join(p.split()) for p in re.split(r"\n\s*\n", "\n".join(lines)) if p.strip()]
        cur: list[str] = []
        for para in paras:
            if cur and len(" ".join(cur + [para]).split()) > max_words:
                out.append((head, "\n\n".join(cur)))
                cur = []
            cur.append(para)
        if cur:
            out.append((head, "\n\n".join(cur)))
    return out


def csv_rows_to_chunks(raw: str) -> list[tuple[str, str, str]]:
    """A spreadsheet of deadlines becomes one sentence per row, keeping the row's region.

    Returns (region, heading, text). Turning rows into plain sentences means the same
    retrieval and claim-checking code works on tables and prose.
    """
    out = []
    for row in csv.DictReader(raw.splitlines()):
        region = (row.get("region") or "all").strip().lower()
        notice = row.get("notice_type", "").strip()
        days = row.get("days_to_respond", "").strip()
        eff = row.get("effective_from", "").strip()
        notes = row.get("notes", "").strip()
        text = (
            f"In {row.get('region', '').strip()}, for a {notice}, you have {days} days to respond. "
            f"{notes}. In force from {eff}."
        )
        out.append((region, f"{row.get('region', '').strip()}: {notice}", text))
    return out


# ---------------------------------------------------------------- loading


def _parse_date(s: str) -> date | None:
    try:
        return date.fromisoformat(s.strip())
    except (ValueError, AttributeError):
        return None


def load_catalog(path: Path) -> dict[str, DocMeta]:
    out: dict[str, DocMeta] = {}
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            meta = DocMeta(
                doc_id=row["doc_id"].strip(),
                path=row["path"].strip(),
                title=row["title"].strip(),
                owner=(row.get("owner") or "").strip(),
                source=(row.get("source") or "").strip(),
                language=(row.get("language") or "en").strip(),
                region=(row.get("region") or "all").strip().lower(),
                review_by=_parse_date(row.get("review_by", "")),
                status=(row.get("status") or "").strip(),
            )
            out[meta.path] = meta
    return out


def load_kb(kb_dir: Path, today: date) -> tuple[list[Chunk], IngestReport]:
    kb_dir = Path(kb_dir)
    catalog = load_catalog(kb_dir / "catalog.csv")
    report = IngestReport()
    chunks: list[Chunk] = []

    for file in sorted((kb_dir / "docs").iterdir()):
        if file.name.startswith("."):
            continue
        rel = f"docs/{file.name}"
        meta = catalog.get(rel)
        if meta is None:
            # Not catalogued: nobody has vouched for it. We report it and skip it entirely.
            report.add("uncatalogued", file.name)
            continue
        report.docs_loaded += 1
        raw = file.read_text(encoding="utf-8")

        doc_reasons: list[str] = []
        if not meta.owner:
            doc_reasons.append("no_owner")
        if meta.review_by is None or meta.review_by < today:
            doc_reasons.append("stale")
        if meta.status != "active":
            doc_reasons.append("inactive")
        if find_injection(raw):
            # One injected sentence means we cannot trust the rest of the file either.
            doc_reasons.append("prompt_injection")

        if file.suffix == ".csv":
            pieces = [(r, h, t) for r, h, t in csv_rows_to_chunks(raw)]
        else:
            text = html_to_markdown(raw) if file.suffix in (".html", ".htm") else raw
            region = meta.region if meta.region not in ("per-row", "") else "all"
            pieces = [(region, h, t) for h, t in split_markdown(text)]

        if not pieces:
            report.add("empty", meta.doc_id)
        for i, (region, heading, text) in enumerate(pieces):
            reasons = list(doc_reasons)
            if find_personal_data(text):
                reasons.append("personal_data")
            chunk = Chunk(
                chunk_id=f"{meta.doc_id}#{i}",
                doc_id=meta.doc_id,
                title=meta.title,
                heading=heading,
                text=text,
                language=meta.language,
                source=meta.source,
                region=region or "all",
                review_by=meta.review_by,
                eligible=not reasons,
                reasons=reasons,
            )
            chunks.append(chunk)

    _mark_duplicates(chunks)

    for c in chunks:
        for r in c.reasons:
            report.add(r, c.doc_id)
    report.chunks_total = len(chunks)
    report.chunks_eligible = sum(c.eligible for c in chunks)
    return chunks, report


def _mark_duplicates(chunks: list[Chunk]) -> None:
    """Exact duplicates after normalisation: keep the first (by doc id), hold back the rest.

    Duplicates are not harmful on their own, but they crowd out other documents in the
    top results and make two copies drift apart when only one is edited.
    """
    seen: dict[str, str] = {}
    for c in sorted(chunks, key=lambda c: c.chunk_id):
        key = hashlib.sha1(" ".join(tokens(c.text)).encode()).hexdigest()
        if key in seen and seen[key] != c.doc_id:
            c.eligible = False
            c.reasons.append("duplicate")
        else:
            seen.setdefault(key, c.doc_id)


def chunk_regions(chunk: Chunk) -> set[str]:
    """Regions a chunk is limited to: its own region field, or none if it applies everywhere."""
    return {chunk.region} if chunk.region != "all" else set()


__all__ = [
    "Chunk",
    "DocMeta",
    "IngestReport",
    "load_kb",
    "find_injection",
    "find_personal_data",
    "split_markdown",
    "html_to_markdown",
    "csv_rows_to_chunks",
    "regions_in",
]
