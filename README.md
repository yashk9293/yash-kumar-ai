# Uplevyl AI Engineer assignment: Guidance Assistant

Yash Kumar · submitted December 2026

| File | Part |
|---|---|
| `assumptions.md` | A: questions for stakeholders, each with the assumption I work from (sent on 12 December) |
| `design.md` | B: the design (about 7 pages) |
| `slice/` | C: the answer-or-abstain gate, with code, tests, eval and README (start with `slice/README.md`) |
| `tools-used.md` | AI tools used, and what for |

The sample pack mentioned in the brief wasn't attached to the email. I asked for it when sending Part A. The slice uses a mock knowledge base I wrote, with the problems I'd expect in a real extract deliberately planted in it (described in `slice/README.md`).

**Results on the mock data (97 labelled questions, English and Spanish):** crisis recall 1.0, zero unsafe answers, zero wrong deadlines, action accuracy 0.93 (English 0.95, Spanish 0.87). These numbers flatter the system, because I wrote both the documents and the questions; `slice/README.md` shows the failures found along the way.

Quick start for the slice (needs [uv](https://docs.astral.sh/uv/)):

```bash
cd slice
uv sync
uv run pytest                 # 55 unit tests, ~1 second, no downloads
uv run gate eval --split all  # full evaluation (downloads ~800 MB of open models on first run)
uv run gate ask "How long does my landlord have to return my deposit?"
```
