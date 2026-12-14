# AI tools used, and what for

**Claude Code** (Anthropic, Claude Opus 5.5) was the only AI tool I used. I used it the way I'd use a fast pair programmer: I set the direction and made the decisions, and it helped me draft and build quickly.

| Part | How I used it |
|---|---|
| A. Assumptions | To draft the questions and assumptions in clear writing. I decided which ones to keep and edited the wording myself. |
| B. Design | To draft sections from the decisions I made: the domain, the two languages, the riskiest part to build, a hosted writer at launch with a planned move to open models, no vector database, and an honest report of failures. |
| C. Slice | To write code, tests, mock documents and eval questions to my design, and to speed up debugging. |

## How I checked the work

- **I ran everything myself.** Every number in the documents comes from a run anyone can repeat: `uv run gate eval --split all --variants`. Reports of earlier runs are in `slice/eval/history/`.
- **My runs found real bugs.** Running the demo, I noticed a staff note reading "4 to 8 weeks" as only 56 days. The first fix passed the unit tests, but my full eval showed Spanish accuracy falling from 0.87 to 0.83, because the Spanish guide says "entre 4 y 8 semanas". The regression check missed it, because it only checked overall accuracy. I fixed the parser and made the check look at each language separately.
- **Tests:** 55 unit tests and one end-to-end test with the real models.
- **Held-out questions** were written after the earlier fixes and run once. The two failures they found are reported as they were.
- **Cost figures** are estimates, not vendor quotes, and the design says so.

## Models used by the code

- `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`: multilingual embeddings (open weights, CPU, via fastembed/ONNX).
- `BAAI/bge-reranker-v2-m3` (int8 ONNX): multilingual reranker (open weights, CPU).

No personal data was sent to any AI tool. The names and phone numbers in the mock documents are invented.
