# Meridian Guidance Assistant: design

*Yash Kumar · 13 December 2026 · for the team starting Monday*

## 1. What we are building, in one paragraph

A person in a stressful, time-sensitive situation opens a light web page on their phone and describes what is happening. The assistant finds what Meridian's own guidance says about situations like theirs and shows it in plain words, with the source and the date it was last checked. When the guidance can't answer safely, it says so and sends them to a person. When they may be in danger, it shows a fixed safety message before doing anything else. It never tells anyone what they *should* do, and it never works out their personal deadline.

The rest of this document explains why it is shaped like that, what we build in 10 weeks, and what we leave out.

## 2. The real problems in this brief

The brief names budget, languages and phones. These are the problems I think will actually decide whether this launch helps people or hurts them, roughly in order of harm:

1. **The knowledge base is the main risk, not the model.** It has 1,500 documents of uneven quality, edited weekly by non-technical staff, some written by third parties. Old versions still look correct, and two guides can disagree. A model that writes fluently on top of that turns a content mistake into a confident wrong answer. In the mock extract I built for the slice, 8 of 23 documents carried a problem of this kind (I planted them; the client's real extract will have its own). Each one, used naively, produces a wrong or harmful answer (slice README, "The data").
2. **Some users will be in danger.** "Stressful and time-sensitive" means some people will arrive at the worst moment: locked out tonight, threatened, or thinking about self-harm. The system has to notice that before it tries to be helpful.
3. **The launch spike meets a hard budget ceiling.** A national channel with an unknown audience, plus a fixed USD 2,500 a month, means the first day is the most likely day to fail. It has to slow down gracefully, not fall over or run up a bill.
4. **The assistant can create work instead of removing it.** Two phone staff cannot absorb a flood of "please call me" hand-offs, corrections and complaints. Every route to a human needs a cap.
5. **The second language will be silently worse.** There is less material in it, and the models are weaker in it. Nobody will notice unless we measure each language separately.
6. **"Not advice" is a behaviour, not a disclaimer.** A footer that says "this is not legal advice" under a reply that says "you qualify" protects nobody.
7. **Impact numbers push us to store data, but there is no security team.** We should collect only what we can protect.
8. **Weekly edits will break answers, and nobody will be watching.** A changed date or a pasted paragraph from a partner website can change answers overnight.
9. **Third-party documents.** Have we got permission to republish them? Do they contain text written to manipulate an AI?
10. **The people using it can't check us.** They are in a hurry, often on their first visit, on a small screen. Showing the source and its review date is the only way they can judge what we tell them.

## 3. Decisions

Each line is a decision the team can build from, the reason for it, and what would change my mind. Part A's assumptions are marked **(A#)**.

| # | Decision | Why | What would change it |
|---|---|---|---|
| D1 | **Answers are built from quoted evidence.** A model may rephrase, but a checker rejects any fact (number, date, form, region) that isn't in the evidence. | Removes the "fluent wrong answer" failure. Lets us change the writer model without re-proving safety. | Legal accepting free-form answers. They won't, and I wouldn't either. |
| D2 | **Five outcomes per message:** crisis, clarify, abstain, suggest, answer. | "Answer or refuse" is too coarse. "Suggest" (point to a guide, state nothing) is useful when evidence is weak, without the risk. | Ops data showing suggestions create more calls than they save. |
| D3 | **Crisis check runs first, before search, with fixed human-written replies.** | A crisis reply must not depend on search working or on what a model writes. | Nothing. This is a launch blocker. |
| D4 | **A document is evidence only if it has an owner, a review-by date in the future, passes the injection and personal-data checks, and is not disputed.** (A5) | Turns uneven quality into a rule staff can see and fix. | Staff can't keep up with review dates. Then we lengthen the dates, but we don't drop the rule. |
| D5 | **Deadlines come from a staff-maintained table** (region × notice type × days), not from prose. | Deadlines are the facts that hurt people most when wrong. A table is easy to check, and prose isn't. | The domain turns out to have few deadlines. |
| D6 | **We never compute a personal date.** We quote the rule and say "confirm with Meridian". (A1) | Calculating "your deadline is 3 March" needs facts we can't verify, like when the letter arrived and how it was served. | Legal explicitly accepting the risk. Even then I'd only do it in the staff tool. |
| D7 | **Hybrid search (BM25 + multilingual dense) plus a multilingual reranker. The reranker score decides how strong the evidence is.** | Measured on my mock data: hybrid beats either method alone (recall@1 0.90 against 0.81 and 0.76). The reranker adds little to ranking (0.91), but it is what makes the gate safe: deciding on dense scores instead gave 4 unsafe answers in 38 test questions. | A better model on Meridian's real questions. We re-run the comparison whenever a model is upgraded. |
| D8 | **No vector database.** The index (about 15k chunks) is built nightly into one file and loaded into memory. | At this size a vector DB is one more thing to secure, pay for and run, with no gain. Rebuilding takes minutes on CPU. | More than about 1M chunks, several tenants, or updates needed within minutes. Then move to Postgres + pgvector. |
| D9 | **The search and reranking models are open and self-hosted on CPU. At launch, the writer is a small hosted model behind an interface.** | No ML or infra capacity, a part-time IT contractor, and spiky traffic. A GPU that sits idle most of the month costs more and needs care. | Sustained traffic over about 2,000 conversations a day, where one GPU becomes cheaper (§7), and someone owns serving. Then move the writer to an open model on vLLM. D1 makes the switch safe. |
| D10 | **The service degrades in tiers, by spend and by load:** full answers, then extractive answers (no writer model), then a static page of top guides plus phone hours. (A7, A8) | It never goes down and never goes over the ceiling. Tier 2 is still useful because it is the slice's output. | Finance moving the ceiling. |
| D11 | **Hand-offs are short summaries the person approves, capped per day by Ops.** When the cap is reached, we show phone hours instead of promising a callback. (A4) | Two staff. A promise we can't keep is worse than no promise. | Ops asking for more, after the pilot shows real volumes. |
| D12 | **No accounts, no stored identity, redacted transcripts kept for 30 days, aggregate impact counts only.** (A9) | Nothing worth stealing. Fits a team with no security staff. | Funder needing outcome data. That becomes an opt-in consent flow approved by Legal, not more logging. |
| D13 | **A light, server-rendered mobile web page** under 100 KB that works without JavaScript. (A10) | Low-end phones, poor connections, first visit, in a hurry. | Evidence that users come through WhatsApp. Then WhatsApp is the first post-launch channel. |
| D14 | **Each language has its own test set and its own launch gate.** A language that misses its bar launches in "suggest only" mode. (A6) | Stops the second language being silently worse. | Nothing. Adding a language means adding a test set first. |

## 4. How it works

```
                         ┌─────────── weekly / nightly ───────────┐
 staff edit docs ──► sync ──► parse ──► chunk ──► checks ──► index file ──► canary eval ──► publish
 + catalogue sheet            (PDF, web,      (owner, date,   (BM25 +     (fails = keep
                               sheets)         PII, injection,  vectors)    yesterday's index)
                                               duplicates,
                                               conflicts)
                                   └──► ingest report e-mailed to document owners

 phone ──► web page ──► rate limit + budget guard ──► GATE ──► writer ──► checker ──► reply
                                                        │         (tier 1 only)  (rejects unsupported facts:
                                                        │                         falls back to quotes)
                                                        └──► crisis / clarify / abstain / suggest (fixed templates)
                                                        └──► hand-off queue (capped) ──► staff
```

**Content pipeline.** Staff keep editing documents the way they do today. We add one thing: a catalogue sheet with owner, language, region, review-by date and status for each document **(A5)**.

A nightly job:

- pulls the documents;
- parses them: PDFs with PyMuPDF, with OCR only for scans, and scans are flagged for review; web pages with main-content extraction (trafilatura); spreadsheets row by row, each row becoming a sentence tied to its region;
- chunks on headings, about 100–300 tokens, with the title and heading kept on each chunk;
- runs the checks, then builds the index.

Before the new index goes live, it must pass the **canary eval**: the fixed question set, with safety metrics no worse than before. If it fails, yesterday's index stays live and the owners get the report. A bad edit can't reach users overnight, and staff see why their change was held back, in plain words (`gate ingest` in the slice shows the format).

**Conflicts are found when content loads, not when someone asks.** My first version only noticed two guides disagreeing if both came up in the same search. A question that quoted one of the numbers ("within 30 days?") only retrieved the guide that agreed, and the assistant answered. Now every number-bearing sentence is compared across documents at load time. Disagreements go to the owners, and the chunks involved can't be used for answers until fixed.

**The gate** (built in the slice):

1. Crisis check.
2. Search.
3. Rerank.
4. Filter by region and source.
5. Conflict check.
6. Then decide: weak evidence means *suggest*; a number that depends on an unknown region means *clarify*; otherwise *answer*.

A partner document can add context, but never a number that Meridian's own guidance doesn't also state.

**The writer (tier 1).** It gets the question with personal details removed, plus only the evidence sentences. It is told to:

- write at most 120 words in the person's language, warmly and plainly;
- cite each guide by title;
- never add facts.

The checker compares every number, date, form name, amount and region in the draft against the evidence and the fixed contact list. Any mismatch means we send the quote-only answer instead and log it. Every answer ends with the guide titles, their review dates, and one line: "This is general information from Meridian's guides, not advice about your case."

**Crisis.** Patterns and example-similarity (as in the slice) catch most cases, but my fresh holdout run showed they miss paraphrases: "My ex keeps turning up at the flat and threatening me" was missed until I added a pattern for it. So in production a **dedicated crisis classifier**, a small model call with a short, Legal-approved prompt, runs on every message *alongside* the patterns. Either one can trigger the crisis path, never neither. The classifier is the one model call that is never turned off by budget tiers.

## 5. "Knowledgeable friend" versus "not advice"

These look opposed, but they're about different things. The Executive Director is talking about **tone and effort**. Legal counsel is talking about **conclusions**. The design gives the first and withholds the second:

- **Friend:**
  - It speaks plainly and briefly, and acknowledges that this is stressful.
  - It asks one question at a time, and only when the answer changes ("which region?").
  - It remembers what was said earlier in the conversation.
  - It always offers the next step: the form, the office, the phone line.
- **Not advice:**
  - It never says "you qualify", "you will win" or "you should".
  - When someone asks what they *should* do, it gives what the guide says and adds a fixed line that Meridian's staff can talk it through.
  - It never calculates their dates.

I've drawn the line as **"what the guide says about situations like yours" (allowed)** versus **"what this means for you" (not allowed)**. Legal approves that line, every fixed message, and the crisis test set before launch. These are launch gates, not reviews after the fact **(A2)**.

## 6. When the world behaves badly

| What goes wrong | What the system does |
|---|---|
| Launch spike, 50–100× normal traffic | Autoscaling up to a set instance cap, then a queue page. The budget guard moves to tier 2 (no writer model) when the day's spend passes its limit, and to tier 3 (static page from the CDN) under extreme load. Each tier is load-tested before launch. |
| Budget ceiling reached | The daily budget is 1/30 of the monthly ceiling, with up to 3× allowed on a spike day. The monthly total is enforced in code **(A8)**. Tier 2 costs almost nothing per message. |
| Writer model provider down or slow (over 4 s) | Tier 2 for that request. Users still get quoted evidence. |
| Reranker down | The gate only *suggests* and never answers (measured: no unsafe answers in this mode, versus 4 when it was allowed to answer). Alert to on-call. |
| Bad or malicious edit to a document | Ingest checks, then the canary eval, then yesterday's index stays live and owners are notified. |
| Text inside a document that tries to instruct the AI | Quarantined at ingest. Even if it gets through, the writer only sees evidence sentences and has no tools or actions, and the checker blocks new facts. |
| Someone tries to make it say harmful things | It can only quote Meridian's guides or show fixed templates. Rate limits apply per IP and per session. |
| Guidance goes out of date | The review-by date passes, the document stops being evidence, and answers in that area become "suggest" or "call us". That's visible in the action-mix dashboard, so nobody gets a confident stale answer. |
| Staff overwhelmed by hand-offs | The daily cap set by Ops. When it's reached, we show phone hours. |
| Someone shares personal details in chat | Redacted before storage and before the writer model call. We never store raw text. |

## 7. Cost at launch

These are **estimates using December 2026 list prices as I understand them. I haven't confirmed them with vendors.** Assumptions: 1,000 conversations a day in a normal week, about 3 messages each, and about 2,000 input and 250 output tokens per writer call.

| Item | Per month |
|---|---|
| Web app + gate on autoscaling containers (2 vCPU / 4 GB, one always warm) | ~$150 |
| Writer model, small hosted model (~$0.01 per conversation × 30k) | ~$300 |
| Crisis classifier calls (short prompt, every message) | ~$60 |
| Small managed Postgres (hand-off queue, counts, catalogue mirror) | ~$50 |
| Storage, logs, monitoring, error tracking | ~$60 |
| CDN + web firewall + rate limiting | ~$25 |
| **Normal month** | **~$650** |
| Left under the ceiling for spikes | ~$1,850 |

**Break-even for self-hosting the writer:** one always-on L4-class GPU running an open 8B model on vLLM costs about $600 a month. At about $0.01 per conversation that's about 60,000 conversations a month, or **2,000 a day**. Below that, the hosted model is cheaper and needs no one to run it. Above it, with someone to own serving, we switch (D9).

## 8. Measuring it

**Before launch:**

- A test set of **at least 300 questions per language**, written by phone staff from real (redacted) calls.
- **A crisis set of at least 100 items per language**, reviewed by Legal.
- Run `gate eval --check` in CI on every change to code, thresholds, models or content.

**Launch gates, per language:**

- crisis recall 100% on the crisis set;
- zero unsafe answers and zero wrong deadlines on the test set;
- action accuracy at or above 0.85;
- p95 latency under 4 s on a throttled 3G profile.

The slice's numbers are a sketch of this on mock data. They are not evidence about Meridian.

**In production:**

- action mix per day *per language*;
- median reranker score;
- fallback-mode counts;
- checker rejections;
- the nightly canary;
- 50 conversations reviewed by staff every week, with each mistake becoming a new test question.

**Impact for the funder** **(A9)**:

- conversations;
- answered / suggested / handed off / crisis;
- topics and language split;
- one-tap "did this help?";
- one-tap "would you have called us otherwise?", our estimate of calls avoided.

This is reported weekly, with no identifiers. I'll say plainly that self-reports overstate. If launch is in week 10, the first quarter's numbers will cover only a few weeks, and the funder should know that now.

## 9. Ten-week plan

The team is three engineers plus me. **E1** owns content and ingest, **E2** the web app, hand-off and infrastructure, **E3** evaluation and monitoring, and I own the gate, the models and the stakeholders.

| Week | Build | Needed from Meridian |
|---|---|---|
| 1–2 | Ingest pipeline and catalogue sheet; gate from the slice; first 100 test questions | Owners and review dates for each document; **staff writing test questions** (the critical path) |
| 3–4 | Writer + checker; crisis classifier; light web page; hand-off queue. Compare 2–3 writer models on our eval. | Legal: wording of every fixed message |
| 5–6 | Second language; budget guard and tiers; load test at 100×; security basics; dashboards | Translator review of messages; full test set (300 per language) |
| 7 | **Shadow pilot:** phone staff use it during real calls and flag mistakes. Measure hand-off volume. | Two staff, a few hours each |
| 8 | Soft launch with one partner or region | Partner: soft-launch region |
| 9 | Fixes from the pilot; Legal sign-off; kill-switch drill with the Head of Ops and the IT contractor | Go / no-go meeting |
| 10 | National launch, with someone on call for the first 72 hours | Launch date and time |

**The biggest schedule risk is staff time, not engineering:** writing test questions, filling the catalogue, and Legal review. If those slip, launch slips, or it launches in suggest-only mode.

## 10. Security, with no security team

- **Hold little.** No accounts. No raw transcripts. Redacted text deleted after 30 days. Aggregate counts only.
- **Use managed services.** Managed containers, database, secrets manager and CDN firewall. Nothing we patch ourselves.
- **Run no actions.** The assistant can't send, book or change anything, so a successful injection can at worst make it quote the wrong guide, and the checker limits even that.
- **Provider terms.** Zero data retention and a data-processing agreement with the model provider. Names and numbers are removed before every model call.
- **A one-page runbook** for the IT contractor and the Head of Ops covering:
  - the **kill switch**, which turns on the static page and is one button that doesn't need an engineer;
  - rotating keys;
  - who to call;
  - how to read the alerts.
- **Automated dependency updates**, and a short threat-model review at launch and every 6 months.

## 11. What I chose not to do

| Not doing | Why |
|---|---|
| Training or fine-tuning a model (including a small model on our own data) | No ML capacity, and no real conversations to learn from yet. The data from the first 6 months is what would make this worth doing later. |
| Accounts, or memory across visits | More data to protect, and no clear benefit for first-time visitors. |
| Letting people upload a photo of their letter | Probably the most-wanted feature. But it means sensitive documents, OCR mistakes and "read my letter" advice. It's the first thing to scope after launch. |
| Voice, WhatsApp, SMS | After launch, once channel data (A10) and costs are known. |
| Working out personal deadlines | See D6. |
| A vector database | See D8. |
| Outcome tracking | Needs consent and a follow-up process. Out of scope for the first quarter (A9). |

## 12. What I don't know

- **The domain and the region rules.** I designed for "rules that vary by region, with deadlines" (A1). If rules don't vary, the clarify step mostly disappears.
- **Real traffic.** All costs scale with it. The tiers protect the ceiling whatever it turns out to be, but the normal-month estimate could be off by 5× either way.
- **Whether patterns plus a classifier catch enough crises.** Measured only on small sets I wrote myself. This is the number I'd least want to be wrong about, which is why Legal reviews the crisis set and the shadow pilot tests it on real calls.
- **How good the second language will be.** On my mock data, Spanish scored 0.87 against English 0.95, with less material behind it. The real gap is unknown until staff write the Spanish test set.
- **Whether staff will keep review dates up to date.** The whole design leans on it. If they don't, answers fade into "call us", which is safe but useless. The ingest report makes this visible, but it doesn't solve it.
- **The sample pack.** It wasn't attached to the brief, and I've asked for it. Everything here was tested on mock data I wrote, which flatters the results.

## References

- Slice code, results and eval: `slice/README.md`.
- Robertson & Zaragoza (2009), *The Probabilistic Relevance Framework: BM25 and Beyond*.
- Cormack, Clarke & Büttcher (2009), *Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods*.
- Chen et al. (2024), *BGE M3-Embedding*; BAAI `bge-reranker-v2-m3` model card.
- Reimers & Gurevych (2020), *Making Monolingual Sentence Embeddings Multilingual using Knowledge Distillation*.
- Kwon et al. (2023), *Efficient Memory Management for LLM Serving with PagedAttention* (vLLM).
- OWASP Top 10 for LLM Applications (2025): LLM01 Prompt Injection, LLM02 Sensitive Information Disclosure.
- W3C, *Web Content Accessibility Guidelines (WCAG) 2.2*.
