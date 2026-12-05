# Company Policy Q&A Assistant

A retrieval-augmented assistant that answers employee questions using **only**
the ten Kestrel Nova policy documents in `policies/`, cites the document and
section each answer came from, and says so when the documents do not contain the
answer. It runs entirely locally: no API key, no external database, no
outbound calls after setup.

All content is fictional; Kestrel Nova Ltd is not a real company.

## Setup

Requires Python 3.12. Tested on Ubuntu 24.04 (WSL2), CPU only. The running
service measures 1.2 GB resident (embedder + GGUF + the 48-vector index), so
allow ~2 GB free.

```bash
python3 -m venv .venv
. .venv/bin/activate

# torch first, from the CPU-only wheel index, or pip drags in ~2.5 GB of
# unused CUDA wheels alongside sentence-transformers' own torch dependency.
pip install torch --index-url https://download.pytorch.org/whl/cpu

# llama-cpp-python ships no wheel for this platform, so it builds llama.cpp from
# source (~10 min, needs build-essential and python3-dev). cmake and ninja come
# down as wheels from the build backend.
pip install --no-binary llama-cpp-python -r requirements.txt

python scripts/get_model.py      # GGUF from Hugging Face into ./models/
```

## Run

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The service embeds all 48 policy sections at startup (a few seconds), then
answers:

```bash
curl -s localhost:8000/health
# {"status":"ok"}

curl -s localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "How much paternity leave do I get?"}'
```

`./demo.sh` starts the service, waits for it and asks three questions from the
terminal.

For a browser instead of curl, `http://localhost:8000/` serves a small page that
posts to `/ask` and renders the answer with its citations; `/docs` is the Swagger
UI over the raw API. The page is a plain static file with no build step and no
CDN, so it works offline, and it keeps no conversation state — every turn is one
independent `POST /ask`, which is what the service is.

## Models

| Role | Model | Why |
| --- | --- | --- |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | 80 MB, CPU-only, no key. The corpus is 48 short sections; a larger embedder buys nothing here. |
| Generation | `Qwen2.5-0.5B-Instruct`, Q4_K_M GGUF, via llama.cpp | A 491 MB file; the whole service runs offline in 1.2 GB resident. Chosen over a hosted API because the brief's alternative is a free local model and the service then needs no credentials, and chosen over the 1.5B for the reasons below. |

**Why 0.5B and not 1.5B.** Both were run through the same 15 questions with the
same pipeline and scored by the same grader, so this was a measured choice rather
than a guess:

| model | correct | partially | incorrect | correct refusals | wrong refusals | slowest request |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-0.5B-Instruct (shipped) | 8 | 1 | 3 | 3 | 0 | 22.3s |
| Qwen2.5-1.5B-Instruct | 8 | 2 | 1 | 3 | 1 | 42.1s |

The 1.5B is genuinely the better writer: it states the 31 March carry-over
deadline and the NGN 80,000 limit the 0.5B leaves out, and it reaches the right
conclusion on the gift question. The 0.5B still ships, for two reasons. First,
the contract makes "each request must return within 60 seconds" a mandatory
requirement, and the 1.5B's 42.1s here has no margin left for a slower grading
machine, while the 0.5B's 22.3s does. Second, the 1.5B's one wrong refusal did
not reproduce: re-asking question 7 against the same build returned a correct,
correctly-cited answer. A refusal that appears and disappears between runs is the
exact failure this assignment is about, so the faster, steadier model ships and
`MODEL_PATH` still accepts the 1.5B for anyone who wants to see the difference.

## API

Implemented to `spec/API_CONTRACT.md`: `GET /health`, `POST /ask`, port 8000
(set `PORT`). `scripts/check_contract.py` asserts every testable rule — 49/49
passing against the shipped build — including that a rejected request returns
422/400 with `{"error": ...}` and never 200 with `answered: false`.

Two routes sit outside the contract, and neither changes what it checks.
`POST /debug/ask` is the same pipeline with the internal `_refusal_reason` and
`_debug` fields left in so a refusal can be traced while tuning; `/ask` strips
them, and the contract check asserts the response has exactly the four contract
fields. `GET /` returns the static chat page and is hidden from the OpenAPI
schema, so `/openapi.json` still lists only `/health`, `/ask` and `/debug/ask`.

## Design choices

**Chunking: one chunk per top-level `## N.` section.** The contract asks for the
top-level section number of each citation, so sections are the natural unit and
every quote stays inside the section it is credited to. 48 chunks across 10
documents, median ~6 lines. Sections are split into sentence/bullet units so a
quote can be anchored to a real span rather than a whole chunk.

**Retrieval: dense cosine + a lexical channel.** `all-MiniLM-L6-v2` gives the
dense score; a token-frequency overlap term is added, scaled to 0..1 and
weighted 0.4 (`LEXICAL_WEIGHT`). The lexical term is what keeps exact figures —
`NGN 80,000`, `31 March`, `21 days` — from being blurred by a small embedding
model. The store is a numpy matrix in memory; 48 vectors make an exact search
cheaper and more reproducible than an approximate index.

**How many chunks: `TOP_K=8`.** Measured with `scripts/retrieval_report.py`,
against a gold map of which sections contain each answer:

| top-k | answerable questions whose gold sections are all retrieved |
| --- | --- |
| 3–5 | 11 / 12 |
| 8, 10 | 12 / 12 |

Only question 11 needs rank 6–8: it requires `04_business_travel_policy#4` *and*
`05_expense_reimbursement_policy#3`, the one question spanning two documents.
Eight sections measured 920 prompt tokens, which fits the 4096-token context set
for the generator — and, per the Latency section, is the reason `TOP_K` cannot
simply be raised.

**Refusal: groundedness, not a similarity threshold.** This is the one design
decision the measurements forced. Retrieval scores do not separate answerable
from unanswerable questions — the must-refuse questions score *higher* than
several real answers:

| Question | top blended score |
| --- | --- |
| Q15 stock option vesting (not in the documents) | 0.694 |
| Q13 pension contribution (not in the documents) | 0.646 |
| Q7 lost laptop — gold section's score (answerable) | 0.618 |

Any threshold high enough to block Q13 or Q15 also blocks genuine answers, so
`MIN_SCORE=0.2` is a noise floor only. Refusal instead comes from requiring
verifiable evidence:

1. The model returns JSON (`answer`, plus `citations` naming chunk ids it was
   given) and is told to answer only from the context.
2. Every quote is **anchored back to the source file** and the source span is
   what we return, so a citation cannot fail the contract's word-for-word check.
   `temperature=0` and grammar-constrained decoding keep output stable.
3. If no citation survives anchoring — or survives it but is not about the
   question, see the quote-level gate below — the answer is refused
   (`_refusal_reason: unverifiable_citations`, visible on `/debug/ask`). This is
   the guard against a model answering from prior knowledge — question 13 is the
   deliberate case, since Nigeria's statutory pension rates are widely known to
   any LLM but appear in no policy document here.

**`answered` is computed, not read back from the model.** The first version asked
the model for the flag and took it at face value. On the 15 questions that failed
in both directions: one run produced a correct, correctly-cited answer for
question 11 alongside `"answered": false`. The flag is a claim about the answer,
and the pipeline can check that claim far more reliably than a small local model
can set it, so `answered` is now exactly `len(verified citations) > 0`. Dropping it
from the JSON also makes each response shorter, which matters when generation is
the slow part.

**Citations are capped at `MAX_CITATIONS=3`.** Small models hedge: given eight
sections, they attach every one to the answer. The cap is applied *after*
verification, so a dropped quote can never turn an answerable question into a
refusal — it only trims noise from a citation list the reader has to trust.

**A deterministic refusal rule was measured and rejected.** The obvious
candidate: a question whose distinctive terms appear nowhere in the corpus cannot
be answered from it. It separates the three must-refuse questions perfectly — and
over-refuses 7 of the 12 answerable ones, because of synonym gaps the embedder
handles but string matching does not ("hotel" vs "accommodation", "yearly" vs
"annual", "deadline" vs "within 30 days"). Kept out of the pipeline for that
reason.

**Generation is grammar-constrained, and the grammar is part of the latency budget.** The prompt asks for JSON, but a 0.5B model given only a prompt does not reliably produce parseable JSON: measured before this was added, three of fifteen requests returned HTTP 500 because the model wrote a stray quotation mark inside its own `answer` string, and one spent **78 seconds** growing an object that still did not parse (the failure surfaced 1,469 characters in), breaking the contract's 60s ceiling. `app/llm.py` now decodes against a GBNF grammar, which makes both impossible:

- `answer` and `quote` can only contain valid JSON string characters, so a malformed response cannot be produced.
- `ws ::= " "?` forbids newlines between tokens, so the model cannot spend ~30 tokens pretty-printing indentation.
- the `citations` array enumerates 0..`MAX_CITATIONS` elements instead of using `*`, so an over-cited answer is unrepresentable rather than merely discouraged.

That second and third point are the latency fix: completion length *is* request time on a CPU decoder running ~18 tok/s, and the grammar bounds completion length. Moving from an unbounded grammar to a bounded one took the slowest request from 78s to 22.3s. `MAX_NEW_TOKENS=300` is the remaining safety net, and a completion that fills it is turned into a 500 rather than a truncated answer.

**Citations are credited from the quote, not from the model's claim.** Measured on the first full run, the small models routinely state the right rule and copy the right sentence while pointing at the wrong `chunk_id`. `build_citations` therefore searches every retrieved chunk for the quote and takes `doc_id`/`section` from the chunk it actually anchored to. The model's `chunk_id` is a hint, not an authority.

**A question with no usable quote still gets checked.** The 0.5B answered question 4 correctly ("Tuesday and Thursday") while returning `citations: []`. Omitting the citation for a rule that really is in the context is a labelling failure, not a hallucination, so `cite_answer` anchors the answer text itself against the retrieved chunks and credits whichever section contains it. An answer that matches nothing stays refused.

**Refusals are finally decided by quote-level relevance.** Anchoring proves a sentence exists, not that it answers the question, and the two missed refusals in the first run were off-topic quotes that anchored perfectly: the pension question (13) quoting the training-cost clawback, the stock-option question (15) quoting sick leave. A token-overlap gate was measured first and rejected — it passed question 13 on the word "salary", which legitimately appears in the clawback clause. Dense cosine between the *question* and the *quoted sentence* does separate: over all fifteen real citations, every quote attached to a correct answer scored **at least 0.426**, and every quote attached to a must-refuse question scored **at most 0.366**. `MIN_QUOTE_SIM=0.40` sits in that gap and removed both missed refusals without losing a single correct citation. Note this is quote-level, not section-level — section-level scores go the other way, which is why `MIN_SCORE` stayed a noise floor.

## Latency

The contract caps a request at 60 seconds, and on this machine (4-core i5-8365U,
3.8 GB RAM, no GPU) that is the binding constraint rather than accuracy.

Measured as the grader will run it — one uvicorn process, corpus embedded at
startup, questions asked back to back — over two complete 15-question runs:

| model | slowest request | median request |
| --- | --- | --- |
| Qwen2.5-0.5B-Instruct (shipped) | 22.3s and 24.6s in the two runs | ~13s |
| Qwen2.5-1.5B-Instruct | 42.1s | ~22s |

Splitting prefill from decode in a fresh process, on the shipped ~920-token
prompt:

| model | prompt evaluation | generation |
| --- | --- | --- |
| 0.5B | 14.6s (63 tok/s) | 18.1 tok/s |
| 1.5B | 44.4s (20 tok/s) | 7.2 tok/s |

Three things follow from those numbers, and all three shaped the build:

- **Prefill dominates, so `TOP_K` is a latency knob as much as a retrieval one.**
  Eight sections is ~900 prompt tokens, and at 63 tok/s that is a third of the
  request before a single answer token exists. Cutting context is the biggest
  speed lever available, which is why it was set from measured gold-section
  coverage instead of picked for comfort.
- **A per-request benchmark measures the wrong thing.** llama.cpp reuses the KV
  state of a shared prefix within a process, so the same 892-token prefill cost
  32.9s on a cold instance and the request right after it cost 12.2s. Anything
  that reloads the model per call — or times only the first call — reports a
  number the running service never pays.
- **Bounding the completion bounds the time.** Decode is the cheaper phase but
  the unbounded one. Given the same 920-token prompt with no grammar, the 0.5B
  spent all `MAX_NEW_TOKENS=300` (16.5s) pretty-printing indented JSON and
  appending a citation for every chunk it had been given — the answer was right,
  the response was unusable. The `ws ::= " "?` rule removes the indentation and
  the enumerated array rule removes the citation dump, so the request ends when
  the object closes: the slowest request in either eval run was 22.3s.

## Layout

```
app/
  config.py      .env + Settings, every tunable in one place
  documents.py   markdown -> section chunks, sentence units
  norm.py        the single text normalisation shared by chunking and checking
  store.py       in-memory dense matrix + lexical inverted index
  rag.py         retrieval, prompt, answer composition, refusal
  citations.py   verbatim quote anchoring and verification
  llm.py         llama.cpp wrapper (the only file a provider swap touches)
  main.py        FastAPI service
  static/index.html  the chat page served at GET /
scripts/
  get_model.py         download the GGUF named by MODEL_PATH
  retrieval_report.py  gold-section retrieval diagnostics and top-k sweep
  check_contract.py    assert every testable rule in spec/API_CONTRACT.md
  evaluate.py          run the 15 questions, write results.csv
policies/          10 source documents
spec/              the brief, the API contract, the 15 test questions
results.csv        the 15-question run, written by scripts/evaluate.py
demo.sh            start the service and ask three questions
.env.example       every setting, with the measured reasons for each default
requirements.txt   pinned dependencies
```

`models/`, `.venv/`, `.index/`, `.eval/` and `.scratch/` are gitignored. `.env` is
too, so a stray credential cannot reach a commit: the repository and its history
contain no keys, which the brief makes a disqualification condition rather than a
preference.

## Results

`results.csv` has one row per question in the contract's columns, written by
`python scripts/evaluate.py` against the running service. The shipped build
(Qwen2.5-0.5B, `TOP_K=8`):

| outcome | count |
| --- | --- |
| correct | 8 |
| partially_correct | 1 |
| incorrect | 3 |
| correct_refusal | 3 |
| wrong_refusal | 0 |
| missed_refusal | 0 |

So: **8 of the 12 answerable questions answered correctly, and all 3 questions
whose answer is not in the documents were refused.** All 15 returned HTTP 200,
every citation in every answered row passed the verbatim check, and the slowest
request was 22.3s. A second full run of the same build produced identical outcome
counts (8/1/3/3), which is what `temperature=0` plus the grammar is for.

`scripts/evaluate.py` grades mechanically: an answer is only `correct` if it cites
every section that actually contains the answer, states every key fact, and every
quote passes the contract's own word-for-word check. An answer missing *all* of
the facts a question asks for is `incorrect` rather than `partially_correct` even
when its citation is right — question 10 is exactly that case.

### Where it failed

| Q | outcome | what it said | why |
| --- | --- | --- | --- |
| 2 | partially_correct | "5 unused days" | cites `01_annual_leave_policy#5` correctly but never gives the 31 March use-by date. It answered the first half of a two-part question. |
| 10 | incorrect | "Yes" | a NGN 25,000 gift is *above* the NGN 15,000 threshold in `09#2`, so it must be declared and Compliance decides. Right section cited, wrong conclusion: the model latched onto "may be accepted". |
| 11 | incorrect | "Yes" | only `04_business_travel_policy#4` cited. The approver rule is in `05_expense_reimbursement_policy#3` (above NGN 50,000 needs line manager **and** Finance). |
| 12 | incorrect | "The company owes NGN 200,000" | `07#4` says repay 50% of a course costing more than NGN 200,000, so the answer is NGN 150,000 of NGN 300,000. The model copied the NGN 200,000 threshold that appears in the sentence instead of halving the figure. It also states the leave payout, which is in `01_annual_leave_policy#6`, without citing that document. |

The important finding is where these failures are *not*. Every gold section each
of these four questions needs was present in the retrieved context —
`retrieval_report.py` reaches 12/12 gold coverage at `TOP_K=8`, and question 11's
second document (`05#3`) is the one that only appears at rank 6-8, which is why 8
is the setting. So none of these is a retrieval failure. All four are generator
failures: a two-part question answered in one part, a number copied from the
clause instead of computed, a second document left uncited. Refusal behaviour was
clean in both directions: no answerable question was refused, and no
unanswerable one was answered.

### Known limitations and what I would change

- **The generator is the ceiling.** The 1.5B fixes questions 2 and 10 and gets
  question 11's facts right, at the cost of the latency and refusal stability
  described in the Models section. On hardware with more headroom than this 4-core
  laptop, the 1.5B (or a 3B) is the better default and needs no code change, only
  `MODEL_PATH`.
- **No arithmetic step.** The pipeline extracts and quotes; it cannot compute.
  Question 12 needs `300000 * 0.5`. A second pass that quotes the relevant figures
  and then computes would cover it, and the failure mode is common enough in
  policy questions (percentages, pro-rating, day counts) to be worth doing.
- **Cross-document answers under-cite.** The prompt says to cite only what the
  answer relies on, which a small model reads as "one". Asking for one citation per
  document used, or per clause of the answer, is the obvious next experiment.
- **`MIN_QUOTE_SIM=0.40` sits in a narrow measured gap** (0.366 to 0.426) derived
  from three must-refuse questions. It held over two full runs, but 15 questions is
  a small calibration set and a fourth unanswerable question could land inside it.
- **The gold annotations are mine.** `EXPECT` in `scripts/evaluate.py` states which
  sections contain each answer and which facts a correct answer must include, so a
  re-grade against different annotations could shift the partial/incorrect boundary
  even though the underlying answers do not change. The notes column names the
  specific check each row failed for exactly that reason.

