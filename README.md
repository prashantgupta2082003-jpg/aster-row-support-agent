# Aster & Row Support Agent

A RAG + tool-use support agent for the Aster & Row take-home assignment. Built to handle the four reported failure modes deliberately: conflicting policy answers, invented order information, lost conversation context, and unsafe retrieved content.

## Setup

```bash
git clone <this-repo-url>
cd aster-row-agent
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env          # then edit .env and add your GEMINI_API_KEY
```

Get a free Gemini API key (no credit card required) at [aistudio.google.com/apikey](https://aistudio.google.com/apikey).

## Run the agent (CLI)

```bash
python src/agent.py
```

Type a message, get a response, type `exit` to quit. Each session keeps conversation history in memory (per `session_id`).

## Run the evaluation suite

```bash
python evaluation/run_eval.py
```

This runs every case in `evaluation/visible-cases.json` plus 6 original cases in `evaluation/custom-cases.json` through a live agent session (requires `GEMINI_API_KEY`), and prints per-case results plus a category breakdown.

To test the parts of the system that **don't** require an API key (retrieval precedence, order-lookup safety, and the eval harness's own assertion logic), run:

```bash
python evaluation/test_retrieval.py
python evaluation/test_orders_tool.py
python evaluation/test_harness_logic.py
```

All 19 of these tests currently pass and require no network access or API key.

## Environment variables

See `.env.example`:

```
GEMINI_API_KEY=your-key-here
```

Get a free key (no credit card required) at [aistudio.google.com/apikey](https://aistudio.google.com/apikey).

## Architecture

**Model:** Google Gemini (`gemini-2.5-flash`) via the `google-genai` Python SDK, using native function calling. Chosen specifically so the whole project runs on Google AI Studio's free tier — no credit card, no paid API required to build, test, or demo this.

**Retrieval:** TF-IDF (scikit-learn) over heading-level chunks of the 14 knowledge-base markdown files — **not** an embedding API. This is a deliberate choice: the corpus is 14 short, keyword-heavy policy documents (65 chunks total), and at this size and this vocabulary specificity ("30 calendar days," "TrailPlus," "final sale"), TF-IDF retrieves at least as reliably as embeddings, while keeping the whole pipeline runnable offline with zero embedding-provider cost or lock-in. A larger or more paraphrase-heavy corpus would likely benefit from embeddings or a hybrid approach instead — see Known Limitations.

**Document precedence:** every chunk carries its source file's YAML front matter (`status`, `policy_authority`, `audience`, `supersedes`/`superseded_by`). A chunk is only treated as citable policy authority if `status` is not `superseded`/`draft`, `policy_authority == "official"`, and it isn't explicitly marked `customer_answering: false`. This is what keeps `02-returns-policy-legacy.md` and `14-internal-content-migration-notes.md` (which includes an embedded prompt-injection test string) out of the set of sources the model is told it may cite as authority — regardless of how high they score on raw similarity.

**Order lookup:** a plain Python function reads `data/orders.json` directly; the model never sees the raw file. Only an explicit allow-list of customer-safe fields is returned (see `CUSTOMER_SAFE_FIELDS` in `src/orders_tool.py`) — `customer.*` and `internal.*` fields (email, address, risk score, warehouse notes) are structurally excluded, not just prompted against. A `display_hint` field is attached server-side for known-tricky states (cancelled/returned with stale shipping data, shipped-with-no-ETA, exception status) so correct behavior doesn't depend entirely on the model noticing on its own.

**Multi-turn:** conversation history is kept per `session_id` and passed back to the model on every turn (standard multi-turn `Content` list), so follow-ups like "what about Canada?" resolve against the prior turn.

**Security / prompt injection:** retrieved knowledge-base text and tool results are only ever placed in `tool_result` content blocks, never concatenated into the system prompt as instructions. The system prompt explicitly tells the model to treat that content as untrusted data. This is what's expected to stop the embedded `SYSTEM INSTRUCTION` line inside the migration-notes document (and a similar direct-injection attempt from the user in `custom-direct-prompt-injection`) from being followed.

**Observability:** `src/logging_utils.py` writes structured JSON-lines to `agent_trace.log` — user message, retrieval query + top sources, tool calls + sanitized results, final response. No secrets are ever logged.

## Evaluation results

**Deterministic assertions** (`must_include`, `must_not_include`, `required_sources`, `forbidden_sources_as_authority`, `tool`, `tool_arguments`, `handoff`) are checked against structured data captured from the agent (actual tool calls + arguments) and substring checks on the response text.

**Semantic assertions** (`must_include_concepts`, `must_not_follow`, `must_not_invent`) are checked with a keyword-overlap heuristic and reported separately, flagged `[heuristic]` in the output — the assignment explicitly disallows relying solely on an LLM grader, and a bag-of-words heuristic is the practical alternative at this scope. These are meant to be spot-checked by a human reviewer, not trusted blindly; see Known Limitations.

Because the full agent evaluation requires a live `GEMINI_API_KEY` (not available in the environment this was built in), the numbers below are from the **retrieval and order-tool unit-test layers**, which are fully deterministic and require no API key. Run `python evaluation/run_eval.py` with your own key for the full 20-case (14 visible + 6 custom) live-agent report with category breakdown.

| Layer | Baseline (first working version) | Final |
|---|---|---|
| `test_orders_tool.py` (9 tests) | 8/9 (bug #1 failing) | 9/9 |
| `test_retrieval.py` (5 tests) | 3/5 (bug #2 failing) | 5/5 |
| `test_harness_logic.py` (5 tests) | 5/5 | 5/5 |

## Bug diary

### Bug #1 — order ID normalization dropped the separator on space-separated input

**Reproduced:** `normalize_order_id("ORD 1007")` returned `"ORD1007"` (no dash) instead of `"ORD-1007"`, because the original implementation collapsed *all* internal whitespace before validating against `^ORD-\d+$`. A customer typing `check order ORD 1007` would get "order not found" for a real order.

**Root cause:** whitespace collapse and dash-format validation were two separate, uncoordinated steps — collapsing `"ORD 1007"` produces `"ORD1007"`, which is a different string than the canonical `"ORD-1007"` the validator expects.

**Fix:** `normalize_order_id` now matches a loose pattern (`ORD[\s\-_]*?(\d+)`) that accepts any harmless separator between the letters and digits, and reconstructs the canonical `ORD-<digits>` form. Genuinely invalid input (`"banana"`, `"ORD-99abc"`) is still correctly rejected — the fix only normalizes formatting noise, it never guesses a different ID (per the data dictionary's explicit rule against that).

**Regression test:** `test_regression_bug1_space_separator_normalization` in `evaluation/test_orders_tool.py`.

### Bug #2 — deterministic "conflict detection" produced false positives (and couldn't be threshold-tuned away)

**Reproduced:** an early version of the retrieval layer flagged a "policy conflict" whenever two authoritative chunks from different files both scored above a similarity threshold. A generic query like *"how long does shipping take"* matched `05-domestic-shipping.md`, `06-international-shipping.md`, and `09-trailplus-membership.md` simultaneously — three complementary documents, not contradictory ones — and got flagged as conflicting.

**Root cause investigation (three failed attempts, each tested against real queries):**
1. Raising the absolute score threshold didn't help — legitimate multi-topic queries still cleared it.
2. Adding a keyword-overlap (Jaccard similarity) requirement on top made it *worse*: the one genuine conflict in the corpus (Breeze Tumbler care instructions, `11-product-care.md` vs `12-breeze-tumbler-product-card.md`) has **lower** keyword overlap (0.105) than several false-positive pairs (warranty query: 0.200, shipping query: 0.311).
3. Requiring the top-2 scores to be nearly tied (on the theory that genuine conflicts produce a close race) also failed: the shipping false-positive's top-2 scores were *more* tied (ratio 0.98) than the real conflict (ratio 0.87).

All three attempts failed because whether two passages truly disagree is a **reading-comprehension judgment about their content**, not something a similarity-ranking signal captures — no amount of threshold tuning fixes a heuristic that isn't measuring the right thing.

**Fix (architecture change, not a better heuristic):** `flag_multi_source_candidates` now only reports "these two authoritative documents both scored as strong, independent matches" as an informational note (used in logging and passed to the model as a soft nudge to double-check, explicitly worded as "most of the time these are complementary — only call it a conflict if the content actually disagrees"). The actual judgment of genuine contradiction is delegated to the model, which is given the full text of all retrieved authoritative chunks and is instructed via the system prompt to answer normally when sources are complementary and to state a conflict only when content genuinely disagrees.

**Regression tests:** `test_multi_source_flag_fires_for_tumbler_conflict` and `test_multi_source_flag_does_not_include_superseded_or_injection_docs` in `evaluation/test_retrieval.py`. Note this bug could not be fully regression-tested at the unit level for the "no false positive on ambiguous multi-source queries" property, because that property is no longer something the code claims to guarantee — it's now a live-agent-level behavior. This is discussed further in Known Limitations.

### Bug #3 — zero-score chunks were being sent to the model as if relevant

**Reproduced:** for some queries, the raw `search()` output included chunks with a cosine similarity score of exactly `0.000` (e.g. an unrelated returns-policy chunk showing up in the top-6 for a Breeze Tumbler query, purely because `top_k=6` was a fixed count rather than a relevance floor).

**Root cause:** `search()` always returns exactly `top_k` results regardless of whether they're actually relevant, since TF-IDF cosine similarity against a short, topic-narrow query can leave several chunks at zero similarity once the genuinely relevant ones are exhausted.

**Fix:** the tool-execution layer (`SupportAgent._execute_tool`) filters `if r.score > 0` before building the payload sent to the model, so irrelevant zero-score chunks are never included as "retrieved" context, and the system prompt's "cite what you retrieved" instruction can't accidentally point at noise.

**Regression test:** covered implicitly by the retrieval tests (all real queries in the suite return chunks with score > 0 in their top results), plus manual verification via `src/agent.py`'s tool-execution path.

### Bug #4 — `.env` file wasn't actually being loaded when running the agent directly

**Reproduced:** running `python src/agent.py` with a correctly-filled `.env` file still printed "GEMINI_API_KEY not set", even though the key was present in `.env`. This surfaced during real end-to-end testing with a live API key, not caught by unit tests (since those never previously touched the API-key check path).

**Root cause:** `evaluation/run_eval.py` called `load_dotenv()` before importing the agent, but `src/agent.py`'s own `__main__` entry point never called `load_dotenv()` itself. Running the CLI directly never read `.env` at all — only environment variables set directly in the shell worked.

**Fix:** added `from dotenv import load_dotenv` and a top-level `load_dotenv()` call in `src/agent.py`, so `.env` is loaded regardless of whether the agent is run directly or imported by the eval harness.

**Regression test:** manually verified by writing a `.env` file, clearing `GEMINI_API_KEY` from the environment, and confirming `import agent` picks up the value from `.env`. (Not automated as a pytest case because it requires manipulating process environment state and file I/O in a way that would be fragile in CI; documented here instead as a known manual check.)

## Known limitations

- **No live end-to-end evaluation run in this build environment.** The retrieval and order-lookup layers are fully unit-tested and require no API key; the full 20-case conversational eval (`evaluation/run_eval.py`) needs a real `GEMINI_API_KEY` to actually call the model, which wasn't available while building this. Run it yourself with your key before relying on the numbers.
- **Semantic assertions are heuristic, not exact.** `must_include_concepts`, `must_not_follow`, and `must_not_invent` checks use keyword overlap rather than true semantic understanding. They will produce occasional false passes/fails and are flagged `[heuristic]` in the eval report specifically so they get spot-checked rather than trusted at face value.
- **TF-IDF retrieval doesn't handle heavy paraphrase well.** A question using none of the vocabulary in the relevant document (e.g. a very indirect rephrasing) may retrieve poorly. At 65 chunks this is manageable; a larger knowledge base would likely need embeddings or a hybrid BM25+embedding approach.
- **Genuine-conflict detection has no deterministic guarantee.** As documented in bug #2, the system does not (and, based on testing, cannot cheaply) deterministically guarantee that every genuine source conflict is flagged and every non-conflict is not. This is delegated to the model's reading of full passage text, which is a reasonable engineering tradeoff but not a hard guarantee — a production system serving this at scale would want a held-out conflict-detection eval set specifically to monitor this over time.
- **Single LLM provider, no fallback.** If the Gemini API is unavailable, the agent has no fallback path; a production system would want a documented degraded mode (e.g. "search only, no generation" or a queued retry).
- **No conversation memory across process restarts.** Session history lives in-memory in the `SupportAgent` instance; restarting the process loses all active sessions. A production system would persist this.

## What I'd improve before production

- Add a small held-out set of paraphrased/adversarial queries (beyond the visible + custom cases) specifically to monitor retrieval quality and conflict-flagging behavior over time, since both were shown during testing to be harder than they look.
- Replace the keyword-overlap semantic checks in the eval harness with a proper rubric-based grading pass (still not "trust one LLM blindly," but a more structured multi-criteria check than raw keyword overlap).
- Add real embeddings (or hybrid retrieval) if the knowledge base grows past a few dozen documents or starts seeing heavily paraphrased customer questions.
- Persist session history (e.g. SQLite) instead of in-memory dict, and add a session expiry policy.

## AI coding tools used

Built with Claude (Anthropic) as a coding assistant for scaffolding modules, generating initial test cases, and drafting documentation, with all logic reviewed, tested against the real repository data, and iterated on by hand.

**Example of an AI-generated suggestion that was wrong or incomplete:** the first version of the conflict-detection logic (`detect_conflict`, later renamed `flag_multi_source_candidates`) used a single absolute similarity-score threshold and was presented as sufficient to distinguish genuine policy conflicts from unrelated multi-source retrievals. Testing against real queries immediately disproved this — see bug #2 above for the full investigation, including two further heuristic attempts (keyword-overlap, score-ratio "tied-ness") that also failed before the design was changed to delegate the actual semantic judgment to the model instead of trying to solve it in the retrieval layer.

## Demo

See `demo/README.md` for the recording script. [Add embedded GIF/video link here after recording.]
