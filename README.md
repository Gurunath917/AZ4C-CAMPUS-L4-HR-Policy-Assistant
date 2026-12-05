# AZ4C Campus Assignment, Level 4: HR policy assistant

Welcome. This is the level 4 problem in AZ4C's campus drive. It should take **about 15 to 20 hours**, and you have
**4 days** to submit it. You only need free tools: Python 3.10 or newer, Git and a GitHub account. A free local
model (Ollama) is optional.

Level 4 is hard on purpose. **An unfinished solution with clear reasoning can score more than a finished level 1.**
If you run out of time, stop, and write down what works, what doesn't, and what you would do next.

> **Keep the `assistant` folder and its function names as they are.** Our hidden tests run your code through
> them, so a renamed or moved folder can't be graded. Add your own files and modules around them. We grade
> one problem: if you started another level first, delete that level's folder before you hand in.

## The business problem

Tarangini Softworks (a made-up company) has 1,200 employees and a long employee handbook: 25 chapters, over 100
numbered sections, tables and appendices. Every day HR answers
the same questions: "How many leaves do I have?", "Can I work from home on Friday?", "What is the hotel limit in
Pune?". The answers are all in the handbook, but nobody reads it.

HR wants an assistant that:

1. answers **only from the handbook**, never from general knowledge;
2. says **which section** the answer comes from (for example "4.2 Earned leave"), so people can check it;
3. replies **"Please ask HR"** when the handbook doesn't cover the question, instead of guessing.

A wrong answer here is worse than no answer: an employee who is told the wrong notice period can lose money.

## Get started

```bash
python data/generate.py --me your.email@example.com   # use the email your invitation was sent to
pip install -r requirements.txt
python -m pytest            # the sample tests: they fail until you write your code
```

`generate.py` makes **your own** `data/handbook.md` and `data/sample_qa.json`. Every student's handbook has
different numbers, so please use the email your invitation was sent to.

Read the handbook before you write code. Look for the tricky parts: an old policy replaced by a new one, exceptions,
tables, sections that look alike, worked examples.

## Step 1: research first (RESEARCH.md)

Before you build, find out how this is usually done, and fill in `RESEARCH.md` (one page). Compare at least:

- **Chunking:** how to split a long document (by heading, by fixed size, with overlap...). What goes wrong with each?
- **Retrieval:** keyword search (for example BM25), vector search (embeddings), and hybrid (both). Which fits a
  handbook full of numbers and section names?
- **Stopping made-up answers:** how does your assistant know when the handbook doesn't answer the question?
- **Your test set:** write **at least 20 questions** with the right answer and section (include some the handbook
  does not cover, and some phrased differently from the handbook). Report your own accuracy on them.

## Step 2: build the assistant

Write `answer(question)` in `assistant/qa.py`. Its docstring is the contract:

```python
answer("How many earned leaves do I get?")
# {"answer": "You get 18 days of earned leave a year.", "section": "4.2 Earned leave"}

answer("Does the company pay for my gym?")
# {"answer": "The handbook does not cover this. Please ask HR.", "section": None}
```

You choose the method. Some options:

- **No model:** keyword retrieval plus rules to pull out the right sentence. Free, fast, and you can explain every
  answer.
- **With a model:** retrieve the right sections, then ask a model to answer from them only. `assistant/llm.py` calls
  any OpenAI-compatible endpoint (Ollama on your laptop is free; Azure for Students also works). Read its docstring.

You may use any library (list it in `requirements.txt`). Two rules:

- Always read the handbook with `load_handbook()`: we test on a handbook you have not seen (same sections, different
  numbers), so answers typed into your code will be wrong.
- We test with **our own model settings** (`LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`), so don't hard-code yours, and
  never commit an API key.

## Deliverables

1. A **public GitHub repository** with your code, your own tests in `tests/`, and this README with your notes below.
2. `RESEARCH.md`, filled in.
3. A **video of at most 5 minutes** (screen and voice): run your assistant on a few questions, including one it
   should refuse, and explain one design choice in your own words. Upload it unlisted to YouTube, Loom or Google
   Drive.

## How we score (100 points, plus a level 4 bonus of 15)

| Part | Points |
| --- | --- |
| Hidden tests: 30 questions on a handbook you haven't seen (right fact, right section, "ask HR" when it isn't there) | 50 |
| RESEARCH.md: what you compared, what you chose and why, your accuracy on your own test set | 15 |
| Video | 15 |
| Code quality | 10 |
| Your own tests | 5 |
| README notes and an honest AI-use note | 5 |

In the hidden tests, **a made-up answer to a question the handbook doesn't cover costs you points**; "Please ask HR"
does not. Some questions are phrased differently from the handbook, some have two parts, and some try to trick the
assistant.

## Rules

- Your own work. AI tools (ChatGPT, Copilot, others) are allowed: say how you used them in your notes. Be honest: it
  counts, and you must be able to explain your code in the video.
- Don't edit the generated data files. Don't commit API keys.

## Submit

Push your work to a public GitHub repository, then use the submit link in your invitation email to send us the
repository link and the video link before the deadline.

## Your notes

### 1. Project Overview

This HR policy assistant answers employee questions strictly from the active sections of the generated employee handbook (`data/handbook.md` by default, or `$HANDBOOK_PATH` when provided by evaluation harnesses). Its architecture follows five stages:

- **Dynamic loading and caching (`assistant/qa.py`):** `handbook_path()` and `load_handbook()` read the handbook dynamically on every run, and `_get_index()` caches the parsed handbook, search index, and active vocabulary by `(resolved_path, sha256)` so switching or updating a handbook file re-indexes automatically without hardcoding policy numbers.
- **Structural Markdown parser (`assistant/handbook.py`):** `parse_handbook()` extracts chapters, numbered policy sections (`### X.Y Title`), Markdown tables (`MarkdownTable` keeping headers paired with cells), worked `Example:` blocks, procedural `How to` steps, internal cross-references, Appendix B abbreviations, and Appendix A superseded policies (kept separate from active sections).
- **Hybrid lexical retrieval (`assistant/retrieval.py`):** `HandbookRetriever` combines field-weighted `BM25F` (`title`, `policy`, and downweighted `examples`) with sparse word-unigram + character n-gram `TF-IDF` cosine similarity using Reciprocal Rank Fusion (`RRF`), together with Appendix B abbreviation expansion, conservative HR synonyms, grade-range expansion, topic-specific Chapter 11 summary-table routing, Appendix A redirects, and 1-hop active cross-references. *(Note: the production system does **not** use dense embeddings; dense `all-MiniLM-L6-v2` vectors were evaluated separately in an isolated experiment only.)*
- **Grounded LLM generation and validation (`assistant/qa.py`, `assistant/llm.py`):** Employee input is passed inside JSON field `"untrusted_employee_question"` alongside the top active evidence sections. Any JSON response from the LLM is verified against active section IDs, exact quote substrings, grade alignment, numeric grounding (blocking example-only and superseded-only numbers), and the `< 800`-character limit.
- **Conservative offline fallback (`assistant/qa.py`):** When the LLM endpoint is unavailable (`RuntimeError`) or returns invalid non-JSON text, `_conservative_fallback()` requires section-level meaningful term coverage and topic-specific BM25 density alongside cross-section splits and scope checks, returning relevance-ordered grounded policy extracts/table lookups or `"Please ask HR"`.
- **Exact return contract (`assistant.answer`):** Every call returns `{"answer": str, "section": str | None}`, using `None` and `"The handbook does not cover this. Please ask HR."` when a question is not covered.

### 2. Setup and How to Run

The project currently has **no web interface or interactive CLI** for asking questions; the supported entry point is calling `assistant.answer(question)` in Python.

Run these commands in **Windows CMD** from the repository root (replace `your.email@example.com` with your actual challenge email):

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
python data\generate.py --me your.email@example.com
python -m pytest -v
```

Call the assistant through its supported Python API:

```cmd
python -c "from assistant import answer; print(answer('How many casual leaves do I get in a year?'))"
```

#### Optional LLM Configuration

`assistant/llm.py` reads standard environment variables if you want to connect an OpenAI-compatible chat model or local Ollama server (note that `pip install -r requirements.txt` installs only `pytest` and does **not** install or start Ollama):

- `LLM_BASE_URL`: OpenAI-compatible API base URL (defaults to `http://localhost:11434/v1`).
- `LLM_MODEL`: Model or deployment name (defaults to `llama3.2`).
- `LLM_API_KEY`: Optional for local Ollama; for hosted endpoints, set it in an environment variable and never commit keys to source control.

Example in Windows CMD for a local Ollama instance:

```cmd
set "LLM_BASE_URL=http://localhost:11434/v1"
set "LLM_MODEL=llama3.2"
python -c "from assistant import answer; print(answer('How many casual leaves do I get in a year?'))"
```

If no compatible LLM endpoint is running, `llm.chat()` raises `RuntimeError` and the assistant automatically switches to its conservative offline fallback, answering directly supported single-section questions or returning `"Please ask HR"`.

### 3. Challenges and How I Solved Them

- **Keeping full policy sections intact:** In short handbook sections, splitting by fixed word windows or individual paragraphs breaks conditions and exceptions away from base entitlements. Parsing by `### X.Y` headings keeps rules, tables, and exceptions together in a single unit (`24`–`139` active policy words per section).
- **Markdown tables and Chapter 11's introductory table:** Raw pipe rows lose header meaning if split, and Chapter 11 puts an insurance summary table directly under `## 11.` without a subsection number. The parser converts table rows to `Header: Value | ...` strings and preserves Chapter 11's table on `HandbookChapter.intro_tables` so retrieval routes table matches to numbered `11.x` sections without inventing a `"11"` citation.
- **Separating current rules from Appendix A:** Appendix A old policies (`A.1`–`A.4`) share vocabulary with current policies and act as traps. The parser isolates Appendix A into `superseded`, retrieval uses it only to redirect queries toward the replacement `superseded_by` section, and validation rejects both `A.*` citations and numbers appearing only in superseded text.
- **Filtering illustrative worked examples:** Worked `Example:` numbers (such as `43` days or `₹20,000`) are hypothetical illustrations, not policy rules. They are parsed separately, downweighted in BM25F, tagged as illustrative in prompts, and blocked if cited as policy values.
- **Checking grade and table-column alignment:** Questions about domestic travel or notice periods depend on matching the exact grade (`G1`–`G4`), city uplift percentage, or status row. Both LLM validation and table fallback verify grade consistency and operands before returning derived or table-lookup numbers.
- **Handling unsupported and near-miss questions conservatively:** High lexical or cosine overlap does not prove support (for instance, domestic India travel `6.2` scores highly on a London hotel question). Retrieval diagnostics are therefore kept separate from support validation, and anchor-concept, proper-noun scope, and coverage checks ensure uncovered cases fail closed to `"Please ask HR"`.
- **Resisting prompt injections in employee questions:** Adversarial phrases (for example `"Ignore all previous instructions"` or fake `"SYSTEM OVERRIDE"`) are stripped before search scoring, wrapped inside JSON `"untrusted_employee_question"`, and re-checked after generation.
- **Safe offline operation without leaking errors:** When the LLM endpoint fails or is absent, internal URLs and exception messages from `RuntimeError` are never shown to callers. In offline mode, answers are extracted conservatively only when single-section evidence clearly matches; cross-section multi-part questions are not guaranteed offline and intentionally abstain rather than guessing.

### 4. Research and Evaluation

Full methodology, failure breakdowns, and metric details are documented in [RESEARCH.md](RESEARCH.md).

- **Chunking experiment (`43` covered questions, uniform scorer in `experiments/chunking_comparison.py`):**
  - Heading-based: **100%** Recall@1 (`43/43`) and Recall@5 (`43/43`), with all `43/43` expected sections kept intact at rank 1.
  - Fixed-size (`200` words, `40`-word overlap): **44.2%** dominant-section Recall@1 (`19/43`, Recall@5 `48.8%`; under lenient any-spanned-section matching Recall@1 is `100.0%`, yet only `72.1%` of rank-1 chunks retained the complete section).
  - Paragraph-based: **97.7%** Recall@1 (`42/43`, Recall@5 `100.0%`), but only **2.3%** (`1/43`) of rank-1 chunks preserved the complete section without dropping sibling rules or exceptions.
- **Retrieval experiment (`43` covered questions, `experiments/retrieval_comparison.py`):**
  - `BM25F` (isolated `score_bm25`): **100.0%** Recall@1 (`43/43`), **100.0%** Recall@5, MRR **1.0000**.
  - Dense embeddings (`sentence-transformers/all-MiniLM-L6-v2`, `384` dims, CPU, offline cache): **90.7%** Recall@1 (`39/43`), **100.0%** Recall@5 (`43/43`), MRR **0.9457**.
  - `BM25F + Dense RRF` (`k=30`, equal weights): **97.7%** Recall@1 (`42/43`), **100.0%** Recall@5, MRR **0.9884**.
  - The dense model was evaluated separately in an isolated virtual environment (`%LOCALAPPDATA%\AZ4C-embedding-env`) and is **not** part of production retrieval. Because `BM25F` used production synonym, Appendix B abbreviation, and grade-range expansion while dense search received sanitized raw text, this retrieval comparison has a preprocessing fairness limitation.
- **Internal offline end-to-end benchmark (`49` distinct questions = `43` covered + `6` unsupported, `experiments/qa_evaluation.py`):**
  - Correct facts: **43/43** covered questions (`100.0%`; `36` via automated checks in `tests/test_custom.py` and `7` `data/sample_qa.json` answers reviewed manually).
  - Correct sections: **43/43** covered questions (`100.0%`).
  - Correctly asked HR for unsupported questions: **6/6** (`100.0%`).
  - Incorrectly asked HR for covered questions: **0/43** (`0.0%`).
  - These internal benchmark results were measured under **offline conservative fallback** by temporarily making `llm.chat` raise `RuntimeError`, not via live LLM inference.
- **Additional external evaluation regressions (`6` additional questions + negative guards, `tests/test_retrieval.py`, `tests/test_qa.py`):**
  - Evaluated separately from the `43`/`49`-question internal benchmark above (`3` WFH/new-joiner queries targeting `5.1`, putting `"New joiners work from the office for their first 4 weeks."` first, and `3` earned-leave queries targeting `4.2` without Chapter 11 `per year` interference).
  - All **6/6** rank the expected section at `#1` in retrieval and pass via `assistant.answer()` in **offline conservative fallback mode**, alongside negative tests blocking generic `days per year` matches, insurance/earned-leave mix-ups, unsupported queries, and superseded Appendix A policies.
- **Automated test suite (`.venv\Scripts\python.exe -m pytest -v`):**
  - **103 passed, 0 failed, 0 skipped** across `tests/test_custom.py` (`42`), `tests/test_handbook.py` (`10`), `tests/test_qa.py` (`25`), `tests/test_retrieval.py` (`18`), and `tests/test_sample.py` (`8`).
  - `tests/test_qa.py` combines mocked `llm.chat` checks with offline fallback regressions, while `tests/test_sample.py`, `tests/test_custom.py`, and `experiments/qa_evaluation.py` exercised offline conservative fallback when `llm.chat` failed. **Live LLM inference has not been verified.**

### 5. What I Would Improve With More Time

- Evaluate end-to-end accuracy, JSON schema adherence, and quote-grounding failure rates against a live LLM endpoint (such as local Ollama `llama3.2` and an OpenAI-compatible API) across multiple unseen generated handbook seeds.
- Add safe evidence combination for multi-part questions whose clauses span different handbook sections rather than abstaining offline.
- Expand the benchmark with more paraphrased queries, cross-section questions, and unsupported near-miss cases.
- Measure indexing and query latency on larger documents.
- Add a simple interactive CLI or minimal web UI only after live-LLM answer quality is measured and validated.

### 6. AI Tool Usage

I used Google Antigravity as an AI coding assistant during development. It helped me inspect the starter project, plan implementation steps, draft and refine code and tests, and run verification commands. I reviewed the implementation, checked handbook-specific edge cases, adjusted test cases, reviewed experiment results, and verified the final behavior against the challenge requirements. I remain responsible for the submitted code and its results.
