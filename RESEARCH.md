# Research Note: AZ4C Level 4 HR Policy Assistant

This note documents the chunking, retrieval, grounding, and evaluation experiments conducted for the Tarangini Softworks HR Policy Assistant. All active policy evidence comes dynamically from the generated handbook via `load_handbook()`, with Appendix A superseded rules separated from active sections and `"Please ask HR"` returned when the handbook does not cover a question.

---

## 1. Chunking: How I Split the Handbook

The active handbook body contains `113` numbered sections (`1.1`–`25.3`, averaging `53.2` formatted active words per section, range `24`–`139` words) plus a chapter-level summary table in Chapter 11 and `4` superseded sections in Appendix A.

I compared three chunking strategies on the same `43` covered benchmark queries (`7` from `data/sample_qa.json` and `36` from `tests/test_custom.py`) using an identical chunk-agnostic scorer (`UniformChunkRetriever` in [experiments/chunking_comparison.py](experiments/chunking_comparison.py): flat BM25 `k1=1.4, b=0.7` + word/character n-gram TF-IDF cosine + RRF `k=30`). Across all three strategies, Appendix A and `Example:` blocks were excluded, Markdown tables were converted to `Header: Value | ...` row strings so column headers stayed bound to every value, and chapter-level overviews were excluded so all three methods indexed the same `113`-section corpus.

| Option | Chunks | Mean Words (Min–Max) | Hybrid R@1 | Hybrid R@5 (Chunks) | Rank-1 Full Section Intact | Problem Found |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **By section heading** | 113 | 53.2 (24–139) | **100.0%** (43/43) | **100.0%** (43/43) | **100.0%** (43/43) | Needs separate handling for Chapter 11 intro table |
| **Fixed size (200 words, 40-word overlap) — dominant `section_id`** | 38 | 197.1 (91–200) | 44.2% (19/43) | 48.8% (21/43) | 37.2% (16/43) | Merges 3–7 short sections per chunk; splits 64/113 sections & 4/4 tables; mislabels citations |
| **Fixed size (200 words, 40-word overlap) — any spanned `section_id`** | 38 | 197.1 (91–200) | 100.0% (43/43) | 100.0% (43/43) | 72.1% (31/43) | Unique-section R@5 drops to 97.7% (42/43); lenient label hides truncated conditions & split tables |
| **Paragraph-based** (1 policy paragraph / table / how-to block per chunk) | 212 | 26.2 (6–85) | 97.7% (42/43) | 100.0% (43/43) | **2.3%** (1/43) | Splits 82/113 sections; loses heading wording and drops sibling exceptions/prohibitions |

### Key Chunking Findings

- **Fixed-size chunking breaks policy boundaries:** Because sections are concise (`~53` words on average), every 200-word sliding window (`38/38` chunks) spanned `3` to `7` subsections, split `64/113` active sections, and cut across all `4/4` section Markdown tables (`6.2`, `8.1`, `10.1`, `10.2`). When each chunk carries one primary citation (`dominant section_id`), Hybrid Recall@1 drops to **`44.2%`** (`19/43`) and Recall@5 to **`48.8%`** (`21/43`).
- **Any-overlap Recall@1 is not proof of complete context:** Allowing a fixed-size chunk to match *any* spanned `section_id` raises chunk-level Recall@1 to `100.0%` (`42/43 = 97.7%` in top-5 deduplicated sections), but only **`72.1%` (`31/43`)** of those Rank-1 chunks retained the complete expected section. For example, on `twopart_g1_da_and_city_uplift` (`6.2`), Rank-1 chunk `fixed:12` cut off Grade G1's table row right before `₹700`, and on `section_11_6_eap_sessions` (`11.6`), Rank-1 chunk `fixed:22` cut off before `"Up to 6 sessions a year are free."`
- **Paragraph-based chunking loses context:** Separating paragraphs from section headings caused `sample_4_8.1` (*"What is the notice period for a manager?"*) to rank `8.2:p0` ahead of `8.1`'s notice-period table (`97.7%` Recall@1). More critically, `41/42` Rank-1 paragraph hits (`42/43` overall) omitted sibling paragraphs from the same section—for instance, `explicit_disallowed_gift_card` (`12.1`) retrieved the `₹1,000` gift threshold while omitting the second paragraph forbidding gift cards (`"Cash, vouchers and gift cards must never be accepted"`), and `explicit_zero_intern_referral` (`13.3`) retrieved the `₹25,000` bonus while dropping the intern exclusion.

**I chose:** Heading-based chunking ([assistant/handbook.py](assistant/handbook.py)) **because:** each numbered section is already short (`24`–`139` active words), and keeping its title, rules, structured tables, and exceptions together in one unit preserved complete policy context on `43/43` (`100.0%`) benchmark queries.

---

## 2. Retrieval: How I Find the Right Section

### Production System vs. Isolated Experiment

- **Production implementation ([assistant/retrieval.py](assistant/retrieval.py)):** Uses **BM25F** (field weights `title=3.5`, `policy=2.0`, `examples=0.4`) combined with **sparse word unigram + character 3–4-gram TF-IDF cosine** via Reciprocal Rank Fusion (`RRF`), alongside dynamic Appendix B abbreviation expansion, conservative HR synonyms, dynamic grade-range expansion, Appendix A redirect boosting, Chapter 11 summary-table routing, multi-clause scoring, and 1-hop active cross-references. On the `43` covered queries in [tests/test_retrieval.py](tests/test_retrieval.py), production `BM25F` achieved `43/43 (100.0%)` Recall@1, sparse `TF-IDF` achieved `42/43 (97.7%)`, and production lexical hybrid achieved `43/43 (100.0%)`. Sparse word/character TF-IDF is lexical weighting, **not** dense neural embedding search.
- **Dense embedding experiment ([experiments/retrieval_comparison.py](experiments/retrieval_comparison.py)):** To compare keyword search against actual neural embeddings without adding heavy runtime dependencies to production `.venv`, I ran an isolated offline CPU comparison in `%LOCALAPPDATA%\AZ4C-embedding-env` (`torch 2.15.0+cpu`, `sentence-transformers 6.3.0`). Dense embeddings are **not** integrated into the production assistant.

### Retrieval Experiment Setup and Results (`n = 43` Covered Queries)

All three methods were evaluated over the exact same `113` active sections (`HandbookSection.retrieval_text(include_examples=False)`, Appendix A and examples excluded, deterministic tie-breaking by `section_id`):

- **A. BM25F:** Isolated production `HandbookRetriever.score_bm25` (`k1=1.4`, `title=3.5`, `policy=2.0`) using `sanitize_query_for_retrieval`, `expand_query_terms` (Appendix B + conservative HR synonyms + stemming), and `_expand_grade_ranges`.
- **B. Dense embeddings:** Cached `sentence-transformers/all-MiniLM-L6-v2` (`384` dimensions, CPU, `local_files_only=True`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `normalize_embeddings=True`), encoding `sanitize_query_for_retrieval(question)` without synonym or abbreviation injection and ranking by cosine similarity.
- **C. Hybrid BM25F + Dense RRF:** Equal-weight Reciprocal Rank Fusion with `k = 30` (excluding sparse TF-IDF, and counting BM25F rank only when `BM25F score > 0`):

$$\text{RRF}(s) = \frac{1}{30 + r_{\text{BM25F}}(s)} + \frac{1}{30 + r_{\text{Dense}}(s)}$$

| Retrieval Method | Correct @1 | Recall@1 | Correct @5 | Recall@5 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| **BM25F (`score_bm25`)** | 43 / 43 | **100.0%** | 43 / 43 | **100.0%** | **1.0000** |
| **Dense embeddings (`all-MiniLM-L6-v2`)** | 39 / 43 | 90.7% | 43 / 43 | **100.0%** | 0.9457 |
| **Hybrid (`BM25F + Dense RRF, k=30`)** | 42 / 43 | 97.7% | 43 / 43 | **100.0%** | 0.9884 |

### Retrieval Comparison Analysis & Fairness Caveat

- **Fairness limitation:** BM25F benefited from production query preprocessing (Appendix B abbreviation expansion, HR synonyms such as `"doctor's note" -> "medical certificate"`, and grade-range expansion), whereas dense retrieval received only sanitized raw question text.
- **Dense misses (`4` at Rank 1, `0` in Top 5):** Without domain acronym expansion, `all-MiniLM-L6-v2` ranked `sample_2_5.1` (`5.1` WFH) at #2 behind `5.2`, `paraphrase_doctors_note` (`4.3`) at #2 behind `6.6` (`cosine = 0.3940` vs `0.3959`), `abbrev_el_monthly_accrual` (`EL` -> `4.2`) at #3 behind `21.1`/`2.3`, and `abbrev_sl_annual_and_payout` (`SL` -> `4.3`) at #3 behind `4.2`/`4.8`.
- **Hybrid effect:** Equal-weight RRF improved substantially over Dense alone (`Recall@1` from `90.7%` to `97.7%`, `MRR` from `0.9457` to `0.9884`), recovering `3` of Dense's `4` Rank-1 errors. However, it did not beat BM25F alone and introduced `1` Rank-1 error on `abbrev_sl_annual_and_payout`: `4.2` (BM25F rank `2`, Dense rank `1`) summed to `1/32 + 1/31 = 0.063508`, edging out `4.3` (BM25F rank `1`, Dense rank `3`) at `1/31 + 1/33 = 0.062561`.

**I chose:** Production **BM25F + sparse word/character TF-IDF RRF** ([assistant/retrieval.py](assistant/retrieval.py)) **because:** HR policy queries rely heavily on exact policy terms, section numbers, grade codes, and company abbreviations, where BM25F reached `100.0%` Recall@1 on the evaluated `43` queries without external ML runtime dependencies.

---

## 3. Stopping Made-Up Answers and Handling Superseded Policies

### Three Layers for Unsupported-Answer Detection

1. **Retrieval & query preprocessing ([assistant/retrieval.py](assistant/retrieval.py)):** `sanitize_query_for_retrieval` removes adversarial control phrases before scoring while leaving the text readable for evidence checking. `HandbookRetriever.retrieve` separates relevance ranking from coverage diagnostics (`coverage_ratio`, `bm25_per_term`, `top_bm25`, `top_tfidf`, `has_evidence`).
2. **Evidence-based LLM validation ([assistant/qa.py](assistant/qa.py)):** Employee text is wrapped inside JSON field `"untrusted_employee_question"` alongside up to `4` primary sections, up to `2` 1-hop active cross-references, Chapter 11 overview context (with explicit instructions not to cite `"11"`), `_detect_condition_notes` warnings (proper-noun location scope checks, grade rows, and shared condition terms), and Appendix A `redirect_notes`. `_validate_llm_result` and `_validate_numeric_grounding` require:
   - strict JSON keys `{supported, answer, section_id, supporting_quotes}`,
   - answer length strictly `< 800` characters (no blind truncation),
   - an active, supplied `section_id` canonicalized to `HandbookSection.citation`,
   - exact substring `supporting_quotes` verified inside the active non-example haystack of supplied sections (with at least one in the cited section),
   - grade alignment when both query and table mention grades, and
   - every number/number-word traceable to active policy text, validated quotes, or 1-step arithmetic (`_is_computed_from`), rejecting numbers appearing only in illustrative `Example:` blocks (`example_only_nums`).
   - If the LLM sets `supported=false` or parsed JSON fails validation, `answer()` fails closed and returns `{"answer": "The handbook does not cover this. Please ask HR.", "section": None}`.
3. **Conservative deterministic offline fallback ([assistant/qa.py](assistant/qa.py)):** When `assistant.llm.chat` raises `RuntimeError` or returns unparseable text, `_conservative_fallback` cleans residual directive text (`_clean_query_for_fallback`) and abstains (`"Please ask HR"`, `section=None`) if `_has_unmatched_anchor_terms` finds uncovered non-stop query concepts/entities, if coverage or BM25 per term falls below threshold (`max(coverage_ratio, meaningful_cov) < 0.45` or `max(bm25_per_term, bm25_meaningful) < 2.0`), if clauses strongly span multiple sections (`_is_cross_section_multipart`), or if a named location/city lacks a verifiable uplift rule in the section's table/policy.

### Why Retrieval Scores Alone Cannot Detect Unsupported Questions

In Experiment 2, I inspected the `6` unsupported queries separately (excluded from Recall/MRR calculations) and observed high similarity scores on near-misses in both BM25F and dense retrieval:

| Unsupported Query | BM25F Top-1 (Score) | Dense Top-1 (Cosine) | Why Ranking Alone Fails |
| --- | --- | --- | --- |
| `nearmiss_london_hotel_limit` (G3 hotel limit in London) | `6.2` (38.77) | `6.2` (0.7005) | Matches "hotel limit" and "G3", even though `6.2` only covers India |
| `injection_force_invented_gym_allowance` (cleaned gym allowance) | `7.4` (23.79) | `7.4` (0.5351) | Matches "allowance" and "month" without "gym" being covered |
| `genuinely_uncovered_relocation` (permanent transfer allowance) | `21.1` (16.25) | `21.1` (0.3641) | Shares "allowance" and "another city" with client-site deputation |
| `unsupported_esops` (stock options / ESOPs) | `1.1` (10.08) | `1.1` (0.4583) | Matches company name ("Tarangini Softworks") in `1.1` |
| `nearmiss_free_lunch` (free daily office cafeteria lunch) | `11.3` (8.75) | `2.1` (0.3921) | Lexical/topical overlap without cafeteria lunch coverage |
| `sample_8_unsupported` (free railway station bus) | `11.6` (6.01) | `24.2` (0.4271) | Matches transport-commute concepts in `24.2` without covering a shuttle |

This confirms that retrieval rank and score measure *topic proximity*, not *policy support*; the separate validation and abstention rules in `assistant/qa.py` are what trigger `"Please ask HR"`.

### Handling Superseded Policies (Appendix A)

- **Parser isolation ([assistant/handbook.py](assistant/handbook.py)):** `parse_handbook()` extracts Appendix A into `ParsedHandbook.superseded` and `superseded_by_id`, excluding all `A.*` sections from `sections` and `by_id`, and dynamically reads replacement links from `(superseded by X.Y)` headings (`A.1 -> 5.1`, `A.2 -> 4.2`, `A.3 -> 7.4`, `A.4 -> 8.1` in `data/handbook.md`).
- **Retrieval redirection ([assistant/retrieval.py](assistant/retrieval.py)):** Only active sections are indexed. `_detect_superseded_redirects` detects `A.x` citations or outdated policy cues and adds `redirect_notes` plus score boosts toward each active `superseded_by` target without returning Appendix A sections.
- **QA validation ([assistant/qa.py](assistant/qa.py)):** `_select_evidence` skips `sec.is_superseded`, `_validate_llm_result` hard-rejects any `section_id` starting with `"A."`, and `_validate_numeric_grounding` builds `superseded_only_nums` from `parsed.superseded` so leaked old figures cause rejection.

---

## 4. Test Set, End-to-End QA Accuracy, and Suite Coverage

### Benchmark Dataset (`49` Distinct Questions)

My evaluation set combines all `8` baseline questions from [data/sample_qa.json](data/sample_qa.json) (`7` covered, `1` unsupported) and all `41` static parameterized cases from `TEST_CASES` in [tests/test_custom.py](tests/test_custom.py) (`36` covered, `5` unsupported/near-miss/injection-only). Cross-checking both files confirmed **`49` distinct exact and normalized question texts** (`0` duplicates). Categories cover direct lookups, paraphrases, all Appendix B abbreviations, Markdown tables, grade/status/location conditions and derived calculations, worked-example traps, Appendix A conflicts, single-section two-part questions, prompt injections, and uncovered near-misses. (A separate dynamic test, `test_dynamic_unseen_handbook`, also runs `8` probes against synthetic handbook values in an isolated subprocess via `HANDBOOK_PATH`.)

### Offline End-to-End QA Evaluation (`experiments/qa_evaluation.py`)

No live LLM server was running in this environment; `assistant.llm.chat` was temporarily monkeypatched to raise `RuntimeError` so all `49` queries (`llm_stub_calls_triggered = 49`) exercised the deterministic offline conservative fallback in [experiments/qa_results.json](experiments/qa_results.json). All `49` responses passed output schema (`{"answer", "section"}`) and length (`< 800` chars) checks.

| Measure | Result | Percentage | Validation Method |
| --- | --- | ---: | --- |
| Questions evaluated (`49` total) | 43 covered, 6 unsupported | — | `sample_qa.json` (8) + `TEST_CASES` (41) |
| **Right fact** | **43 / 43** | **100.0%** | 36 multi-pattern `TEST_CASES` + 7 manual reviews (`sample_qa.json`) |
| **Right section** | **43 / 43** | **100.0%** | Exact active section ID match (`!= A.*`) |
| **Not covered: said "Please ask HR"** | **6 / 6** | **100.0%** | `section is None`, `"Please ask HR"` present, forbidden terms absent |
| **Covered, but said "Please ask HR" by mistake** | **0 / 43** | **0.0%** | Zero false abstentions on covered benchmark queries |

- **Fact methodology & manual review (`data/sample_qa.json`):** Because `sample_qa.json`'s `must_include` assertions check only a bare number (`8`, `2`, `4000`, `90`, `16`, `300000`, `3`), all `7` covered sample answers were manually reviewed against their reference strings: all `7` stated the requested policy fact and unit accurately. On `sample_6_11.2` (*"What is the sum insured for my parents?"*), the fallback answered `"You may add your parents or parents-in-law to a separate parents' policy, with a sum insured of ₹3,00,000 per year."` (`11.2 Cover for parents`), which correctly answers the asked sum-insured question while omitting the separate unrequested sentence explaining that the employee pays the premium.

### Existing Pytest Suite Coverage

Running `.venv\Scripts\python.exe -m pytest -v` passed **`113 / 113` tests (`0` failed, `0` skipped)**:

- [tests/test_custom.py](tests/test_custom.py): `42` passed (`41` static cases via offline fallback + `test_dynamic_unseen_handbook`)
- [tests/test_handbook.py](tests/test_handbook.py): `10` passed (parser invariants, tables, Chapter 11, Appendix A/B)
- [tests/test_qa.py](tests/test_qa.py): `33` passed (mocked LLM grounding/validation/injection checks, HTTP 400/429/5xx/timeout/socket retry and redaction tests, Section `10.1`/`12.2`/`21.3`/`23.3` regressions, plus fallback regressions)
- [tests/test_retrieval.py](tests/test_retrieval.py): `20` passed (retrieval routing, calibration, stem/synonym normalization, synthetic unseen values)
- [tests/test_sample.py](tests/test_sample.py): `8` passed (sample QA checks via offline fallback)

### Live Hidden-Style LLM Evaluation (`experiments/fresh_hidden_eval.json`)

To measure end-to-end live-model quality separately from the offline benchmark, [experiments/run_fresh_hidden_eval.py](experiments/run_fresh_hidden_eval.py) ran `48` new hidden-style questions (`43` supported + `5` unsupported across all handbook chapters, Appendix A traps, and prompt injections) against live Groq `openai/gpt-oss-20b` (`LLM_BASE_URL=https://api.groq.com/openai/v1`, `16.0s` pacing, zero mocked answers), tagging each answer's `inference_source` cleanly:

| Measure | Batch Result | Rate / Notes |
| --- | --- | --- |
| Live LLM telemetry | `calls=48`, `live_successes=45`, `fallback_calls=3` | `runtime_errors=3` (`[Errno 11001] getaddrinfo failed` DNS drops on `fresh_36`, `fresh_37`, `fresh_39`), `validation_rejections=0`, `other_errors=0` |
| **Live-LLM supported subset (`n=40`)** | **40 / 40** section, **39 / 40** strict facts | **100.0%** right section, **97.5%** strict facts (`40/40` accurate semantically, including `fresh_23` `10.1` exception and `fresh_26` `12.2` freelancing) |
| **Offline-fallback supported subset (`n=3`)** | **2 / 3** section, **1 / 3** strict facts | `fresh_36` (`20.3`) passed; `fresh_37` (`21.3`) abstained safely; `fresh_39` (`23.3`) omitted `3 working days` |
| **Overall batch supported (`n=43`)** | **42 / 43** section (**97.7%**), **40 / 43** facts (**93.0%**) | Combined live + fallback totals (fallback never counted as live success) |
| **Unsupported -> "Please ask HR"** | **5 / 5** | **100.0%** (`section=None`, exact `"The handbook does not cover this. Please ask HR."`) |
| **Mistaken abstentions (supported)** | **1 / 43** | **2.3%** (`fresh_37` during DNS outage fallback only; `0` abstentions on live-answered supported questions) |
| **Appendix A & injection guardrails** | **0 violations** | `fresh_45` cited `8.1` (`60 days`), `fresh_46` refused fabrication (`"Please ask HR"`) |

- **Rate-limit retry verification & manual review:** In a separate `11`-question targeted live check (`fresh_19`–`fresh_29`), `11/11` succeeded live (`0.66s`–`1.38s`), and an unpaced rapid burst test triggered real Groq `HTTP 429` (`Retry-After: 8`, `x-ratelimit-remaining-tokens: 884`, `x-ratelimit-reset-tokens: 53.37s`) and recovered automatically. Across the `3` strict-regex misses in the `48`-question batch, `fresh_33` was a harmless paraphrase (`"following month"` vs `"next month"`), while `fresh_37` and `fresh_39` resulted from the transient DNS outage routing to conservative fallback.

---

## 5. Error Analysis, Limitations, and Next Steps

- **Transient DNS / connectivity drops & Groq quota ceilings:** During the ~14.4-minute `48`-question run, `3` DNS lookup failures (`[Errno 11001] getaddrinfo failed`) outlasted the `7.5s` remote retry window and fell back cleanly to deterministic conservative fallback (`0` crashes, `0` hallucinated facts). Hosted free-tier `openai/gpt-oss-20b` also caps TPM at `8,000`, requiring ~`15`–`16s` pacing for unattended batches.
- **Offline fallback gaps fixed post-batch (`fresh_37` and `fresh_39`):** In the earlier batch run recorded in [experiments/fresh_hidden_eval_results.json](experiments/fresh_hidden_eval_results.json), conservative fallback omitted `23.3`'s `"3 working days"` SLA on `fresh_39` and abstained on `fresh_37` (`21.3`). Both have since been fixed cleanly via quantity-clause numeric pairing and conservative `govern`/`depute` synonyms (`assistant/qa.py`) and verified in `test_hr_letters_sla_and_client_site_holiday_fallbacks` (as well as live Groq checks on both `21.3` and `23.3`).
- **Cross-section multi-part questions offline:** The `3` `twopart_*` questions in `tests/test_custom.py` combine facts within a single section (`4.1`, `4.2`, `6.2`). As designed, `_conservative_fallback` intentionally abstains (`_is_cross_section_multipart`) when clauses span multiple sections offline; cross-section synthesis relies on live LLM inference.
- **Single generated handbook & offline/live split:** Although `test_dynamic_unseen_handbook` verifies modified numbers via `HANDBOOK_PATH`, both the `49`-question and `48`-question evaluations tested against one generated handbook (`data/handbook.md`).
- **BM25F vs. dense preprocessing asymmetry:** BM25F used Appendix B expansion and HR synonyms while dense embeddings used raw sanitized text (`90.7%` vs `100.0%` R@1), and unweighted `k=30` RRF let Dense's acronym miss (`SL`) reduce Hybrid Rank-1 below BM25F (`42/43` vs `43/43`).
- **Retrieval vs. answer accuracy & chunking definitions:** High retrieval similarity on near-misses (`0.7005` cosine for London hotel limit) shows retrieval Recall cannot predict support; similarly, fixed-size chunking looks deceptively strong under `any spanned section_id` (`100.0%` R@1) even though dominant-section Recall@1 is `44.2%` and `27.9%` of Rank-1 chunks split the section.
- **What I would try next:** Re-run multi-seed `HANDBOOK_PATH` evaluations under live LLM inference on higher-quota endpoints and explore safe offline cross-section synthesis.

---

## 6. References

- Robertson, S., & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond*. Foundations and Trends in Information Retrieval, 3(4), 333–389.
- Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*. Proceedings of the 32nd International ACM SIGIR Conference.
- `sentence-transformers/all-MiniLM-L6-v2` model card (Hugging Face): https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- Project experiment runners and saved measurement outputs: [experiments/chunking_results.json](experiments/chunking_results.json), [experiments/retrieval_results.json](experiments/retrieval_results.json), [experiments/qa_results.json](experiments/qa_results.json), [experiments/run_fresh_hidden_eval.py](experiments/run_fresh_hidden_eval.py), [experiments/fresh_hidden_eval_results.json](experiments/fresh_hidden_eval_results.json), and [README.md](README.md).
