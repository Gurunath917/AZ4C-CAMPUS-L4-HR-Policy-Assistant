# Technical Research Report
## AZ4C Level 4 – AI-Powered HR Policy Assistant

**Organization:** Tarangini Softworks
**Project:** HR Policy Assistant
**Focus Areas:** Document Processing · Information Retrieval · Retrieval-Grounded Generation · Policy Validation · Prompt Injection Protection · Evaluation

---

## Executive Summary

This research documents the engineering experiments and design decisions behind an AI-powered HR Policy Assistant developed for the AZ4C Level 4 challenge.

The primary objective was to build a system that answers employee questions using the company handbook while avoiding unsupported claims, outdated policies, incorrect numerical answers, and prompt-injection attempts.

Rather than selecting a retrieval strategy based on assumptions, I compared multiple chunking and retrieval approaches using a consistent benchmark. I also evaluated how the system handles unsupported questions, superseded policies, structured tables, numerical conditions, and multi-part queries.

The experiments led to five major engineering decisions:

1. **Section-based chunking:** Keeping each numbered policy section intact preserved its rules, tables, conditions, and exceptions.
2. **Hybrid lexical retrieval:** BM25F combined with sparse word- and character-level TF-IDF provided the strongest measured retrieval performance.
3. **Evidence-grounded generation:** The LLM must produce answers supported by exact quotations from active handbook sections.
4. **Deterministic validation:** Separate validation layers check citations, numerical claims, policy polarity, answer completeness, and output structure.
5. **Conservative fallback:** When the handbook cannot support an answer, the system returns the exact response `Please ask HR`.

The selected chunking and retrieval approaches achieved **100% Recall@1 on the 43 covered queries** in the original retrieval benchmark. Subsequent development expanded the automated test suite to 132 tests, with all 132 reported passing in both offline and live Ollama verification.

The central design principle is simple:

> A reliable HR assistant should prefer an honest unanswered question over a confident but unsupported policy answer.

---

# 1. Problem Understanding and Engineering Objectives

An HR handbook contains more than ordinary text. It includes:

- Numbered policy sections and subsections.
- Tables containing grade-wise allowances and limits.
- Conditions and exceptions.
- Approval requirements and deadlines.
- Cross-references between policy sections.
- Superseded policies that must not be treated as current.
- Illustrative examples that explain calculations but do not establish policy.

A basic keyword search or generic LLM can retrieve related information without necessarily retrieving the complete policy rule.

For example, retrieving a hotel allowance amount without its grade, city, or travel conditions can produce an incorrect answer. Similarly, retrieving an older policy can cause the assistant to provide an outdated entitlement.

I therefore focused on the following engineering objectives:

| Objective | Engineering requirement |
|---|---|
| Accurate retrieval | Retrieve the correct active policy section |
| Complete context | Preserve tables, conditions, and exceptions |
| Grounded answers | Require supporting evidence from the handbook |
| Numerical reliability | Validate amounts, percentages, durations, and calculations |
| Policy version awareness | Separate superseded policies from active policies |
| Security | Treat employee questions as untrusted input |
| Safe abstention | Return `Please ask HR` when evidence is insufficient |
| Maintainability | Load policy content dynamically rather than hardcoding answers |

---

# 2. Chunking Strategy: Preserving Policy Context

## 2.1 Why Chunking Matters

The handbook contains:

- 113 numbered active sections (`1.1`–`25.3`).
- A Chapter 11 summary table.
- Four superseded sections in Appendix A.
- An average of 53.2 formatted active words per numbered section.

The active sections are relatively short. Therefore, I investigated whether splitting them into fixed-size or paragraph-level chunks would improve retrieval or damage policy context.

The objective was not simply to maximize retrieval scores. A retrieved chunk also needed to preserve the complete policy rule required to answer the question.

## 2.2 Experimental Setup

I compared three strategies using the same 43 covered benchmark queries:

- 7 questions from `data/sample_qa.json`.
- 36 covered questions from `tests/test_custom.py`.

All approaches used the same chunk-agnostic scorer:

- BM25 (`k1 = 1.4`, `b = 0.7`).
- Word and character n-gram TF-IDF cosine similarity.
- Reciprocal Rank Fusion (`RRF`, `k = 30`).

To ensure a fair corpus comparison:

- Appendix A was excluded.
- Illustrative `Example:` blocks were excluded.
- Chapter-level overviews were excluded.
- Markdown tables were converted into row-oriented text so that column headers remained associated with their values.

## 2.3 Experimental Results

| Chunking strategy | Chunks | Mean words | Hybrid Recall@1 | Hybrid Recall@5 | Complete section at Rank 1 |
|---|---:|---:|---:|---:|---:|
| **Section-heading based** | 113 | 53.2 | **100.0%** | **100.0%** | **100.0%** |
| Fixed-size, dominant section ID | 38 | 197.1 | 44.2% | 48.8% | 37.2% |
| Fixed-size, any spanned section ID | 38 | 197.1 | 100.0% | 100.0% | 72.1% |
| Paragraph-based | 212 | 26.2 | 97.7% | 100.0% | 2.3% |

*Recall@5 is chunk-level recall for this comparison. The fixed-size any-spanned-section method achieved 97.7% Recall@5 after deduplicating section IDs.*

## 2.4 What the Experiments Revealed

### A. Fixed-size chunking broke policy boundaries

The 200-word sliding-window strategy merged approximately 3–7 short policy sections into each chunk.

It also:

- Split 64 of the 113 active sections.
- Split all four section-level Markdown tables.
- Created ambiguous section ownership for citations.

When each chunk was assigned one dominant section ID, Recall@1 dropped to 44.2%.

Allowing any section spanned by a chunk to count as correct improved the score, but this did not guarantee complete policy context.

For example:

- In `twopart_g1_da_and_city_uplift` (Section 6.2), a retrieved chunk cut off Grade G1's table row before the ₹700 value.
- In `section_11_6_eap_sessions` (Section 11.6), a retrieved chunk omitted the sentence specifying that up to six sessions per year are free.

This demonstrated that a high chunk-level recall score can hide incomplete evidence.

### B. Paragraph-based chunking lost sibling conditions

Paragraph-based chunking produced 212 smaller chunks.

Although retrieval remained strong, only 1 of 43 Rank-1 results retained the complete expected section.

Two important examples:

- `explicit_disallowed_gift_card` (Section 12.1): The retrieved paragraph contained the ₹1,000 gift threshold but omitted the separate prohibition against accepting cash, vouchers, and gift cards.
- `explicit_zero_intern_referral` (Section 13.3): The retrieved paragraph contained the ₹25,000 referral bonus but omitted the exclusion for intern hires.

This showed why retrieving an individual paragraph can be insufficient when a policy's exceptions are located elsewhere in the same section.

### C. Section-heading chunking preserved complete evidence

Section-based chunking retained:

- The section heading.
- The policy text.
- Related tables.
- Conditions and exceptions.
- Supporting details needed for citations.

It achieved 100% Recall@1 and preserved the complete expected section in all 43 benchmark queries.

## 2.5 Final Chunking Decision

**Selected approach: Heading-based section chunking.**

I selected section-level chunking because the handbook was already organized into relatively short numbered policies.

Instead of imposing arbitrary word boundaries, I used the existing document structure as the natural retrieval boundary.

Implementation: `assistant/handbook.py`

---

# 3. Retrieval Strategy: Finding the Correct Policy

## 3.1 Production Retrieval Architecture

The production retrieval system uses a hybrid lexical approach:

**BM25F + Sparse Word/Character TF-IDF + Reciprocal Rank Fusion**

The production BM25F field weights are:

| Field | Weight |
|---|---:|
| Title | 3.5 |
| Policy text | 2.0 |
| Illustrative examples | 0.4 |

Additional retrieval capabilities include:

- Dynamic abbreviation expansion using Appendix B.
- Conservative HR terminology synonyms.
- Dynamic grade-range expansion.
- Appendix A superseded-policy redirection.
- Chapter 11 summary-table routing.
- Multi-clause scoring.
- One-hop active policy cross-references.

Sparse TF-IDF uses word and character n-grams to improve matching when employee questions use slightly different terminology from the handbook.

**Important distinction:** Sparse word/character TF-IDF is lexical retrieval, not dense neural embedding search.

## 3.2 Comparing Lexical and Dense Retrieval

I conducted a separate offline CPU experiment to compare production lexical retrieval against actual neural embeddings.

To avoid adding heavyweight ML dependencies to the production environment, the embedding experiment ran in an isolated environment:

- Model: `sentence-transformers/all-MiniLM-L6-v2`
- Embedding dimensions: 384
- Runtime: CPU
- Local model loading: `local_files_only=True`
- Offline execution: `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`
- Similarity: Cosine similarity

All approaches ranked the same 113 active handbook sections. Appendix A and illustrative examples were excluded.

### Experimental Results (43 Covered Queries)

| Retrieval method | Correct @1 | Recall@1 | Correct @5 | Recall@5 | MRR |
|---|---:|---:|---:|---:|---:|
| **BM25F** | 43/43 | **100.0%** | 43/43 | **100.0%** | **1.0000** |
| Dense embeddings | 39/43 | 90.7% | 43/43 | 100.0% | 0.9457 |
| BM25F + Dense RRF | 42/43 | 97.7% | 43/43 | 100.0% | 0.9884 |

### Why Dense Retrieval Did Not Win

Dense embeddings were useful for semantic similarity, but several HR-specific queries depended on exact terminology, abbreviations, and policy identifiers.

Examples included:

- WFH policy questions.
- Doctor's note versus medical certificate.
- EL monthly accrual.
- SL annual entitlement.

Without domain-specific abbreviation and synonym expansion, the embedding model ranked some relevant sections below closely related sections.

The hybrid BM25F + Dense RRF approach recovered three of the four dense Rank-1 misses, but introduced one Rank-1 error on the SL abbreviation query.

For that query, BM25F correctly ranked Section 4.3 first, while the dense model ranked Section 4.2 first. Equal-weight RRF allowed the dense ranking to change the final top result.

### Fairness Limitation

This was not a perfectly symmetric comparison:

- BM25F used production query preprocessing, including abbreviation expansion, HR synonyms, and grade-range expansion.
- Dense retrieval used sanitized raw question text without the same expansion.

This limitation is important when interpreting the results.

## 3.3 Final Retrieval Decision

**Selected approach: Production BM25F + sparse word/character TF-IDF RRF.**

BM25F achieved the strongest measured Rank-1 performance, while sparse TF-IDF provided additional lexical matching signals.

I retained dense embeddings as an isolated research experiment rather than adding them to production.

This decision kept the production system lightweight while prioritizing the exact terminology and structured policy identifiers common in HR questions.

Implementation: `assistant/retrieval.py`

---

# 4. Grounded Answer Generation and Hallucination Prevention

## 4.1 Why Retrieval Scores Are Not Enough

A section can be highly relevant to a question without actually containing the answer.

For example, a question about a hotel allowance in London can retrieve the domestic travel allowance section because it contains the terms "hotel", "allowance", and a grade code.

However, a high similarity score does not establish that the domestic policy applies to London.

I therefore separated retrieval relevance from policy support.

## 4.2 Three-Layer Evidence and Validation Architecture

### Layer 1 — Query Sanitization and Evidence Retrieval

Implementation: `assistant/retrieval.py`

The system:

- Removes adversarial control phrases from retrieval queries.
- Preserves the employee's meaningful policy terms.
- Separates relevance ranking from evidence-coverage diagnostics.
- Calculates coverage and BM25-related signals.
- Detects outdated-policy references.
- Retrieves active cross-referenced sections where appropriate.

The retrieved content is evidence for answering, not permission to invent missing policy details.

### Layer 2 — Evidence-Grounded LLM Generation and Validation

Implementation: `assistant/qa.py`

The employee question is passed as untrusted data inside the structured prompt.

The LLM receives relevant active handbook evidence and is instructed to produce a structured response.

The expected JSON structure is:

```json
{
  "supported": true,
  "answer": "The handbook-supported answer.",
  "section_id": "5.1",
  "supporting_quotes": [
    "An exact quotation from the active handbook section."
  ]
}
```

The validation layer checks:

| Validation | Purpose |
|---|---|
| JSON structure | Reject malformed or unexpected output |
| Answer length | Enforce the 800-character limit |
| Section citation | Require a supplied active policy section |
| Supporting quotations | Verify exact evidence against the handbook |
| Numeric grounding | Reject unsupported amounts and calculations |
| Grade alignment | Prevent answers using another grade's allowance |
| Policy polarity | Distinguish permitted, prohibited, and excluded cases |
| Superseded policy protection | Reject outdated policy citations |
| Example-number protection | Prevent illustrative numbers from becoming policy entitlements |

Supporting quotations must be exact substrings of the active non-example policy evidence. At least one quotation must come from the section being cited.

Numerical claims must be traceable to active policy evidence, validated quotations, or permitted one-step arithmetic.

Numbers appearing only in illustrative `Example:` blocks cannot establish policy entitlements.

If the LLM reports that the question is unsupported, or its response fails validation, the system does not return the unverified answer.

### Layer 3 — Conservative Offline Fallback

When the LLM is unavailable or returns unusable output, the system uses a conservative deterministic fallback.

The fallback checks:

- Unmatched meaningful query terms.
- Evidence coverage.
- BM25 relevance per meaningful query term.
- Multi-section question complexity.
- Named-location and allowance-table support.

It abstains when the evidence is insufficient.

The exact fallback response is:

```text
Please ask HR
```

The output contract is:

```python
{
    "answer": "Please ask HR",
    "section": None
}
```

This design allows the assistant to fail safely rather than fabricate an HR policy answer.

---

# 5. Handling Superseded Policies

## 5.1 The Problem

The handbook contains Appendix A with four superseded policies.

These older policies may still be mentioned by employees, but they must never be treated as current entitlements.

Simply excluding Appendix A from normal retrieval is not enough. The assistant must also understand which active policy replaced the old rule.

## 5.2 Implementation

### Handbook Parsing

Implementation: `assistant/handbook.py`

`parse_handbook()` separates Appendix A into:

- `ParsedHandbook.superseded`
- `ParsedHandbook.superseded_by_id`

Superseded sections are excluded from the active `sections` and `by_id` collections.

The replacement relationships are extracted dynamically from the handbook headings.

| Superseded section | Active replacement |
|---|---|
| A.1 | 5.1 |
| A.2 | 4.2 |
| A.3 | 7.4 |
| A.4 | 8.1 |

### Retrieval Redirection

Implementation: `assistant/retrieval.py`

When a question references an old policy, the system detects the outdated-policy cue and redirects retrieval toward the corresponding active replacement section.

Appendix A is not returned as active policy evidence.

### QA Validation

Implementation: `assistant/qa.py`

The validation layer:

- Rejects citations to section IDs beginning with `A.`.
- Excludes superseded content from active evidence.
- Checks whether old numerical values are supported only by superseded policies.
- Requires answers about old policies to be grounded in the active replacement policy when one exists.

This allows the assistant to explain what changed without presenting the outdated rule as current.

---

# 6. Evaluation Methodology and Results

## 6.1 Benchmark Dataset

The original static benchmark contains 49 distinct questions:

| Source | Total questions | Covered | Unsupported |
|---|---:|---:|---:|
| `data/sample_qa.json` | 8 | 7 | 1 |
| `tests/test_custom.py` | 41 | 36 | 5 |
| **Total** | **49** | **43** | **6** |

The questions cover:

- Direct policy lookups.
- Paraphrased employee questions.
- Appendix B abbreviations.
- Structured Markdown tables.
- Grade-specific and location-specific conditions.
- Numerical calculations.
- Illustrative-example traps.
- Superseded-policy conflicts.
- Multi-part questions.
- Prompt-injection attempts.
- Unsupported policy requests.

A separate dynamic test, `test_dynamic_unseen_handbook`, checks eight additional probes against synthetic handbook values through an isolated `HANDBOOK_PATH` configuration.

## 6.2 Original Offline QA Evaluation

The original evaluation used a conservative offline fallback by temporarily replacing the LLM call with a simulated runtime error.

All 49 queries exercised the offline path.

| Measure | Result |
|---|---:|
| Questions evaluated | 49 |
| Covered questions | 43 |
| Unsupported questions | 6 |
| Correct facts among covered questions | 43/43 |
| Correct active sections | 43/43 |
| Unsupported questions safely rejected | 6/6 |
| False abstentions among covered questions | 0/43 |

All 49 responses passed the output-schema and character-length checks.

The seven covered baseline questions were also manually reviewed because their automated assertions checked only bare numbers and could not independently establish semantic correctness.

This evaluation measures the original deterministic offline behavior. It should not be confused with live LLM answer accuracy.

## 6.3 Live Hidden-Style Evaluation

A separate experiment used 48 hidden-style questions against:

**Model:** `openai/gpt-oss-20b`
**Provider:** Groq
**Endpoint:** `https://api.groq.com/openai/v1`

The batch contained:

- 43 supported questions.
- 5 unsupported questions.

The experiment recorded whether each answer came from live inference or fallback.

### Results

| Measure | Result |
|---|---:|
| Total calls | 48 |
| Live successes | 45 |
| Fallback calls | 3 |
| Runtime errors | 3 |
| Validation rejections | 0 |
| Other errors | 0 |

For the supported subset:

| Measure | Result |
|---|---:|
| Correct sections | 42/43 (97.7%) |
| Strict fact matches | 40/43 (93.0%) |
| Semantically accurate answers after manual review | 40/43 live and fallback combined |

For unsupported questions:

| Measure | Result |
|---|---:|
| Correct safe fallback | 5/5 (100%) |

The three runtime errors were DNS lookup failures during the batch. They triggered the conservative fallback rather than causing crashes or unsupported answers.

### Rate-Limit and Recovery Testing

A separate 11-question targeted live check completed all 11 questions successfully.

An additional rapid-burst test triggered a real Groq HTTP 429 rate-limit response. The configured retry mechanism recovered automatically after the provider's retry interval.

This experiment highlighted the importance of separating model quality from network reliability and provider rate limits.

## 6.4 Expanded Regression Testing After Subsequent Development

The original test suite was subsequently expanded as additional defects and edge cases were discovered.

The latest reported verification results are:

| Verification | Result |
|---|---:|
| QA unit tests | 52 passed |
| Complete offline test suite | 132 passed |
| Complete live Ollama test suite | 132 passed |
| Live custom policy cases | 41/41 passed |
| Live sample cases | 8/8 passed |
| `git diff --check` | Exit code 0 |

The live verification used local Ollama with `llama3.2`.

The full live test run took approximately 258 seconds.

**Important:** These results belong to the expanded implementation and test suite. They are separate from the original 49-question offline evaluation and the earlier 48-question Groq hidden-style experiment.

---

# 7. Important Failure Analysis and Engineering Lessons

The experiments revealed several problems that are easy to overlook when building a basic RAG application.

## 7.1 High Retrieval Similarity Does Not Guarantee Policy Support

A London hotel allowance question achieved high similarity against the domestic travel policy.

The section was relevant to hotel allowances and grades, but did not establish that the domestic allowance applied to London.

**Lesson:** Retrieval relevance and policy applicability must be validated separately.

## 7.2 Complete Section Context Matters More Than Small Chunks

Paragraph-level retrieval could return a valid-looking threshold while omitting the prohibition or exception in the next paragraph.

**Lesson:** The system must preserve the full context needed to interpret a policy, not merely retrieve a matching sentence.

## 7.3 Numerical Grounding Requires More Than Keyword Matching

A number can appear in a handbook as:

- A current entitlement.
- An outdated value.
- An illustrative example.
- A table value for another grade.
- A value belonging to another city or condition.

**Lesson:** Numerical validation must consider where a number appears and what policy conditions apply to it.

## 7.4 Superseded Policies Need Explicit Replacement Handling

Removing old policies from active retrieval prevents direct citation, but employees may still ask about them.

**Lesson:** A reliable assistant should understand the relationship between old and replacement policies rather than simply ignoring old-policy questions.

## 7.5 Model Output Must Be Treated as Untrusted Until Validated

Even when the LLM returns valid JSON, it may produce an incomplete answer, unsupported number, incorrect section, or question echo.

**Lesson:** Structured output alone does not guarantee a correct answer. Evidence validation must happen after generation.

## 7.6 Network Failures Should Not Become Policy Hallucinations

The Groq experiment experienced temporary DNS failures, while the system continued to return safe fallback responses.

**Lesson:** Model availability and policy correctness are different concerns. Runtime failures should not cause the assistant to invent an answer.

---

# 8. Limitations and Future Improvements

The research also identified areas for further improvement.

| Area | Current limitation | Possible next improvement |
|---|---|---|
| Cross-section questions | Offline fallback conservatively abstains when multiple sections are needed | Safely support evidence-grounded multi-section synthesis |
| Dense retrieval | Not integrated into production | Re-evaluate with identical query preprocessing |
| Evaluation diversity | Original benchmark uses one generated handbook | Run multi-seed tests with additional synthetic handbook versions |
| Live inference reliability | External provider DNS and quota limits can affect evaluation | Evaluate higher-quota and more reliable inference endpoints |
| Retrieval evaluation | Recall does not fully measure policy completeness | Add section-completeness and evidence-sufficiency metrics |
| Model variability | Results can vary across inference runs | Add repeat-run and multi-seed live evaluations |

The most important future direction is improving safe offline handling of cross-section questions without weakening the current abstention and grounding rules.

---

# 9. Final Engineering Decisions

| Component | Selected approach | Reason |
|---|---|---|
| Document processing | Numbered-section parsing | Preserves handbook structure |
| Chunking | Heading-based section chunks | Keeps complete policy context |
| Primary retrieval | BM25F | Strongest measured Recall@1 |
| Secondary retrieval signal | Sparse word/character TF-IDF | Improves lexical matching |
| Result fusion | Reciprocal Rank Fusion | Combines retrieval rankings |
| Dense embeddings | Isolated research experiment | Did not outperform production lexical retrieval |
| Answer generation | Evidence-grounded LLM | Generates natural-language answers |
| Answer validation | Deterministic evidence and numeric checks | Prevents unsupported output |
| Superseded policies | Active-section redirection | Avoids outdated entitlements |
| Unsupported questions | Conservative fallback | Avoids fabricated policy answers |

---

# 10. Conclusion

This project was an exercise in building a reliable policy-question-answering system rather than simply connecting a language model to a document.

The experiments showed that chunking decisions directly affect whether important policy conditions survive retrieval. They also showed that dense semantic similarity does not automatically outperform domain-aware lexical retrieval, particularly when policy questions depend on exact grades, abbreviations, section identifiers, and numerical conditions.

The final architecture combines structured handbook parsing, section-level chunking, hybrid lexical retrieval, evidence-grounded generation, deterministic validation, and conservative fallback behavior.

The most important outcome is the emphasis on answer reliability:

- Retrieve the relevant active policy.
- Preserve the complete rule and its exceptions.
- Generate only from supplied evidence.
- Validate the answer before returning it.
- Abstain when the handbook does not support a response.

The expanded implementation has also been tested against a growing regression suite, including unsupported questions, superseded policies, numerical conditions, and prompt-injection attempts.

**My main takeaway:** In an HR policy assistant, correctness is not just about finding relevant text. It is about proving that the answer is supported by the correct policy, under the correct conditions, before presenting it to an employee.

---

# 11. References

### Research Papers

1. Robertson, S., & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond*. Foundations and Trends in Information Retrieval, 3(4), 333–389.
2. Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*. Proceedings of the 32nd International ACM SIGIR Conference.

### Models and Libraries

- [Sentence Transformers – all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

### Project Experiment Files

- `experiments/chunking_comparison.py`
- `experiments/chunking_results.json`
- `experiments/retrieval_comparison.py`
- `experiments/retrieval_results.json`
- `experiments/qa_evaluation.py`
- `experiments/qa_results.json`
- `experiments/run_fresh_hidden_eval.py`
- `experiments/fresh_hidden_eval_results.json`

### Main Implementation

- `assistant/handbook.py`
- `assistant/retrieval.py`
- `assistant/qa.py`
- `assistant/llm.py`
- `data/handbook.md`
- `tests/test_custom.py`
- `tests/test_handbook.py`
- `tests/test_qa.py`
- `tests/test_retrieval.py`
- `tests/test_sample.py`

---

**Report prepared for the AZ4C Level 4 HR Policy Assistant technical evaluation.**
