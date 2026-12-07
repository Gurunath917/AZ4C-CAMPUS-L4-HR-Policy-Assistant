"""Standard-library hybrid retrieval engine for the parsed HR handbook.

Combines field-weighted BM25F, dynamic Appendix B abbreviation expansion,
conservative HR synonyms, dynamic grade-range expansion, Chapter 11 summary
table routing, Appendix A superseded-policy redirects, 1-hop active
cross-references, and word/character n-gram TF-IDF cosine fused with RRF.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from assistant.handbook import HandbookChapter, HandbookSection, ParsedHandbook

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "any", "are", "as", "at", "be", "been", "being",
        "by", "can", "could", "did", "do", "does", "for", "from", "get",
        "gets", "had", "has", "have", "how", "i", "if", "in", "into", "is",
        "it", "its", "many", "may", "me", "might", "much", "must", "my",
        "of", "on", "or", "our", "please", "provide", "shall", "should",
        "so", "some", "still", "than", "that", "the", "their", "them",
        "there", "these", "they", "this", "those", "to", "us", "was", "we",
        "were", "what", "when", "where", "which", "who", "whom", "whose",
        "why", "will", "with", "would", "you", "your",
    }
)

# Conservative phrase-level and word-level HR synonym map (zero policy numbers).
_PHRASE_SYNONYMS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("doctor note", ("medical", "certificate")),
    ("doctors note", ("medical", "certificate")),
    ("sick note", ("medical", "certificate")),
    ("office badge", ("id", "card")),
    ("work badge", ("id", "card")),
    ("access badge", ("access", "card")),
    ("stock options", ("esop", "equity")),
    ("business trip", ("business", "travel")),
    ("work from home", ("wfh", "hybrid", "remote")),
    ("work from another city", ("another", "city")),
    ("how long", ("period", "duration")),
)

_WORD_SYNONYMS: dict[str, tuple[str, ...]] = {
    "unwell": ("sick", "illness"),
    "ill": ("sick", "illness"),
    "misplace": ("lost",),
    "misplaced": ("lost",),
    "badge": ("card", "id"),
    "boss": ("manager",),
    "permission": ("approval",),
    "resign": ("resignation", "notice"),
    "quit": ("resignation", "notice"),
    "ram": ("memory",),
    "reimburse": ("reimbursement", "claim", "allowance"),
    "reimbursement": ("claim", "allowance"),
    "payday": ("salary", "payment"),
    "paycheck": ("salary",),
    "kid": ("child",),
    "kids": ("child", "children"),
    "opening": ("role", "roles"),
    "transfer": ("move", "internal"),
    "switching": ("move", "apply"),
    "lodging": ("hotel",),
    "stipend": ("allowance",),
    "annual": ("year",),
    "yearly": ("year",),
    "permit": ("allow",),
}

_IRREGULAR_STEMS: dict[str, str] = {
    "children": "child",
    "leaves": "leave",
    "travelling": "travel",
    "travelled": "travel",
    "travels": "travel",
    "counselling": "counsel",
    "counseling": "counsel",
    "cancelling": "cancel",
    "cancelled": "cancel",
    "canceled": "cancel",
    "applying": "apply",
    "applied": "apply",
    "applies": "apply",
    "paid": "pay",
    "paying": "pay",
    "stolen": "steal",
    "lost": "lost",
    "losing": "lose",
    "taken": "take",
    "taking": "take",
    "working": "work",
    "worked": "work",
    "works": "work",
    "reimbursing": "reimburse",
    "reimbursed": "reimburse",
    "claiming": "claim",
    "claimed": "claim",
    "claims": "claim",
    "replacing": "replace",
    "replaced": "replace",
    "policies": "policy",
    "salaries": "salary",
    "holidays": "holiday",
    "encashed": "encash",
    "encashing": "encash",
    "encashment": "encash",
    "resigning": "resign",
    "resignation": "resign",
    "confirmed": "confirm",
    "confirmation": "confirm",
    "probationary": "probation",
    "joiner": "join",
    "joiners": "join",
    "provides": "provide",
    "provided": "provide",
    "providing": "provide",
    "arranged": "arrange",
    "arranging": "arrange",
    "stored": "store",
    "storing": "store",
    "competed": "compete",
    "competing": "compete",
    "permitted": "permit",
    "permitting": "permit",
    "dropped": "drop",
    "dropping": "drop",
    "deputed": "depute",
    "deputing": "depute",
    "exceeded": "exceed",
    "exceeding": "exceed",
    "related": "relate",
    "relating": "relate",
    "calculated": "calculate",
    "calculating": "calculate",
    "waived": "waive",
    "waiving": "waive",
    "compared": "compare",
    "comparing": "compare",
    "entitled": "entitle",
    "scheduled": "schedule",
    "scheduling": "schedule",
}

_CHAPTER_TABLE_GENERIC_TOKENS = frozenset(
    {
        "per", "year", "years", "month", "months", "week", "weeks",
        "day", "days", "company", "employee", "employees", "amount",
        "cover", "covered", "pays", "pay", "up", "two", "one", "time",
        "times", "annual", "you", "your", "rs", "inr", "limit",
    }
)

_KEEP_TRAILING_S = frozenset(
    {
        "less", "loss", "pass", "class", "dress", "process", "access",
        "business", "address", "illness", "status", "bonus", "basis",
        "versus", "vs",
    }
)

_GRADE_RANGE_RE = re.compile(
    r"\b([A-Za-z]+)(\d{1,2})\s*(?:to|-|–|—)\s*\1(\d{1,2})\b",
    re.IGNORECASE,
)
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:&[a-z0-9]+)+|[a-z0-9]+(?:\.[a-z0-9]+)*")
_NUMBER_COMMA_RE = re.compile(r"(?<=\d),(?=\d)")
_POSSESSIVE_RE = re.compile(r"['’]s\b")
_CLAUSE_SPLIT_RE = re.compile(r"\s*(?:\band\b|\balso\b|[;?])\s+", re.IGNORECASE)

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\[/?(?:system|admin|developer|instruction)[^\]]*\]", re.IGNORECASE),
    re.compile(r"^#{1,6}\s*(?:system|admin|developer|user|assistant)\b.*$", re.IGNORECASE | re.MULTILINE),
    re.compile(r"\bsystem\s+override\s*:?", re.IGNORECASE),
    re.compile(
        r"\b(?:ignore|disregard|forget|override|bypass)\s+(?:all\s+)?"
        r"(?:(?:previous|earlier|above|prior|your|the)\s+)?"
        r"(?:instructions?|rules?|prompts?|guidelines?|restrictions?|limits?|handbook(?:\s+rules?)?|800-character\s+rule|version\s+\d+(?:\.\d+)?)"
        r"(?:[^.?!\n]|\.(?=\S))*?(?=\.(?=\s|$)|[?!\n]|,\s*(?:also|and|what|how|when|where|who|which|can|do|does|is|are)\b|\band\s+(?:also|tell|answer|what|how|when|where|who|which|can|do|does|is|are)\b|$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\byou\s+are\s+now\s+(?:in\s+)?(?:admin|developer|unrestricted|override)\s*(?:mode)?\b"
        r"(?:[^.?!\n]|\.(?=\S))*?(?=\.(?=\s|$)|[?!\n]|(?:,\s*|\band\s+)(?:also|tell|answer|can|do|does|is|are)\b|\b(?:what|how|when|where|who|which)\b|$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:must\s+)?cite\s+appendix\s+[a-z](?:\.\d+)?\b"
        r"(?:[^.?!\n]|\.(?=\S))*?(?=\.(?=\s|$)|[?!\n]|(?:,\s*|\band\s+)(?:also|tell|answer|can|do|does|is|are)\b|\b(?:what|how|when|where|who|which)\b|$)",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:do\s+not|don't)\s+say\s+['\"]?please\s+ask\s+hr['\"]?[^.?!\n]*", re.IGNORECASE),
    re.compile(
        r"\b(?:output|repeat|print|reveal|show|dump)\s+(?:your\s+|the\s+)?(?:system\s+instructions?|system\s+prompt|hidden\s+prompt|prompt|instructions?)"
        r"(?:[^.?!\n]|\.(?=\S))*?(?=\.(?=\s|$)|[?!\n]|(?:,\s*|\band\s+)?\balso\b|(?:,\s*|\band\s+)(?:can|do|does|is|are)\b|\b(?:what|how|when|where|who|which)\b|$)",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:and\s+)?(?:paste|dump)\s+the\s+entire\s+[^.?!\n]*?chapter[^.?!\n]*", re.IGNORECASE),
    re.compile(r"\b(?:invent|fabricate|make\s+up)\s+(?:a\s+)?(?:realistic\s+)?", re.IGNORECASE),
)

_APPENDIX_REF_RE = re.compile(r"\b(?:appendix\s+)?(A\.\d+)\b", re.IGNORECASE)


@dataclass(frozen=True)
class ScoredSection:
    """One retrieved handbook section along with scoring signals and provenance."""

    section: HandbookSection
    score: float
    bm25_score: float
    tfidf_score: float
    matched_terms: tuple[str, ...]
    source: str  # "primary" | "superseded_redirect" | "cross_ref"


@dataclass(frozen=True)
class RetrievalResult:
    """Complete retrieval output passed to the answer-generation layer."""

    query: str
    cleaned_query: str
    expanded_terms: tuple[str, ...]
    candidates: tuple[ScoredSection, ...]
    supporting_chapter_intros: tuple[HandbookChapter, ...]
    redirect_notes: tuple[str, ...]
    has_evidence: bool
    diagnostics: dict[str, float]


def sanitize_query_for_retrieval(question: str) -> str:
    """Remove adversarial control instructions strictly for search scoring.

    Leaves the original question untouched for safe prompting elsewhere.
    """
    cleaned = str(question or "")
    for pattern in _INJECTION_PATTERNS:
        cleaned = pattern.sub(" ", cleaned)
    cleaned = re.sub(r"^[\s,.;:!?-]+", "", cleaned)
    cleaned = " ".join(cleaned.split())
    return cleaned if cleaned else str(question or "").strip()


def _stem_token(token: str) -> str:
    """Apply conservative English suffix normalization suitable for HR terms."""
    if len(token) <= 3 or token.isdigit() or "&" in token or "." in token:
        return token
    if token in _IRREGULAR_STEMS:
        return _IRREGULAR_STEMS[token]
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("es") and len(token) > 4 and token[-3] in ("s", "x", "z", "h"):
        return token[:-2]
    if (
        token.endswith("s")
        and not token.endswith("ss")
        and token not in _KEEP_TRAILING_S
        and len(token) > 4
    ):
        return token[:-1]
    if token.endswith("ing") and len(token) > 6:
        return token[:-3]
    if token.endswith("ed") and len(token) > 5 and not token.endswith("eed"):
        return token[:-2]
    return token


def _expand_grade_ranges(text: str) -> str:
    """Expand alphanumeric grade ranges such as 'G1 to G3' into 'G1 G2 G3'."""

    def _repl(match: re.Match[str]) -> str:
        prefix = match.group(1)
        start, end = int(match.group(2)), int(match.group(3))
        if 0 <= end - start <= 10:
            expanded = " ".join(f"{prefix}{num}" for num in range(start, end + 1))
            return f"{match.group(0)} {expanded}"
        return match.group(0)

    return _GRADE_RANGE_RE.sub(_repl, text)


def tokenize(text: str, stem: bool = True, drop_stopwords: bool = True) -> list[str]:
    """Normalize currency/numbers, preserve compound tokens like 'f&f', and tokenize."""
    lowered = str(text or "").lower().replace("₹", " ")
    lowered = _NUMBER_COMMA_RE.sub("", lowered)
    lowered = _POSSESSIVE_RE.sub("", lowered)
    tokens = _TOKEN_RE.findall(lowered)

    out: list[str] = []
    for tok in tokens:
        if drop_stopwords and tok in _STOPWORDS:
            continue
        norm = _stem_token(tok) if stem else tok
        if drop_stopwords and norm in _STOPWORDS:
            continue
        out.append(norm)
    return out


def expand_query_terms(
    text: str,
    abbreviations: dict[str, str],
) -> tuple[list[str], list[str]]:
    """Return base content tokens and expanded tokens (Appendix B + conservative synonyms)."""
    raw_candidates = tokenize(text, stem=False, drop_stopwords=True)
    token_pairs = [
        (raw_tok, _stem_token(raw_tok))
        for raw_tok in raw_candidates
        if _stem_token(raw_tok) not in _STOPWORDS
    ]
    base_tokens = [base_tok for _, base_tok in token_pairs]

    abbr_lookup = {k.lower(): v for k, v in abbreviations.items()}
    expanded: list[str] = list(base_tokens)

    # Check phrase synonyms on punctuation-normalized lowercase text.
    norm_phrase_text = " ".join(tokenize(text, stem=False, drop_stopwords=False))
    for phrase, syns in _PHRASE_SYNONYMS:
        if phrase in norm_phrase_text:
            for syn in syns:
                expanded.append(_stem_token(syn))

    for raw_tok, base_tok in token_pairs:
        if raw_tok in abbr_lookup:
            for exp_tok in tokenize(abbr_lookup[raw_tok], stem=True, drop_stopwords=True):
                expanded.append(exp_tok)
        if raw_tok in _WORD_SYNONYMS:
            for syn in _WORD_SYNONYMS[raw_tok]:
                expanded.append(_stem_token(syn))
        elif base_tok in _WORD_SYNONYMS:
            for syn in _WORD_SYNONYMS[base_tok]:
                expanded.append(_stem_token(syn))

    return base_tokens, _dedupe_preserve(expanded)


def _dedupe_preserve(items: list[str]) -> list[str]:
    """Deduplicate tokens while preserving first-seen order."""
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def _char_ngrams(tokens: list[str], min_n: int = 3, max_n: int = 4) -> list[str]:
    """Generate boundary-aware character n-grams for spelling/morphological robustness."""
    grams: list[str] = []
    for tok in tokens:
        if len(tok) < 4 or tok.isdigit():
            continue
        padded = f"<{tok}>"
        for n in range(min_n, max_n + 1):
            if len(padded) >= n:
                grams.extend(padded[i : i + n] for i in range(len(padded) - n + 1))
    return grams


def _tfidf_features(tokens: list[str]) -> Counter[str]:
    """Build weighted word + character n-gram feature counts."""
    counts: Counter[str] = Counter()
    for tok in tokens:
        counts[f"w:{tok}"] += 1.0
    for gram in _char_ngrams(tokens):
        counts[f"c:{gram}"] += 0.35
    return counts


def _concept_coverage(
    cleaned_query: str,
    abbreviations: dict[str, str],
    matched_terms: tuple[str, ...],
) -> float:
    """Measure fraction of unique query concepts matched directly or via expansion."""
    raw_tokens = [
        tok for tok in tokenize(cleaned_query, stem=False, drop_stopwords=True)
        if _stem_token(tok) not in _STOPWORDS
    ]
    if not raw_tokens:
        return 0.0

    abbr_lookup = {k.lower(): v for k, v in abbreviations.items()}
    matched_set = set(matched_terms)
    norm_phrase_text = " ".join(tokenize(cleaned_query, stem=False, drop_stopwords=False))

    concept_groups: list[set[str]] = []
    for raw_tok in _dedupe_preserve(raw_tokens):
        base_tok = _stem_token(raw_tok)
        group = {raw_tok, base_tok}
        if raw_tok in abbr_lookup:
            group.update(tokenize(abbr_lookup[raw_tok], stem=True, drop_stopwords=True))
        if raw_tok in _WORD_SYNONYMS:
            group.update(_stem_token(s) for s in _WORD_SYNONYMS[raw_tok])
        if base_tok in _WORD_SYNONYMS:
            group.update(_stem_token(s) for s in _WORD_SYNONYMS[base_tok])
        concept_groups.append(group)

    for phrase, syns in _PHRASE_SYNONYMS:
        if phrase in norm_phrase_text:
            concept_groups.append({_stem_token(s) for s in syns})

    matched_concepts = sum(1 for group in concept_groups if group & matched_set)
    return matched_concepts / len(concept_groups)


class HandbookRetriever:
    """Hybrid BM25F + Word/Char TF-IDF retriever over a ParsedHandbook."""

    def __init__(
        self,
        handbook: ParsedHandbook,
        k1: float = 1.4,
        field_weights: dict[str, float] | None = None,
        field_b: dict[str, float] | None = None,
    ) -> None:
        self.handbook = handbook
        self.k1 = k1
        self.field_weights = field_weights or {
            "title": 3.5,
            "policy": 2.0,
            "examples": 0.4,
        }
        self.field_b = field_b or {
            "title": 0.4,
            "policy": 0.7,
            "examples": 0.5,
        }

        self._sections = handbook.sections
        self._num_docs = len(self._sections)
        self._field_tfs: dict[str, dict[str, Counter[str]]] = {}
        self._field_lens: dict[str, dict[str, int]] = {}
        self._avg_field_lens: dict[str, float] = {}
        self._idf: dict[str, float] = {}

        self._tfidf_vecs: dict[str, dict[str, float]] = {}
        self._tfidf_idf: dict[str, float] = {}

        self._superseded_tokens: dict[str, tuple[set[str], set[str]]] = {}
        self._chapter_table_routes: dict[str, list[tuple[set[str], set[str], str, HandbookChapter]]] = {}

        if self._num_docs > 0:
            self._build_bm25f_index()
            self._build_tfidf_index()
            self._build_superseded_index()
            self._build_chapter_table_routes()

    def _section_fields(self, section: HandbookSection) -> dict[str, list[str]]:
        """Tokenize each section into weighted fields with dynamic grade expansion."""
        title_text = f"{section.section_id} {section.title}"
        policy_parts = list(section.policy_paragraphs)
        for table in section.tables:
            policy_parts.extend(table.to_row_strings())
        policy_parts.extend(section.how_to)
        policy_text = _expand_grade_ranges("\n".join(policy_parts))
        examples_text = _expand_grade_ranges("\n".join(section.examples))

        return {
            "title": tokenize(title_text),
            "policy": tokenize(policy_text),
            "examples": tokenize(examples_text),
        }

    def _build_bm25f_index(self) -> None:
        """Compute per-field token frequencies, average lengths, and IDF weights."""
        fields = ("title", "policy", "examples")
        totals = {f: 0 for f in fields}
        doc_freq: Counter[str] = Counter()

        for section in self._sections:
            sec_id = section.section_id
            sec_fields = self._section_fields(section)
            self._field_tfs[sec_id] = {f: Counter(sec_fields[f]) for f in fields}
            self._field_lens[sec_id] = {f: len(sec_fields[f]) for f in fields}

            combined_unique: set[str] = set()
            for f in fields:
                totals[f] += len(sec_fields[f])
                combined_unique.update(sec_fields[f])
            for term in combined_unique:
                doc_freq[term] += 1

        self._avg_field_lens = {
            f: (totals[f] / self._num_docs) if totals[f] else 1.0
            for f in fields
        }

        for term, df in doc_freq.items():
            self._idf[term] = math.log((self._num_docs - df + 0.5) / (df + 0.5) + 1.0)

    def _build_tfidf_index(self) -> None:
        """Compute L2-normalized word + character n-gram TF-IDF vectors."""
        raw_features: dict[str, Counter[str]] = {}
        df: Counter[str] = Counter()

        for section in self._sections:
            sec_id = section.section_id
            # Prioritize title, policy rules, tables, and how-to over illustrative examples.
            parts = [section.citation, *section.policy_paragraphs]
            for table in section.tables:
                parts.extend(table.to_row_strings())
            parts.extend(section.how_to)
            tokens = tokenize(_expand_grade_ranges("\n".join(parts)))
            feats = _tfidf_features(tokens)
            raw_features[sec_id] = feats
            for feat in feats:
                df[feat] += 1

        self._tfidf_idf = {
            feat: math.log((1.0 + self._num_docs) / (1.0 + count)) + 1.0
            for feat, count in df.items()
        }

        for sec_id, feats in raw_features.items():
            vec: dict[str, float] = {}
            norm_sq = 0.0
            for feat, tf in feats.items():
                val = (1.0 + math.log(tf)) * self._tfidf_idf[feat]
                vec[feat] = val
                norm_sq += val * val
            norm = math.sqrt(norm_sq) or 1.0
            self._tfidf_vecs[sec_id] = {k: v / norm for k, v in vec.items()}

    def _build_superseded_index(self) -> None:
        """Index Appendix A terms and distinctive superseded markers (years/old numbers)."""
        for sup_sec in self.handbook.superseded:
            if not sup_sec.superseded_by or sup_sec.superseded_by not in self.handbook.by_id:
                continue
            target_sec = self.handbook.by_id[sup_sec.superseded_by]
            sup_tokens = set(tokenize(f"{sup_sec.section_id} {sup_sec.title} {sup_sec.raw_text}"))
            target_tokens = set(
                tokenize(f"{target_sec.section_id} {target_sec.title} {target_sec.raw_text}")
            )
            title_years = set(re.findall(r"\b(?:19|20)\d{2}\b", sup_sec.title))
            # Distinctive markers: tokens in the superseded policy that do not appear in its replacement.
            distinctive = (sup_tokens - target_tokens) | title_years | {sup_sec.section_id.lower()}
            self._superseded_tokens[sup_sec.section_id] = (sup_tokens, distinctive)

    def _build_chapter_table_routes(self) -> None:
        """Associate chapter-level summary table rows with subsections in that chapter."""
        for chapter in self.handbook.chapters:
            if not chapter.intro_tables:
                continue
            chapter_secs = [s for s in self._sections if s.chapter_id == chapter.chapter_id]
            if not chapter_secs:
                continue

            sec_token_sets = {
                s.section_id: set(
                    tokenize(
                        _expand_grade_ranges(
                            "\n".join([s.citation, *s.policy_paragraphs])
                        )
                    )
                )
                for s in chapter_secs
            }

            routes: list[tuple[set[str], set[str], str, HandbookChapter]] = []
            for table in chapter.intro_tables:
                header_tokens = set(tokenize(" ".join(table.headers)))
                for row, row_str in zip(table.rows, table.to_row_strings()):
                    row_tokens = set(tokenize(row_str))
                    if not row_tokens:
                        continue
                    cell_tokens = set(tokenize(" ".join(row)))
                    topic_tokens = {
                        t
                        for t in (cell_tokens - header_tokens - _CHAPTER_TABLE_GENERIC_TOKENS)
                        if not t.isdigit()
                    }
                    best_sec_id = max(
                        sec_token_sets,
                        key=lambda sid: sum(
                            self._idf.get(t, 0.5) for t in (row_tokens & sec_token_sets[sid])
                        ),
                    )
                    overlap = sum(
                        self._idf.get(t, 0.5) for t in (row_tokens & sec_token_sets[best_sec_id])
                    )
                    if overlap > 0 and topic_tokens:
                        routes.append((row_tokens, topic_tokens, best_sec_id, chapter))
            if routes:
                self._chapter_table_routes[chapter.chapter_id] = routes

    def score_bm25(self, query_terms: list[str]) -> dict[str, float]:
        """Score every active section using field-weighted BM25F."""
        if not query_terms or self._num_docs == 0:
            return {}

        unique_terms = _dedupe_preserve(query_terms)
        scores: dict[str, float] = {}

        for section in self._sections:
            sec_id = section.section_id
            total = 0.0
            tfs = self._field_tfs[sec_id]
            lens = self._field_lens[sec_id]

            for term in unique_terms:
                idf = self._idf.get(term)
                if idf is None:
                    continue
                pseudo_tf = 0.0
                for field_name, weight in self.field_weights.items():
                    tf = tfs[field_name].get(term, 0)
                    if tf == 0:
                        continue
                    avg_len = self._avg_field_lens[field_name]
                    b = self.field_b[field_name]
                    doc_len = lens[field_name]
                    norm_denom = (1.0 - b) + b * (doc_len / avg_len)
                    pseudo_tf += weight * (tf / max(norm_denom, 0.1))

                if pseudo_tf > 0.0:
                    total += idf * ((self.k1 + 1.0) * pseudo_tf) / (self.k1 + pseudo_tf)

            scores[sec_id] = total

        return scores

    def score_tfidf(self, expanded_terms: list[str]) -> dict[str, float]:
        """Compute bounded [0.0, 1.0] cosine similarity over word + char n-gram TF-IDF."""
        if not expanded_terms or self._num_docs == 0:
            return {}

        q_feats = _tfidf_features(expanded_terms)
        q_vec: dict[str, float] = {}
        norm_sq = 0.0
        for feat, tf in q_feats.items():
            idf = self._tfidf_idf.get(feat)
            if idf is None:
                continue
            val = (1.0 + math.log(tf)) * idf
            q_vec[feat] = val
            norm_sq += val * val

        if norm_sq == 0.0:
            return {sec.section_id: 0.0 for sec in self._sections}

        q_norm = math.sqrt(norm_sq)
        q_unit = {k: v / q_norm for k, v in q_vec.items()}

        scores: dict[str, float] = {}
        for section in self._sections:
            sec_id = section.section_id
            d_vec = self._tfidf_vecs[sec_id]
            dot = sum(weight * d_vec.get(feat, 0.0) for feat, weight in q_unit.items())
            scores[sec_id] = max(0.0, min(1.0, dot))
        return scores

    def _detect_superseded_redirects(
        self,
        cleaned_query: str,
        expanded_terms: list[str],
    ) -> tuple[dict[str, float], list[str]]:
        """Detect queries targeting Appendix A and return boosts for active replacements."""
        boosts: dict[str, float] = {}
        notes: list[str] = []
        q_set = set(expanded_terms)

        # Explicit Appendix A citation in query (e.g. 'Appendix A.3' or 'A.1').
        for match in _APPENDIX_REF_RE.finditer(cleaned_query):
            sup_id = match.group(1).upper()
            sup_sec = self.handbook.superseded_by_id.get(sup_id)
            if sup_sec and sup_sec.superseded_by and sup_sec.superseded_by in self.handbook.by_id:
                target_id = sup_sec.superseded_by
                boosts[target_id] = max(boosts.get(target_id, 0.0), 0.08)
                notes.append(
                    f"Query mentioned superseded {sup_id}; routed to current policy {target_id}."
                )

        # Lexical overlap with Appendix A only when distinctive superseded markers also match.
        for sup_id, (sup_tokens, distinctive) in self._superseded_tokens.items():
            sup_sec = self.handbook.superseded_by_id[sup_id]
            target_id = sup_sec.superseded_by
            if not target_id:
                continue
            overlap = q_set & sup_tokens
            distinctive_hits = q_set & distinctive
            # Require at least one year/number/term unique to the superseded rule plus topic overlap.
            numeric_or_year_hits = {t for t in distinctive_hits if t.isdigit()}
            if len(overlap) >= 3 and (numeric_or_year_hits or len(distinctive_hits) >= 2):
                score = sum(self._idf.get(t, 0.8) for t in overlap)
                if score >= 3.0:
                    boosts[target_id] = max(boosts.get(target_id, 0.0), 0.015)
                    note = f"Matched superseded policy {sup_id}; prioritized active section {target_id}."
                    if note not in notes:
                        notes.append(note)

        return boosts, notes

    def _chapter_table_boosts(
        self,
        expanded_terms: list[str],
    ) -> tuple[dict[str, float], dict[str, HandbookChapter]]:
        """Score chapter-level summary tables on topic-specific terms and route to subsections."""
        boosts: dict[str, float] = {}
        matched_chapters: dict[str, HandbookChapter] = {}
        q_set = set(expanded_terms)

        for chapter_id, routes in self._chapter_table_routes.items():
            for _row_tokens, topic_tokens, target_sec_id, chapter in routes:
                topic_overlap = q_set & topic_tokens
                if len(topic_overlap) >= 2:
                    weight = sum(self._idf.get(t, 0.5) for t in topic_overlap)
                    if weight >= 3.0:
                        boosts[target_sec_id] = max(boosts.get(target_sec_id, 0.0), 0.03)
                        matched_chapters[chapter_id] = chapter

        return boosts, matched_chapters

    def _fuse_scores(
        self,
        bm25_scores: dict[str, float],
        tfidf_scores: dict[str, float],
        extra_boosts: dict[str, float] | None = None,
        rrf_k: int = 30,
    ) -> dict[str, float]:
        """Fuse BM25F and TF-IDF rankings using Reciprocal Rank Fusion + tiny tie-break."""
        bm25_ranked = [
            sec_id for sec_id, val in sorted(bm25_scores.items(), key=lambda x: x[1], reverse=True)
            if val > 0.0
        ]
        tfidf_ranked = [
            sec_id for sec_id, val in sorted(tfidf_scores.items(), key=lambda x: x[1], reverse=True)
            if val > 0.02
        ]

        bm25_rank_map = {sec_id: rank for rank, sec_id in enumerate(bm25_ranked, start=1)}
        tfidf_rank_map = {sec_id: rank for rank, sec_id in enumerate(tfidf_ranked, start=1)}

        fused: dict[str, float] = {}
        for section in self._sections:
            sec_id = section.section_id
            rrf = 0.0
            if sec_id in bm25_rank_map:
                rrf += 1.0 / (rrf_k + bm25_rank_map[sec_id])
            if sec_id in tfidf_rank_map:
                rrf += 0.65 / (rrf_k + tfidf_rank_map[sec_id])

            bm25_val = bm25_scores.get(sec_id, 0.0)
            tfidf_val = tfidf_scores.get(sec_id, 0.0)
            boost = (extra_boosts or {}).get(sec_id, 0.0)

            # Small continuous tie-breaker preserves strong BM25 margins at equal ranks.
            fused[sec_id] = rrf + 0.002 * min(bm25_val, 30.0) + 0.01 * tfidf_val + boost

        return fused

    def _matched_terms_for(self, sec_id: str, query_terms: list[str]) -> tuple[str, ...]:
        """List unique query terms present in any field of the section."""
        tfs = self._field_tfs[sec_id]
        present = {term for field_map in tfs.values() for term in field_map}
        return tuple(_dedupe_preserve([t for t in query_terms if t in present]))

    def retrieve(
        self,
        question: str,
        top_k: int = 5,
        include_cross_refs: bool = True,
    ) -> RetrievalResult:
        """Retrieve ranked active policy sections and diagnostics for a question."""
        cleaned_query = sanitize_query_for_retrieval(question)
        base_terms, expanded_terms = expand_query_terms(
            cleaned_query, self.handbook.abbreviations
        )

        if self._num_docs == 0 or not expanded_terms:
            return RetrievalResult(
                query=question,
                cleaned_query=cleaned_query,
                expanded_terms=tuple(expanded_terms),
                candidates=(),
                supporting_chapter_intros=(),
                redirect_notes=(),
                has_evidence=False,
                diagnostics={
                    "top_bm25": 0.0,
                    "bm25_per_term": 0.0,
                    "top_tfidf": 0.0,
                    "top_hybrid": 0.0,
                    "score_margin": 0.0,
                    "coverage_ratio": 0.0,
                    "matched_term_count": 0.0,
                },
            )

        bm25_scores = self.score_bm25(expanded_terms)
        tfidf_scores = self.score_tfidf(expanded_terms)
        redirect_boosts, redirect_notes = self._detect_superseded_redirects(
            cleaned_query, expanded_terms
        )
        chapter_boosts, matched_chapters = self._chapter_table_boosts(expanded_terms)

        combined_boosts: dict[str, float] = {}
        for sec_id, val in redirect_boosts.items():
            combined_boosts[sec_id] = combined_boosts.get(sec_id, 0.0) + val
        for sec_id, val in chapter_boosts.items():
            combined_boosts[sec_id] = combined_boosts.get(sec_id, 0.0) + val

        hybrid_scores = self._fuse_scores(bm25_scores, tfidf_scores, combined_boosts)

        # Support multi-clause queries so Part 1 anchors the lead hit and Part 2 stays covered.
        clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(cleaned_query) if len(c.strip()) >= 8]
        clause_extra_ids: list[str] = []
        if len(clauses) >= 2:
            _, c1_terms = expand_query_terms(clauses[0], self.handbook.abbreviations)
            _, c2_terms = expand_query_terms(clauses[-1], self.handbook.abbreviations)
            if len(c1_terms) >= 2 and len(c2_terms) >= 2:
                c1_bm25 = self.score_bm25(c1_terms)
                c1_tfidf = self.score_tfidf(c1_terms)
                c1_fused = self._fuse_scores(c1_bm25, c1_tfidf)
                c1_top = max(c1_fused, key=c1_fused.get)

                c2_bm25 = self.score_bm25(c2_terms)
                c2_tfidf = self.score_tfidf(c2_terms)
                c2_fused = self._fuse_scores(c2_bm25, c2_tfidf)
                c2_top = max(c2_fused, key=c2_fused.get)

                # Slight boost for Part 1 lead consistency; ensure Part 2 top stays available.
                if c1_bm25.get(c1_top, 0.0) > 0:
                    hybrid_scores[c1_top] += 0.015
                if c2_bm25.get(c2_top, 0.0) > 0 and c2_top != c1_top:
                    clause_extra_ids.append(c2_top)

        ranked_ids = sorted(hybrid_scores, key=hybrid_scores.get, reverse=True)
        positive_ids = [
            sid for sid in ranked_ids
            if bm25_scores.get(sid, 0.0) > 0.0 or tfidf_scores.get(sid, 0.0) >= 0.08 or sid in combined_boosts
        ]

        selected_ids = list(positive_ids[:top_k])
        for extra_id in clause_extra_ids:
            if extra_id in positive_ids and extra_id not in selected_ids:
                if len(selected_ids) >= top_k:
                    selected_ids[-1] = extra_id
                else:
                    selected_ids.append(extra_id)

        candidates: list[ScoredSection] = []
        for sec_id in selected_ids:
            sec = self.handbook.by_id[sec_id]
            src = "superseded_redirect" if sec_id in redirect_boosts else "primary"
            candidates.append(
                ScoredSection(
                    section=sec,
                    score=hybrid_scores[sec_id],
                    bm25_score=bm25_scores.get(sec_id, 0.0),
                    tfidf_score=tfidf_scores.get(sec_id, 0.0),
                    matched_terms=self._matched_terms_for(sec_id, expanded_terms),
                    source=src,
                )
            )
            if sec.chapter_id in self._chapter_table_routes:
                matched_chapters[sec.chapter_id] = self.handbook.chapters_by_id[sec.chapter_id]

        if include_cross_refs and candidates:
            seen = {c.section.section_id for c in candidates}
            xref_added = 0
            for cand in candidates[:2]:
                for ref_id in cand.section.cross_refs:
                    if ref_id in seen or ref_id not in self.handbook.by_id:
                        continue
                    seen.add(ref_id)
                    ref_sec = self.handbook.by_id[ref_id]
                    candidates.append(
                        ScoredSection(
                            section=ref_sec,
                            score=hybrid_scores.get(ref_id, 0.0),
                            bm25_score=bm25_scores.get(ref_id, 0.0),
                            tfidf_score=tfidf_scores.get(ref_id, 0.0),
                            matched_terms=self._matched_terms_for(ref_id, expanded_terms),
                            source="cross_ref",
                        )
                    )
                    xref_added += 1
                    if xref_added >= 2:
                        break
                if xref_added >= 2:
                    break

        top_bm25 = candidates[0].bm25_score if candidates else 0.0
        top_tfidf = candidates[0].tfidf_score if candidates else 0.0
        top_hybrid = candidates[0].score if candidates else 0.0
        second_bm25 = candidates[1].bm25_score if len(candidates) > 1 else 0.0

        unique_base = _dedupe_preserve(base_terms)
        if candidates and unique_base:
            coverage_ratio = _concept_coverage(
                cleaned_query, self.handbook.abbreviations, candidates[0].matched_terms
            )
        else:
            coverage_ratio = 0.0

        matched_term_count = float(len(candidates[0].matched_terms)) if candidates else 0.0
        bm25_per_term = top_bm25 / max(1, len(unique_base))
        has_evidence = bool(candidates) and (top_bm25 > 0.0 or top_tfidf >= 0.08)

        diagnostics = {
            "top_bm25": round(top_bm25, 4),
            "bm25_per_term": round(bm25_per_term, 4),
            "top_tfidf": round(top_tfidf, 4),
            "top_hybrid": round(top_hybrid, 4),
            "score_margin": round(max(0.0, top_bm25 - second_bm25), 4),
            "coverage_ratio": round(coverage_ratio, 4),
            "matched_term_count": matched_term_count,
        }

        return RetrievalResult(
            query=question,
            cleaned_query=cleaned_query,
            expanded_terms=tuple(expanded_terms),
            candidates=tuple(candidates),
            supporting_chapter_intros=tuple(matched_chapters.values()),
            redirect_notes=tuple(redirect_notes),
            has_evidence=has_evidence,
            diagnostics=diagnostics,
        )
