"""Experiment 1: Compare heading-based, fixed-size (200w/40w), and paragraph-based chunking.

Evaluates all three chunking strategies on the exact same 43 covered benchmark queries
from data/sample_qa.json and tests/test_custom.py, using a uniform BM25 + Word/Char
TF-IDF + RRF retrieval scorer and preserving Appendix A isolation, separate illustrative
examples, and table header-row bindings.

Usage:
    .venv/Scripts/python.exe -m experiments.chunking_comparison
"""
from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from assistant.handbook import HandbookSection, ParsedHandbook, parse_handbook
from assistant.qa import load_handbook
from assistant.retrieval import (
    HandbookRetriever,
    _dedupe_preserve,
    _expand_grade_ranges,
    _tfidf_features,
    expand_query_terms,
    sanitize_query_for_retrieval,
    tokenize,
)
from tests.test_custom import TEST_CASES

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_QA_PATH = ROOT / "data" / "sample_qa.json"
DEFAULT_RESULTS_PATH = ROOT / "experiments" / "chunking_results.json"

FIXED_CHUNK_WORDS = 200
FIXED_CHUNK_OVERLAP = 40


@dataclass(frozen=True)
class EvalQuery:
    """Single covered benchmark query with expected active handbook section."""

    query_id: str
    source: str
    question: str
    expected_section: str


@dataclass(frozen=True)
class TextChunk:
    """One indexed chunk with section metadata preserved for evaluation."""

    chunk_id: str
    strategy: str
    section_id: str
    contained_section_ids: tuple[str, ...]
    text: str
    word_count: int
    unit_kind: str


@dataclass(frozen=True)
class ScoredChunk:
    """Scored chunk candidate produced by UniformChunkRetriever."""

    chunk: TextChunk
    hybrid_score: float
    bm25_score: float
    tfidf_score: float


@dataclass(frozen=True)
class UnitSegment:
    """Ordered active policy segment used to track splits across fixed-size windows."""

    unit_id: str
    section_id: str
    unit_kind: str
    text: str


class UniformChunkRetriever:
    """Chunk-agnostic BM25 + Word/Char TF-IDF + RRF retriever using shared preprocessing.

    Applies the exact same scoring formula, tokenizer, abbreviation expansion, and grade
    range expansion across all chunking strategies without strategy-specific boosts.
    """

    def __init__(
        self,
        chunks: list[TextChunk],
        abbreviations: dict[str, str],
        k1: float = 1.4,
        b: float = 0.7,
        rrf_k: int = 30,
    ) -> None:
        self.chunks = chunks
        self.abbreviations = abbreviations
        self.k1 = k1
        self.b = b
        self.rrf_k = rrf_k
        self._num_docs = len(chunks)

        self._tfs: dict[str, Counter[str]] = {}
        self._lens: dict[str, int] = {}
        self._avg_len = 1.0
        self._bm25_idf: dict[str, float] = {}

        self._tfidf_vecs: dict[str, dict[str, float]] = {}
        self._tfidf_idf: dict[str, float] = {}

        if self._num_docs > 0:
            self._build_bm25()
            self._build_tfidf()

    def _build_bm25(self) -> None:
        """Index chunk token frequencies and IDF weights for flat BM25."""
        total_len = 0
        df: Counter[str] = Counter()

        for chunk in self.chunks:
            tokens = tokenize(_expand_grade_ranges(chunk.text))
            self._tfs[chunk.chunk_id] = Counter(tokens)
            self._lens[chunk.chunk_id] = len(tokens)
            total_len += len(tokens)
            for term in set(tokens):
                df[term] += 1

        self._avg_len = (total_len / self._num_docs) if total_len else 1.0
        self._bm25_idf = {
            term: math.log((self._num_docs - count + 0.5) / (count + 0.5) + 1.0)
            for term, count in df.items()
        }

    def _build_tfidf(self) -> None:
        """Index L2-normalized word + character n-gram TF-IDF vectors."""
        raw_feats: dict[str, Counter[str]] = {}
        df: Counter[str] = Counter()

        for chunk in self.chunks:
            tokens = tokenize(_expand_grade_ranges(chunk.text))
            feats = _tfidf_features(tokens)
            raw_feats[chunk.chunk_id] = feats
            for feat in feats:
                df[feat] += 1

        self._tfidf_idf = {
            feat: math.log((1.0 + self._num_docs) / (1.0 + count)) + 1.0
            for feat, count in df.items()
        }

        for cid, feats in raw_feats.items():
            vec: dict[str, float] = {}
            norm_sq = 0.0
            for feat, tf in feats.items():
                val = (1.0 + math.log(tf)) * self._tfidf_idf[feat]
                vec[feat] = val
                norm_sq += val * val
            norm = math.sqrt(norm_sq) or 1.0
            self._tfidf_vecs[cid] = {k: v / norm for k, v in vec.items()}

    def score_bm25(self, query_terms: list[str]) -> dict[str, float]:
        """Compute BM25 score for every chunk."""
        unique_terms = _dedupe_preserve(query_terms)
        scores: dict[str, float] = {}
        for chunk in self.chunks:
            cid = chunk.chunk_id
            tf_map = self._tfs[cid]
            doc_len = self._lens[cid]
            norm_denom = (1.0 - self.b) + self.b * (doc_len / self._avg_len)

            total = 0.0
            for term in unique_terms:
                idf = self._bm25_idf.get(term)
                tf = tf_map.get(term, 0)
                if idf is None or tf == 0:
                    continue
                adj_tf = tf / max(norm_denom, 0.1)
                total += idf * ((self.k1 + 1.0) * adj_tf) / (self.k1 + adj_tf)
            scores[cid] = total
        return scores

    def score_tfidf(self, query_terms: list[str]) -> dict[str, float]:
        """Compute word + char n-gram TF-IDF cosine similarity for every chunk."""
        q_feats = _tfidf_features(query_terms)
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
            return {chunk.chunk_id: 0.0 for chunk in self.chunks}

        q_norm = math.sqrt(norm_sq)
        q_unit = {k: v / q_norm for k, v in q_vec.items()}

        scores: dict[str, float] = {}
        for chunk in self.chunks:
            d_vec = self._tfidf_vecs[chunk.chunk_id]
            dot = sum(w * d_vec.get(feat, 0.0) for feat, w in q_unit.items())
            scores[chunk.chunk_id] = max(0.0, min(1.0, dot))
        return scores

    def retrieve(self, question: str) -> list[ScoredChunk]:
        """Return all chunks ranked by RRF fusion of BM25 and TF-IDF."""
        cleaned = sanitize_query_for_retrieval(question)
        _, expanded_terms = expand_query_terms(cleaned, self.abbreviations)
        if not expanded_terms or self._num_docs == 0:
            return []

        bm25_scores = self.score_bm25(expanded_terms)
        tfidf_scores = self.score_tfidf(expanded_terms)

        bm25_ranked = [
            cid for cid, v in sorted(bm25_scores.items(), key=lambda x: x[1], reverse=True) if v > 0.0
        ]
        tfidf_ranked = [
            cid for cid, v in sorted(tfidf_scores.items(), key=lambda x: x[1], reverse=True) if v > 0.02
        ]
        bm25_rank = {cid: rank for rank, cid in enumerate(bm25_ranked, start=1)}
        tfidf_rank = {cid: rank for rank, cid in enumerate(tfidf_ranked, start=1)}

        scored: list[ScoredChunk] = []
        for chunk in self.chunks:
            cid = chunk.chunk_id
            rrf = 0.0
            if cid in bm25_rank:
                rrf += 1.0 / (self.rrf_k + bm25_rank[cid])
            if cid in tfidf_rank:
                rrf += 0.65 / (self.rrf_k + tfidf_rank[cid])
            bm25_v = bm25_scores[cid]
            tfidf_v = tfidf_scores[cid]
            hybrid = rrf + 0.002 * min(bm25_v, 30.0) + 0.01 * tfidf_v
            scored.append(
                ScoredChunk(
                    chunk=chunk,
                    hybrid_score=hybrid,
                    bm25_score=bm25_v,
                    tfidf_score=tfidf_v,
                )
            )

        scored.sort(key=lambda item: item.hybrid_score, reverse=True)
        return scored


def load_covered_benchmark_queries(parsed: ParsedHandbook) -> list[EvalQuery]:
    """Load the exact 43 covered evaluation queries and confirm section IDs exist."""
    queries: list[EvalQuery] = []

    sample_items = json.loads(SAMPLE_QA_PATH.read_text(encoding="utf-8"))
    for idx, item in enumerate(sample_items, start=1):
        if item.get("section") is not None:
            queries.append(
                EvalQuery(
                    query_id=f"sample_{idx}_{item['section']}",
                    source="data/sample_qa.json",
                    question=item["question"],
                    expected_section=item["section"],
                )
            )

    for case in TEST_CASES:
        if case.expected_section is not None:
            queries.append(
                EvalQuery(
                    query_id=case.case_id,
                    source="tests/test_custom.py",
                    question=case.question,
                    expected_section=case.expected_section,
                )
            )

    invalid = [q for q in queries if q.expected_section not in parsed.by_id]
    if invalid:
        raise ValueError(f"Invalid expected section IDs found: {invalid}")
    if len(queries) != 43:
        raise ValueError(f"Expected 43 covered queries, got {len(queries)}")

    return queries


def _section_active_text(section: HandbookSection) -> str:
    """Format one active section with heading, paragraphs, structured table rows, and how-to."""
    return section.retrieval_text(include_examples=False)


def build_heading_chunks(parsed: ParsedHandbook) -> list[TextChunk]:
    """Strategy 1: One chunk per active numbered section heading (examples excluded)."""
    chunks: list[TextChunk] = []
    for sec in parsed.sections:
        text = _section_active_text(sec)
        chunks.append(
            TextChunk(
                chunk_id=f"heading:{sec.section_id}",
                strategy="heading",
                section_id=sec.section_id,
                contained_section_ids=(sec.section_id,),
                text=text,
                word_count=len(text.split()),
                unit_kind="section",
            )
        )
    return chunks


def _collect_ordered_active_units(parsed: ParsedHandbook) -> list[UnitSegment]:
    """Collect ordered active non-example units across the 113 sections with table headers bound."""
    units: list[UnitSegment] = []
    for sec in parsed.sections:
        units.append(
            UnitSegment(
                unit_id=f"{sec.section_id}:heading",
                section_id=sec.section_id,
                unit_kind="heading",
                text=sec.citation,
            )
        )
        for idx, para in enumerate(sec.policy_paragraphs):
            units.append(
                UnitSegment(
                    unit_id=f"{sec.section_id}:para:{idx}",
                    section_id=sec.section_id,
                    unit_kind="paragraph",
                    text=para,
                )
            )
        for t_idx, table in enumerate(sec.tables):
            for r_idx, row_str in enumerate(table.to_row_strings()):
                units.append(
                    UnitSegment(
                        unit_id=f"{sec.section_id}:table:{t_idx}:row:{r_idx}",
                        section_id=sec.section_id,
                        unit_kind="table_row",
                        text=row_str,
                    )
                )
        for h_idx, how_to in enumerate(sec.how_to):
            units.append(
                UnitSegment(
                    unit_id=f"{sec.section_id}:howto:{h_idx}",
                    section_id=sec.section_id,
                    unit_kind="how_to",
                    text=how_to,
                )
            )
    return units


def build_fixed_size_chunks(
    parsed: ParsedHandbook,
    chunk_words: int = FIXED_CHUNK_WORDS,
    overlap_words: int = FIXED_CHUNK_OVERLAP,
) -> tuple[list[TextChunk], dict[str, Any]]:
    """Strategy 2: Sliding 200-word chunks with 40-word overlap over active policy content.

    Tables are represented via header-bound row strings before splitting so column context
    is preserved even when a fixed boundary falls inside a table. Tracks both the dominant
    single section ID and all spanned section IDs for transparent analysis.
    """
    if overlap_words >= chunk_words:
        raise ValueError("overlap_words must be strictly smaller than chunk_words")

    units = _collect_ordered_active_units(parsed)
    word_stream: list[tuple[str, str, str, str]] = []
    unit_total_words: dict[str, int] = {}

    for unit in units:
        words = unit.text.split()
        unit_total_words[unit.unit_id] = len(words)
        for word in words:
            word_stream.append((word, unit.section_id, unit.unit_id, unit.unit_kind))

    stride = chunk_words - overlap_words
    chunks: list[TextChunk] = []
    table_chunks_touched: dict[str, set[int]] = {}
    section_chunks_touched: dict[str, set[int]] = {}
    multi_section_chunk_count = 0

    idx = 0
    chunk_num = 0
    while idx < len(word_stream):
        window = word_stream[idx : idx + chunk_words]
        if not window:
            break

        sec_counts: Counter[str] = Counter(item[1] for item in window)
        ordered_secs = tuple(_dedupe_preserve([item[1] for item in window]))
        # Dominant section = most words in the window (earliest wins ties).
        dominant_sec = max(ordered_secs, key=lambda sid: sec_counts[sid])
        if len(ordered_secs) > 1:
            multi_section_chunk_count += 1

        for sid in ordered_secs:
            section_chunks_touched.setdefault(sid, set()).add(chunk_num)
        for _, sid, unit_id, unit_kind in window:
            if unit_kind == "table_row":
                table_id = ":".join(unit_id.split(":")[:3])
                table_chunks_touched.setdefault(table_id, set()).add(chunk_num)

        text = " ".join(item[0] for item in window)
        chunks.append(
            TextChunk(
                chunk_id=f"fixed:{chunk_num}",
                strategy="fixed_200_40",
                section_id=dominant_sec,
                contained_section_ids=ordered_secs,
                text=text,
                word_count=len(window),
                unit_kind="fixed_window",
            )
        )

        if idx + chunk_words >= len(word_stream):
            break
        idx += stride
        chunk_num += 1

    split_tables = sorted(tid for tid, cids in table_chunks_touched.items() if len(cids) > 1)
    split_sections = sorted(sid for sid, cids in section_chunks_touched.items() if len(cids) > 1)

    audit = {
        "total_stream_words": len(word_stream),
        "chunk_size_words": chunk_words,
        "overlap_words": overlap_words,
        "stride_words": stride,
        "multi_section_chunks": multi_section_chunk_count,
        "split_section_count": len(split_sections),
        "split_tables": split_tables,
        "section_chunks_touched": {k: len(v) for k, v in section_chunks_touched.items()},
    }
    return chunks, audit


def build_paragraph_chunks(parsed: ParsedHandbook) -> tuple[list[TextChunk], dict[str, Any]]:
    """Strategy 3: One policy paragraph per chunk, plus intact header-bound tables & how-to blocks."""
    chunks: list[TextChunk] = []
    unit_counts: Counter[str] = Counter()

    for sec in parsed.sections:
        for p_idx, para in enumerate(sec.policy_paragraphs):
            chunks.append(
                TextChunk(
                    chunk_id=f"para:{sec.section_id}:p{p_idx}",
                    strategy="paragraph",
                    section_id=sec.section_id,
                    contained_section_ids=(sec.section_id,),
                    text=para,
                    word_count=len(para.split()),
                    unit_kind="paragraph",
                )
            )
            unit_counts["paragraph"] += 1

        for t_idx, table in enumerate(sec.tables):
            table_text = "\n".join(table.to_row_strings())
            chunks.append(
                TextChunk(
                    chunk_id=f"para:{sec.section_id}:t{t_idx}",
                    strategy="paragraph",
                    section_id=sec.section_id,
                    contained_section_ids=(sec.section_id,),
                    text=table_text,
                    word_count=len(table_text.split()),
                    unit_kind="table",
                )
            )
            unit_counts["table"] += 1

        for h_idx, how_to in enumerate(sec.how_to):
            chunks.append(
                TextChunk(
                    chunk_id=f"para:{sec.section_id}:h{h_idx}",
                    strategy="paragraph",
                    section_id=sec.section_id,
                    contained_section_ids=(sec.section_id,),
                    text=how_to,
                    word_count=len(how_to.split()),
                    unit_kind="how_to",
                )
            )
            unit_counts["how_to"] += 1

    audit = {
        "unit_breakdown": dict(unit_counts),
        "sections_split_into_multiple_chunks": sum(
            1
            for s in parsed.sections
            if (len(s.policy_paragraphs) + len(s.tables) + len(s.how_to)) > 1
        ),
    }
    return chunks, audit


def _missing_section_units(
    chunk_text: str,
    section: HandbookSection,
) -> list[str]:
    """Return any policy paragraphs, formatted table rows, or how-to blocks missing from chunk_text."""
    norm_chunk = " ".join(chunk_text.split())
    missing: list[str] = []

    for idx, para in enumerate(section.policy_paragraphs):
        if " ".join(para.split()) not in norm_chunk:
            missing.append(f"para_{idx}: {para[:90]}")

    for t_idx, table in enumerate(section.tables):
        for r_idx, row_str in enumerate(table.to_row_strings()):
            if " ".join(row_str.split()) not in norm_chunk:
                missing.append(f"table_{t_idx}_row_{r_idx}: {row_str[:90]}")

    for h_idx, how_to in enumerate(section.how_to):
        if " ".join(how_to.split()) not in norm_chunk:
            missing.append(f"howto_{h_idx}: {how_to[:90]}")

    return missing


def _eval_rank_list(
    ranked_ids: list[tuple[str, tuple[str, ...]]],
    expected_section: str,
    allow_multi_section_match: bool,
) -> tuple[bool, bool]:
    """Return (hit_r1, hit_r5_chunks) for a generic pre-sorted chunk ID list."""
    if not ranked_ids:
        return False, False

    def matches(sec_id: str, contained: tuple[str, ...]) -> bool:
        return (expected_section in contained) if allow_multi_section_match else (sec_id == expected_section)

    hit_r1 = matches(*ranked_ids[0])
    hit_r5 = any(matches(sid, cont) for sid, cont in ranked_ids[:5])
    return hit_r1, hit_r5


def evaluate_chunk_strategy(
    name: str,
    chunks: list[TextChunk],
    queries: list[EvalQuery],
    parsed: ParsedHandbook,
    allow_multi_section_match: bool = False,
) -> dict[str, Any]:
    """Evaluate Recall@1, Recall@5, BM25/TF-IDF ablations, and rank-1 unit preservation."""
    retriever = UniformChunkRetriever(chunks, parsed.abbreviations)
    chunk_by_id = {c.chunk_id: c for c in chunks}
    n = len(queries)
    r1 = 0
    r5_chunks = 0
    r5_unique_sections = 0
    bm25_r1 = bm25_r5 = 0
    tfidf_r1 = tfidf_r5 = 0
    rank1_intact_count = 0
    failures: list[dict[str, Any]] = []
    context_losses: list[dict[str, Any]] = []

    for q in queries:
        cleaned = sanitize_query_for_retrieval(q.question)
        _, exp_terms = expand_query_terms(cleaned, parsed.abbreviations)

        bm25_map = retriever.score_bm25(exp_terms)
        bm25_order = [
            (chunk_by_id[cid].section_id, chunk_by_id[cid].contained_section_ids)
            for cid, _ in sorted(bm25_map.items(), key=lambda x: x[1], reverse=True)
        ]
        b_r1, b_r5 = _eval_rank_list(bm25_order, q.expected_section, allow_multi_section_match)
        bm25_r1 += int(b_r1)
        bm25_r5 += int(b_r5)

        tfidf_map = retriever.score_tfidf(exp_terms)
        tfidf_order = [
            (chunk_by_id[cid].section_id, chunk_by_id[cid].contained_section_ids)
            for cid, _ in sorted(tfidf_map.items(), key=lambda x: x[1], reverse=True)
        ]
        t_r1, t_r5 = _eval_rank_list(tfidf_order, q.expected_section, allow_multi_section_match)
        tfidf_r1 += int(t_r1)
        tfidf_r5 += int(t_r5)

        ranked = retriever.retrieve(q.question)
        top5 = ranked[:5]

        def matches(cand: ScoredChunk) -> bool:
            if allow_multi_section_match:
                return q.expected_section in cand.chunk.contained_section_ids
            return cand.chunk.section_id == q.expected_section

        hit_r1 = bool(ranked) and matches(ranked[0])
        hit_r5 = any(matches(c) for c in top5)

        seen_secs: list[str] = []
        for cand in ranked:
            ids = cand.chunk.contained_section_ids if allow_multi_section_match else (cand.chunk.section_id,)
            for sid in ids:
                if sid not in seen_secs:
                    seen_secs.append(sid)
            if len(seen_secs) >= 5:
                break
        hit_r5_dedup = q.expected_section in seen_secs[:5]

        if hit_r1:
            r1 += 1
            missing_units = _missing_section_units(ranked[0].chunk.text, parsed.by_id[q.expected_section])
            if not missing_units:
                rank1_intact_count += 1
            else:
                context_losses.append(
                    {
                        "query_id": q.query_id,
                        "question": q.question,
                        "expected_section": q.expected_section,
                        "chunk_id": ranked[0].chunk.chunk_id,
                        "missing_unit_count": len(missing_units),
                        "missing_units": missing_units,
                    }
                )
        if hit_r5:
            r5_chunks += 1
        if hit_r5_dedup:
            r5_unique_sections += 1

        if not hit_r1 or not hit_r5:
            actual_rank = next(
                (i + 1 for i, cand in enumerate(ranked) if matches(cand)),
                None,
            )
            failures.append(
                {
                    "query_id": q.query_id,
                    "question": q.question,
                    "expected_section": q.expected_section,
                    "hit_r1": hit_r1,
                    "hit_r5_chunks": hit_r5,
                    "first_matching_chunk_rank": actual_rank,
                    "top5_chunks": [
                        {
                            "chunk_id": c.chunk.chunk_id,
                            "section_id": c.chunk.section_id,
                            "contained_sections": list(c.chunk.contained_section_ids),
                            "hybrid_score": round(c.hybrid_score, 4),
                            "bm25": round(c.bm25_score, 4),
                            "tfidf": round(c.tfidf_score, 4),
                        }
                        for c in top5
                    ],
                }
            )

    word_counts = [c.word_count for c in chunks]
    return {
        "strategy": name,
        "num_chunks": len(chunks),
        "mean_chunk_words": round(sum(word_counts) / len(chunks), 2) if chunks else 0.0,
        "min_chunk_words": min(word_counts) if chunks else 0,
        "max_chunk_words": max(word_counts) if chunks else 0,
        "num_queries": n,
        "r1_hits": r1,
        "recall_at_1": round(r1 / n, 4),
        "r5_chunk_hits": r5_chunks,
        "recall_at_5_chunks": round(r5_chunks / n, 4),
        "r5_unique_section_hits": r5_unique_sections,
        "recall_at_5_unique_sections": round(r5_unique_sections / n, 4),
        "bm25_only": {"r1_hits": bm25_r1, "recall_at_1": round(bm25_r1 / n, 4), "r5_hits": bm25_r5, "recall_at_5": round(bm25_r5 / n, 4)},
        "tfidf_only": {"r1_hits": tfidf_r1, "recall_at_1": round(tfidf_r1 / n, 4), "r5_hits": tfidf_r5, "recall_at_5": round(tfidf_r5 / n, 4)},
        "rank1_full_section_context_intact": f"{rank1_intact_count}/{r1}" if r1 else "0/0",
        "rank1_full_section_context_over_43": f"{rank1_intact_count}/{n}",
        "failures": failures,
        "rank1_context_losses": context_losses,
    }


def evaluate_production_heading_baseline(
    parsed: ParsedHandbook,
    queries: list[EvalQuery],
) -> dict[str, Any]:
    """Run the untouched production HandbookRetriever as a reference baseline."""
    retriever = HandbookRetriever(parsed)
    n = len(queries)
    r1 = 0
    r5 = 0
    misses: list[dict[str, Any]] = []

    for q in queries:
        res = retriever.retrieve(q.question, top_k=5, include_cross_refs=False)
        top_ids = [c.section.section_id for c in res.candidates]
        if top_ids and top_ids[0] == q.expected_section:
            r1 += 1
        if q.expected_section in top_ids[:5]:
            r5 += 1
        else:
            misses.append({"query_id": q.query_id, "expected": q.expected_section, "top5": top_ids})

    return {
        "strategy": "heading_production_handbook_retriever (BM25F + redirects + Ch11 + clause boost)",
        "num_chunks": len(parsed.sections),
        "num_queries": n,
        "r1_hits": r1,
        "recall_at_1": round(r1 / n, 4),
        "r5_hits": r5,
        "recall_at_5": round(r5 / n, 4),
        "misses": misses,
    }


def run_experiment(output_path: Path = DEFAULT_RESULTS_PATH) -> dict[str, Any]:
    """Execute the full chunking comparison experiment and write structured JSON results."""
    parsed = parse_handbook(load_handbook())
    queries = load_covered_benchmark_queries(parsed)

    heading_chunks = build_heading_chunks(parsed)
    fixed_chunks, fixed_audit = build_fixed_size_chunks(parsed)
    para_chunks, para_audit = build_paragraph_chunks(parsed)

    # Sanity invariants: Appendix A excluded, Illustrative examples excluded, all IDs valid.
    for chunk_set in (heading_chunks, fixed_chunks, para_chunks):
        for chunk in chunk_set:
            assert not chunk.section_id.startswith("A."), chunk
            assert all(not sid.startswith("A.") for sid in chunk.contained_section_ids), chunk
            assert chunk.section_id in parsed.by_id, chunk
            assert "Example:" not in chunk.text, chunk

    results = {
        "experiment": "Step 5 Experiment 1 - Chunking Strategy Comparison",
        "handbook_stats": {
            "active_sections": len(parsed.sections),
            "superseded_appendix_a_sections_excluded": len(parsed.superseded),
            "distinct_target_sections_in_queries": len({q.expected_section for q in queries}),
            "num_queries": len(queries),
            "query_sources": {
                "data/sample_qa.json": sum(1 for q in queries if q.source == "data/sample_qa.json"),
                "tests/test_custom.py": sum(1 for q in queries if q.source == "tests/test_custom.py"),
            },
        },
        "scorer_config": {
            "bm25": {"k1": 1.4, "b": 0.7, "tokenizer": "retrieval.tokenize + _expand_grade_ranges"},
            "tfidf": {"word_weight": 1.0, "char_3_4_gram_weight": 0.35, "norm": "L2"},
            "rrf_fusion": {"rrf_k": 30, "weights": {"bm25": 1.0, "tfidf": 0.65}},
            "query_preprocessing": "sanitize_query_for_retrieval + dynamic Appendix B + conservative HR synonyms",
        },
        "audits": {
            "fixed_200_40": fixed_audit,
            "paragraph": para_audit,
        },
        "strategies": {
            "heading_uniform_scorer": evaluate_chunk_strategy(
                "Heading-based (uniform scorer)",
                heading_chunks,
                queries,
                parsed,
                allow_multi_section_match=False,
            ),
            "fixed_200_40_primary_section": evaluate_chunk_strategy(
                "Fixed-size 200w/40w (dominant section_id)",
                fixed_chunks,
                queries,
                parsed,
                allow_multi_section_match=False,
            ),
            "fixed_200_40_any_overlap": evaluate_chunk_strategy(
                "Fixed-size 200w/40w (any spanned section_id)",
                fixed_chunks,
                queries,
                parsed,
                allow_multi_section_match=True,
            ),
            "paragraph_uniform_scorer": evaluate_chunk_strategy(
                "Paragraph-based (uniform scorer)",
                para_chunks,
                queries,
                parsed,
                allow_multi_section_match=False,
            ),
        },
        "production_reference": evaluate_production_heading_baseline(parsed, queries),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return results


def _print_summary(results: dict[str, Any]) -> None:
    """Print a concise console summary of the measured chunking comparison results."""
    print(f"Queries evaluated: {results['handbook_stats']['num_queries']}")
    print(f"Active sections: {results['handbook_stats']['active_sections']}")
    print("-" * 124)
    header = (
        f"{'Strategy':<44} | {'Chunks':>6} | {'MeanW':>5} | "
        f"{'Hybrid R@1':>13} | {'Hybrid R@5':>13} | {'BM25 R@1':>11} | {'TFIDF R@1':>11} | {'R1 Intact':>9}"
    )
    print(header)
    print("-" * 124)
    for key in (
        "heading_uniform_scorer",
        "fixed_200_40_primary_section",
        "fixed_200_40_any_overlap",
        "paragraph_uniform_scorer",
    ):
        s = results["strategies"][key]
        r1_str = f"{s['r1_hits']}/{s['num_queries']} ({s['recall_at_1']:.1%})"
        r5_str = f"{s['r5_chunk_hits']}/{s['num_queries']} ({s['recall_at_5_chunks']:.1%})"
        b1 = f"{s['bm25_only']['r1_hits']}/{s['num_queries']} ({s['bm25_only']['recall_at_1']:.0%})"
        t1 = f"{s['tfidf_only']['r1_hits']}/{s['num_queries']} ({s['tfidf_only']['recall_at_1']:.0%})"
        intact = s["rank1_full_section_context_over_43"]
        print(
            f"{s['strategy']:<44} | {s['num_chunks']:>6} | {s['mean_chunk_words']:>5.1f} | "
            f"{r1_str:>13} | {r5_str:>13} | {b1:>11} | {t1:>11} | {intact:>9}"
        )

    prod = results["production_reference"]
    pr1 = f"{prod['r1_hits']}/{prod['num_queries']} ({prod['recall_at_1']:.1%})"
    pr5 = f"{prod['r5_hits']}/{prod['num_queries']} ({prod['recall_at_5']:.1%})"
    print("-" * 124)
    print(f"{'Production reference (BM25F+redirects+Ch11)':<44} | {prod['num_chunks']:>6} |   N/A | {pr1:>13} | {pr5:>13} |")


if __name__ == "__main__":
    summary = run_experiment()
    _print_summary(summary)
