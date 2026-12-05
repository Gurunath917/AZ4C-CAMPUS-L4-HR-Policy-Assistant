"""Experiment 2: Compare BM25F, Dense Neural Embeddings (all-MiniLM-L6-v2), and Hybrid RRF.

Evaluates three retrieval methods over the same 113 active handbook sections and the exact
43 covered benchmark queries (7 from data/sample_qa.json, 36 from tests/test_custom.py),
plus exploratory diagnostics on the 6 unsupported queries kept separate from recall/MRR.

Usage (orchestrator runs in project .venv and delegates dense encoding to the isolated
CPU embedding virtual environment %LOCALAPPDATA%\\AZ4C-embedding-env):
    .venv/Scripts/python.exe -m experiments.retrieval_comparison
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_QA_PATH = ROOT / "data" / "sample_qa.json"
DEFAULT_RESULTS_PATH = ROOT / "experiments" / "retrieval_results.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
RRF_K = 30


def _isolated_python_path() -> Path:
    """Return the isolated CPU embedding environment Python executable."""
    local_app_data = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(local_app_data) / "AZ4C-embedding-env" / "Scripts" / "python.exe"


def _encode_dense_worker() -> int:
    """Worker mode executed inside AZ4C-embedding-env to encode corpus and queries offline."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

    import huggingface_hub
    import numpy as np
    import sentence_transformers
    import torch
    import transformers
    from sentence_transformers import SentenceTransformer

    payload = json.loads(sys.stdin.read())
    doc_texts: list[str] = payload["doc_texts"]
    covered_queries: list[str] = payload["covered_queries"]
    unsupported_queries: list[str] = payload["unsupported_queries"]

    model = SentenceTransformer(MODEL_NAME, device="cpu", local_files_only=True)
    doc_embs = model.encode(
        doc_texts,
        device="cpu",
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    covered_embs = model.encode(
        covered_queries,
        device="cpu",
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    unsupported_embs = (
        model.encode(
            unsupported_queries,
            device="cpu",
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        if unsupported_queries
        else np.empty((0, doc_embs.shape[1]), dtype=doc_embs.dtype)
    )

    covered_sims = (covered_embs @ doc_embs.T).tolist()
    unsupported_sims = (unsupported_embs @ doc_embs.T).tolist() if unsupported_queries else []

    response = {
        "model_name": MODEL_NAME,
        "embedding_dim": int(doc_embs.shape[1]),
        "device": str(model.device),
        "cuda_available": bool(torch.cuda.is_available()),
        "normalize_embeddings": True,
        "local_files_only": True,
        "offline_flags": {
            "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"),
            "TRANSFORMERS_OFFLINE": os.environ.get("TRANSFORMERS_OFFLINE"),
            "HF_DATASETS_OFFLINE": os.environ.get("HF_DATASETS_OFFLINE"),
        },
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "sentence_transformers": sentence_transformers.__version__,
            "transformers": transformers.__version__,
            "huggingface_hub": huggingface_hub.__version__,
            "numpy": np.__version__,
        },
        "covered_sims": covered_sims,
        "unsupported_sims": unsupported_sims,
    }
    sys.stdout.write(json.dumps(response))
    return 0


def _build_active_no_example_handbook(parsed: Any) -> Any:
    """Remove illustrative examples from active sections so BM25F and Dense use identical corpus text."""
    stripped_sections = tuple(replace(sec, examples=()) for sec in parsed.sections)
    stripped_by_id = {sec.section_id: sec for sec in stripped_sections}
    return replace(parsed, sections=stripped_sections, by_id=stripped_by_id)


def _rank_scores(scores: dict[str, float]) -> list[str]:
    """Sort section IDs by descending score with deterministic tie-break by section_id."""
    return sorted(scores, key=lambda sid: (-scores[sid], sid))


def _evaluate_method(
    name: str,
    queries: list[dict[str, Any]],
    ranked_lists: list[list[str]],
    score_maps: list[dict[str, float]],
) -> dict[str, Any]:
    """Compute Recall@1, Recall@5, full-ranking MRR, MRR@5, and detailed per-query misses."""
    n = len(queries)
    r1_hits = 0
    r5_hits = 0
    rr_sum = 0.0
    rr5_sum = 0.0
    misses: list[dict[str, Any]] = []
    per_query_ranks: list[dict[str, Any]] = []

    for q, ranked, s_map in zip(queries, ranked_lists, score_maps):
        expected = q["expected_section"]
        rank = ranked.index(expected) + 1
        rr = 1.0 / rank
        rr_sum += rr
        if rank == 1:
            r1_hits += 1
        if rank <= 5:
            r5_hits += 1
            rr5_sum += rr

        top5 = [
            {"section_id": sid, "score": round(s_map[sid], 6)}
            for sid in ranked[:5]
        ]
        per_query_ranks.append(
            {
                "query_id": q["query_id"],
                "expected_section": expected,
                "rank": rank,
                "reciprocal_rank": round(rr, 6),
                "top1_section": ranked[0],
                "top1_score": round(s_map[ranked[0]], 6),
                "expected_score": round(s_map[expected], 6),
            }
        )
        if rank > 1:
            misses.append(
                {
                    "query_id": q["query_id"],
                    "question": q["question"],
                    "cleaned_query": q["cleaned_query"],
                    "expected_section": expected,
                    "expected_rank": rank,
                    "expected_score": round(s_map[expected], 6),
                    "top5": top5,
                }
            )

    recall_1 = r1_hits / n
    recall_5 = r5_hits / n
    mrr = rr_sum / n
    mrr_at_5 = rr5_sum / n

    return {
        "method": name,
        "num_queries": n,
        "r1_hits": r1_hits,
        "r5_hits": r5_hits,
        "recall_at_1": round(recall_1, 6),
        "recall_at_5": round(recall_5, 6),
        "mrr": round(mrr, 6),
        "mrr_at_5": round(mrr_at_5, 6),
        "r1_misses_count": len(misses),
        "r5_misses_count": sum(1 for item in misses if item["expected_rank"] > 5),
        "misses": misses,
        "per_query": per_query_ranks,
    }


def _compute_hybrid_rrf(
    section_ids: list[str],
    bm25_scores: dict[str, float],
    dense_scores: dict[str, float],
    rrf_k: int = RRF_K,
) -> dict[str, float]:
    """Compute equal-weight Reciprocal Rank Fusion over BM25F and Dense rankings.

    Only sections with positive BM25F score receive a BM25F rank contribution so
    zero-overlap sections do not obtain arbitrary alphabetical RRF credit.
    """
    bm25_positive_ranked = [
        sid for sid in _rank_scores(bm25_scores) if bm25_scores[sid] > 0.0
    ]
    dense_ranked = _rank_scores(dense_scores)

    bm25_rank = {sid: rank for rank, sid in enumerate(bm25_positive_ranked, start=1)}
    dense_rank = {sid: rank for rank, sid in enumerate(dense_ranked, start=1)}

    hybrid_scores: dict[str, float] = {}
    for sid in section_ids:
        score = 0.0
        if sid in bm25_rank:
            score += 1.0 / (rrf_k + bm25_rank[sid])
        if sid in dense_rank:
            score += 1.0 / (rrf_k + dense_rank[sid])
        hybrid_scores[sid] = score
    return hybrid_scores


def run_experiment(output_path: Path = DEFAULT_RESULTS_PATH) -> dict[str, Any]:
    """Run BM25F, Dense, and Hybrid RRF evaluation and save verified JSON results."""
    from assistant.handbook import parse_handbook
    from assistant.qa import load_handbook
    from assistant.retrieval import (
        HandbookRetriever,
        expand_query_terms,
        sanitize_query_for_retrieval,
    )
    from tests.test_custom import TEST_CASES

    raw_parsed = parse_handbook(load_handbook())
    parsed = _build_active_no_example_handbook(raw_parsed)

    # Confirm Appendix A exclusion, active section count, and zero fake chapter IDs.
    assert len(parsed.sections) == 113
    assert all(not sec.section_id.startswith("A.") for sec in parsed.sections)
    assert all(not sec.examples for sec in parsed.sections)
    assert "11" not in parsed.by_id

    covered: list[dict[str, Any]] = []
    unsupported: list[dict[str, Any]] = []

    sample_items = json.loads(SAMPLE_QA_PATH.read_text(encoding="utf-8"))
    for idx, item in enumerate(sample_items, start=1):
        cleaned = sanitize_query_for_retrieval(item["question"])
        if item.get("section") is not None:
            covered.append(
                {
                    "query_id": f"sample_{idx}_{item['section']}",
                    "source": "data/sample_qa.json",
                    "question": item["question"],
                    "cleaned_query": cleaned,
                    "expected_section": item["section"],
                }
            )
        else:
            unsupported.append(
                {
                    "query_id": f"sample_{idx}_unsupported",
                    "source": "data/sample_qa.json",
                    "question": item["question"],
                    "cleaned_query": cleaned,
                }
            )

    for case in TEST_CASES:
        cleaned = sanitize_query_for_retrieval(case.question)
        if case.expected_section is not None:
            covered.append(
                {
                    "query_id": case.case_id,
                    "source": "tests/test_custom.py",
                    "question": case.question,
                    "cleaned_query": cleaned,
                    "expected_section": case.expected_section,
                }
            )
        else:
            unsupported.append(
                {
                    "query_id": case.case_id,
                    "source": "tests/test_custom.py",
                    "question": case.question,
                    "cleaned_query": cleaned,
                }
            )

    assert len(covered) == 43, f"Expected 43 covered queries, got {len(covered)}"
    assert len(unsupported) == 6, f"Expected 6 unsupported queries, got {len(unsupported)}"
    invalid_secs = [q for q in covered if q["expected_section"] not in parsed.by_id]
    assert not invalid_secs, f"Invalid expected section IDs: {invalid_secs}"

    section_ids = [sec.section_id for sec in parsed.sections]
    doc_texts = [sec.retrieval_text(include_examples=False) for sec in parsed.sections]

    # Delegate dense encoding cleanly to the isolated CPU environment.
    iso_python = _isolated_python_path()
    if not iso_python.exists():
        raise FileNotFoundError(f"Isolated embedding Python not found: {iso_python}")

    worker_payload = {
        "doc_texts": doc_texts,
        "covered_queries": [q["cleaned_query"] for q in covered],
        "unsupported_queries": [q["cleaned_query"] for q in unsupported],
    }
    proc = subprocess.run(
        [str(iso_python), "-m", "experiments.retrieval_comparison", "--encode-dense"],
        cwd=str(ROOT),
        input=json.dumps(worker_payload),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Dense worker failed (exit {proc.returncode}).\nSTDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
        )
    dense_out = json.loads(proc.stdout)

    # Isolate production BM25F cleanly via stripped active handbook (examples=()).
    bm25_retriever = HandbookRetriever(parsed)

    bm25_score_maps: list[dict[str, float]] = []
    bm25_ranked_lists: list[list[str]] = []
    dense_score_maps: list[dict[str, float]] = []
    dense_ranked_lists: list[list[str]] = []
    hybrid_score_maps: list[dict[str, float]] = []
    hybrid_ranked_lists: list[list[str]] = []

    for q_idx, q in enumerate(covered):
        _, expanded_terms = expand_query_terms(q["cleaned_query"], parsed.abbreviations)
        b_scores_raw = bm25_retriever.score_bm25(expanded_terms)
        b_scores = {sid: float(b_scores_raw.get(sid, 0.0)) for sid in section_ids}
        d_scores = {sid: float(score) for sid, score in zip(section_ids, dense_out["covered_sims"][q_idx])}
        h_scores = _compute_hybrid_rrf(section_ids, b_scores, d_scores, rrf_k=RRF_K)

        bm25_score_maps.append(b_scores)
        bm25_ranked_lists.append(_rank_scores(b_scores))
        dense_score_maps.append(d_scores)
        dense_ranked_lists.append(_rank_scores(d_scores))
        hybrid_score_maps.append(h_scores)
        hybrid_ranked_lists.append(_rank_scores(h_scores))

    method_bm25 = _evaluate_method("BM25F (production score_bm25)", covered, bm25_ranked_lists, bm25_score_maps)
    method_dense = _evaluate_method(f"Dense Embeddings ({MODEL_NAME})", covered, dense_ranked_lists, dense_score_maps)
    method_hybrid = _evaluate_method(f"Hybrid RRF (BM25F + Dense, k={RRF_K})", covered, hybrid_ranked_lists, hybrid_score_maps)

    # Pairwise comparison: queries where one method succeeds at R@1 / R@5 and the other misses.
    comparisons: list[dict[str, Any]] = []
    for idx, q in enumerate(covered):
        b_rank = method_bm25["per_query"][idx]["rank"]
        d_rank = method_dense["per_query"][idx]["rank"]
        h_rank = method_hybrid["per_query"][idx]["rank"]
        if b_rank != d_rank or b_rank > 1 or d_rank > 1 or h_rank > 1:
            comparisons.append(
                {
                    "query_id": q["query_id"],
                    "question": q["question"],
                    "expected_section": q["expected_section"],
                    "bm25f_rank": b_rank,
                    "dense_rank": d_rank,
                    "hybrid_rank": h_rank,
                    "bm25f_top1": bm25_ranked_lists[idx][0],
                    "dense_top1": dense_ranked_lists[idx][0],
                    "hybrid_top1": hybrid_ranked_lists[idx][0],
                }
            )

    # Separate exploratory observations on the 6 unsupported queries (excluded from recall/MRR).
    unsupported_observations: list[dict[str, Any]] = []
    for u_idx, uq in enumerate(unsupported):
        _, expanded_terms = expand_query_terms(uq["cleaned_query"], parsed.abbreviations)
        b_scores_raw = bm25_retriever.score_bm25(expanded_terms)
        b_scores = {sid: float(b_scores_raw.get(sid, 0.0)) for sid in section_ids}
        d_scores = {sid: float(score) for sid, score in zip(section_ids, dense_out["unsupported_sims"][u_idx])}
        h_scores = _compute_hybrid_rrf(section_ids, b_scores, d_scores, rrf_k=RRF_K)

        b_top = _rank_scores(b_scores)[0]
        d_top = _rank_scores(d_scores)[0]
        h_top = _rank_scores(h_scores)[0]
        unsupported_observations.append(
            {
                "query_id": uq["query_id"],
                "question": uq["question"],
                "cleaned_query": uq["cleaned_query"],
                "bm25f_top1": {"section_id": b_top, "score": round(b_scores[b_top], 4)},
                "dense_top1": {"section_id": d_top, "cosine": round(d_scores[d_top], 4)},
                "hybrid_top1": {"section_id": h_top, "rrf_score": round(h_scores[h_top], 6)},
            }
        )

    results: dict[str, Any] = {
        "experiment": "Step 5 Experiment 2 - BM25F vs Dense Embeddings vs Hybrid RRF",
        "corpus": {
            "active_sections": len(parsed.sections),
            "superseded_appendix_a_excluded": len(parsed.superseded),
            "illustrative_examples_excluded": True,
            "chapter_only_documents_excluded": True,
            "text_representation": "HandbookSection.retrieval_text(include_examples=False)",
        },
        "benchmark": {
            "num_covered_queries": len(covered),
            "sources": {
                "data/sample_qa.json": sum(1 for q in covered if q["source"] == "data/sample_qa.json"),
                "tests/test_custom.py": sum(1 for q in covered if q["source"] == "tests/test_custom.py"),
            },
            "distinct_expected_sections": len({q["expected_section"] for q in covered}),
            "tie_breaker": "descending score, ascending section_id",
        },
        "method_configs": {
            "bm25f": {
                "implementation": "assistant.retrieval.HandbookRetriever.score_bm25 on example-free ParsedHandbook",
                "field_weights": bm25_retriever.field_weights,
                "field_b": bm25_retriever.field_b,
                "k1": bm25_retriever.k1,
                "query_preprocessing": "sanitize_query_for_retrieval + expand_query_terms (Appendix B + conservative HR synonyms + stemming)",
                "document_preprocessing": "HandbookRetriever._section_fields with _expand_grade_ranges and tokenize",
            },
            "dense_embeddings": {
                "isolated_interpreter": str(iso_python),
                "model_name": dense_out["model_name"],
                "embedding_dim": dense_out["embedding_dim"],
                "device": dense_out["device"],
                "cuda_available": dense_out["cuda_available"],
                "local_files_only": dense_out["local_files_only"],
                "normalize_embeddings": dense_out["normalize_embeddings"],
                "offline_flags": dense_out["offline_flags"],
                "versions": dense_out["versions"],
                "query_preprocessing": "sanitize_query_for_retrieval only (no synonym or unsupported-term injection)",
                "similarity": "cosine similarity (dot product of L2-normalized embeddings)",
            },
            "hybrid_rrf": {
                "formula": "1 / (30 + bm25f_rank) + 1 / (30 + dense_rank) (bm25f_rank present only when bm25f_score > 0)",
                "rrf_k": RRF_K,
                "weights": {"bm25f": 1.0, "dense": 1.0},
                "sparse_tfidf_included": False,
            },
        },
        "methods": {
            "bm25f": method_bm25,
            "dense_embeddings": method_dense,
            "hybrid_rrf": method_hybrid,
        },
        "rank_differences_and_misses": comparisons,
        "unsupported_exploratory_observations_excluded_from_metrics": unsupported_observations,
    }

    # Self-validation assertions before writing final results.
    for key, metrics in results["methods"].items():
        assert metrics["num_queries"] == 43, key
        assert metrics["recall_at_1"] <= metrics["recall_at_5"], key
        assert 0.0 <= metrics["mrr"] <= 1.0, key

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return results


def _print_summary(results: dict[str, Any]) -> None:
    """Print concise summary metrics for BM25F, Dense, Hybrid, and rank disagreements."""
    print(f"Queries evaluated: {results['benchmark']['num_covered_queries']} | Corpus: {results['corpus']['active_sections']} active sections")
    print("-" * 98)
    print(f"{'Method':<44} | {'Recall@1':>15} | {'Recall@5':>15} | {'MRR':>8} | {'MRR@5':>8}")
    print("-" * 98)
    for key in ("bm25f", "dense_embeddings", "hybrid_rrf"):
        m = results["methods"][key]
        r1 = f"{m['r1_hits']}/{m['num_queries']} ({m['recall_at_1']:.1%})"
        r5 = f"{m['r5_hits']}/{m['num_queries']} ({m['recall_at_5']:.1%})"
        print(f"{m['method']:<44} | {r1:>15} | {r5:>15} | {m['mrr']:>8.4f} | {m['mrr_at_5']:>8.4f}")
    print("-" * 98)


def main() -> int:
    parser = argparse.ArgumentParser(description="Experiment 2: BM25F vs Dense vs Hybrid RRF")
    parser.add_argument("--encode-dense", action="store_true", help="Internal worker flag for isolated dense env")
    args = parser.parse_args()
    if args.encode_dense:
        return _encode_dense_worker()

    summary = run_experiment()
    _print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
