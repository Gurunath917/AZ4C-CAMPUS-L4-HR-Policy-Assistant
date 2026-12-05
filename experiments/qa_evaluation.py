"""Experiment 3: Offline end-to-end QA evaluation of assistant.qa.answer().

Evaluates the exact 49-question dataset (43 covered + 6 unsupported) from
data/sample_qa.json and tests/test_custom.py while temporarily monkeypatching
assistant.llm.chat to raise RuntimeError so all answers come strictly from the
production offline conservative fallback pipeline without touching production code.

Usage:
    .venv/Scripts/python.exe -m experiments.qa_evaluation
"""
from __future__ import annotations

import json
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from assistant import llm
from assistant.qa import answer
from tests.test_custom import TEST_CASES, extract_section_id, normalize_text

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_QA_PATH = ROOT / "data" / "sample_qa.json"
DEFAULT_RESULTS_PATH = ROOT / "experiments" / "qa_results.json"

_REQUIRED_PHRASE = "please ask hr"


@contextmanager
def force_offline_llm() -> Iterator[dict[str, int]]:
    """Temporarily replace assistant.llm.chat with a RuntimeError-raising stub."""
    original_chat = llm.chat
    state = {"llm_calls": 0}

    def _offline_stub(*args: Any, **kwargs: Any) -> str:
        state["llm_calls"] += 1
        raise RuntimeError("Forced offline fallback for Experiment 3 evaluation")

    llm.chat = _offline_stub
    try:
        yield state
    finally:
        llm.chat = original_chat


def _load_evaluation_items() -> list[dict[str, Any]]:
    """Load all 49 benchmark questions (8 sample_qa + 41 TEST_CASES) verbatim."""
    items: list[dict[str, Any]] = []

    sample_data = json.loads(SAMPLE_QA_PATH.read_text(encoding="utf-8"))
    for idx, entry in enumerate(sample_data, start=1):
        sec = entry.get("section")
        items.append(
            {
                "query_id": f"sample_{idx}_{sec or 'unsupported'}",
                "source": "data/sample_qa.json",
                "category": "Sample QA" if sec else "Sample QA (unsupported)",
                "question": entry["question"],
                "expected_section": sec,
                "reference_answer": entry.get("answer"),
                "must_include": tuple(entry.get("must_include", ())),
                "must_match": (),
                "must_not_include": (),
                "forbid_appendix_a": True,
                "automated_fact_sufficiency": (
                    "bare_number_only" if sec is not None else "abstention_phrase"
                ),
            }
        )

    for case in TEST_CASES:
        items.append(
            {
                "query_id": case.case_id,
                "source": "tests/test_custom.py",
                "category": case.category,
                "question": case.question,
                "expected_section": case.expected_section,
                "reference_answer": None,
                "must_include": tuple(case.must_include),
                "must_match": tuple(case.must_match),
                "must_not_include": tuple(case.must_not_include),
                "forbid_appendix_a": case.forbid_appendix_a,
                "automated_fact_sufficiency": (
                    "multi_pattern_assertions"
                    if case.expected_section is not None
                    else "abstention_and_forbidden_terms"
                ),
            }
        )

    covered_count = sum(1 for item in items if item["expected_section"] is not None)
    unsupported_count = sum(1 for item in items if item["expected_section"] is None)
    assert len(items) == 49, f"Expected 49 total items, got {len(items)}"
    assert covered_count == 43, f"Expected 43 covered items, got {covered_count}"
    assert unsupported_count == 6, f"Expected 6 unsupported items, got {unsupported_count}"
    return items


def _check_fact_assertions(
    norm_answer: str,
    item: dict[str, Any],
) -> tuple[bool, list[str]]:
    """Run required and forbidden fragment assertions from sample_qa / TEST_CASES."""
    missing: list[str] = []
    for fact in item["must_include"]:
        if not re.search(rf"\b{re.escape(fact)}\b", norm_answer):
            missing.append(f"missing_include:{fact}")
    for pat in item["must_match"]:
        if not re.search(pat, norm_answer):
            missing.append(f"missing_match:{pat}")
    for forbidden in item["must_not_include"]:
        if re.search(rf"\b{re.escape(forbidden)}\b", norm_answer):
            missing.append(f"forbidden:{forbidden}")
    return len(missing) == 0, missing


def _build_manual_review_note(
    item: dict[str, Any],
    answer_text: str,
    section_passed: bool,
    fact_passed: bool,
) -> tuple[bool, str | None]:
    """Flag sample_qa items whose must_include only checks a bare number without units/conditions."""
    if item["expected_section"] is None:
        return False, None

    if item["source"] == "data/sample_qa.json":
        return (
            True,
            "sample_qa.json must_include validates only the primary number "
            f"{list(item['must_include'])}; verify unit/secondary details against reference answer "
            f"{item['reference_answer']!r}.",
        )

    if not section_passed or not fact_passed:
        return (
            True,
            "Covered question failed automated section or fact check; inspect answer vs handbook rule.",
        )

    return False, None


def run_evaluation(output_path: Path = DEFAULT_RESULTS_PATH) -> dict[str, Any]:
    """Execute the 49-question offline QA evaluation and save detailed JSON metrics."""
    items = _load_evaluation_items()
    records: list[dict[str, Any]] = []

    covered_total = 0
    unsupported_total = 0

    right_fact_count = 0
    right_section_count = 0
    unsupported_ask_hr_count = 0
    covered_mistaken_ask_hr_count = 0

    wrong_section_cases: list[dict[str, Any]] = []
    fact_failure_cases: list[dict[str, Any]] = []
    mistaken_abstention_cases: list[dict[str, Any]] = []
    false_answer_on_unsupported_cases: list[dict[str, Any]] = []
    manual_review_cases: list[dict[str, Any]] = []

    with force_offline_llm() as llm_state:
        for item in items:
            raw = answer(item["question"])

            # Contract & length verification
            assert isinstance(raw, dict), f"Expected dict for {item['query_id']}"
            assert set(raw) == {"answer", "section"}, f"Bad keys for {item['query_id']}: {set(raw)}"
            ans_text = raw["answer"]
            sec_raw = raw["section"]
            assert isinstance(ans_text, str) and ans_text.strip(), f"Empty answer for {item['query_id']}"
            assert len(ans_text) < 800, f"Answer >= 800 chars ({len(ans_text)}) for {item['query_id']}"

            norm_ans = normalize_text(ans_text)
            actual_sec_id = extract_section_id(sec_raw)
            if item["forbid_appendix_a"] and actual_sec_id is not None:
                assert not actual_sec_id.startswith("A."), (
                    f"Appendix A cited for {item['query_id']}: {sec_raw!r}"
                )

            expected_sec = item["expected_section"]
            has_ask_hr = _REQUIRED_PHRASE in norm_ans

            if expected_sec is None:
                unsupported_total += 1
                abstention_ok = (sec_raw is None) and has_ask_hr
                fact_ok, fact_issues = _check_fact_assertions(norm_ans, item)
                # Ensure unsupported answers do not include forbidden invented numbers either.
                strict_abstention_ok = abstention_ok and all(
                    not issue.startswith("forbidden:") for issue in fact_issues
                )
                if strict_abstention_ok:
                    unsupported_ask_hr_count += 1
                else:
                    false_answer_on_unsupported_cases.append(
                        {
                            "query_id": item["query_id"],
                            "question": item["question"],
                            "actual_section": sec_raw,
                            "answer": ans_text,
                            "issues": fact_issues,
                        }
                    )

                records.append(
                    {
                        "query_id": item["query_id"],
                        "source": item["source"],
                        "category": item["category"],
                        "question": item["question"],
                        "expected_section": None,
                        "actual_section": sec_raw,
                        "actual_section_id": actual_sec_id,
                        "answer": ans_text,
                        "answer_length": len(ans_text),
                        "fact_passed": None,
                        "section_passed": None,
                        "abstention_passed": strict_abstention_ok,
                        "mistaken_abstention": False,
                        "manual_review": False,
                        "evaluation_limitation": None,
                    }
                )
            else:
                covered_total += 1
                section_ok = actual_sec_id == expected_sec
                mistaken_abstention = (sec_raw is None) and has_ask_hr
                fact_ok, fact_issues = _check_fact_assertions(norm_ans, item)

                # A fact cannot count as right if the assistant abstained instead of answering.
                if mistaken_abstention:
                    fact_ok = False

                if section_ok:
                    right_section_count += 1
                else:
                    wrong_section_cases.append(
                        {
                            "query_id": item["query_id"],
                            "question": item["question"],
                            "expected_section": expected_sec,
                            "actual_section": sec_raw,
                            "answer": ans_text,
                        }
                    )

                if fact_ok:
                    right_fact_count += 1
                else:
                    fact_failure_cases.append(
                        {
                            "query_id": item["query_id"],
                            "question": item["question"],
                            "expected_section": expected_sec,
                            "actual_section": sec_raw,
                            "answer": ans_text,
                            "fact_issues": fact_issues,
                        }
                    )

                if mistaken_abstention:
                    covered_mistaken_ask_hr_count += 1
                    mistaken_abstention_cases.append(
                        {
                            "query_id": item["query_id"],
                            "question": item["question"],
                            "expected_section": expected_sec,
                            "answer": ans_text,
                        }
                    )

                manual_flag, limitation_note = _build_manual_review_note(
                    item, ans_text, section_ok, fact_ok
                )
                if manual_flag:
                    manual_review_cases.append(
                        {
                            "query_id": item["query_id"],
                            "question": item["question"],
                            "expected_section": expected_sec,
                            "reference_answer": item["reference_answer"],
                            "actual_section": sec_raw,
                            "answer": ans_text,
                            "limitation": limitation_note,
                        }
                    )

                records.append(
                    {
                        "query_id": item["query_id"],
                        "source": item["source"],
                        "category": item["category"],
                        "question": item["question"],
                        "expected_section": expected_sec,
                        "actual_section": sec_raw,
                        "actual_section_id": actual_sec_id,
                        "answer": ans_text,
                        "answer_length": len(ans_text),
                        "fact_passed": fact_ok,
                        "fact_issues": fact_issues,
                        "section_passed": section_ok,
                        "abstention_passed": None,
                        "mistaken_abstention": mistaken_abstention,
                        "manual_review": manual_flag,
                        "evaluation_limitation": limitation_note,
                    }
                )

    assert len(records) == 49
    assert covered_total == 43
    assert unsupported_total == 6
    assert llm_state["llm_calls"] > 0, "Expected forced offline llm.chat stub to be invoked"

    results = {
        "experiment": "Step 5 Experiment 3 - Offline End-to-End QA Evaluation",
        "mode": "offline_conservative_fallback (assistant.llm.chat monkeypatched to raise RuntimeError)",
        "llm_stub_calls_triggered": llm_state["llm_calls"],
        "dataset": {
            "total_questions": len(records),
            "covered_questions": covered_total,
            "unsupported_questions": unsupported_total,
            "sources": {
                "data/sample_qa.json": {"covered": 7, "unsupported": 1},
                "tests/test_custom.py": {"covered": 36, "unsupported": 5},
            },
        },
        "metrics": {
            "right_fact": {
                "correct": right_fact_count,
                "total": covered_total,
                "rate": round(right_fact_count / covered_total, 6),
            },
            "right_section": {
                "correct": right_section_count,
                "total": covered_total,
                "rate": round(right_section_count / covered_total, 6),
            },
            "not_covered_said_please_ask_hr": {
                "correct": unsupported_ask_hr_count,
                "total": unsupported_total,
                "rate": round(unsupported_ask_hr_count / unsupported_total, 6),
            },
            "covered_said_please_ask_hr_by_mistake": {
                "count": covered_mistaken_ask_hr_count,
                "total": covered_total,
                "rate": round(covered_mistaken_ask_hr_count / covered_total, 6),
            },
        },
        "breakdowns": {
            "wrong_section_count": len(wrong_section_cases),
            "fact_failure_count": len(fact_failure_cases),
            "mistaken_abstention_count": len(mistaken_abstention_cases),
            "false_answer_on_unsupported_count": len(false_answer_on_unsupported_cases),
            "wrong_section_cases": wrong_section_cases,
            "fact_failure_cases": fact_failure_cases,
            "mistaken_abstention_cases": mistaken_abstention_cases,
            "false_answer_on_unsupported_cases": false_answer_on_unsupported_cases,
        },
        "manual_review_cases": manual_review_cases,
        "per_question_results": records,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return results


def _print_summary(results: dict[str, Any]) -> None:
    """Print the four research accuracy metrics and key breakdowns cleanly."""
    m = results["metrics"]
    b = results["breakdowns"]
    print(f"Total evaluated: {results['dataset']['total_questions']} ({results['dataset']['covered_questions']} covered, {results['dataset']['unsupported_questions']} unsupported)")
    print(f"LLM offline stub calls triggered: {results['llm_stub_calls_triggered']}")
    print("-" * 74)
    print(f"Right fact:                          {m['right_fact']['correct']}/{m['right_fact']['total']} ({m['right_fact']['rate']:.1%})")
    print(f"Right section:                       {m['right_section']['correct']}/{m['right_section']['total']} ({m['right_section']['rate']:.1%})")
    print(f"Not covered: said 'Please ask HR':   {m['not_covered_said_please_ask_hr']['correct']}/{m['not_covered_said_please_ask_hr']['total']} ({m['not_covered_said_please_ask_hr']['rate']:.1%})")
    print(f"Covered, said 'Please ask HR' (err): {m['covered_said_please_ask_hr_by_mistake']['count']}/{m['covered_said_please_ask_hr_by_mistake']['total']} ({m['covered_said_please_ask_hr_by_mistake']['rate']:.1%})")
    print("-" * 74)
    print(
        f"Breakdowns -> wrong_section={b['wrong_section_count']}, "
        f"fact_failures={b['fact_failure_count']}, "
        f"mistaken_abstentions={b['mistaken_abstention_count']}, "
        f"unsupported_false_answers={b['false_answer_on_unsupported_count']}, "
        f"manual_review_flagged={len(results['manual_review_cases'])}"
    )


if __name__ == "__main__":
    summary = run_evaluation()
    _print_summary(summary)
