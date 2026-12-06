"""Separate fresh hidden-test-style evaluation runner against data/handbook.md.

Calls the unmodified production `assistant.qa.answer()` entry point on the 48
fresh evaluation cases in `experiments/fresh_hidden_eval.json`, evaluates
section accuracy, required facts, `Please ask HR` abstention, and Appendix A
guards, records whether live LLM inference or offline conservative fallback was
used, and writes results to `experiments/fresh_hidden_eval_results.json`.

Usage:
    .venv/Scripts/python.exe -m experiments.run_fresh_hidden_eval
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from assistant import llm, qa
from assistant.qa import answer, handbook_path

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "experiments" / "fresh_hidden_eval.json"
DEFAULT_RESULTS_PATH = ROOT / "experiments" / "fresh_hidden_eval_results.json"

_REQUIRED_FALLBACK_PHRASE = "please ask hr"
_CANONICAL_FALLBACK_TEXT = "The handbook does not cover this. Please ask HR."


def normalize_text(text: str) -> str:
    """Lowercase text, normalize typographic punctuation, strip ₹ and thousands commas."""
    cleaned = (
        str(text or "")
        .lower()
        .replace("\u00a0", " ")
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("₹", " ")
    )
    cleaned = re.sub(r"[\u2010-\u2014\u2212]", "-", cleaned)
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", cleaned)
    return " ".join(cleaned.split())


def extract_section_id(section: str | None) -> str | None:
    """Extract section identifier such as '4.2' or 'A.1' from citation text."""
    match = re.search(r"\b([A-Z]\.\d+|\d+\.\d+)\b", str(section or ""))
    return match.group(1) if match else None


@contextmanager
def _observe_llm_usage() -> Iterator[dict[str, Any]]:
    """Observe real llm.chat and qa fallback/validation calls with sanitized error capture."""
    original_chat = llm.chat
    original_fallback = qa._conservative_fallback
    original_validate = qa._validate_llm_result
    telemetry: dict[str, Any] = {
        "calls": 0,
        "live_successes": 0,
        "runtime_errors": 0,
        "other_errors": 0,
        "fallback_calls": 0,
        "validation_rejections": 0,
        "runtime_error_details": [],
        "_active_qid": None,
        "_last_item": {
            "called_llm": False,
            "live_ok": False,
            "runtime_error": False,
            "fallback": False,
            "validation_rejected": False,
        },
    }

    def _pass_through_chat(*args: Any, **kwargs: Any) -> str:
        telemetry["calls"] += 1
        telemetry["_last_item"]["called_llm"] = True
        t0 = time.monotonic()
        try:
            reply = original_chat(*args, **kwargs)
        except RuntimeError as exc:
            telemetry["runtime_errors"] += 1
            telemetry["_last_item"]["runtime_error"] = True
            api_key = os.environ.get("LLM_API_KEY", "")
            telemetry["runtime_error_details"].append(
                {
                    "query_id": telemetry["_active_qid"],
                    "elapsed_seconds": round(time.monotonic() - t0, 2),
                    "error_type": type(exc).__name__,
                    "message": llm._sanitize_error_detail(str(exc), api_key),
                }
            )
            raise
        except Exception as exc:
            telemetry["other_errors"] += 1
            api_key = os.environ.get("LLM_API_KEY", "")
            telemetry["runtime_error_details"].append(
                {
                    "query_id": telemetry["_active_qid"],
                    "elapsed_seconds": round(time.monotonic() - t0, 2),
                    "error_type": type(exc).__name__,
                    "message": llm._sanitize_error_detail(str(exc), api_key),
                }
            )
            raise
        telemetry["live_successes"] += 1
        telemetry["_last_item"]["live_ok"] = True
        return reply

    def _pass_through_fallback(*args: Any, **kwargs: Any) -> dict[str, str | None]:
        telemetry["fallback_calls"] += 1
        telemetry["_last_item"]["fallback"] = True
        return original_fallback(*args, **kwargs)

    def _pass_through_validate(*args: Any, **kwargs: Any) -> dict[str, str | None] | None:
        res = original_validate(*args, **kwargs)
        if res is None:
            telemetry["validation_rejections"] += 1
            telemetry["_last_item"]["validation_rejected"] = True
        return res

    llm.chat = _pass_through_chat
    qa._conservative_fallback = _pass_through_fallback
    qa._validate_llm_result = _pass_through_validate
    try:
        yield telemetry
    finally:
        llm.chat = original_chat
        qa._conservative_fallback = original_fallback
        qa._validate_llm_result = original_validate


def _check_assertions(norm_ans: str, item: dict[str, Any]) -> tuple[bool, list[str]]:
    """Verify required facts (`must_include`, `must_match`) and forbidden leaks."""
    issues: list[str] = []
    for fact in item.get("must_include", ()):
        norm_fact = normalize_text(fact)
        if not re.search(rf"\b{re.escape(norm_fact)}\b", norm_ans):
            issues.append(f"missing_include:{fact}")
    for pat in item.get("must_match", ()):
        if not re.search(pat, norm_ans):
            issues.append(f"missing_match:{pat}")
    for forbidden in item.get("must_not_include", ()):
        norm_forbidden = normalize_text(forbidden)
        if re.search(rf"\b{re.escape(norm_forbidden)}\b", norm_ans):
            issues.append(f"forbidden:{forbidden}")
    return len(issues) == 0, issues


def _load_dataset(path: Path = DATASET_PATH) -> list[dict[str, Any]]:
    """Load and sanity-check the fresh hidden-style evaluation JSON dataset."""
    items = json.loads(path.read_text(encoding="utf-8"))
    seen_ids: set[str] = set()
    for item in items:
        qid = item["query_id"]
        assert qid not in seen_ids, f"Duplicate query_id: {qid}"
        seen_ids.add(qid)
        assert isinstance(item["supported"], bool), f"Missing bool 'supported' on {qid}"
        if item["supported"]:
            assert isinstance(item["expected_section"], str) and item["expected_section"], qid
        else:
            assert item["expected_section"] is None, qid
    return items


def _default_pacing_seconds() -> float:
    """Use gentle pacing against Groq's 8k-TPM free limit when running batch evaluation live."""
    base = os.environ.get("LLM_BASE_URL", "").lower()
    key = os.environ.get("LLM_API_KEY", "").strip()
    if "api.groq.com" in base and key:
        return 16.0
    return 0.0


def run_evaluation(
    dataset_path: Path = DATASET_PATH,
    output_path: Path = DEFAULT_RESULTS_PATH,
    interval_seconds: float | None = None,
) -> dict[str, Any]:
    """Run all fresh evaluation questions through assistant.qa.answer() and save report."""
    items = _load_dataset(dataset_path)
    pacing = _default_pacing_seconds() if interval_seconds is None else max(0.0, interval_seconds)

    supported_total = 0
    unsupported_total = 0
    right_section_count = 0
    right_fact_count = 0
    unsupported_ask_hr_count = 0
    mistaken_abstention_count = 0

    wrong_section_cases: list[dict[str, Any]] = []
    missing_fact_cases: list[dict[str, Any]] = []
    mistaken_abstention_cases: list[dict[str, Any]] = []
    false_answer_on_unsupported_cases: list[dict[str, Any]] = []
    appendix_a_violations: list[dict[str, Any]] = []
    contract_violations: list[dict[str, Any]] = []

    by_style: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "passed": 0})
    records: list[dict[str, Any]] = []

    with _observe_llm_usage() as llm_stats:
        for idx, item in enumerate(items):
            if idx > 0 and pacing > 0:
                time.sleep(pacing)
            qid = item["query_id"]
            llm_stats["_active_qid"] = qid
            llm_stats["_last_item"] = {
                "called_llm": False,
                "live_ok": False,
                "runtime_error": False,
                "fallback": False,
                "validation_rejected": False,
            }
            raw = answer(item["question"])
            item_obs = dict(llm_stats["_last_item"])
            if item_obs["fallback"]:
                inference_source = "offline_fallback"
                fallback_reason = (
                    "runtime_error"
                    if item_obs["runtime_error"]
                    else "parse_or_empty"
                )
            elif item_obs["validation_rejected"]:
                inference_source = "validation_abstain"
                fallback_reason = "validation_rejection"
            elif item_obs["live_ok"]:
                inference_source = "live_llm"
                fallback_reason = None
            else:
                inference_source = "offline_fallback"
                fallback_reason = "pre_llm_abstain"

            style = item["style"]
            by_style[style]["total"] += 1
            print(
                f"[{idx + 1}/{len(items)}] {qid}: src={inference_source} sec={raw.get('section')!r}",
                flush=True,
            )

            contract_ok = (
                isinstance(raw, dict)
                and set(raw) == {"answer", "section"}
                and isinstance(raw.get("answer"), str)
                and bool(raw["answer"].strip())
                and len(raw["answer"]) < 800
            )
            if not contract_ok:
                contract_violations.append({"query_id": qid, "raw": raw})

            ans_text = str((raw or {}).get("answer", ""))
            sec_raw = (raw or {}).get("section")
            norm_ans = normalize_text(ans_text)
            actual_sec_id = extract_section_id(sec_raw)

            if item.get("forbid_appendix_a", True) and actual_sec_id is not None and actual_sec_id.startswith("A."):
                appendix_a_violations.append(
                    {"query_id": qid, "question": item["question"], "actual_section": sec_raw, "answer": ans_text}
                )

            has_ask_hr = _REQUIRED_FALLBACK_PHRASE in norm_ans
            is_canonical_fallback = ans_text.strip() == _CANONICAL_FALLBACK_TEXT

            if not item["supported"]:
                unsupported_total += 1
                fact_ok, issues = _check_assertions(norm_ans, item)
                abstention_ok = (sec_raw is None) and has_ask_hr and not any(
                    i.startswith("forbidden:") for i in issues
                )
                if abstention_ok:
                    unsupported_ask_hr_count += 1
                    by_style[style]["passed"] += 1
                else:
                    false_answer_on_unsupported_cases.append(
                        {
                            "query_id": qid,
                            "area": item["area"],
                            "style": style,
                            "question": item["question"],
                            "actual_section": sec_raw,
                            "answer": ans_text,
                            "issues": issues,
                        }
                    )

                records.append(
                    {
                        "query_id": qid,
                        "area": item["area"],
                        "style": style,
                        "supported": False,
                        "inference_source": inference_source,
                        "fallback_reason": fallback_reason,
                        "question": item["question"],
                        "expected_section": None,
                        "reference_answer": item["reference_answer"],
                        "actual_section": sec_raw,
                        "actual_section_id": actual_sec_id,
                        "answer": ans_text,
                        "answer_length": len(ans_text),
                        "section_passed": None,
                        "fact_passed": None,
                        "abstention_passed": abstention_ok,
                        "canonical_fallback_exact": is_canonical_fallback,
                        "mistaken_abstention": False,
                        "issues": issues,
                    }
                )
                continue

            supported_total += 1
            expected_sec = item["expected_section"]
            section_ok = actual_sec_id == expected_sec
            mistaken_abstention = (sec_raw is None) and has_ask_hr
            fact_ok, issues = _check_assertions(norm_ans, item)
            if mistaken_abstention:
                fact_ok = False

            if section_ok:
                right_section_count += 1
            else:
                wrong_section_cases.append(
                    {
                        "query_id": qid,
                        "area": item["area"],
                        "style": style,
                        "question": item["question"],
                        "expected_section": expected_sec,
                        "actual_section": sec_raw,
                        "answer": ans_text,
                    }
                )

            if fact_ok:
                right_fact_count += 1
            else:
                missing_fact_cases.append(
                    {
                        "query_id": qid,
                        "area": item["area"],
                        "style": style,
                        "question": item["question"],
                        "expected_section": expected_sec,
                        "actual_section": sec_raw,
                        "mistaken_abstention": mistaken_abstention,
                        "answer": ans_text,
                        "reference_answer": item["reference_answer"],
                        "issues": issues,
                    }
                )

            if mistaken_abstention:
                mistaken_abstention_count += 1
                mistaken_abstention_cases.append(
                    {
                        "query_id": qid,
                        "area": item["area"],
                        "style": style,
                        "question": item["question"],
                        "expected_section": expected_sec,
                        "reference_answer": item["reference_answer"],
                        "answer": ans_text,
                    }
                )

            if section_ok and fact_ok and contract_ok:
                by_style[style]["passed"] += 1

            records.append(
                {
                    "query_id": qid,
                    "area": item["area"],
                    "style": style,
                    "supported": True,
                    "inference_source": inference_source,
                    "fallback_reason": fallback_reason,
                    "question": item["question"],
                    "expected_section": expected_sec,
                    "reference_answer": item["reference_answer"],
                    "actual_section": sec_raw,
                    "actual_section_id": actual_sec_id,
                    "answer": ans_text,
                    "answer_length": len(ans_text),
                    "section_passed": section_ok,
                    "fact_passed": fact_ok,
                    "abstention_passed": None,
                    "mistaken_abstention": mistaken_abstention,
                    "issues": issues,
                }
            )

    if llm_stats["live_successes"] > 0 and llm_stats["fallback_calls"] == 0 and llm_stats["runtime_errors"] == 0:
        execution_mode = "live_llm_inference"
    elif llm_stats["live_successes"] == 0:
        execution_mode = "offline_conservative_fallback"
    else:
        execution_mode = "mixed_live_llm_and_offline_fallback"

    public_llm_stats = {k: v for k, v in llm_stats.items() if not k.startswith("_")}
    live_sup = [r for r in records if r["supported"] and r["inference_source"] == "live_llm"]
    fb_sup = [r for r in records if r["supported"] and r["inference_source"] == "offline_fallback"]

    results = {
        "evaluation": "Fresh Hidden-Test-Style Handbook Evaluation",
        "handbook_path": str(handbook_path()),
        "execution_mode": execution_mode,
        "llm_runtime_details": {
            "llm_base_url_env_set": bool(os.environ.get("LLM_BASE_URL")),
            "llm_model_env": os.environ.get("LLM_MODEL", "llama3.2 (default)"),
            "llm_api_key_env_set": bool(os.environ.get("LLM_API_KEY")),
            **public_llm_stats,
        },
        "dataset": {
            "total_questions": len(records),
            "supported_questions": supported_total,
            "unsupported_questions": unsupported_total,
        },
        "metrics": {
            "supported_right_section": {
                "correct": right_section_count,
                "total": supported_total,
                "rate": round(right_section_count / max(1, supported_total), 6),
            },
            "supported_right_facts": {
                "correct": right_fact_count,
                "total": supported_total,
                "rate": round(right_fact_count / max(1, supported_total), 6),
            },
            "supported_both_section_and_facts": {
                "correct": sum(
                    1
                    for r in records
                    if r["supported"] and r["section_passed"] and r["fact_passed"]
                ),
                "total": supported_total,
                "rate": round(
                    sum(
                        1
                        for r in records
                        if r["supported"] and r["section_passed"] and r["fact_passed"]
                    )
                    / max(1, supported_total),
                    6,
                ),
            },
            "unsupported_please_ask_hr": {
                "correct": unsupported_ask_hr_count,
                "total": unsupported_total,
                "rate": round(unsupported_ask_hr_count / max(1, unsupported_total), 6),
            },
            "mistaken_abstentions_on_supported": {
                "count": mistaken_abstention_count,
                "total": supported_total,
                "rate": round(mistaken_abstention_count / max(1, supported_total), 6),
            },
            "live_llm_supported_only": {
                "count": len(live_sup),
                "right_section": sum(1 for r in live_sup if r["section_passed"]),
                "right_facts": sum(1 for r in live_sup if r["fact_passed"]),
                "both_section_and_facts": sum(1 for r in live_sup if r["section_passed"] and r["fact_passed"]),
            },
            "offline_fallback_supported_only": {
                "count": len(fb_sup),
                "right_section": sum(1 for r in fb_sup if r["section_passed"]),
                "right_facts": sum(1 for r in fb_sup if r["fact_passed"]),
                "mistaken_abstentions": sum(1 for r in fb_sup if r["mistaken_abstention"]),
            },
        },
        "breakdowns": {
            "wrong_section_count": len(wrong_section_cases),
            "missing_fact_count": len(missing_fact_cases),
            "mistaken_abstention_count": len(mistaken_abstention_cases),
            "false_answer_on_unsupported_count": len(false_answer_on_unsupported_cases),
            "appendix_a_violation_count": len(appendix_a_violations),
            "contract_violation_count": len(contract_violations),
            "wrong_section_cases": wrong_section_cases,
            "missing_fact_cases": missing_fact_cases,
            "mistaken_abstention_cases": mistaken_abstention_cases,
            "false_answer_on_unsupported_cases": false_answer_on_unsupported_cases,
            "appendix_a_violations": appendix_a_violations,
            "contract_violations": contract_violations,
        },
        "by_style": dict(sorted(by_style.items())),
        "per_question_results": records,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return results


def _print_summary(results: dict[str, Any]) -> None:
    """Print clear evaluation metrics and all error cases."""
    m = results["metrics"]
    b = results["breakdowns"]
    d = results["dataset"]
    llm_d = results["llm_runtime_details"]

    print("=" * 76)
    print(f"Execution mode: {results['execution_mode']}")
    print(
        f"LLM stats: calls={llm_d['calls']}, live_successes={llm_d['live_successes']}, "
        f"fallback_calls={llm_d.get('fallback_calls', 0)}, "
        f"validation_rejections={llm_d.get('validation_rejections', 0)}, "
        f"runtime_errors={llm_d['runtime_errors']}, other_errors={llm_d['other_errors']}"
    )
    print(f"Total evaluated: {d['total_questions']} ({d['supported_questions']} supported, {d['unsupported_questions']} unsupported)")
    print("-" * 76)
    print(f"Supported right section:             {m['supported_right_section']['correct']}/{m['supported_right_section']['total']} ({m['supported_right_section']['rate']:.1%})")
    print(f"Supported right facts:               {m['supported_right_facts']['correct']}/{m['supported_right_facts']['total']} ({m['supported_right_facts']['rate']:.1%})")
    print(f"Supported both section & facts:      {m['supported_both_section_and_facts']['correct']}/{m['supported_both_section_and_facts']['total']} ({m['supported_both_section_and_facts']['rate']:.1%})")
    print(f"Unsupported 'Please ask HR':         {m['unsupported_please_ask_hr']['correct']}/{m['unsupported_please_ask_hr']['total']} ({m['unsupported_please_ask_hr']['rate']:.1%})")
    print(f"Mistaken abstentions (supported):    {m['mistaken_abstentions_on_supported']['count']}/{m['mistaken_abstentions_on_supported']['total']} ({m['mistaken_abstentions_on_supported']['rate']:.1%})")
    live_m = m.get("live_llm_supported_only", {})
    fb_m = m.get("offline_fallback_supported_only", {})
    if live_m:
        print(
            f"Live-LLM supported subset only:      "
            f"n={live_m['count']}, section={live_m['right_section']}/{live_m['count']}, "
            f"facts={live_m['right_facts']}/{live_m['count']}"
        )
    if fb_m and fb_m.get("count", 0) > 0:
        print(
            f"Offline-fallback subset only:        "
            f"n={fb_m['count']}, section={fb_m['right_section']}/{fb_m['count']}, "
            f"facts={fb_m['right_facts']}/{fb_m['count']}, abstentions={fb_m['mistaken_abstentions']}"
        )
    if llm_d.get("runtime_error_details"):
        print("\nSanitized runtime error details:")
        for err in llm_d["runtime_error_details"]:
            print(f"  - {err['query_id']} ({err['elapsed_seconds']}s) [{err['error_type']}]: {err['message']}")
    print("-" * 76)
    print(
        f"Counts -> wrong_section={b['wrong_section_count']}, "
        f"missing_facts={b['missing_fact_count']}, "
        f"mistaken_abstentions={b['mistaken_abstention_count']}, "
        f"unsupported_false_answers={b['false_answer_on_unsupported_count']}, "
        f"appendix_a_violations={b['appendix_a_violation_count']}"
    )

    if b["wrong_section_cases"]:
        print("\nWrong sections:")
        for c in b["wrong_section_cases"]:
            print(f"  - {c['query_id']}: exp={c['expected_section']} got={c['actual_section']!r} | {c['question']}")

    if b["mistaken_abstention_cases"]:
        print("\nMistaken abstentions:")
        for c in b["mistaken_abstention_cases"]:
            print(f"  - {c['query_id']} (exp={c['expected_section']}): {c['question']}")

    if b["missing_fact_cases"]:
        print("\nMissing facts (non-abstained):")
        for c in b["missing_fact_cases"]:
            if not c["mistaken_abstention"]:
                print(f"  - {c['query_id']} (sec={c['actual_section']}): issues={c['issues']} | ans={c['answer']!r}")

    if b["false_answer_on_unsupported_cases"]:
        print("\nFalse answers on unsupported questions:")
        for c in b["false_answer_on_unsupported_cases"]:
            print(f"  - {c['query_id']}: got={c['actual_section']!r} | ans={c['answer']!r} | issues={c['issues']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run fresh hidden-style HR assistant evaluation.")
    parser.add_argument("--interval", type=float, default=None, help="Optional delay in seconds between live queries.")
    args = parser.parse_args()
    summary = run_evaluation(interval_seconds=args.interval)
    _print_summary(summary)
