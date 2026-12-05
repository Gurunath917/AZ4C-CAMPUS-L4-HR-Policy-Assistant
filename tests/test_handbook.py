"""Unit tests for the dynamic Markdown handbook parser in assistant/handbook.py."""
from __future__ import annotations

from assistant.handbook import MarkdownTable, parse_handbook
from assistant.qa import load_handbook

SYNTHETIC_HANDBOOK = """# Acme Corp: Employee Handbook

Version 3.1, applies from 1 May 2027. Owner: People Ops.

## Contents

- 1. Overview
- 2. Travel and Benefits
- 11. Insurance Overview
- Appendix A: Superseded policies (for reference only)
- Appendix B: Abbreviations

## 1. Overview

This chapter introduces the rules for all staff.

### 1.1 About this guide

It is version 3.1 and replaces older memos. Accrual is 1.25 units per month.
Unknown ref 99.9 should be ignored, while see 2.1 and Appendix A.1.

### 1.2 Leave rules

Employees receive annual days as stated in 2.1.

Example: Priya starts mid-year and uses 9 days as an example.

How to apply:

1. Open the portal.
2. Submit your dates.

## 2. Travel and Benefits

This chapter explains travel limits.

### 2.1 Travel table

Travel limits depend on band:

| Band | Allowance | Hotel cap |
|---|---|---|
| B1 | ₹850 | ₹3,200 |
| B2 | ₹1,150 | ₹4,500 |

How to claim: upload PDF receipts within 14 days.

## 11. Insurance Overview

Summary of coverage below:

| Cover | Who | Limit |
|---|---|---|
| Health | Family | ₹6,00,000 |
| Life | Employee | 3x salary |

### 11.1 Health cover

Family coverage is ₹6,00,000 per year.

## Appendix A: Superseded policies (for reference only)

Old policies must never be used.

### A.1 Old travel policy 2022 (superseded by 2.1)

Previously B1 hotel cap was ₹2,000.

### A.2 Legacy guide (no tag)

Old rule without explicit replacement tag.

## Appendix B: Abbreviations

Short forms used in this guide.

### B.1 Abbreviations

- PTO: paid time off (1.2).
- TVL: travel allowance (2.1).
- COMP: total compensation package.
"""


def test_chapters_subsections_and_skip_toc() -> None:
    """Extracts chapters and subsections dynamically while skipping ## Contents."""
    parsed = parse_handbook(SYNTHETIC_HANDBOOK)

    assert parsed.title == "Acme Corp: Employee Handbook"
    assert "Version 3.1" in parsed.version_info
    assert "Contents" not in parsed.chapters_by_id
    assert [ch.chapter_id for ch in parsed.chapters] == ["1", "2", "11", "A", "B"]

    assert [sec.section_id for sec in parsed.sections] == ["1.1", "1.2", "2.1", "11.1"]
    assert parsed.by_id["1.2"].title == "Leave rules"
    assert parsed.by_id["1.2"].citation == "1.2 Leave rules"
    assert parsed.by_id["1.2"].chapter_id == "1"
    assert parsed.by_id["1.2"].chapter_title == "Overview"


def test_chapter_intro_and_crlf_handling() -> None:
    """Preserves chapter introductory text and handles Windows CRLF line endings."""
    crlf_text = SYNTHETIC_HANDBOOK.replace("\n", "\r\n")
    parsed = parse_handbook(crlf_text)

    ch1 = parsed.chapters_by_id["1"]
    assert ch1.intro_text == "This chapter introduces the rules for all staff."
    assert ch1.intro_paragraphs == ("This chapter introduces the rules for all staff.",)
    assert ch1.intro_tables == ()


def test_markdown_table_extraction() -> None:
    """Preserves Markdown table headers, rows, row strings, and Markdown rendering."""
    parsed = parse_handbook(SYNTHETIC_HANDBOOK)
    sec = parsed.by_id["2.1"]

    assert len(sec.tables) == 1
    table = sec.tables[0]
    assert isinstance(table, MarkdownTable)
    assert table.headers == ("Band", "Allowance", "Hotel cap")
    assert table.rows == (
        ("B1", "₹850", "₹3,200"),
        ("B2", "₹1,150", "₹4,500"),
    )
    assert table.to_row_strings() == (
        "Band: B1 | Allowance: ₹850 | Hotel cap: ₹3,200",
        "Band: B2 | Allowance: ₹1,150 | Hotel cap: ₹4,500",
    )
    assert "| B1 | ₹850 | ₹3,200 |" in table.to_markdown()


def test_chapter_11_intro_table_preserved_without_fake_section() -> None:
    """Preserves Chapter 11 intro table at chapter level with no artificial section ID."""
    parsed = parse_handbook(SYNTHETIC_HANDBOOK)

    ch11 = parsed.chapters_by_id["11"]
    assert ch11.intro_paragraphs == ("Summary of coverage below:",)
    assert len(ch11.intro_tables) == 1
    assert ch11.intro_tables[0].headers == ("Cover", "Who", "Limit")
    assert ch11.intro_tables[0].rows[0] == ("Health", "Family", "₹6,00,000")

    assert "11" not in parsed.by_id
    assert "11.0" not in parsed.by_id
    assert "11.1" in parsed.by_id


def test_appendix_a_excluded_and_superseded_mapped() -> None:
    """Separates Appendix A from active sections and extracts superseded_by links."""
    parsed = parse_handbook(SYNTHETIC_HANDBOOK)

    assert all(not sec.section_id.startswith("A.") for sec in parsed.sections)
    assert "A.1" not in parsed.by_id
    assert "A.2" not in parsed.by_id

    assert [sec.section_id for sec in parsed.superseded] == ["A.1", "A.2"]
    a1 = parsed.superseded_by_id["A.1"]
    a2 = parsed.superseded_by_id["A.2"]
    assert a1.is_superseded is True
    assert a1.superseded_by == "2.1"
    assert a2.is_superseded is True
    assert a2.superseded_by is None


def test_appendix_b_abbreviation_extraction() -> None:
    """Dynamically parses abbreviations and optional section links from Appendix B."""
    parsed = parse_handbook(SYNTHETIC_HANDBOOK)

    assert "B.1" not in parsed.by_id
    assert len(parsed.reference_sections) == 1
    assert parsed.abbreviations == {
        "PTO": "paid time off",
        "TVL": "travel allowance",
        "COMP": "total compensation package",
    }
    assert parsed.abbreviation_sections == {
        "PTO": "1.2",
        "TVL": "2.1",
    }


def test_examples_how_to_and_raw_text_preserved() -> None:
    """Separates rules, examples, and how-to steps while keeping raw text and illustrative labels."""
    parsed = parse_handbook(SYNTHETIC_HANDBOOK)

    sec12 = parsed.by_id["1.2"]
    assert sec12.policy_paragraphs == ("Employees receive annual days as stated in 2.1.",)
    assert sec12.examples == ("Example: Priya starts mid-year and uses 9 days as an example.",)
    assert sec12.how_to == ("How to apply:\n\n1. Open the portal.\n2. Submit your dates.",)
    assert "Example: Priya" in sec12.raw_text
    assert "How to apply:" in sec12.raw_text

    retrieval = sec12.retrieval_text(include_examples=True)
    assert "[Illustrative example - not a policy limit]" in retrieval
    assert "Priya starts mid-year" in retrieval

    retrieval_no_ex = sec12.retrieval_text(include_examples=False)
    assert "Priya starts mid-year" not in retrieval_no_ex

    sec21 = parsed.by_id["2.1"]
    assert sec21.how_to == ("How to claim: upload PDF receipts within 14 days.",)


def test_cross_references_only_known_ids() -> None:
    """Extracts cross-references only for known section IDs and skips version/unknown numbers."""
    parsed = parse_handbook(SYNTHETIC_HANDBOOK)

    sec11 = parsed.by_id["1.1"]
    # '3.1' is a version number, '1.25' and '99.9' are not known section IDs.
    assert sec11.cross_refs == ("2.1", "A.1")
    assert parsed.by_id["1.2"].cross_refs == ("2.1",)


def test_empty_and_malformed_inputs() -> None:
    """Handles empty text, missing headings, and malformed tables gracefully."""
    empty = parse_handbook("")
    assert empty.sections == ()
    assert empty.chapters == ()
    assert empty.abbreviations == {}

    whitespace = parse_handbook("   \n\t  ")
    assert whitespace.sections == ()

    malformed = """
Plain intro without headings.

### 3.1 Orphan section

| Broken | Table without separator |
| A | B |

| Valid | Row |
|---|---|
| OnlyOneCell |
| One | Two | Three |
"""
    parsed = parse_handbook(malformed)
    assert len(parsed.sections) == 1
    sec = parsed.by_id["3.1"]
    assert sec.chapter_id == "3"
    # Pipe lines without a separator stay prose; valid table normalizes odd row widths safely.
    assert any("Broken" in p for p in sec.policy_paragraphs)
    assert len(sec.tables) == 1
    assert sec.tables[0].rows == (
        ("OnlyOneCell", ""),
        ("One", "Two | Three"),
    )


def test_real_generated_handbook_structural_invariants() -> None:
    """Verifies dynamic parsing invariants on the generated handbook without hardcoding values."""
    parsed = parse_handbook(load_handbook())

    assert parsed.title != ""
    assert parsed.version_info != ""
    assert "Contents" not in parsed.chapters_by_id
    assert len(parsed.sections) > 0
    assert all(not sec.section_id.startswith("A.") for sec in parsed.sections)
    assert len(parsed.superseded) > 0
    assert all(sec.is_superseded for sec in parsed.superseded)
    assert "11" in parsed.chapters_by_id
    assert len(parsed.chapters_by_id["11"].intro_tables) == 1
    assert "11" not in parsed.by_id
    assert len(parsed.abbreviations) > 0
    assert all(sec.raw_text != "" for sec in parsed.sections)
    known = set(parsed.by_id) | set(parsed.superseded_by_id) | {s.section_id for s in parsed.reference_sections}
    assert all(ref in known for sec in parsed.sections for ref in sec.cross_refs)
