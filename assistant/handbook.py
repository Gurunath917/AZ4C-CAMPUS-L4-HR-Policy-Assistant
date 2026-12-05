"""Dynamic Markdown parser for the employee handbook.

Parses chapters, numbered policy sections, Markdown tables, worked examples,
procedural how-to blocks, cross-references, Appendix A (superseded policies),
and Appendix B (abbreviations) using only the Python standard library.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_H1_RE = re.compile(r"^#\s+(.+?)\s*$")
_CONTENTS_RE = re.compile(r"^##\s+Contents\s*$", re.IGNORECASE)
_NUMBERED_CHAPTER_RE = re.compile(r"^##\s+(\d+)\.\s+(.+?)\s*$")
_APPENDIX_CHAPTER_RE = re.compile(r"^##\s+Appendix\s+([A-Z])\s*:\s+(.+?)\s*$", re.IGNORECASE)
_GENERIC_H2_RE = re.compile(r"^##\s+(.+?)\s*$")
_SECTION_RE = re.compile(r"^###\s+((?:\d+|[A-Z])\.\d+)\s+(.+?)\s*$")
_TABLE_SEP_RE = re.compile(r"^\|(?:\s*:?-+:?\s*\|)+\s*$")
_EXAMPLE_RE = re.compile(r"^Example\s*:", re.IGNORECASE)
_HOW_TO_RE = re.compile(r"^How\s+to\b", re.IGNORECASE)
_STEP_LIST_RE = re.compile(r"^(?:\d+\.|[-*])\s+")
_SUPERSEDED_BY_RE = re.compile(
    r"\(\s*superseded\s+by\s+((?:\d+|[A-Z])\.\d+)\s*\)",
    re.IGNORECASE,
)
_ABBR_BULLET_RE = re.compile(r"^[-*]\s+([A-Za-z0-9&/+-]+)\s*:\s*(.+?)\s*$")
_ABBR_SECTION_RE = re.compile(r"\s*\(((?:\d+|[A-Z])\.\d+)\)\s*$")
_SECTION_REF_RE = re.compile(r"(?<![.\w₹$€£])((?:\d+|[A-Z])\.\d+)(?!\.\d)(?!\d)")


@dataclass(frozen=True)
class MarkdownTable:
    """Structured representation of a Markdown pipe table."""

    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]

    def to_row_strings(self) -> tuple[str, ...]:
        """Format each table row as 'Header: Value | ...' for text retrieval."""
        formatted: list[str] = []
        for row in self.rows:
            pairs = [
                f"{header}: {value}"
                for header, value in zip(self.headers, row)
                if header or value
            ]
            if pairs:
                formatted.append(" | ".join(pairs))
        return tuple(formatted)

    def to_markdown(self) -> str:
        """Render the table back into Markdown pipe syntax."""
        if not self.headers:
            return ""
        header_line = "| " + " | ".join(self.headers) + " |"
        sep_line = "|" + "---|" * len(self.headers)
        row_lines = ["| " + " | ".join(row) + " |" for row in self.rows]
        return "\n".join([header_line, sep_line, *row_lines])


@dataclass(frozen=True)
class HandbookChapter:
    """Top-level handbook chapter and any introductory content before subsections."""

    chapter_id: str
    title: str
    intro_text: str
    intro_paragraphs: tuple[str, ...]
    intro_tables: tuple[MarkdownTable, ...]


@dataclass(frozen=True)
class HandbookSection:
    """Single parsed handbook subsection with separated rules, tables, and examples."""

    section_id: str
    title: str
    chapter_id: str
    chapter_title: str
    raw_text: str
    policy_paragraphs: tuple[str, ...]
    tables: tuple[MarkdownTable, ...]
    examples: tuple[str, ...]
    how_to: tuple[str, ...]
    cross_refs: tuple[str, ...] = ()
    is_superseded: bool = False
    superseded_by: str | None = None

    @property
    def citation(self) -> str:
        """Return the full section citation, e.g. '4.2 Earned leave'."""
        return f"{self.section_id} {self.title}"

    def retrieval_text(self, include_examples: bool = True) -> str:
        """Build clean text for retrieval and prompting with labelled examples."""
        parts: list[str] = [self.citation, *self.policy_paragraphs]
        for table in self.tables:
            parts.extend(table.to_row_strings())
        parts.extend(self.how_to)
        if include_examples:
            for example in self.examples:
                parts.append(f"[Illustrative example - not a policy limit] {example}")
        return "\n\n".join(part for part in parts if part)


@dataclass(frozen=True)
class ParsedHandbook:
    """Complete structured handbook with active policies separated from appendices."""

    title: str
    version_info: str
    chapters: tuple[HandbookChapter, ...]
    chapters_by_id: dict[str, HandbookChapter] = field(repr=False)
    sections: tuple[HandbookSection, ...]
    by_id: dict[str, HandbookSection] = field(repr=False)
    superseded: tuple[HandbookSection, ...]
    superseded_by_id: dict[str, HandbookSection] = field(repr=False)
    reference_sections: tuple[HandbookSection, ...]
    abbreviations: dict[str, str]
    abbreviation_sections: dict[str, str]


@dataclass
class _RawSection:
    section_id: str
    title: str
    chapter_id: str
    chapter_title: str
    lines: list[str]


@dataclass
class _RawChapter:
    chapter_id: str
    title: str
    intro_lines: list[str]


def _split_pipe_row(line: str) -> list[str]:
    """Split a Markdown pipe-table row into stripped cell values."""
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _normalize_row(cells: list[str], width: int) -> tuple[str, ...]:
    """Pad or merge cells to match the header column count safely."""
    if len(cells) == width:
        return tuple(cells)
    if len(cells) < width:
        return tuple(cells + [""] * (width - len(cells)))
    return tuple(cells[: width - 1] + [" | ".join(cells[width - 1 :])])


def _classify_prose_blocks(
    prose_text: str,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Split prose text into policy paragraphs, worked examples, and how-to blocks."""
    raw_blocks = [block.strip() for block in re.split(r"\n\s*\n", prose_text) if block.strip()]
    policy_paragraphs: list[str] = []
    examples: list[str] = []
    how_to: list[str] = []

    idx = 0
    while idx < len(raw_blocks):
        block = raw_blocks[idx]
        if _EXAMPLE_RE.match(block):
            examples.append(block)
            idx += 1
            continue

        if _HOW_TO_RE.match(block):
            if (
                block.rstrip().endswith(":")
                and idx + 1 < len(raw_blocks)
                and _STEP_LIST_RE.match(raw_blocks[idx + 1])
            ):
                how_to.append(f"{block}\n\n{raw_blocks[idx + 1]}")
                idx += 2
                continue
            how_to.append(block)
            idx += 1
            continue

        policy_paragraphs.append(block)
        idx += 1

    return tuple(policy_paragraphs), tuple(examples), tuple(how_to)


def _parse_body_blocks(
    body: str,
) -> tuple[tuple[str, ...], tuple[MarkdownTable, ...], tuple[str, ...], tuple[str, ...]]:
    """Extract tables, policy paragraphs, worked examples, and how-to steps from a body."""
    cleaned = body.strip()
    if not cleaned:
        return (), (), (), ()

    lines = cleaned.split("\n")
    prose_lines: list[str] = []
    tables: list[MarkdownTable] = []

    idx = 0
    while idx < len(lines):
        line = lines[idx]
        if (
            line.strip().startswith("|")
            and idx + 1 < len(lines)
            and _TABLE_SEP_RE.match(lines[idx + 1].strip())
        ):
            headers = tuple(_split_pipe_row(line))
            width = len(headers)
            idx += 2  # Skip header and separator lines.
            rows: list[tuple[str, ...]] = []
            while idx < len(lines) and lines[idx].strip().startswith("|"):
                row_cells = _split_pipe_row(lines[idx])
                rows.append(_normalize_row(row_cells, width))
                idx += 1
            if width > 0:
                tables.append(MarkdownTable(headers=headers, rows=tuple(rows)))
            # Preserve block boundary around removed tables so adjacent paragraphs stay separate.
            prose_lines.append("")
            continue

        prose_lines.append(line)
        idx += 1

    policy_paragraphs, examples, how_to = _classify_prose_blocks("\n".join(prose_lines))
    return policy_paragraphs, tuple(tables), examples, how_to


def _parse_abbreviations(body: str) -> tuple[dict[str, str], dict[str, str]]:
    """Extract abbreviations and optional section references from Appendix B bullets."""
    abbreviations: dict[str, str] = {}
    abbreviation_sections: dict[str, str] = {}

    for raw_line in body.splitlines():
        match = _ABBR_BULLET_RE.match(raw_line.strip())
        if not match:
            continue
        abbr = match.group(1).strip()
        desc = match.group(2).strip().rstrip(".")
        sec_match = _ABBR_SECTION_RE.search(desc)
        if sec_match:
            abbreviation_sections[abbr] = sec_match.group(1)
            desc = desc[: sec_match.start()].strip()
        abbreviations[abbr] = desc

    return abbreviations, abbreviation_sections


def _extract_cross_refs(
    section_id: str,
    text: str,
    known_ids: set[str],
) -> tuple[str, ...]:
    """Find referenced section IDs that exist in the parsed handbook."""
    found: list[str] = []
    seen: set[str] = set()

    for match in _SECTION_REF_RE.finditer(text):
        candidate = match.group(1)
        if candidate == section_id or candidate not in known_ids:
            continue
        prefix = text[max(0, match.start() - 14) : match.start()].lower()
        if re.search(r"(?:\bversion|\bv)\s*$", prefix):
            continue
        if candidate not in seen:
            seen.add(candidate)
            found.append(candidate)

    return tuple(found)


def _split_document(
    text: str,
) -> tuple[str, str, list[_RawChapter], list[_RawSection]]:
    """Split normalized Markdown text into document metadata, chapters, and sections."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")

    doc_title = ""
    version_lines: list[str] = []
    chapters: list[_RawChapter] = []
    sections: list[_RawSection] = []

    current_chapter: _RawChapter | None = None
    current_section: _RawSection | None = None
    in_contents = False
    seen_first_h2 = False

    for line in lines:
        if not seen_first_h2:
            h1_match = _H1_RE.match(line)
            if h1_match and not doc_title:
                doc_title = h1_match.group(1).strip()
                continue

        if _CONTENTS_RE.match(line):
            seen_first_h2 = True
            in_contents = True
            current_section = None
            continue

        num_ch = _NUMBERED_CHAPTER_RE.match(line)
        app_ch = _APPENDIX_CHAPTER_RE.match(line) if not num_ch else None
        gen_ch = _GENERIC_H2_RE.match(line) if not (num_ch or app_ch) else None

        if num_ch or app_ch or gen_ch:
            seen_first_h2 = True
            in_contents = False
            current_section = None
            if num_ch:
                ch_id, ch_title = num_ch.group(1).strip(), num_ch.group(2).strip()
            elif app_ch:
                ch_id = app_ch.group(1).strip().upper()
                ch_title = f"Appendix {ch_id}: {app_ch.group(2).strip()}"
            else:
                assert gen_ch is not None
                ch_id, ch_title = "", gen_ch.group(1).strip()
            current_chapter = _RawChapter(chapter_id=ch_id, title=ch_title, intro_lines=[])
            chapters.append(current_chapter)
            continue

        if in_contents:
            continue

        sec_match = _SECTION_RE.match(line)
        if sec_match:
            sec_id = sec_match.group(1).strip()
            sec_title = sec_match.group(2).strip()
            if current_chapter is None:
                fallback_id = sec_id.split(".", 1)[0]
                current_chapter = _RawChapter(chapter_id=fallback_id, title="", intro_lines=[])
                chapters.append(current_chapter)
            current_section = _RawSection(
                section_id=sec_id,
                title=sec_title,
                chapter_id=current_chapter.chapter_id,
                chapter_title=current_chapter.title,
                lines=[],
            )
            sections.append(current_section)
            continue

        if current_section is not None:
            current_section.lines.append(line)
        elif current_chapter is not None:
            current_chapter.intro_lines.append(line)
        elif not seen_first_h2 and line.strip():
            version_lines.append(line.strip())

    return doc_title, " ".join(version_lines), chapters, sections


def parse_handbook(text: str) -> ParsedHandbook:
    """Parse handbook Markdown text into structured chapters, sections, and appendices."""
    if not text or not text.strip():
        return ParsedHandbook(
            title="",
            version_info="",
            chapters=(),
            chapters_by_id={},
            sections=(),
            by_id={},
            superseded=(),
            superseded_by_id={},
            reference_sections=(),
            abbreviations={},
            abbreviation_sections={},
        )

    doc_title, version_info, raw_chapters, raw_sections = _split_document(text)

    parsed_chapters: list[HandbookChapter] = []
    chapters_by_id: dict[str, HandbookChapter] = {}
    for raw_ch in raw_chapters:
        intro_text = "\n".join(raw_ch.intro_lines).strip()
        intro_paragraphs, intro_tables, _, _ = _parse_body_blocks(intro_text)
        chapter = HandbookChapter(
            chapter_id=raw_ch.chapter_id,
            title=raw_ch.title,
            intro_text=intro_text,
            intro_paragraphs=intro_paragraphs,
            intro_tables=intro_tables,
        )
        parsed_chapters.append(chapter)
        if raw_ch.chapter_id:
            chapters_by_id[raw_ch.chapter_id] = chapter

    known_ids = {raw_sec.section_id for raw_sec in raw_sections}

    active_sections: list[HandbookSection] = []
    by_id: dict[str, HandbookSection] = {}
    superseded_sections: list[HandbookSection] = []
    superseded_by_id: dict[str, HandbookSection] = {}
    reference_sections: list[HandbookSection] = []
    abbreviations: dict[str, str] = {}
    abbreviation_sections: dict[str, str] = {}

    for raw_sec in raw_sections:
        raw_text = "\n".join(raw_sec.lines).strip()
        policy_paragraphs, tables, examples, how_to = _parse_body_blocks(raw_text)
        cross_refs = _extract_cross_refs(raw_sec.section_id, raw_text, known_ids)

        is_appendix_a = raw_sec.chapter_id == "A" or raw_sec.section_id.startswith("A.")
        is_appendix_b = raw_sec.chapter_id == "B" or raw_sec.section_id.startswith("B.")

        superseded_by: str | None = None
        if is_appendix_a:
            sup_match = _SUPERSEDED_BY_RE.search(raw_sec.title)
            if sup_match and sup_match.group(1) in known_ids:
                superseded_by = sup_match.group(1)

        section = HandbookSection(
            section_id=raw_sec.section_id,
            title=raw_sec.title,
            chapter_id=raw_sec.chapter_id,
            chapter_title=raw_sec.chapter_title,
            raw_text=raw_text,
            policy_paragraphs=policy_paragraphs,
            tables=tables,
            examples=examples,
            how_to=how_to,
            cross_refs=cross_refs,
            is_superseded=is_appendix_a,
            superseded_by=superseded_by,
        )

        if is_appendix_a:
            superseded_sections.append(section)
            superseded_by_id[section.section_id] = section
        elif is_appendix_b:
            reference_sections.append(section)
            abbrs, abbr_secs = _parse_abbreviations(raw_text)
            abbreviations.update(abbrs)
            abbreviation_sections.update(abbr_secs)
        else:
            active_sections.append(section)
            by_id[section.section_id] = section

    return ParsedHandbook(
        title=doc_title,
        version_info=version_info,
        chapters=tuple(parsed_chapters),
        chapters_by_id=chapters_by_id,
        sections=tuple(active_sections),
        by_id=by_id,
        superseded=tuple(superseded_sections),
        superseded_by_id=superseded_by_id,
        reference_sections=tuple(reference_sections),
        abbreviations=abbreviations,
        abbreviation_sections=abbreviation_sections,
    )
