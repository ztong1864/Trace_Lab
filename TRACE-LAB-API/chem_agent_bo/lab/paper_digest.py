"""Compact paper digests for drafting evidence cards, built from TRACE's own pdftotext text.

A model cannot read twenty whole papers in one chat message, so each paper gets a digest of at most
PAPER_DIGEST_CHARS: the abstract, the rows of its tables, the table notes (reaction conditions are usually there)
and the sentences that carry conditions and results, best first. `page_view` shows one whole page when the digest
is not enough.

Three text variants per page, all from pdftotext:
  reading  the default mode, prose in reading order (a paragraph per line with the xpdf build Git ships)
  layout   -layout: table columns kept, the two columns of a page side by side
  rows     built here from `layout`: each table under a "Table N" caption, one row per line with its cells joined
           by " | ", then the table's note
Everything a digest or a page view shows is cut from these texts and kept only when it is found again in them
(normalize_text), so a line quoted exactly as shown always passes the quote check, which looks in every variant.
A quote must still find all its pieces in one variant of one page: a table row and a body sentence cannot be joined.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Any

PAPER_DIGEST_CHARS = 9_000
ABSTRACT_CHARS = 900
TABLE_CHARS = 3_500
SENTENCE_CHARS = 4_000
MAX_TABLE_POINTERS = 5  # `see` lines for tables not shown; the rest share one line (a review has dozens)
PAGE_VIEW_CHARS = 12_000
MIN_QUOTE_PIECE = 8  # locate_quote ignores quote pieces shorter than this, so such rows are not shown
MIN_PARAGRAPH_CHARS = 20  # shorter reading-order lines are headings, labels or single table cells
MAX_TABLE_ROWS = 80

_REFERENCES_HEADING = re.compile(
    r"^\s*(?:■\s*)?(?:\d{1,2}(?:\.\d{1,2})*\.?\s+)?"  # also a review's numbered heading: `10. References`
    r"(references?|references and notes|notes and references|literature cited|bibliography)\s*:?\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_CAPTION_AT = re.compile(r"\b(?:Table|TABLE)\s+(?:\d{1,2}|[IVX]{1,4})\b")
_CAPTION = re.compile(r"^\s*(?:Table|TABLE)\s+(\d{1,2}|[IVX]{1,4})\b\s*(.*)$")
_OTHER_CAPTION = re.compile(r"^\s*(Table|Scheme|Figure|Fig\.|Chart)\s*\d", re.IGNORECASE)
_FOOTNOTE = re.compile(r"^\s*(\[[a-z](?:\s*,\s*[a-z])*\]|[a-z](?:,[a-z])*\s|[a-z](?=[A-Z]))")
_FOOTNOTE_START = re.compile(r"^\s*(?:\[?[a-z]\]?\s*)?(?:reaction |general |standard )?conditions?\s*:", re.IGNORECASE)
_ENTRY = re.compile(r"^\d{1,3}[a-z]?(?:\s*,?\s*[a-z])*\.?$")  # entry numbers: 1, 8c, 15h,i
_CELL_GAP = re.compile(r"\s{2,}")
_ABSTRACT = re.compile(r"\bA\s?BSTRACT\b\s*[:.]?|\bAbstract\b\s*[:.]?")
# A sentence ends at . ! ? (after an optional citation such as [7,8b]) before a capital, a bracket or a compound
# label / name that starts with a digit (2a, 1H NMR, 4-OH-TEMPO) -- not before a bare number (ca. 3 h).
_SENTENCE_END = re.compile(r"(?<=[.!?])(?:\[[\dA-Za-z,\s\-–]{1,15}\])?[\])]?\s+(?=[A-Z(\[\"']|\d+-?[A-Za-z])")
_ABBREVIATIONS = re.compile(
    r"(?:\bet al|\bFigs?|\bRefs?|\be\.g|\bi\.e|\bvs|\bca|\bequiv|\bapprox|\bEqs?|\bNo|\bTab|\bcf|\bSect|\bvol|\bp|\bpp"
    r"|\bDr|\bProf|\bSi|(?<!°)(?<![\d°]\s)\b[A-Z])\.$"  # an initial (A. Author), not a unit (25 °C., 0.5 M.)
)
_STAR = re.compile(r"optimi[sz]ed|\boptimal\b|standard (?:reaction )?conditions?|best (?:result|conditions?)"
                   r"|highest (?:yield|selectivity|conversion)", re.IGNORECASE)
_RESULT = re.compile(r"\d+(?:\.\d+)?\s*%|\byields?\b|\bconversion\b|\bselectivity\b|\bee\b|\bd\.?r\.?\b", re.IGNORECASE)
_CONDITION = re.compile(
    r"mol\s*%|°\s*C|℃|\brt\b|room temperature|\bO2\b|\bair\b|\bargon\b|\bN2\b|solvent|catalyst|loading"
    r"|temperature|additive|ligand|\bbase\b|oxidant",
    re.IGNORECASE,
)
_QUANTITY = re.compile(r"\b\d+(?:\.\d+)?\s*(?:mol\s*%|°\s*C|℃|h|min|equiv|atm|bar|mmol|mL|M|K|%)(?![A-Za-z])")
# Download stamps, licence lines and running heads that the repeated-line test misses on short papers.
_STAMP = re.compile(r"downloaded (?:from|via)|terms and conditions|creative commons|all rights reserved|"
                    r"©|\bcopyright\b|see https?://|for personal use only", re.IGNORECASE)
# Article front matter: printed beside the title and abstract, never part of a sentence to quote.
_FRONT_MATTER = re.compile(r"^(?:received|accepted|revised|published|first published|doi\b|cite this|e-?mail|"
                           r"keywords?\b|abbreviations\b|rsc\.li/|https?://|www\.)", re.IGNORECASE)
_TITLE_NOISE = re.compile(r"doi|https?:|www\.|@|©|received|accepted|published|cite this|journal|volume|"
                          r"article|letters?\b|communication|review\b|supporting information|open access|"
                          r"\bedition\b|angewandte",
                          re.IGNORECASE)


def display_text(text: str) -> str:
    """TRACE's normalize_text without the lower-casing: what digests show. display_text(x).lower() == normalize_text(x)."""
    text = unicodedata.normalize("NFKC", str(text))
    text = text.replace("­", "")
    text = re.sub(r"[‐‑‒–—−]", "-", text)
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"(?<=[A-Za-z])-\s*\n\s*(?=[a-z])", "", text)
    return re.sub(r"\s+", " ", text).strip()


def _normalize(text: str) -> str:
    return display_text(text).lower()


# ---------------------------------------------------------------------------
# Tables: rows under a "Table N" caption, rebuilt from the -layout text's character columns
# ---------------------------------------------------------------------------

def _caption_match(text: str) -> bool:
    """`Table 1`, `Table 1.`, `Table 1 | ...`, `Table 1  The effects ...` -- not prose such as `Table 1, entry 3`."""
    match = _CAPTION.match(text)
    if not match:
        return False
    rest = match.group(2).strip()
    return not rest or bool(re.match(r"[.:|]|[A-Z(\[]", rest))


def _text_left(lines: list[str]) -> int:
    """Where the page's text starts (most lines), not a stamp printed along the left margin at column 0."""
    starts = sorted(len(line) - len(line.lstrip()) for line in lines if line.strip())
    return starts[int(len(starts) * 0.1)] if starts else 0


def _gutter(lines: list[str]) -> int | None:
    """The column of blanks between the two text columns of a two-column page, or None for one column.

    -layout prints the two columns side by side, so nearly every long line has a blank at the same position.
    Returns the right-most position of the widest such band (the right column starts just after it). The search
    is over the middle of the text, not of the line: a stamp printed along the left margin puts its text at
    column 0 and the columns far to the right of it."""
    width = _page_width(lines)
    left = _text_left(lines)
    span = width - left
    long_lines = [line for line in lines if line.strip() and len(line) > left + span * 0.6]
    if span < 60 or len(long_lines) < 10:
        return None
    blank = [
        sum(1 for line in long_lines if x >= len(line) or line[x] == " ") / len(long_lines)
        for x in range(width)
    ]
    best: tuple[int, int] | None = None  # (band width, right end)
    x = left + int(span * 0.3)
    while x < left + int(span * 0.7):
        if blank[x] >= 0.88:
            start = x
            while x + 1 < width and blank[x + 1] >= 0.88:
                x += 1
            if best is None or x - start + 1 > best[0]:
                best = (x - start + 1, x)
        x += 1
    return best[1] if best else None


def _page_width(lines: list[str]) -> int:
    """The width of the page's text in characters: a high percentile of the line lengths, not the longest line
    (a download stamp printed along the margin can add hundreds of characters to one line)."""
    lengths = sorted(len(line) for line in lines if line.strip())
    return lengths[int(len(lengths) * 0.9)] if lengths else 0


def _column(lines: list[str], index: int, start: int, gutter: int | None) -> tuple[int, int | None]:
    """(first, end) character positions of the table under a caption at lines[index][start:]. The left edge is
    where the page's text starts, so the letters of a margin stamp do not become a first cell."""
    edge = max(0, min(_text_left(lines), start) - 2)
    if gutter is None:
        return edge, None
    if start >= gutter - 1:
        return gutter, None
    below = [line for line in lines[index + 1 : index + 16] if line.strip()]
    crossing = sum(1 for line in below if len(line) > gutter and line[gutter] != " ")  # text in the gutter itself
    return (edge, None) if crossing >= 3 else (edge, gutter)


def _prose_cell(text: str) -> bool:
    return len(text) >= 45 and len(text.split()) >= 7


def find_tables(layout_page: str, page_number: int) -> list[dict[str, Any]]:
    """Every table under a `Table N` caption on one -layout page: caption, rows (cells joined by " | "), note."""
    lines = [line.rstrip("\r") for line in layout_page.split("\n")]
    gutter = _gutter(lines)
    tables = []
    for index, line in enumerate(lines):
        for match in _CAPTION_AT.finditer(line):
            before = line[: match.start()]
            if before.strip() and not before.endswith("  "):  # in a sentence: "... (Table 1, entry 7)"
                continue
            first, end = _column(lines, index, match.start(), gutter)
            raw = (line[match.start() : end] if end is not None else line[match.start() :]).strip()
            caption = " ".join(re.split(r"\s{4,}", raw)[0].split())  # not the other column's text beside it
            if not _caption_match(caption):
                continue
            table = _walk_rows(lines, index, first, end, caption)
            if table:
                tables.append({"page": page_number, **table})
    return tables


def _walk_rows(lines: list[str], index: int, first: int, end: int | None, caption: str) -> dict[str, Any] | None:
    """From the caption down: title lines, rows, then the note; stops at prose, another caption or a long gap."""

    def part(line: str) -> str:
        return (line[first:end] if end is not None else line[first:]).strip()

    caption_parts = [caption]
    kept: list[list[str]] = []
    footnote: list[str] = []
    seen_cells, prose_rows, blanks, right_after_caption = False, 0, 0, True
    for line in lines[index + 1 :]:
        text = part(line)
        if not text:
            blanks += 1
            right_after_caption = False
            if (footnote and blanks >= 2) or (seen_cells and blanks >= 4):
                break
            continue
        gap, blanks = blanks, 0
        single = " ".join(text.split())
        cells = [cell for cell in _CELL_GAP.split(text) if cell]
        if _OTHER_CAPTION.match(single):
            break
        if footnote:
            if len(cells) >= 3 and _ENTRY.match(cells[0]):
                break
            # Across a blank line (the other column's line between two of the note's) the note goes on while its
            # sentence does, or with the next footnote mark (`a Ligand ...`); a new sentence there is the text after.
            if gap and re.search(r"[.!?†‡)\]]$", footnote[-1]) and not _FOOTNOTE.match(single):
                break
            footnote.append(single)
            continue
        # The note: right after the rows, or right under the caption when the table itself is a picture (its
        # conditions are then the only text of it); before any row only with a clear start (`[a]`, `a Reaction
        # conditions:`), not every line that happens to begin with a single letter.
        clear_start = _FOOTNOTE_START.match(single) or single.startswith("[") and _FOOTNOTE.match(single)
        if clear_start or (seen_cells and len(cells) == 1 and _FOOTNOTE.match(single)
                           and (len(single) > 40 or "condition" in single.lower())):
            footnote.append(single)
            continue
        if right_after_caption and not kept and len(cells) == 1 and not _ENTRY.match(single):
            caption_parts.append(single)  # the caption's title runs on
            continue
        right_after_caption = False
        if any(_prose_cell(cell) for cell in cells):
            prose_rows += 1
            if seen_cells or prose_rows >= 2:
                break  # prose after the table, or prose under a table that is a picture
            continue
        if len(kept) >= MAX_TABLE_ROWS:
            break
        kept.append(cells)
        seen_cells = seen_cells or len(cells) >= 2
    while kept and len(kept[-1]) == 1:  # a lone label after the last row belongs to what follows
        kept.pop()
    entries = [position for position, cells in enumerate(kept) if len(cells) >= 3 and _ENTRY.match(cells[0])]
    if not kept and not footnote:
        return None
    return {
        "caption": " ".join(caption_parts),
        "rows": [" | ".join(cells) for cells in kept],
        "shown_from": max(0, entries[0] - 2) if entries else 0,  # up to two header rows before the first entry
        "footnote": display_text("\n".join(footnote)),  # `temp-` + `erature` joined as the reading text has it
        "reliable": len(entries) >= 3,
    }


def table_lines(table: dict[str, Any]) -> str:
    """The table as it goes into the page's `rows` text: caption, one row per line, then the note."""
    return "\n".join([table["caption"], *table["rows"], *([table["footnote"]] if table["footnote"] else [])])


# ---------------------------------------------------------------------------
# Prose: paragraphs and sentences from the reading-order text
# ---------------------------------------------------------------------------

def _line_key(line: str) -> str:
    return re.sub(r"\d+", "#", " ".join(line.split()).lower())


def repeated_lines(reading: list[str]) -> set[str]:
    """Running heads and feet, download stamps: lines (digits ignored) on a third or more of the pages, at least two."""
    if len(reading) < 2:
        return set()
    counts: Counter[str] = Counter()
    for page in reading:
        counts.update({_line_key(line) for line in page.splitlines() if len(line.strip()) >= MIN_PARAGRAPH_CHARS})
    threshold = max(2, -(-len(reading) // 3))
    return {key for key, count in counts.items() if count >= threshold}


def references_start_page(pages: list[str]) -> int | None:
    """1-based page of the last References heading after the first page (also `■REFERENCES`). The last one, not the
    first: a review's table of contents lists `References` on page 2, and cutting there would drop the whole review."""
    found = None
    for number, page in enumerate(pages, start=1):
        if number > 1 and _REFERENCES_HEADING.search(page):
            found = number
    return found


def paragraphs(text: dict[str, Any], page: int) -> list[str]:
    """The page's prose: runs of reading-order lines joined (a short line -- a heading, a label, a table cell --
    ends a run), without running heads and stamps, and on the References page only what comes before the heading."""
    raw = text["reading"][page - 1]
    if page == text.get("references_from_page"):
        match = _REFERENCES_HEADING.search(raw)
        if match:
            raw = raw[: match.start()]
    repeated = text.get("_repeated")
    if repeated is None:
        repeated = text["_repeated"] = repeated_lines(text["reading"])
    out: list[str] = []
    run: list[str] = []

    def close() -> None:
        if run:
            joined = display_text("\n".join(run))
            if len(joined) >= MIN_PARAGRAPH_CHARS:
                out.append(joined)
            run.clear()

    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    title = display_text(text.get("title") or "")
    for position, stripped in enumerate(lines):
        if (len(stripped) < MIN_PARAGRAPH_CHARS or _line_key(stripped) in repeated or _STAMP.search(stripped)
                or _FRONT_MATTER.match(stripped) or (page == 1 and title and display_text(stripped) == title)):
            close()
            continue
        following = lines[position + 1] if position + 1 < len(lines) else ""
        # On page 1 a longer line can stand alone too: the author line above the abstract has no sentence end.
        if _OTHER_CAPTION.match(stripped) or _heading_like(stripped, following, 200 if page == 1 else 40):
            close()  # a caption or a heading stands alone, not glued to the sentence after it
            run.append(stripped)
            close()
            continue
        run.append(stripped)
    close()
    return out


def _heading_like(line: str, following: str, limit: int = 40) -> bool:
    """A heading or a one-line label: short, no sentence end, and the next line starts a new sentence."""
    return len(line) < limit and not re.search(r"[.!?:;,\-]$", line) and bool(re.match(r"[A-Z0-9(\[]", following or "A"))


def split_sentences(text: str) -> list[str]:
    """Sentences of already display_text-ed text; abbreviations such as `et al.` or `Fig.` do not end one."""
    pieces, start = [], 0
    for match in _SENTENCE_END.finditer(text):
        if _ABBREVIATIONS.search(text[start : match.start()]):
            continue
        sentence = text[start : match.start() + len(match.group(0).strip())].strip()
        if sentence:
            pieces.append(sentence)
        start = match.end()
    tail = text[start:].strip()
    if tail:
        pieces.append(tail)
    return pieces


class _Checker:
    """The page variants, normalized once, for checking that what is shown can be quoted."""

    def __init__(self, text: dict[str, Any]) -> None:
        self.pages = [
            [_normalize(page) for page in text[variant]] for variant in ("reading", "layout", "rows") if text.get(variant)
        ]

    def verifies(self, shown: str, page: int) -> bool:
        wanted = _normalize(shown)
        return bool(wanted) and any(page <= len(items) and wanted in items[page - 1] for items in self.pages)


def _checker(text: dict[str, Any]) -> _Checker:
    if "_checker" not in text:
        text["_checker"] = _Checker(text)
    return text["_checker"]


def page_sentences(text: dict[str, Any], page: int) -> list[str]:
    checker = _checker(text)
    return [
        sentence
        for paragraph in paragraphs(text, page)
        for sentence in split_sentences(paragraph)
        if checker.verifies(sentence, page)
    ]


def _abstract(text: dict[str, Any]) -> str:
    """Page 1's abstract (after an `Abstract` label, else its first long paragraph), cut at a sentence end."""
    if not text["reading"]:
        return ""
    found = paragraphs(text, 1)
    joined = " ".join(found)
    match = _ABSTRACT.search(joined)
    if match:
        source = joined[match.end() :]
    else:
        source = next((paragraph for paragraph in found if len(paragraph) >= 350), "")
    shown = ""
    for sentence in split_sentences(source):
        if len(shown) + len(sentence) + 1 > ABSTRACT_CHARS or _OTHER_CAPTION.match(sentence):
            break
        candidate = f"{shown} {sentence}".strip()
        if not _checker(text).verifies(candidate, 1):
            break  # the label's paragraph ended: what follows is not contiguous on the page
        shown = candidate
    return shown


def guess_title(reading: list[str]) -> str:
    """Page 1's first line that reads like a title (best effort: pdftotext gives no font sizes)."""
    if not reading:
        return ""
    for line in reading[0].splitlines()[:25]:
        shown = display_text(line)
        words = shown.split()
        if not 25 <= len(shown) <= 250 or not 4 <= len(words) <= 35 or shown.isupper():
            continue
        if _TITLE_NOISE.search(shown) or _STAMP.search(shown) or shown.endswith((".", ",", ";")):
            continue
        if sum(char.isdigit() for char in shown) > len(shown) * 0.15:
            continue
        return shown
    return ""


# ---------------------------------------------------------------------------
# Digest and page view
# ---------------------------------------------------------------------------

def page_texts(layout: list[str], reading: list[str], *, references_from: int | None = None) -> dict[str, Any]:
    """What the digest is built from: the two pdftotext variants, the tables and the `rows` variant built from them."""
    tables: list[dict[str, Any]] = []
    rows: list[str] = []
    for number, page in enumerate(layout, start=1):
        found = find_tables(page, number)
        tables.extend(found)
        rows.append("\n".join(table_lines(table) for table in found))
    return {"reading": list(reading or layout), "layout": list(layout), "rows": rows, "tables": tables,
            "references_from_page": references_from, "title": guess_title(list(reading or layout))}


def _tier(sentence: str) -> int:
    """1 optimized/standard conditions, 2 a result with a condition, 3 a result or a quantity; 0 = not shown."""
    if len(sentence) < 40 or len(sentence) > 600 or not re.search(r"\d", sentence):
        return 0
    has_result, has_condition = bool(_RESULT.search(sentence)), bool(_CONDITION.search(sentence))
    has_quantity = bool(_QUANTITY.search(sentence))
    if _STAR.search(sentence) and (has_result or has_condition or has_quantity):
        return 1
    if has_result and (has_condition or has_quantity) and "%" in sentence:
        return 2
    if has_result or has_quantity:
        return 3
    return 0


def _page_ranges(pages: Any) -> str:
    """`2-9, 12, 15-40` for a set of page numbers."""
    numbers, parts = sorted(set(pages)), []
    for number in numbers:
        if parts and number == parts[-1][1] + 1:
            parts[-1][1] = number
        else:
            parts.append([number, number])
    return ", ".join(f"{low}-{high}" if high > low else str(low) for low, high in parts)


def paper_digest(record: dict[str, Any], text: dict[str, Any], *, page_hint: str) -> str:
    """One paper's digest, at most PAPER_DIGEST_CHARS. `page_hint` + a page number names the whole-page view."""
    label = record.get("label") or record["source_id"]
    last = int(record.get("references_from_page") or record.get("page_count") or len(text["reading"]))
    header = [
        f"=== PAPER {label} | source_id {record['source_id']} ===",
        f"file: {record.get('file', '')} | {record.get('page_count', len(text['reading']))} pages"
        + (f" (References from p{record['references_from_page']}; later pages left out)"
           if record.get("references_from_page") else "")
        + f" | DOI {record.get('doi') or 'not found'}",
    ]
    if record.get("title"):
        header.append(f"title (guessed from page 1): {record['title']}")
    out = header[:]
    abstract = _abstract(text)
    if abstract:
        out += ["-- abstract --", f"[p1] {abstract}"]
    table_budget, table_out, pointers, hidden_pages = TABLE_CHARS, [], [], []
    for table in text["tables"]:
        if table["page"] > last:
            continue
        name = table["caption"][:90]
        if not table["reliable"] and not table["rows"] and table["footnote"]:
            # The table itself is a picture: its note (the reaction conditions) is all there is to quote.
            lines = [f"[p{table['page']} table] {table['caption']} (the table itself is a picture)",
                     f"[p{table['page']} note] {table['footnote']}"]
            size = sum(len(line) + 1 for line in lines)
            if size <= table_budget:
                table_out += lines
                table_budget -= size
                continue
        if not table["reliable"]:
            if len(pointers) < MAX_TABLE_POINTERS:
                pointers.append(f"[p{table['page']} table] {name} -- rows not rebuilt reliably; see: {page_hint} {table['page']}")
            else:
                hidden_pages.append(table["page"])
            continue
        lines = [f"[p{table['page']} table] {table['caption']}",
                 *(f"[p{table['page']} row] {row}" for row in table["rows"][table.get("shown_from", 0) :]
                   if len(_normalize(row)) >= MIN_QUOTE_PIECE)]
        if table["footnote"]:
            lines.append(f"[p{table['page']} note] {table['footnote']}")
        size = sum(len(line) + 1 for line in lines)
        if size > table_budget:
            kept, used = [], 0
            for line in lines:
                if used + len(line) + 1 > table_budget - 120:
                    break
                kept.append(line)
                used += len(line) + 1
            if len(kept) > 3:
                kept.append(f"   ... {len(lines) - len(kept)} more lines of this table: {page_hint} {table['page']}")
                table_out += kept
            elif len(pointers) < MAX_TABLE_POINTERS:
                pointers.append(f"[p{table['page']} table] {name} -- too long for the digest; see: {page_hint} {table['page']}")
            else:
                hidden_pages.append(table["page"])
            table_budget = 0
            continue
        table_out += lines
        table_budget -= size
    if hidden_pages:
        pointers.append(f"-- {len(hidden_pages)} more table(s) not shown, on page(s) {_page_ranges(hidden_pages)}: "
                        f"{page_hint} N --")
    if table_out or pointers:
        out += ["-- tables (rows rebuilt from the PDF layout; check the paper if a row looks shifted) --",
                *table_out, *pointers]
    candidates = []
    for page in range(1, min(last, len(text["reading"])) + 1):
        for position, sentence in enumerate(page_sentences(text, page)):
            tier = _tier(sentence)
            if tier:
                candidates.append((tier, page, position, sentence))
    candidates.sort()
    # What is left of the paper's cap, so that sentences that do not fit are named by page instead of being cut.
    budget = min(SENTENCE_CHARS, PAPER_DIGEST_CHARS - sum(len(line) + 1 for line in out) - 250)
    shown, used, left_out = [], 0, set()
    for tier, page, _, sentence in candidates:
        line = f"[p{page}{' ★' if tier == 1 else ''}] {sentence}"
        if used + len(line) + 1 > budget:
            left_out.add(page)
            continue
        shown.append(line)
        used += len(line) + 1
    while True:
        lines = out + (["-- condition / yield sentences (★ = optimized or standard conditions) --", *shown] if shown else [])
        if left_out:
            lines.append(f"-- more sentences not shown on page(s) {_page_ranges(left_out)}: {page_hint} N --")
        digest = "\n".join(lines)
        if len(digest) <= PAPER_DIGEST_CHARS or not shown:
            break
        left_out.add(int(re.match(r"\[p(\d+)", shown.pop()).group(1)))  # whole sentences out, never half a line
    if len(digest) > PAPER_DIGEST_CHARS:
        digest = digest[: PAPER_DIGEST_CHARS - 80].rsplit("\n", 1)[0] + f"\n-- cut at {PAPER_DIGEST_CHARS} characters; see: {page_hint} N --"
    return digest


def page_view(text: dict[str, Any], page: int, *, label: str) -> str:
    """Every table row and sentence of one page, one per line (for targeted lookups), at most PAGE_VIEW_CHARS."""
    count = len(text["reading"])
    if not 1 <= page <= count:
        raise ValueError(f"{label} has pages 1-{count}; there is no page {page}.")
    out = [f"=== {label} page {page} of {count} (quote the text after the [..] prefix exactly) ==="]
    for table in [item for item in text["tables"] if item["page"] == page]:
        out.append(f"[p{page} table] {table['caption']}" + ("" if table["reliable"] else "   (rows not rebuilt reliably)"))
        out += [f"[p{page} row] {row}" for row in table["rows"]]
        if table["footnote"]:
            out.append(f"[p{page} note] {table['footnote']}")
    out += [f"[p{page}] {sentence}" for sentence in page_sentences(text, page)]
    shown = "\n".join(out)
    if len(shown) > PAGE_VIEW_CHARS:
        shown = shown[: PAGE_VIEW_CHARS - 60].rsplit("\n", 1)[0] + "\n-- cut: the page is longer than this view --"
    return shown
