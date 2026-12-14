"""Turn papers into checkable text for drafting evidence cards.

The workflow is split so that the parts that can be wrong are checked by code:

1. `prepare_sources`  PDF -> per-page text, a manifest, the project's context and
                      page-tagged packets for whoever drafts the cards.
2. (drafting)         done outside TRACE, into `evidence_work/drafts/*.jsonl`.
3. `verify_drafts`    every quote and number is checked against the page text.
4. review sheet       the chemist accepts or rejects; see `evidence_sheet`.

Everything lives in `<project>/evidence_work/`; the project's own evidence file is
only touched when reviewed cards are imported.
"""

from __future__ import annotations

import csv
import difflib
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import unicodedata
from collections import Counter
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from chem_agent_bo.lab import paper_digest
from chem_agent_bo.lab.evidence import LAB_EVIDENCE_TARGET_NODES, EvidenceStore
from chem_agent_bo.lab.project import LabProject

WORK_DIR = "evidence_work"
PAGES_PER_PACKET = 12
# Below this many characters per page a PDF is treated as scanned.
MIN_CHARS_PER_PAGE = 200
MAX_OPTIONS_IN_CONTEXT = 300

_DOI = re.compile(r"\b10\.\d{4,9}/[^\s\"<>]+", re.IGNORECASE)


class LiteratureError(ValueError):
    """A paper can't be turned into text, or a work file is missing."""


def work_dir(project_dir: str | Path) -> Path:
    return Path(project_dir) / WORK_DIR


def _git_bundled_pdftotext() -> list[Path]:
    """Where Git for Windows keeps the pdftotext it ships (`<Git>/mingw64/bin`): next to the git on PATH, then the
    usual install folders. A TRACE started from PowerShell or as a service has Git's `cmd` folder on PATH at most,
    not `mingw64/bin`, so PATH alone misses it. Nothing is found on other systems (no such folders)."""
    roots: list[Path] = []
    git = shutil.which("git")
    if git:
        for parent in Path(git).resolve().parents:  # <Git>/cmd/git.exe, <Git>/bin/git.exe, <Git>/mingw64/bin/git.exe
            if (parent / "mingw64" / "bin").is_dir():
                roots.append(parent)
                break
    for variable in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)"):
        if os.environ.get(variable):
            roots.append(Path(os.environ[variable]) / "Git")
    if os.environ.get("LOCALAPPDATA"):
        roots.append(Path(os.environ["LOCALAPPDATA"]) / "Programs" / "Git")
    return [root / "mingw64" / "bin" / "pdftotext.exe" for root in roots]


def find_pdftotext() -> str:
    """Locate pdftotext: $PDFTOTEXT, then PATH, then the copy Git for Windows ships."""
    configured = os.environ.get("PDFTOTEXT", "").strip()
    if configured and Path(configured).is_file():
        return configured
    found = shutil.which("pdftotext") or next(
        (str(path) for path in _git_bundled_pdftotext() if path.is_file()), None
    )
    if not found:
        setting = f" PDFTOTEXT is set to {configured}, which does not exist." if configured else ""
        raise LiteratureError(
            f"pdftotext (poppler) was not found.{setting} Install poppler, or set the PDFTOTEXT environment "
            "variable to the full path of pdftotext. On Windows, TRACE also uses the pdftotext that comes with "
            "Git for Windows (<Git>\\mingw64\\bin\\pdftotext.exe)."
        )
    return found


def extract_pages(pdf_path: str | Path, *, layout: bool = True) -> list[str]:
    """Text of each page: `layout=True` keeps table columns, `False` gives reading order (better for prose)."""
    path = Path(pdf_path)
    if not path.is_file():
        raise LiteratureError(f"No such file: {path}")
    exe = find_pdftotext()
    with tempfile.TemporaryDirectory() as tmp:
        # Some pdftotext builds mishandle non-ASCII paths (paper names carry °, ·, ...), so work on a copy.
        source = Path(tmp) / "paper.pdf"
        shutil.copyfile(path, source)
        completed = subprocess.run(
            [exe, *(["-layout"] if layout else []), "-enc", "UTF-8", str(source), "-"],
            capture_output=True,
            timeout=180,
            check=False,
        )
    if completed.returncode != 0:
        detail = completed.stderr.decode("utf-8", errors="replace").strip()[:300]
        raise LiteratureError(f"pdftotext could not read {path.name}: {detail or 'exit ' + str(completed.returncode)}")
    text = completed.stdout.decode("utf-8", errors="replace")
    pages = text.split("\f")
    if pages and not pages[-1].strip():
        pages.pop()
    return pages


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")[:48] or "paper"


def source_id_for(path: str | Path, sha256: str) -> str:
    """Stable id: the file name plus a hash prefix, so a renamed copy of the same paper keeps its hash part."""
    return f"{slug(Path(path).stem)}_{sha256[:8]}"


def guess_doi(pages: list[str]) -> str:
    for page in pages[:2]:
        match = _DOI.search(page)
        if match:
            return match.group(0).rstrip(".,;)]}")
    return ""


def references_start_page(pages: list[str]) -> int | None:
    """1-based page of the last References heading after the first page, if any (see paper_digest: a review's
    table of contents lists `References` on page 2, and the first heading would cut the whole review)."""
    return paper_digest.references_start_page(pages)


def prepare_sources(
    project_dir: str | Path,
    pdf_paths: list[str | Path],
    *,
    pages_per_packet: int = PAGES_PER_PACKET,
) -> dict[str, Any]:
    """Extract page text and packets for each PDF and refresh the project's context file.

    Safe to repeat: a paper is identified by its content hash, so it is never added twice.
    """
    project = LabProject(Path(project_dir))
    if not project.config_path.exists():
        raise LiteratureError(f"No project at {project.project_dir} (missing project.yaml).")
    base = work_dir(project.project_dir)
    (base / "text").mkdir(parents=True, exist_ok=True)
    (base / "packets").mkdir(exist_ok=True)
    (base / "drafts").mkdir(exist_ok=True)
    (base / "digests").mkdir(exist_ok=True)
    manifest = {item["source_id"]: item for item in read_manifest(project.project_dir)}
    results = []
    for raw in pdf_paths:
        path = Path(raw)
        try:
            record = _prepare_one(base, path, pages_per_packet=pages_per_packet)
        except LiteratureError as exc:
            record = {"file": path.name, "path": str(path.resolve()), "status": "failed", "error": str(exc)}
        else:
            texts = record.pop("_texts", None)
            # A paper keeps its label (P1, P2, ...) when it is prepared again; a new one gets the next number.
            record["label"] = (manifest.get(record["source_id"]) or {}).get("label") or _next_label(manifest.values())
            manifest[record["source_id"]] = record
            if texts is not None:
                _write_digest(base, record, texts)
        results.append(record)
    _write_jsonl(base / "sources.jsonl", list(manifest.values()))
    context_path = write_context(project.project_dir)
    return {
        "project_dir": str(project.project_dir),
        "work_dir": str(base),
        "context": str(context_path),
        "sources": results,
        "ready_count": sum(1 for item in results if item.get("status") == "ready"),
    }


def _prepare_one(base: Path, path: Path, *, pages_per_packet: int) -> dict[str, Any]:
    pages = extract_pages(path)
    reading = extract_pages(path, layout=False)
    sha = file_sha256(path)
    source_id = source_id_for(path, sha)
    characters = sum(len(page.strip()) for page in pages)
    # The reading order has the heading on a line of its own; in the column layout the other column runs beside it.
    references_from = references_start_page(reading) or references_start_page(pages)
    record: dict[str, Any] = {
        "source_id": source_id,
        "file": path.name,
        "path": str(path.resolve()),
        "sha256": sha,
        "page_count": len(pages),
        "characters": characters,
        "doi": guess_doi(pages),
        "references_from_page": references_from,
        "packets": [],
    }
    if not pages or characters / max(1, len(pages)) < MIN_CHARS_PER_PAGE:
        record["status"] = "needs_ocr"
        record["note"] = "Almost no text was found; this looks like a scanned PDF. Run OCR first."
        return record
    record["status"] = "ready"
    texts = paper_digest.page_texts(pages, reading, references_from=references_from)
    record["title"] = texts["title"]
    record["tables"] = len(texts["tables"])
    record["readable_tables"] = sum(1 for table in texts["tables"] if table["reliable"])
    record["_texts"] = texts
    (base / "text" / f"{source_id}.json").write_text(
        json.dumps(
            {"source_id": source_id, "file": path.name, "sha256": sha, "pages": pages, "pages_reading": reading,
             "pages_rows": texts["rows"], "tables": texts["tables"], "title": texts["title"]},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    last_page = references_from if references_from else len(pages)
    for old in (base / "packets").glob(f"{source_id}_p*.txt"):
        old.unlink()
    for first in range(1, last_page + 1, pages_per_packet):
        last = min(first + pages_per_packet - 1, last_page)
        name = f"{source_id}_p{first:02d}-{last:02d}.txt"
        header = (
            f"SOURCE {source_id}\nfile: {path.name}\nsha256: {sha[:8]}\ndoi: {record['doi'] or 'not found'}\n"
            f"pages {first}-{last} of {len(pages)}"
            + (f" (references start on page {references_from}; later pages are left out)" if references_from else "")
            + "\n"
        )
        body = "\n".join(_packet_page(number, pages, reading) for number in range(first, last + 1))
        (base / "packets" / name).write_text(header + body + "\n", encoding="utf-8")
        record["packets"].append(name)
    return record


_TABLE_WORD = re.compile(r"\bTable\s+\d", re.IGNORECASE)
_TABLE_ROW = re.compile(r"\d\S*\s{2,}\S.*\s{2,}\S")


def _looks_tabular(layout_page: str) -> bool:
    return bool(_TABLE_WORD.search(layout_page)) or sum(bool(_TABLE_ROW.search(line)) for line in layout_page.splitlines()) >= 4


def _packet_page(number: int, layout: list[str], reading: list[str]) -> str:
    """One page for the drafter: prose in reading order, plus the column layout when the page has a table."""
    text = f"\n=== PAGE {number} (reading order) ===\n{(reading[number - 1] if number <= len(reading) else '').rstrip()}"
    if _looks_tabular(layout[number - 1]):
        text += f"\n--- PAGE {number} (table layout; quote table rows from here) ---\n{layout[number - 1].rstrip()}"
    return text


def write_context(project_dir: str | Path) -> Path:
    """What the project needs from a paper, taken from the project itself (variables, options, scope)."""
    project = LabProject(Path(project_dir))
    config = project.load_config()
    design = project.load_design_space()
    active = set(design.variable_names)
    variables = []
    for variable in design.variables:
        options = variable.option_values()
        entry: dict[str, Any] = {
            "name": variable.name,
            "type": variable.kind,
            "optimized": variable.name in active,
            "unit": variable.unit,
            "option_count": len(options),
            "options": options[:MAX_OPTIONS_IN_CONTEXT],
        }
        if variable.kind == "continuous":
            entry.update(low=variable.low, high=variable.high)
        variables.append(entry)
    store = EvidenceStore.load(project.evidence_path)
    context = {
        "project_id": config.project_id,
        "reaction_name": config.reaction_name,
        "reaction_scope": config.reaction_scope,
        "objective_name": config.objective_name,
        "goal": config.goal,
        "prompt_card_chars": _prompt_card_chars(project.project_dir, config.agent_config_path),
        "variables": variables,
        "existing_cards": [
            {"card_id": card.card_id, "doi": card.doi, "source": card.source[:160]} for card in store.cards
        ],
    }
    base = work_dir(project.project_dir)
    base.mkdir(parents=True, exist_ok=True)
    path = base / "context.json"
    path.write_text(json.dumps(context, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _prompt_card_chars(project_dir: Path, agent_config_path: str) -> int:
    """How many characters of each card the agent's prompt keeps, from the project's agent config."""
    from chem_agent_bo.lab.service import _load_agentic_config  # lazy: only needed when a context is written

    try:
        return int(_load_agentic_config(agent_config_path, project_dir=project_dir).prompt.decision_engine_knowledge_max_chars)
    except Exception:  # noqa: BLE001 - any unreadable config falls back to the built-in default
        return DEFAULT_PROMPT_CARD_CHARS


def read_manifest(project_dir: str | Path) -> list[dict[str, Any]]:
    """The project's papers in the order they were added, each with its label (P1, P2, ...)."""
    return _with_labels(_read_jsonl(work_dir(project_dir) / "sources.jsonl"))


_LABEL = re.compile(r"P(\d+)")


def _next_label(records: Any) -> str:
    numbers = [int(match.group(1)) for item in records for match in [_LABEL.fullmatch(str(item.get("label") or ""))] if match]
    return f"P{max(numbers, default=0) + 1}"


def _with_labels(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Papers prepared before labels existed get the next free numbers, in manifest order (the same each time)."""
    for record in records:
        if not record.get("label"):
            record["label"] = _next_label(records)
    return records


def find_source(project_dir: str | Path, value: Any) -> dict[str, Any] | None:
    """A paper's manifest record by its source_id or its label (`P2`, `p2`)."""
    wanted = str(value or "").strip()
    for record in read_manifest(project_dir):
        if wanted == record["source_id"] or wanted.upper() == str(record.get("label") or "").upper():
            return record
    return None


def _stored_text(project_dir: str | Path, source_id: str) -> dict[str, Any]:
    path = work_dir(project_dir) / "text" / f"{source_id}.json"
    if not path.exists():
        raise LiteratureError(f"No extracted text for source `{source_id}`; run evidence-prepare first.")
    return json.loads(path.read_text(encoding="utf-8"))


def paper_texts(project_dir: str | Path, source_id: str, record: dict[str, Any] | None = None) -> dict[str, Any]:
    """What a digest and a page view are built from (paper_digest.page_texts). Papers prepared before the `rows`
    variant existed get their tables rebuilt from the stored layout text."""
    stored = _stored_text(project_dir, source_id)
    record = record or find_source(project_dir, source_id) or {}
    layout = list(stored["pages"])
    reading = list(stored.get("pages_reading") or layout)
    references_from = record.get("references_from_page")
    if "pages_rows" in stored and "tables" in stored:
        return {"reading": reading, "layout": layout, "rows": list(stored["pages_rows"]), "tables": stored["tables"],
                "references_from_page": references_from, "title": stored.get("title", "")}
    return paper_digest.page_texts(layout, reading, references_from=references_from)


def load_page_texts(project_dir: str | Path, source_id: str) -> dict[str, list[str]]:
    """Every text variant of a paper a quote is looked for in: `layout` (table columns), `reading` (prose order)
    and `rows` (tables rebuilt one row per line, as digests show them)."""
    texts = paper_texts(project_dir, source_id, record={})
    return {"layout": texts["layout"], "reading": texts["reading"], "rows": texts["rows"]}


def _page_hint(record: dict[str, Any]) -> str:
    return f"evidence_page {record.get('label') or record['source_id']}"


def _write_digest(base: Path, record: dict[str, Any], texts: dict[str, Any]) -> str:
    digest = paper_digest.paper_digest(record, texts, page_hint=_page_hint(record))
    (base / "digests").mkdir(parents=True, exist_ok=True)
    (base / "digests" / f"{record['source_id']}.txt").write_text(digest + "\n", encoding="utf-8")
    return digest


def paper_digest_text(project_dir: str | Path, source_id: str) -> str:
    """One paper's digest (abstract, tables, condition and yield sentences), built once and kept in digests/."""
    record = find_source(project_dir, source_id)
    if record is None:
        raise LiteratureError(f"No paper `{source_id}` in this project's evidence work.")
    path = work_dir(project_dir) / "digests" / f"{record['source_id']}.txt"
    if path.exists():
        return path.read_text(encoding="utf-8").rstrip("\n")
    return _write_digest(work_dir(project_dir), record, paper_texts(project_dir, record["source_id"], record))


def paper_page_view(project_dir: str | Path, source_id: str, page: int) -> str:
    """Every table row and sentence of one page, for what a digest leaves out."""
    record = find_source(project_dir, source_id)
    if record is None:
        raise LiteratureError(f"No paper `{source_id}` in this project's evidence work.")
    texts = paper_texts(project_dir, record["source_id"], record)
    try:
        return paper_digest.page_view(texts, int(page), label=f"{record.get('label')} ({record['source_id']})")
    except ValueError as exc:  # no such page
        raise LiteratureError(str(exc)) from exc


def load_pages(project_dir: str | Path, source_id: str) -> list[str]:
    return load_page_texts(project_dir, source_id)["layout"]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records), encoding="utf-8")


# ---------------------------------------------------------------------------
# Verifying drafts against the paper text
# ---------------------------------------------------------------------------

# Statuses a draft may propose. `direct` and `same_start_end` say the paper matches the
# project's own reaction, which needs the chemist's knowledge of both, so they are downgraded.
DRAFTABLE_STATUSES = ("same_reaction_family", "variable_level", "background", "out_of_scope")
CHEMIST_ONLY_STATUSES = ("direct", "same_start_end")
DEFAULT_TARGET_NODES = ("design_init_experiments", "hypothesis_action")
MAX_QUOTE_CHARS = 900
MIN_SUMMARY_CHARS = 40
# The decision engine keeps only this many characters of each card's text (summary, then a status
# line, then the transferability note, then the excerpt) unless the agent config says otherwise.
DEFAULT_PROMPT_CARD_CHARS = 400
# Room to leave after the summary so the status line and the start of the note are still in view.
PROMPT_TAIL_CHARS = 100
FUZZY_THRESHOLD = 0.95
MIN_OPTION_CHARS = 3
MIN_DUPLICATE_CHARS = 20

_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_OTHER_QUANTITY = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:mol\s*%|°\s*C|℃|h\b|hours?\b|mmol\b|mL\b|equiv\b|atm\b|bar\b)", re.IGNORECASE
)
_ELLIPSIS = re.compile(r"\[\s*(?:\.\.\.|…)\s*\]|\.\.\.|…")
_CONFIDENCE_WORDS = {"high", "medium", "low", "strong", "moderate", "weak"}


def normalize_text(text: str) -> str:
    """Make PDF text and quotes comparable: unicode forms, dashes, hyphenation, case and spacing."""
    text = unicodedata.normalize("NFKC", str(text))
    text = text.replace("­", "")
    text = re.sub(r"[‐‑‒–—−]", "-", text)
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"(?<=[A-Za-z])-\s*\n\s*(?=[a-z])", "", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def _numbers(text: str) -> set[str]:
    return set(_NUMBER.findall(text))


def _has_number(text: str, number: str) -> bool:
    return bool(re.search(rf"(?<![\d.]){re.escape(number)}(?!\d|\.\d)", text))


def _fuzzy_score(part: str, text: str) -> float:
    """Best similarity of `part` to any stretch of `text`; 0 when the digits in it are not all present."""
    size = len(part)
    if size < 20 or len(text) < size // 2:
        return 0.0
    step = max(8, size // 6)
    best, best_start = 0.0, 0
    for start in range(0, max(1, len(text) - size + 1), step):
        matcher = SequenceMatcher(None, text[start : start + size], part, autojunk=False)
        if matcher.real_quick_ratio() <= best or matcher.quick_ratio() <= best:
            continue
        score = matcher.ratio()
        if score > best:
            best, best_start = score, start
    for start in range(max(0, best_start - step), min(len(text), best_start + step) + 1):
        score = SequenceMatcher(None, text[start : start + size], part, autojunk=False).ratio()
        if score > best:
            best, best_start = score, start
    # A near match must not differ in a digit: 87 vs 88 is a fabricated result, not a typo.
    window = text[max(0, best_start - step) : best_start + size + step]
    return best if _numbers(part) <= _numbers(window) else 0.0


def _match_on_page(parts: list[str], page_text: str) -> tuple[str, float] | None:
    """('exact' | 'fuzzy', score) when every part of the quote is on the page, else None."""
    worst, mode = 1.0, "exact"
    for part in parts:
        if part in page_text:
            continue
        score = _fuzzy_score(part, page_text)
        if score < FUZZY_THRESHOLD:
            return None
        worst, mode = min(worst, score), "fuzzy"
    return mode, worst


def locate_quote(quote: str, texts: dict[str, list[str]], page: int | None) -> dict[str, Any] | None:
    """Find a quote in the paper. Tries the stated page first, then every page.

    A quote may join excerpts with `...`; each piece must be found (on the same page).
    Returns {page, variant, mode, score} or None.
    """
    parts = [part.strip() for part in _ELLIPSIS.split(normalize_text(quote)) if len(part.strip()) >= 8]
    if not parts:
        return None
    normalized = {variant: [normalize_text(item) for item in pages] for variant, pages in texts.items()}
    page_count = max((len(pages) for pages in normalized.values()), default=0)
    order = list(range(1, page_count + 1))
    if page and 1 <= page <= page_count:
        order.remove(page)
        order.insert(0, page)
    best: dict[str, Any] | None = None
    for number in order:
        for variant, pages in normalized.items():
            if number > len(pages):
                continue
            found = _match_on_page(parts, pages[number - 1])
            if found is None:
                continue
            hit = {"page": number, "variant": variant, "mode": found[0], "score": round(found[1], 3)}
            if found[0] == "exact":
                return hit
            if best is None or hit["score"] > best["score"]:
                best = hit
    return best


def _loose(text: str) -> str:
    """Normalized text with `_`, `-` and spaces treated alike, so `4_OH_TEMPO` finds `4-OH-TEMPO`."""
    return re.sub(r"[_\-\s]+", " ", normalize_text(text))


def _option_hits(quote_norm: str, variables: list[dict[str, Any]]) -> dict[str, list[str]]:
    quote_norm = _loose(quote_norm)
    hits: dict[str, list[str]] = {}
    for variable in variables:
        if variable.get("type") == "continuous":
            continue
        found = []
        for option in variable.get("options", []):
            normalized = _loose(option)
            if len(normalized) < MIN_OPTION_CHARS:
                continue
            if re.search(rf"(?<![a-z0-9]){re.escape(normalized)}(?![a-z0-9])", quote_norm):
                found.append(str(option))
        if found:
            hits[variable["name"]] = found
    return hits


def _confidence_text(value: Any) -> str | None:
    """Normalize a confidence to '0.85'-style text or a word; None when it is neither."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return f"{float(value):g}" if 0 <= float(value) <= 1 else None
    text = str(value or "").strip().lower()
    if text in _CONFIDENCE_WORDS:
        return text
    try:
        return f"{float(text):g}" if 0 <= float(text) <= 1 else None
    except ValueError:
        return None


class _Findings:
    def __init__(self) -> None:
        self.errors: list[dict[str, str]] = []
        self.warnings: list[dict[str, str]] = []

    def error(self, code: str, message: str) -> None:
        self.errors.append({"code": code, "message": message})

    def warn(self, code: str, message: str) -> None:
        self.warnings.append({"code": code, "message": message})


def check_draft(
    draft: dict[str, Any],
    *,
    texts: dict[str, list[str]] | None,
    context: dict[str, Any],
    taken_card_ids: set[str],
    existing_excerpts: list[str],
    same_paper_card_ids: list[str] | None = None,
    reviewed: bool = False,
) -> dict[str, Any]:
    """Check one drafted finding against the paper. Returns the draft plus `status`, `errors`, `warnings`.

    status is `ok`, `rejected` (has errors) or `duplicate` (already in the project).
    `reviewed=True` is for rows a chemist has gone through: they may set direct / same_start_end.
    What this cannot prove: that a yield belongs to the condition the summary names. The
    chemist checks that by reading the quote beside the summary in the review sheet.
    """
    found = _Findings()
    source_id = str(draft.get("source_id") or "").strip()
    finding_id = str(draft.get("finding_id") or "").strip()
    quote = str(draft.get("quote") or "").strip()
    summary = str(draft.get("summary") or "").strip()
    result: dict[str, Any] = {
        **draft,
        "source_id": source_id,
        "finding_id": finding_id,
        "card_id": f"{source_id}_{slug(finding_id)}" if source_id and finding_id else "",
    }
    if not source_id or not finding_id:
        found.error("missing_id", "Every draft needs a source_id and a finding_id.")
    if texts is None:
        found.error("unknown_source", f"Source `{source_id}` has no extracted text (not prepared, or it needs OCR).")
    if not quote:
        found.error("no_quote", "A draft needs a verbatim quote from the paper.")
    elif len(quote) > MAX_QUOTE_CHARS:
        found.error("quote_too_long", f"The quote has {len(quote)} characters; the limit is {MAX_QUOTE_CHARS}.")
    if len(summary) < MIN_SUMMARY_CHARS:
        found.error(
            "summary_too_short", f"The summary needs at least {MIN_SUMMARY_CHARS} characters of what was run and found."
        )
    prompt_chars = int(context.get("prompt_card_chars") or DEFAULT_PROMPT_CARD_CHARS)
    if len(summary) > prompt_chars - PROMPT_TAIL_CHARS:
        found.warn(
            "summary_long",
            f"The summary has {len(summary)} characters, but the agent's prompt keeps only {prompt_chars} per card "
            f"(summary, then the mapping status, then the transferability note). Above about "
            f"{prompt_chars - PROMPT_TAIL_CHARS} the status line and the note fall out of view: put the finding "
            "first and shorten it.",
        )
    if not str(draft.get("transferability_note") or "").strip():
        found.error(
            "no_transferability_note",
            "Say how the paper's substrate, scale or conditions differ from this project.",
        )

    page_hint = draft.get("page")
    try:
        page_hint = int(page_hint) if page_hint not in (None, "") else None
    except (TypeError, ValueError):
        found.warn("bad_page", f"page `{draft.get('page')}` is not a number; searching every page.")
        page_hint = None
    quote_norm = normalize_text(quote)
    page_text_norm = ""
    if texts is not None and quote and len(quote) <= MAX_QUOTE_CHARS:
        located = locate_quote(quote, texts, page_hint)
        if located is None:
            found.error(
                "quote_not_found",
                "The quote was not found in the paper's text (checked every page, every text layout). "
                "Quote the paper word for word.",
            )
        else:
            result["page"] = located["page"]
            result["quote_match"] = {key: located[key] for key in ("mode", "score", "variant")}
            if page_hint is not None and located["page"] != page_hint:
                found.warn("page_corrected", f"The quote is on page {located['page']}, not page {page_hint}; corrected.")
            if located["mode"] == "fuzzy":
                found.warn("quote_approximate", f"The quote matches the paper only approximately ({located['score']}).")
            page_text_norm = " ".join(
                normalize_text(pages[located["page"] - 1]) for pages in texts.values() if located["page"] <= len(pages)
            )

    # Numbers in the summary must come from the paper.
    if summary and quote_norm:
        for number in dict.fromkeys(_PERCENT.findall(summary)):
            if not _has_number(quote_norm, number):
                found.error("number_not_in_quote", f"The summary says {number}%, which is not in the quote.")
        if page_text_norm:
            for number in dict.fromkeys(_OTHER_QUANTITY.findall(summary)):
                if not _has_number(page_text_norm, number):
                    found.warn("number_not_on_page", f"The summary gives {number}, which is not on the quoted page.")

    # Scope: exact design variable names.
    variables = context.get("variables", [])
    names = [item["name"] for item in variables]
    optimized = {item["name"] for item in variables if item.get("optimized")}
    scope = draft.get("variable_scope") or []
    scope = [item.strip() for item in scope.replace(";", ",").split(",")] if isinstance(scope, str) else list(scope)
    scope = [str(item).strip() for item in scope if str(item).strip()]
    for name in scope:
        if name not in names:
            close = difflib.get_close_matches(name, names, n=1)
            hint = f" Did you mean `{close[0]}`?" if close else ""
            found.error("unknown_variable", f"variable_scope names `{name}`, which is not a design variable.{hint}")
    result["variable_scope"] = scope
    if not scope:
        found.error("no_variable_scope", "List the design variables this finding is about (variable_scope).")

    # Status: drafts cannot claim the paper matches the project's own reaction.
    status = str(draft.get("proposed_mapping_status") or draft.get("mapping_status") or "same_reaction_family")
    status = status.strip().lower()
    if status in CHEMIST_ONLY_STATUSES and reviewed:
        pass
    elif status in CHEMIST_ONLY_STATUSES:
        found.warn(
            "status_downgraded",
            f"`{status}` needs the chemist's judgement; set to same_reaction_family for review.",
        )
        status = "same_reaction_family"
    elif status not in DRAFTABLE_STATUSES:
        allowed = list(DRAFTABLE_STATUSES) + (list(CHEMIST_ONLY_STATUSES) if reviewed else [])
        found.error("bad_status", f"mapping_status `{status}` must be one of {allowed}.")
    result["mapping_status"] = status
    if scope and status != "background" and all(name in names for name in scope) and not optimized.intersection(scope):
        found.warn(
            "not_retrievable",
            "None of these variables is optimized in this project, so the card would never be shown; "
            "use `background` or name an optimized variable.",
        )

    confidence = _confidence_text(draft.get("confidence", "medium"))
    if confidence is None:
        found.error("bad_confidence", "confidence must be a number from 0 to 1, or high / medium / low.")
    result["confidence"] = confidence or "medium"

    nodes = draft.get("target_nodes") or list(DEFAULT_TARGET_NODES)
    nodes = [item.strip() for item in nodes.split(",")] if isinstance(nodes, str) else list(nodes)
    for node in nodes:
        if node not in LAB_EVIDENCE_TARGET_NODES:
            found.error("bad_target_node", f"target node `{node}` is not one of {list(LAB_EVIDENCE_TARGET_NODES)}.")
    result["target_nodes"] = nodes

    # Which of the project's options the quote mentions, and whether it reads like a per-candidate result table.
    hits = _option_hits(quote_norm, variables)
    result["matched_options"] = hits
    if any(len(options) >= 2 for options in hits.values()) and _PERCENT.search(summary + " " + quote):
        found.warn(
            "lookup_like",
            "The quote gives results for several of this project's options; keep it as advisory context, "
            "not a table to read candidates off.",
        )

    if same_paper_card_ids:
        shown = ", ".join(same_paper_card_ids[:4]) + (" ..." if len(same_paper_card_ids) > 4 else "")
        found.warn(
            "paper_already_cited",
            f"{len(same_paper_card_ids)} existing card(s) already cite this paper ({shown}); "
            "accept this finding only if it adds something they don't say.",
        )

    card_id = result["card_id"]
    if card_id and card_id in taken_card_ids:
        result["status"] = "duplicate"
        found.warn("duplicate_card_id", f"card_id `{card_id}` already exists in the project.")
    elif quote_norm and any(
        len(quote_norm) >= MIN_DUPLICATE_CHARS and (quote_norm in old or old in quote_norm)
        for old in existing_excerpts
        if len(old) >= MIN_DUPLICATE_CHARS
    ):
        result["status"] = "duplicate"
        found.warn("duplicate_quote", "An existing card already quotes this passage.")
    else:
        result["status"] = "rejected" if found.errors else "ok"
    result["errors"] = found.errors
    result["warnings"] = found.warnings
    return result


def cards_citing(store: EvidenceStore, doi: str) -> list[str]:
    """Ids of existing cards whose doi field or source text carries this DOI."""
    wanted = doi.strip().lower().rstrip(".")
    if not wanted:
        return []
    return [
        card.card_id
        for card in store.cards
        if wanted == card.doi.strip().lower().rstrip(".") or wanted in card.source.lower()
    ]


def read_drafts(project_dir: str | Path) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """All drafts in evidence_work/drafts/*.jsonl, plus any lines that are not a JSON object."""
    drafts, problems = [], []
    for path in sorted((work_dir(project_dir) / "drafts").glob("*.jsonl")):
        for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
                if not isinstance(payload, dict):
                    raise ValueError("not a JSON object")
            except (json.JSONDecodeError, ValueError) as exc:
                problems.append({"file": path.name, "line": str(number), "message": f"not a JSON object ({exc})"})
                continue
            drafts.append({**payload, "_draft_file": path.name, "_draft_line": number})
    return drafts, problems


def verify_drafts(project_dir: str | Path) -> dict[str, Any]:
    """Check every draft in evidence_work/drafts/ against the extracted paper text.

    Writes `verified.jsonl` (one line per draft, with status, errors and warnings) and
    returns a summary. A repeated finding_id within a source is an error on the later one.
    """
    project = LabProject(Path(project_dir))
    base = work_dir(project.project_dir)
    context_path = base / "context.json"
    if not context_path.exists():
        raise LiteratureError("No evidence_work/context.json; run evidence-prepare first.")
    context = json.loads(context_path.read_text(encoding="utf-8"))
    manifest = read_manifest(project.project_dir)
    ready = {item["source_id"] for item in manifest if item.get("status") == "ready"}
    labels = {str(item["label"]).upper(): item["source_id"] for item in manifest}
    store = EvidenceStore.load(project.evidence_path)
    taken = {card.card_id for card in store.cards}
    existing_excerpts = [normalize_text(card.supporting_excerpt) for card in store.cards]
    dois = {item["source_id"]: item.get("doi", "") for item in manifest}
    drafts, unreadable = read_drafts(project.project_dir)
    text_cache: dict[str, dict[str, list[str]] | None] = {}
    seen: dict[tuple[str, str], str] = {}
    records = []
    for draft in drafts:
        source_id = str(draft.get("source_id") or "").strip()
        source_id = labels.get(source_id.upper(), source_id)  # a digest names its paper P2 as well as by source_id
        draft = {**draft, "source_id": source_id}
        if _is_no_findings(draft):
            records.append(_no_findings_record(draft, known=source_id in dois))
            continue
        if source_id not in text_cache:
            text_cache[source_id] = load_page_texts(project.project_dir, source_id) if source_id in ready else None
        texts = text_cache[source_id]
        if texts and isinstance(draft.get("quote"), str):
            draft["quote"] = tidy_quote(draft["quote"], texts)
        record = check_draft(
            draft,
            texts=texts,
            context=context,
            taken_card_ids=taken,
            existing_excerpts=existing_excerpts,
            same_paper_card_ids=cards_citing(store, dois.get(source_id, "")),
        )
        explain_quote_not_found(record, texts)
        key = (record["source_id"], record["finding_id"])
        if record["finding_id"] and key in seen:
            record["errors"].append(
                {"code": "repeated_finding_id", "message": f"finding_id repeats {seen[key]}; ids must be unique per source."}
            )
            record["status"] = "rejected"
        seen.setdefault(key, f"{draft['_draft_file']} line {draft['_draft_line']}")
        records.append(record)
    _write_jsonl(base / "verified.jsonl", records)
    by_code: Counter[str] = Counter()
    for record in records:
        by_code.update(item["code"] for item in record["errors"] + record["warnings"])
    return {
        "verified_path": str(base / "verified.jsonl"),
        "checked": len(records),
        "ok": sum(item["status"] == "ok" for item in records),
        "rejected": sum(item["status"] == "rejected" for item in records),
        "duplicate": sum(item["status"] == "duplicate" for item in records),
        "no_findings": sum(item["status"] == "skipped" for item in records),
        "with_warnings": sum(bool(item["warnings"]) for item in records if item["status"] == "ok"),
        "unreadable_lines": unreadable,
        "by_code": dict(by_code.most_common()),
        "records": records,
    }


def drafting_progress(project_dir: str | Path) -> dict[str, str]:
    """source_id -> `drafted` (it has finding lines) or `no_findings` (only a no_findings line), from the draft files.
    Papers missing here have not been drafted yet."""
    labels = {str(item["label"]).upper(): item["source_id"] for item in read_manifest(project_dir)}
    progress: dict[str, str] = {}
    for draft in read_drafts(project_dir)[0]:
        source_id = str(draft.get("source_id") or "").strip()
        source_id = labels.get(source_id.upper(), source_id)
        if _is_no_findings(draft):
            progress.setdefault(source_id, "no_findings")
        else:
            progress[source_id] = "drafted"
    return progress


def _is_no_findings(draft: dict[str, Any]) -> bool:
    """`{"source_id": "P3", "no_findings": "why"}`: the paper was read and holds nothing for the project."""
    return draft.get("no_findings") not in (None, "", False) and not str(draft.get("quote") or "").strip()


def _no_findings_record(draft: dict[str, Any], *, known: bool) -> dict[str, Any]:
    reason = draft["no_findings"]
    record = {**draft, "finding_id": "", "card_id": "", "status": "skipped", "errors": [], "warnings": [],
              "no_findings": reason if isinstance(reason, str) else "no reason given"}
    if not known:
        record["status"] = "rejected"
        record["errors"] = [{"code": "unknown_source",
                             "message": f"Source `{draft['source_id']}` is not a paper of this project."}]
    return record


# ---------------------------------------------------------------------------
# Small slips in a quote, and why a quote was not found
# ---------------------------------------------------------------------------

_RUN_ON_ELLIPSIS = re.compile(r"\.{4,}")  # `air....Without`: a sentence period run into the `...`
_ELLIPSIS_SPLIT = re.compile(f"({_ELLIPSIS.pattern})")
# A reference number the quote left out after a period, comma or bracket: `(Scheme 12).26 In contrast`.
_LEFT_OUT_CITATION = r"(?:\d{1,3}(?:\s*[,-]\s*\d{1,3})*)?"


def _loose_pattern(piece: str) -> re.Pattern[str] | None:
    """The piece's words and digits as they are, with the spacing around brackets and punctuation free (the PDF
    has `( S )- 2a` where a quote writes `(S)- 2a`) and room for a left-out reference number after punctuation."""
    tokens = re.findall(r"\w+|[^\w\s]", paper_digest.display_text(piece))
    if len(tokens) < 4:
        return None
    parts = [re.escape(tokens[0])]
    for before, token in zip(tokens, tokens[1:]):
        if before[-1].isalnum() or before[-1] == "_":
            parts.append(r"\s+" if token[0].isalnum() or token[0] == "_" else r"\s*")
        else:
            parts.append(rf"\s*{_LEFT_OUT_CITATION}\s*" if before in ".,;)]" else r"\s*")
        parts.append(re.escape(token))
    return re.compile("".join(parts), re.IGNORECASE)


def tidy_quote(quote: Any, texts: dict[str, list[str]] | None) -> Any:
    """Undo small slips that make a word-for-word quote look approximate, so it is found word for word and the
    check does not fall back to fuzzy matching (half a minute or more per quote in a long review):
    - a period run into the `...` (`air....Without`, then `.without` is looked for);
    - a period added at the end or start of a piece where the paper has none (`84% yield.` for
      `84% yield (Table 1, entry 6).`);
    - a reference number left out (`(Scheme 12). In contrast` for `(Scheme 12).26 In contrast`) or the PDF's spacing
      around brackets tidied (`(S)- 2a` for `( S )- 2a`): the piece is replaced by the paper's own wording.
    Words and digits are never changed. The tidied quote is used only when it is then found word for word on one
    page; otherwise the quote goes to the check unchanged and is matched approximately as before."""
    if not texts or not isinstance(quote, str):
        return quote
    pages = [normalize_text(page) for layout in texts.values() for page in layout]
    display_pages: list[str] = []

    def found(text: str) -> bool:
        parts = [part.strip() for part in _ELLIPSIS.split(normalize_text(text)) if len(part.strip()) >= 8]
        return bool(parts) and any(all(part in page for part in parts) for page in pages)

    def paper_wording(text: str) -> str | None:
        pattern = _loose_pattern(text)
        if pattern is None:
            return None
        if not display_pages:
            display_pages.extend(paper_digest.display_text(page) for layout in texts.values() for page in layout)
        return next((match.group(0) for page in display_pages for match in [pattern.search(page)] if match), None)

    if found(quote):
        return quote
    pieces = _ELLIPSIS_SPLIT.split(_RUN_ON_ELLIPSIS.sub(". ... ", quote))
    for index in range(0, len(pieces), 2):  # even items are text, odd items the `...` between them
        piece = pieces[index]
        if len(normalize_text(piece)) < 8 or found(piece):
            continue
        candidates = [piece.strip(), piece.rstrip().rstrip(".").strip(), piece.lstrip().lstrip(".").strip(),
                      piece.strip().strip(".").strip()]
        replacement = next((candidate for candidate in candidates if found(candidate)), None)
        if replacement is None:
            replacement = next((wording for candidate in dict.fromkeys(candidates)
                                for wording in [paper_wording(candidate)] if wording), None)
        if replacement is not None:
            pieces[index] = (" " if piece[:1].isspace() else "") + replacement + (" " if piece[-1:].isspace() else "")
    tidied = "".join(pieces)
    return tidied if found(tidied) else quote


def explain_quote_not_found(record: dict[str, Any], texts: dict[str, list[str]] | None) -> None:
    """`quote_not_found` only says that the quote is not in the paper. When every piece of it is there word for
    word, the pieces are on different pages, or on one page in different text layouts (locate_quote wants all of
    them in one layout, and table rows are a layout of their own, apart from the sentences): say which in a
    `hint`, so the fix is the right one."""
    error = next((item for item in record["errors"] if item["code"] == "quote_not_found"), None)
    if error is None or not texts:
        return
    parts = [part.strip() for part in _ELLIPSIS.split(normalize_text(record.get("quote") or "")) if len(part.strip()) >= 8]
    if len(parts) < 2:
        return
    layouts = [[normalize_text(page) for page in pages] for pages in texts.values()]
    pages_of: list[set[int]] = []
    for part in parts:
        pages = {number for layout in layouts for number, page in enumerate(layout, 1) if part in page}
        if not pages:
            return  # a piece that is not in the paper: the message is right as it is
        pages_of.append(pages)
    common = set.intersection(*pages_of)
    if common:
        page = min(common)
        error["hint"] = (f"every piece is on page {page}, but table rows ([p{page} row]) and sentences ([p{page}]) are "
                         "separate text layouts and cannot be joined in one quote: quote the rows with their table "
                         "note ([note]), or the sentence, and put the other in a second finding.")
    else:
        where = ", ".join("/".join(f"p{number}" for number in sorted(pages)) for pages in pages_of)
        error["hint"] = (f"every piece is in the paper, but not on one page ({where}): join only pieces of one page, "
                         "or make separate findings.")


# ---------------------------------------------------------------------------
# Review sheet: what the chemist reads, edits and accepts
# ---------------------------------------------------------------------------

SHEET_NAME = "review_sheet.csv"
LIST_SEPARATOR = " | "
# The chemist works left to right: decide, see the claim beside the quote, then the context.
SHEET_COLUMNS = [
    "decision",
    "card_id",
    "mapping_status",
    "confidence",
    "summary",
    "supporting_excerpt",
    "page",
    "locator",
    "transferability_note",
    "variable_scope",
    "target_nodes",
    "reaction_scope",
    "source",
    "doi",
    "checks",
    "source_id",
    "finding_id",
]
_DECISIONS = {"", "accept", "reject"}
_REQUIRED_SHEET_COLUMNS = ("decision", "card_id", "summary", "supporting_excerpt", "source_id", "finding_id")


class SheetError(LiteratureError):
    """The review sheet can't be turned into cards; `problems` lists each row's issue."""

    def __init__(self, message: str, problems: list[str]) -> None:
        super().__init__(message)
        self.problems = problems


def _split_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return [item.strip() for item in str(value or "").split("|") if item.strip()]


def build_sheet(project_dir: str | Path, *, force: bool = False) -> dict[str, Any]:
    """Write review_sheet.csv from the verified drafts that passed (status ok).

    A sheet where someone has already entered decisions is not overwritten unless `force`
    (the old one is then kept next to it with a timestamp).
    """
    base = work_dir(project_dir)
    verified = _read_jsonl(base / "verified.jsonl")
    if not verified:
        raise LiteratureError("No verified drafts; run evidence-verify first.")
    path = base / SHEET_NAME
    if path.exists():
        decided = sum(1 for row in _read_sheet_rows(path) if str(row.get("decision") or "").strip())
        if decided and not force:
            raise LiteratureError(
                f"{path.name} already has {decided} decision(s) entered; regenerating would lose them. "
                "Use --force to replace it (the old sheet is kept)."
            )
        if decided:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            shutil.copy2(path, base / f"review_sheet_{stamp}.csv")
    sources = {item["source_id"]: item for item in read_manifest(project_dir)}
    rows = []
    for record in verified:
        if record.get("status") != "ok":
            continue
        source = sources.get(record["source_id"], {})
        citation = str(record.get("source") or "").strip() or (
            f"{source.get('file', record['source_id'])} (DOI {source['doi']})" if source.get("doi") else str(source.get("file", record["source_id"]))
        )
        rows.append(
            {
                "decision": "",
                "card_id": record["card_id"],
                "mapping_status": record["mapping_status"],
                "confidence": record["confidence"],
                "summary": record["summary"],
                "supporting_excerpt": record["quote"],
                "page": record.get("page", ""),
                "locator": record.get("locator", ""),
                "transferability_note": record["transferability_note"],
                "variable_scope": LIST_SEPARATOR.join(record["variable_scope"]),
                "target_nodes": LIST_SEPARATOR.join(record["target_nodes"]),
                "reaction_scope": str(record.get("reaction_scope") or ""),
                "source": citation,
                "doi": source.get("doi", ""),
                "checks": LIST_SEPARATOR.join(f"[{item['code']}] {item['message']}" for item in record["warnings"]),
                "source_id": record["source_id"],
                "finding_id": record["finding_id"],
            }
        )
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SHEET_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return {
        "sheet_path": str(path),
        "row_count": len(rows),
        # Rejected and duplicate drafts; a paper's `no_findings` line is not a draft left out.
        "skipped": sum(1 for record in verified if record.get("status") not in ("ok", "skipped")),
        "with_checks": sum(bool(row["checks"]) for row in rows),
    }


def _read_sheet_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def restore_replaced_characters(edited: str, original: str) -> str:
    """Put back the characters a non-UTF-8 save replaced with '?'.

    Excel's plain "CSV" saves in the system code page (GBK on Chinese Windows); every character that code page
    lacks -- ligatures such as ﬀ and ﬁ, ∼, −, thin spaces -- becomes '?' (two for one outside the BMP). Only runs of
    '?' standing exactly where the original has such characters are put back; every other difference, i.e. the
    reviewer's own edits, is kept.
    """
    edited, original = str(edited or ""), str(original or "")
    if "?" not in edited or not original or edited == original:
        return edited
    pieces = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, original, edited, autojunk=False).get_opcodes():
        old, new = original[i1:i2], edited[j1:j2]
        replaced = tag == "replace" and set(new) == {"?"} and all(ord(char) > 127 for char in old)
        pieces.append(old if replaced and len(old) <= len(new) <= 2 * len(old) else new)
    return "".join(pieces)


def _restore_from_built_sheets(rows: list[dict[str, str]], base: Path) -> list[str]:
    """Undo '?' replacements in an uploaded sheet, cell by cell, against the sheets TRACE built (the current one
    and those kept by a forced rebuild, newest winning). Returns the cells that were changed."""
    built: dict[str, dict[str, str]] = {}
    for path in [*sorted(base.glob("review_sheet_2*.csv")), base / SHEET_NAME]:
        if path.exists():
            built.update({str(row.get("card_id") or "").strip(): row for row in _read_sheet_rows(path)})
    restored = []
    for number, row in enumerate(rows, start=2):
        original = built.get(str(row.get("card_id") or "").strip())
        if not original:
            continue
        for column, value in row.items():
            if column in (None, "decision") or not isinstance(value, str) or column not in original:
                continue
            fixed = restore_replaced_characters(value, original[column])
            if fixed != value:
                row[column] = fixed
                restored.append(f"row {number} {column}")
    return restored


def cards_from_sheet(project_dir: str | Path, sheet_path: str | Path | None = None) -> dict[str, Any]:
    """Turn the accepted rows of a filled-in sheet into card dicts, re-checking each against the paper.

    Raises SheetError (nothing is returned) if any accepted row has a problem: an unknown
    decision, an edited quote that is no longer in the paper, a bad status, and so on.
    """
    base = work_dir(project_dir)
    path = Path(sheet_path) if sheet_path else base / SHEET_NAME
    if not path.exists():
        raise LiteratureError(f"No review sheet at {path}; run evidence-sheet first.")
    rows = _read_sheet_rows(path)
    if rows:
        missing = [name for name in _REQUIRED_SHEET_COLUMNS if name not in rows[0]]
        if missing:
            raise SheetError(f"The sheet is missing column(s): {', '.join(missing)}.", [])
    context = json.loads((base / "context.json").read_text(encoding="utf-8"))
    sources = {item["source_id"]: item for item in read_manifest(project_dir)}
    # The excerpt each card had when it was verified; an approximate match was flagged on the sheet then.
    verified_quotes = {str(item.get("card_id")): str(item.get("quote") or "") for item in _read_jsonl(base / "verified.jsonl")}
    restored_cells = _restore_from_built_sheets(rows, base)
    problems: list[str] = []
    cards: list[dict[str, Any]] = []
    counts = {"accepted": 0, "rejected": 0, "undecided": 0}
    text_cache: dict[str, dict[str, list[str]] | None] = {}
    reviewed_on = datetime.now().strftime("%Y-%m-%d")
    for number, row in enumerate(rows, start=2):
        decision = str(row.get("decision") or "").strip().lower()
        label = f"row {number} ({row.get('card_id') or 'no card_id'})"
        if decision not in _DECISIONS:
            problems.append(f"{label}: decision `{row.get('decision')}` must be `accept`, `reject` or empty.")
            continue
        if decision == "reject":
            counts["rejected"] += 1
            continue
        if decision == "":
            counts["undecided"] += 1
            continue
        source_id = str(row.get("source_id") or "").strip()
        source = sources.get(source_id)
        if source is None or source.get("status") != "ready":
            problems.append(f"{label}: source `{source_id}` is not a prepared paper.")
            continue
        if source_id not in text_cache:
            text_cache[source_id] = load_page_texts(project_dir, source_id)
        checked = check_draft(
            {
                "source_id": source_id,
                "finding_id": str(row.get("finding_id") or "").strip(),
                "page": row.get("page"),
                "quote": row.get("supporting_excerpt"),
                "summary": row.get("summary"),
                "variable_scope": _split_list(row.get("variable_scope")),
                "proposed_mapping_status": row.get("mapping_status"),
                "confidence": row.get("confidence") or "medium",
                "transferability_note": row.get("transferability_note"),
                "target_nodes": _split_list(row.get("target_nodes")) or list(DEFAULT_TARGET_NODES),
            },
            texts=text_cache[source_id],
            context=context,
            taken_card_ids=set(),
            existing_excerpts=[],
            reviewed=True,
        )
        card_id = str(row.get("card_id") or "").strip()
        excerpt = str(row.get("supporting_excerpt") or "")
        # '?' left where the drafted excerpt had none: characters the sheet's encoding could not store.
        unstored = excerpt.count("?") > verified_quotes.get(card_id, "").count("?")
        save_hint = (
            f"{label}: the excerpt has '?' where the paper has other characters, so the sheet was saved in a format "
            "that cannot store them. Save it as CSV UTF-8 (in Excel: Save As > CSV UTF-8 (Comma delimited)) and upload "
            "it again."
        )
        if checked["errors"]:
            problems.extend(f"{label}: [{item['code']}] {item['message']}" for item in checked["errors"])
            problems.extend([save_hint] if unstored else [])
            continue
        match = checked.get("quote_match") or {}
        if match.get("mode") == "fuzzy" and normalize_text(excerpt) != normalize_text(verified_quotes.get(card_id, "")):
            # Approximate matching exists for PDF text-layer noise in a drafted quote. A quote someone typed over
            # must be word for word, or "highest" could become "lowest" and still be filed as the paper's words.
            problems.append(
                f"{label}: [quote_edited_not_verbatim] The edited excerpt is not word for word in the paper "
                f"(closest match {match.get('score')}). Restore the drafted excerpt or copy the text from the PDF exactly."
            )
            problems.extend([save_hint] if unstored else [])
            continue
        counts["accepted"] += 1
        cards.append(
            {
                "card_id": str(row.get("card_id") or "").strip(),
                "source": str(row.get("source") or "").strip(),
                "summary": str(checked["summary"]).strip(),
                "reaction_scope": str(row.get("reaction_scope") or "").strip(),
                "variable_scope": checked["variable_scope"],
                "target_nodes": checked["target_nodes"],
                "mapping_status": checked["mapping_status"],
                "confidence": checked["confidence"],
                "allowed_use": "advisory",
                "source_type": "literature",
                "source_path": source.get("path", ""),
                "doi": str(row.get("doi") or source.get("doi") or "").strip(),
                "supporting_excerpt": str(checked["quote"]).strip(),
                "transferability_note": str(checked["transferability_note"]).strip(),
                "leakage_risk": "clean_literature_prior",
                "notes": (
                    f"Extracted from {source.get('file', source_id)}, p. {checked['page']}"
                    + (f" ({row['locator']})" if str(row.get("locator") or "").strip() else "")
                    + f"; file sha256 {str(source.get('sha256', ''))[:8]}. Drafted by an assistant, reviewed by the chemist on {reviewed_on}."
                ),
            }
        )
    if problems:
        raise SheetError(
            f"{len(problems)} problem(s) in the accepted rows; nothing was imported.", problems
        )
    return {"cards": cards, "sheet_path": str(path), **counts, "restored_cells": restored_cells}


def log_accepted(project_dir: str | Path, cards: list[dict[str, Any]], *, sheet_path: str, backup_dir: str) -> None:
    """Keep a record of what a sheet added, next to the work files."""
    path = work_dir(project_dir) / "accepted.jsonl"
    stamp = datetime.now().isoformat(timespec="seconds")
    with path.open("a", encoding="utf-8") as handle:
        for card in cards:
            handle.write(
                json.dumps(
                    {"card_id": card["card_id"], "accepted_at": stamp, "sheet": sheet_path, "backup_dir": backup_dir},
                    ensure_ascii=False,
                )
                + "\n"
            )
