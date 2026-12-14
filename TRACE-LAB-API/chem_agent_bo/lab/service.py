"""Ask/tell service layer for real-lab TRACE projects."""

from __future__ import annotations

import base64
import binascii
import csv
import hashlib
import io
import json
import os
import re
import shutil
import threading
import uuid
from contextlib import contextmanager
from dataclasses import asdict, fields, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import yaml
from olympus.campaigns import Campaign, ParameterSpace
from olympus.objects import ParameterContinuous, ParameterVector

from chem_agent_bo.bo.base import ExclusionConstraint, normalize_acquisition_type
from chem_agent_bo.bo.registry import build_planner, supported_acquisitions, validate_planner_options
from chem_agent_bo.config import load_agentic_bo_config
from chem_agent_bo.config.schema import AgenticBOConfig
from chem_agent_bo.lab.design_space import DescriptorTableError, DesignSpace
from chem_agent_bo.lab.evidence import (
    LAB_EVIDENCE_TARGET_NODES,
    SELECTION_MODES,
    EvidenceStore,
    retrieval_preview,
)
from chem_agent_bo.lab.project import (
    LabProject,
    ObservationTable,
    ProjectConfig,
    RecommendationBatch,
)
from chem_agent_bo.agent.relations import claims_repeat, describe_differences, relation_sentence
from chem_agent_bo.lab.registry import REGISTRY_FILENAME, ProjectRegistry, default_handle, validate_handle
from chem_agent_bo.runtime import ActionCapabilityPolicy, ControllerRuntime, ControllerRuntimeConfig
from chem_agent_bo.runtime.lab_evidence import LabEvidenceProvider
from chem_agent_bo.utils.run_io import capture_third_party_output


PROJECT_ROOT = Path(__file__).resolve().parents[2]
LAB_SUPPORTED_PLANNERS = {"atlas", "chunked_gp", "random"}
# Planners that can use per-option numeric descriptors as GP inputs.
LAB_DESCRIPTOR_PLANNERS = {"atlas", "chunked_gp"}
# Above this many combinations Atlas's optimizer takes many minutes or never finishes; an ask
# whose planner comes from project.yaml then runs chunked_gp instead.
ATLAS_LARGE_SPACE = 100_000

# Settings that update_project_config may change. project_id, objective_name and
# goal are deliberately excluded: existing observations depend on them.
EDITABLE_CONFIG_FIELDS = (
    "reaction_name",
    "reaction_scope",
    "planner_name",
    "acquisition_function",
    "planner_options",
    "controller_mode",
    "agent_config_path",
    "batch_size",
    "seed",
    "planner_use_descriptors",
    "allow_random_fallback",
    "repeat_failed_conditions",
    "evidence_selection",
)
LOCKED_CONFIG_FIELDS = ("project_id", "objective_name", "goal")
# Largest CSV/JSON text accepted for one part of an upload (design, descriptors, ...).
MAX_UPLOAD_PART_BYTES = 20 * 1024 * 1024
# Most PDFs one add_evidence_papers request may carry.
MAX_EVIDENCE_PAPERS = 10


class ProjectBusyError(RuntimeError):
    """An ask is already running for this project."""


class ProjectCheckError(ValueError):
    """A project folder failed the project check; `report` holds the details."""

    def __init__(self, message: str, report: dict[str, Any]) -> None:
        super().__init__(message)
        self.report = report


# One lock per project folder (per process): two overlapping asks on the same
# project would compute the same next round id and overwrite each other's batch.
_ASK_LOCKS: dict[str, threading.Lock] = {}
_ASK_LOCKS_GUARD = threading.Lock()


def _project_ask_lock(project_dir: Path) -> threading.Lock:
    key = os.path.normcase(str(Path(project_dir).resolve()))
    with _ASK_LOCKS_GUARD:
        return _ASK_LOCKS.setdefault(key, threading.Lock())


@contextmanager
def _project_lock_or_busy(project_dir: Path, action: str) -> Iterator[None]:
    """Hold the project's ask lock for a write, or raise ProjectBusyError if an ask runs."""
    lock = _project_ask_lock(project_dir)
    if not lock.acquire(blocking=False):
        raise ProjectBusyError(
            f"An ask is running for project `{Path(project_dir).name}`; {action} after it finishes."
        )
    try:
        yield
    finally:
        lock.release()


class LabBOService:
    """Batch ask/tell service for wet-lab optimization."""

    def __init__(self, projects_root: str | Path | None = None, *, allow_paths: bool = True) -> None:
        """`allow_paths` lets callers pass folder paths instead of handles (CLI, scripts).
        The web API turns it off so a URL can only name a project by its handle."""
        self.projects_root = Path(projects_root) if projects_root is not None else None
        self.allow_paths = bool(allow_paths)
        self.registry = ProjectRegistry(self.projects_root) if self.projects_root is not None else None

    def project_path(self, project_id_or_dir: str | Path) -> Path:
        if self.allow_paths:
            raw = Path(project_id_or_dir)
            if raw.exists() or raw.is_absolute() or self.projects_root is None:
                return raw
        if self.projects_root is None:
            raise ValueError("No projects root configured; pass a project folder path.")
        handle = validate_handle(project_id_or_dir)
        registered = self.registry.resolve(handle)
        return registered if registered is not None else self.projects_root / handle

    def handle_for(self, project_dir: str | Path) -> str:
        """The handle a project folder is addressed by (registry name or root folder name)."""
        registered = self.registry.handle_for(project_dir) if self.registry is not None else None
        return registered or Path(project_dir).name

    def list_projects(self) -> list[dict[str, Any]]:
        """Projects in the projects root plus registered outside projects, each with its handle."""
        if self.projects_root is None:
            return []
        items: list[dict[str, Any]] = []
        if self.projects_root.exists():
            for path in sorted(self.projects_root.iterdir()):
                if path.is_dir() and not path.name.startswith(("_", ".")) and (path / "project.yaml").exists():
                    items.append(_project_listing(path.name, path, registered=False))
        for handle, entry in sorted(self.registry.entries().items()):
            items.append(_project_listing(handle, Path(str(entry.get("path") or "")), registered=True))
        return items

    def check_project(self, project_id_or_dir: str | Path) -> dict[str, Any]:
        """Consistency report (errors, warnings, facts) for a known project."""
        from chem_agent_bo.lab.project_check import check_project

        project_dir = self.project_path(project_id_or_dir)
        if not (project_dir / "project.yaml").exists():
            raise FileNotFoundError(f"No project `{project_id_or_dir}`.")
        return {**check_project(project_dir), "handle": self.handle_for(project_dir)}

    def check_folder(self, path: str | Path) -> dict[str, Any]:
        """Consistency report for a folder on the server's disk, e.g. before registering it."""
        from chem_agent_bo.lab.project_check import check_project

        return check_project(_existing_absolute_folder(path))

    def register_project(
        self,
        path: str | Path,
        *,
        handle: str | None = None,
        drop_config_keys: list[str] | None = None,
        set_config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Make an existing project folder available by handle, used in place (no copy).

        The folder must pass the project check. `drop_config_keys` removes the listed
        unknown settings (e.g. from another TRACE fork) and `set_config` changes editable
        settings (e.g. an `agent_config_path` that points at another server) in project.yaml
        after one backup; if the check still fails, the original project.yaml is put back.
        """
        if set_config is not None and not isinstance(set_config, dict):
            raise ValueError("set_config must be an object of settings, e.g. {\"agent_config_path\": \"configs/agent_bo.yaml\"}.")
        from chem_agent_bo.lab.project_check import check_project

        if self.registry is None:
            raise ValueError("No projects root configured, so there is no registry.")
        folder = _existing_absolute_folder(path)
        if not (folder / "project.yaml").exists():
            raise FileNotFoundError(f"No project.yaml in {folder}.")
        if self.projects_root is not None and folder.parent == self.projects_root.resolve():
            raise ValueError(f"{folder} is already in the projects root as `{folder.name}`.")
        chosen = validate_handle(handle) if handle else default_handle(folder)
        lock = _project_ask_lock(folder)
        if not lock.acquire(blocking=False):
            raise ProjectBusyError(f"An ask is running for {folder}; register it after the ask finishes.")
        try:
            backup_path, config_changes = _rewrite_project_yaml(
                folder, drop=list(drop_config_keys or []), updates=dict(set_config or {})
            )
            report = check_project(folder)
            if not report["ok"]:
                if backup_path:
                    shutil.copy2(backup_path, folder / "project.yaml")
                raise ProjectCheckError(f"{folder} did not pass the project check.", report)
            entry = self.registry.add(chosen, folder)
        finally:
            lock.release()
        return {
            "handle": chosen,
            "project_dir": entry["path"],
            "registered_at": entry["registered_at"],
            "config_backup_path": str(backup_path) if backup_path else "",
            "config_changes": config_changes,
            "check": report,
        }

    def upload_project(
        self,
        handle: str,
        *,
        config: ProjectConfig,
        design_records: list[dict[str, Any]] | None = None,
        design_csv: str | None = None,
        descriptor_tables: list[dict[str, Any]] | None = None,
        observations: list[dict[str, Any]] | None = None,
        observations_csv: str | None = None,
        observation_source: str = "historical",
        allow_duplicate_observations: bool = False,
        evidence_cards: list[dict[str, Any]] | None = None,
        evidence_jsonl: str | None = None,
        evidence_csv: str | None = None,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Create a project in the projects root from uploaded parts, all or nothing.

        The project is built in a hidden temporary folder: design space, descriptor
        tables, settings validation, observations, evidence cards, then the full project
        check. Only if every step passes is it moved into place; otherwise the temporary
        folder is removed and nothing changes. With `overwrite`, an existing project
        without observations or batches is replaced and kept in `_backups/`.
        """
        from chem_agent_bo.lab.evidence import parse_evidence_upload
        from chem_agent_bo.lab.project_check import check_project

        if self.projects_root is None:
            raise ValueError("No projects root configured.")
        handle = validate_handle(handle)
        if self.registry is not None and self.registry.resolve(handle) is not None:
            raise FileExistsError(f"`{handle}` is the handle of a registered project; choose another project id.")
        target = self.projects_root / handle
        if target.exists():
            if not overwrite:
                raise FileExistsError(f"Lab project already exists: {target}")
            existing = LabProject(target)
            if (existing.observations_path.exists() and existing.load_observations().rows) or list(
                target.glob("recommendations_round_*.json")
            ):
                raise FileExistsError(
                    f"Refusing to overwrite `{handle}`: it has observations or recommendation batches. "
                    "Change settings with PATCH /api/projects/{project_id}/config, or reset the project first."
                )

        design = DesignSpace.from_long_records(_table_rows(design_records, design_csv, name="design space"))
        descriptor_reports = []
        for index, table in enumerate(descriptor_tables or [], start=1):
            try:
                design, report = design.with_descriptor_table(
                    str(table.get("variable") or ""),
                    _table_rows(table.get("rows"), table.get("csv"), name=f"descriptor table {index}"),
                    value_column=str(table.get("value_column") or ""),
                    aliases=dict(table.get("aliases") or {}),
                    replace=bool(table.get("replace", False)),
                )
            except DescriptorTableError as exc:
                exc.report["table_index"] = index
                raise
            descriptor_reports.append(report)
        cards = None
        if evidence_cards or evidence_jsonl or evidence_csv:
            for text, name in ((evidence_jsonl, "evidence JSONL"), (evidence_csv, "evidence CSV")):
                _check_upload_size(text, name)
            cards = parse_evidence_upload(cards=evidence_cards, jsonl=evidence_jsonl, csv_text=evidence_csv)
        observation_rows = (
            _table_rows(observations, observations_csv, name="observations")
            if observations or str(observations_csv or "").strip()
            else []
        )

        config = replace(config, project_id=config.project_id or handle).normalized()
        if cards is not None and not config.evidence_file.lower().endswith(".jsonl"):
            config = replace(config, evidence_file="evidence_cards.jsonl")
        self.projects_root.mkdir(parents=True, exist_ok=True)
        temp = self.projects_root / f".upload-{handle}-{uuid.uuid4().hex[:8]}"
        try:
            _validate_project_config(config, project_dir=temp)
            project = LabProject.create(temp, config=config, design_space=design)
            imported = None
            if observation_rows:
                imported = LabBOService().import_observations(
                    temp,
                    rows=observation_rows,
                    source=observation_source or "historical",
                    allow_duplicates=allow_duplicate_observations,
                )
            if cards is not None:
                EvidenceStore(cards).write_jsonl(project.evidence_path)
            report = check_project(temp)
            if not report["ok"]:
                raise ProjectCheckError("The uploaded project did not pass the project check.", report)
            backup_path = ""
            if target.exists():
                backup = _unique_backup_dir(
                    self.projects_root / "_backups" / f"{handle}_replaced_{_timestamp_for_path()}"
                )
                backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(target), str(backup))
                backup_path = str(backup)
            os.replace(temp, target)
        finally:
            if temp.exists():
                shutil.rmtree(temp, ignore_errors=True)
        return {
            **self.project_summary(handle),
            "check": {**report, "project_dir": str(target)},
            "descriptor_tables": descriptor_reports,
            "observations_import": (
                {key: imported[key] for key in ("imported_count", "skipped_count", "skipped")} if imported else None
            ),
            "evidence_card_count": len(cards) if cards is not None else 0,
            "replaced_backup_path": backup_path,
        }

    def add_descriptor_table(
        self,
        project_id_or_dir: str | Path,
        *,
        variable: str,
        value_column: str,
        rows: list[dict[str, Any]] | None = None,
        csv_text: str | None = None,
        aliases: dict[str, str] | None = None,
        replace: bool = False,
    ) -> dict[str, Any]:
        """Attach a descriptor table (one row per option) to a variable of a project's design space.

        The old design_space.csv is backed up to `_backups/`; nothing is written if any
        option is left without descriptors (see DesignSpace.with_descriptor_table).
        """
        table = _table_rows(rows, csv_text, name="descriptor table")
        project = LabProject(self.project_path(project_id_or_dir))
        if not project.config_path.exists():
            raise FileNotFoundError(f"No project `{project_id_or_dir}`.")
        lock = _project_ask_lock(project.project_dir)
        if not lock.acquire(blocking=False):
            raise ProjectBusyError(
                f"An ask is running for project `{project.project_dir.name}`; "
                "change its descriptors after the ask finishes."
            )
        try:
            updated, report = project.load_design_space().with_descriptor_table(
                variable, table, value_column=value_column, aliases=aliases, replace=replace
            )
            backup_dir = _unique_backup_dir(
                project.project_dir.parent / "_backups" / f"{project.project_dir.name}_design_{_timestamp_for_path()}"
            )
            backup_dir.mkdir(parents=True)
            shutil.copy2(project.design_space_path, backup_dir / "design_space.csv")
            updated.write_csv(project.design_space_path)
        finally:
            lock.release()
        return {
            "handle": self.handle_for(project.project_dir),
            "report": report,
            "backup_path": str(backup_dir / "design_space.csv"),
            "descriptor_eligibility": updated.planner_descriptor_eligibility(),
        }

    def import_evidence(
        self,
        project_id_or_dir: str | Path,
        *,
        cards: list[dict[str, Any]] | None = None,
        jsonl: str | None = None,
        csv_text: str | None = None,
        mode: str = "append",
    ) -> dict[str, Any]:
        """Add (`append`) or swap in (`replace`) evidence cards, validated strictly.

        The old evidence file is backed up. A project whose evidence file is a CSV is
        converted to `evidence_cards.jsonl` (project.yaml is backed up too).
        """
        from chem_agent_bo.lab.evidence import EvidenceImportError, parse_evidence_upload

        mode = str(mode or "append").strip().lower()
        if mode not in {"append", "replace"}:
            raise ValueError(f"mode must be `append` or `replace`; got `{mode}`.")
        for text, name in ((jsonl, "evidence JSONL"), (csv_text, "evidence CSV")):
            _check_upload_size(text, name)
        status_notes: list[str] = []
        new_cards = parse_evidence_upload(cards=cards, jsonl=jsonl, csv_text=csv_text, notes=status_notes)
        project = LabProject(self.project_path(project_id_or_dir))
        if not project.config_path.exists():
            raise FileNotFoundError(f"No project `{project_id_or_dir}`.")
        with _project_lock_or_busy(project.project_dir, "import evidence"):
            config = project.load_config()
            old_path = project.evidence_path
            existing = EvidenceStore.load(old_path).cards if old_path.exists() else []
            if mode == "append":
                taken = {card.card_id for card in existing}
                clashes = sorted(card.card_id for card in new_cards if card.card_id in taken)
                if clashes:
                    raise EvidenceImportError(
                        f"{len(clashes)} card_id(s) already exist in the project; nothing was imported.",
                        [f"card_id `{card_id}` already exists." for card_id in clashes],
                    )
            cards_out = (existing if mode == "append" else []) + new_cards
            backup_dir, converted_from = _write_evidence_cards(project, config, cards_out)
        return {
            "handle": self.handle_for(project.project_dir),
            "mode": mode,
            "imported_count": len(new_cards),
            "card_count": len(cards_out),
            "card_ids": [card.card_id for card in new_cards],
            "evidence_file": project.load_config().evidence_file,
            "converted_from": converted_from,
            "backup_dir": str(backup_dir),
            **({"status_notes": status_notes} if status_notes else {}),
        }

    def remove_evidence(self, project_id_or_dir: str | Path, *, card_ids: list[str] | None) -> dict[str, Any]:
        """Remove cards by card_id, e.g. to undo an accepted review sheet exactly (cards added since are kept),
        including back to a project with no cards at all. The old evidence file is backed up, and the removed
        cards come back whole in `removed_cards`."""
        items = [card_ids] if isinstance(card_ids, str) else list(card_ids or [])
        wanted = list(dict.fromkeys(str(item).strip() for item in items if str(item).strip()))
        if not wanted:
            raise ValueError("Give the card_ids to remove.")
        project = LabProject(self.project_path(project_id_or_dir))
        if not project.config_path.exists():
            raise FileNotFoundError(f"No project `{project_id_or_dir}`.")
        with _project_lock_or_busy(project.project_dir, "remove evidence"):
            config = project.load_config()
            existing = EvidenceStore.load(project.evidence_path).cards if project.evidence_path.exists() else []
            present = {card.card_id for card in existing}
            removed = [card_id for card_id in wanted if card_id in present]
            if not removed:
                raise ValueError(f"None of these card_ids is in the project: {', '.join(wanted[:10])}.")
            kept = [card for card in existing if card.card_id not in set(removed)]
            gone = [asdict(card) for card in existing if card.card_id in set(removed)]
            backup_dir, converted_from = _write_evidence_cards(project, config, kept)
        return {
            "handle": self.handle_for(project.project_dir),
            "removed": removed,
            "removed_count": len(removed),
            "removed_cards": gone,  # every field, so a caller can put them back with an append import
            "not_found": [card_id for card_id in wanted if card_id not in present],
            "card_count": len(kept),
            "evidence_file": project.load_config().evidence_file,
            "converted_from": converted_from,
            "backup_dir": str(backup_dir),
        }

    def accept_evidence_sheet(
        self, project_id_or_dir: str | Path, *, sheet_path: str | Path | None = None
    ) -> dict[str, Any]:
        """Import the rows a chemist marked `accept` in the review sheet.

        Each accepted row is re-checked against its paper first (an edited quote must still be
        in the text). Any problem stops everything; then the cards go through `import_evidence`,
        which validates strictly, takes the project lock and backs up the old evidence file.
        """
        from chem_agent_bo.lab.literature import cards_from_sheet, log_accepted

        project_dir = self.project_path(project_id_or_dir)
        parsed = cards_from_sheet(project_dir, sheet_path)
        summary = {key: parsed[key] for key in ("accepted", "rejected", "undecided", "sheet_path", "restored_cells")}
        if not parsed["cards"]:
            return {**summary, "imported_count": 0, "card_ids": []}
        result = self.import_evidence(project_id_or_dir, cards=parsed["cards"], mode="append")
        log_accepted(project_dir, parsed["cards"], sheet_path=parsed["sheet_path"], backup_dir=result["backup_dir"])
        return {**summary, **result, "card_ids": [card["card_id"] for card in parsed["cards"]]}

    # --- Evidence cards from papers, for callers that cannot reach the project folder ---------------
    # The CLI's evidence-prepare / -verify / -sheet / -accept over HTTP (FounDryClaw's trace-collab tool):
    # papers, drafts and sheets travel as content; the work files stay in <project>/evidence_work/ as with
    # the CLI, and only accepted rows of a reviewed sheet ever reach the project's evidence file.

    def _evidence_project(self, project_id_or_dir: str | Path) -> LabProject:
        project = LabProject(self.project_path(project_id_or_dir))
        if not project.config_path.exists():
            raise FileNotFoundError(f"No project `{project_id_or_dir}`.")
        return project

    def add_evidence_papers(self, project_id_or_dir: str | Path, *, papers: list[dict[str, Any]] | None) -> dict[str, Any]:
        """Store uploaded PDFs ({name, content_b64}) in evidence_work/pdfs/ and prepare their text and packets.

        A paper already added (same content, whatever its name) is not added again; its record comes back
        with `already_added: true`.
        """
        from chem_agent_bo.lab import literature

        items = list(papers or [])
        if not items:
            raise ValueError("Give at least one paper as {name, content_b64}.")
        if len(items) > MAX_EVIDENCE_PAPERS:
            raise ValueError(f"At most {MAX_EVIDENCE_PAPERS} papers per request; got {len(items)}.")
        decoded: list[tuple[str, bytes]] = []
        for index, item in enumerate(items, start=1):
            if not isinstance(item, dict):
                raise ValueError(f"Paper {index} must be an object with name and content_b64.")
            name = _paper_file_name(item.get("name"), index)
            raw = item.get("content_b64")
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError(f"{name}: content_b64 is empty.")
            try:
                content = base64.b64decode(raw, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise ValueError(f"{name}: content_b64 is not valid base64.") from exc
            if len(content) > MAX_UPLOAD_PART_BYTES:
                raise ValueError(f"{name} is larger than {MAX_UPLOAD_PART_BYTES // (1024 * 1024)} MB.")
            if not content.startswith(b"%PDF-"):
                raise ValueError(f"{name} is not a PDF file.")
            decoded.append((name, content))
        literature.find_pdftotext()  # a clear error before anything is stored
        project = self._evidence_project(project_id_or_dir)
        with _project_lock_or_busy(project.project_dir, "add papers"):
            pdf_dir = literature.work_dir(project.project_dir) / "pdfs"
            pdf_dir.mkdir(parents=True, exist_ok=True)
            known = {
                str(record["sha256"]): record
                for record in literature.read_manifest(project.project_dir)
                if record.get("sha256")
            }
            results: list[dict[str, Any] | None] = []
            pending: list[tuple[int, Path]] = []
            stored: dict[str, Path] = {}
            for name, content in decoded:
                sha = hashlib.sha256(content).hexdigest()
                if sha in known:
                    results.append({**_slim_paper_record(known[sha]), "already_added": True})
                    continue
                if sha in stored:  # the same paper twice in one request
                    results.append({"file": name, "status": "duplicate", "note": f"Same content as {stored[sha].name}."})
                    continue
                target = pdf_dir / name
                if target.exists() and literature.file_sha256(target) != sha:
                    target = pdf_dir / f"{target.stem}_{sha[:8]}{target.suffix}"
                target.write_bytes(content)
                stored[sha] = target
                pending.append((len(results), target))
                results.append(None)
            if pending:
                prepared = literature.prepare_sources(project.project_dir, [path for _, path in pending])
                for (position, _), record in zip(pending, prepared["sources"]):
                    results[position] = _slim_paper_record(record)
            else:
                literature.write_context(project.project_dir)
        papers_out = [item for item in results if item is not None]
        return {
            "handle": self.handle_for(project.project_dir),
            "papers": papers_out,
            "ready_count": sum(1 for item in papers_out if item.get("status") == "ready"),
        }

    def evidence_packets(self, project_id_or_dir: str | Path, *, source_id: str) -> dict[str, Any]:
        """The project's context.json and the reading packets of one prepared paper."""
        from chem_agent_bo.lab import literature

        project = self._evidence_project(project_id_or_dir)
        base = literature.work_dir(project.project_dir)
        wanted = str(source_id or "").strip()
        if not wanted:
            raise ValueError("source_id is required.")
        record = {item["source_id"]: item for item in literature.read_manifest(project.project_dir)}.get(wanted)
        if record is None:
            raise FileNotFoundError(f"No paper `{wanted}` in this project's evidence work; add the paper first.")
        if record.get("status") != "ready":
            raise ValueError(f"Paper `{wanted}` has status {record.get('status')} and no packets. {record.get('note') or ''}".strip())
        context_path = base / "context.json"
        if not context_path.exists():
            raise literature.LiteratureError("No evidence_work/context.json; add the papers again.")
        packets = []
        for name in record.get("packets") or []:
            path = base / "packets" / name
            if not path.exists():
                raise literature.LiteratureError(f"Packet {name} is missing; add the paper again.")
            packets.append({"name": name, "text": path.read_text(encoding="utf-8")})
        return {
            "handle": self.handle_for(project.project_dir),
            **_slim_paper_record(record),
            "context": json.loads(context_path.read_text(encoding="utf-8")),
            "packets": packets,
        }

    def evidence_digests(self, project_id_or_dir: str | Path, *, source_ids: Any = None) -> dict[str, Any]:
        """The project's context.json and the digest of each ready paper (all of them, or the source_ids / labels
        given): abstract, table rows and notes, condition and yield sentences, at most about 9000 characters each.
        A digest is what a drafter reads instead of the whole paper, so many papers fit in one go."""
        from chem_agent_bo.lab import literature

        project = self._evidence_project(project_id_or_dir)
        base = literature.work_dir(project.project_dir)
        context_path = base / "context.json"
        if not context_path.exists():
            raise literature.LiteratureError("No papers have been added to this project yet; add papers first.")
        wanted = source_ids.split(",") if isinstance(source_ids, str) else list(source_ids or [])
        wanted = [str(item).strip() for item in wanted if str(item).strip()]
        records = literature.read_manifest(project.project_dir)
        if wanted:
            chosen, missing = [], []
            for value in wanted:
                record = literature.find_source(project.project_dir, value)
                if record is None:
                    missing.append(value)
                elif record["source_id"] not in {item["source_id"] for item in chosen}:
                    chosen.append(record)
            if missing:
                raise FileNotFoundError(f"No paper {', '.join(f'`{item}`' for item in missing)} in this project's "
                                        "evidence work; add the paper first.")
            records = chosen
        progress = literature.drafting_progress(project.project_dir)
        papers = []
        for record in records:
            item = {key: value for key, value in _slim_paper_record(record).items() if key != "packets"}
            item["drafting"] = progress.get(record["source_id"], "not_drafted")
            if record.get("status") == "ready":
                item["digest"] = literature.paper_digest_text(project.project_dir, record["source_id"])
            papers.append(item)
        return {
            "handle": self.handle_for(project.project_dir),
            "context": json.loads(context_path.read_text(encoding="utf-8")),
            "papers": papers,
        }

    def evidence_page(self, project_id_or_dir: str | Path, *, source_id: str, page: Any) -> dict[str, Any]:
        """Every table row and sentence of one page of a paper (by source_id or label), for what a digest leaves out."""
        from chem_agent_bo.lab import literature

        project = self._evidence_project(project_id_or_dir)
        record = literature.find_source(project.project_dir, source_id)
        if record is None:
            raise FileNotFoundError(f"No paper `{source_id}` in this project's evidence work; add the paper first.")
        if record.get("status") != "ready":
            raise ValueError(f"Paper `{source_id}` has status {record.get('status')} and no text.")
        try:
            number = int(page)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"page must be a page number, not `{page}`.") from exc
        return {
            "handle": self.handle_for(project.project_dir),
            "source_id": record["source_id"],
            "label": record.get("label"),
            "page": number,
            "text": literature.paper_page_view(project.project_dir, record["source_id"], number),
        }

    def submit_evidence_drafts(
        self,
        project_id_or_dir: str | Path,
        *,
        jsonl: str | None,
        name: str = "drafts",
        mode: str = "replace",
    ) -> dict[str, Any]:
        """Write drafted findings to evidence_work/drafts/<name>.jsonl and check every draft against the papers."""
        from chem_agent_bo.lab import literature

        mode = str(mode or "replace").strip().lower()
        if mode not in {"replace", "append"}:
            raise ValueError(f"mode must be `replace` or `append`; got `{mode}`.")
        text = str(jsonl or "").lstrip("﻿").replace("\r\n", "\n")
        if not text.strip():
            raise ValueError("The drafts JSONL is empty.")
        _check_upload_size(text, "drafts JSONL")
        project = self._evidence_project(project_id_or_dir)
        base = literature.work_dir(project.project_dir)
        if not (base / "context.json").exists():
            raise literature.LiteratureError("No papers have been added to this project yet; add papers first.")
        with _project_lock_or_busy(project.project_dir, "check drafts"):
            drafts_dir = base / "drafts"
            drafts_dir.mkdir(parents=True, exist_ok=True)
            path = drafts_dir / f"{literature.slug(name or 'drafts')}.jsonl"
            body = text if text.endswith("\n") else text + "\n"
            if mode == "append" and path.exists():
                existing = path.read_text(encoding="utf-8-sig")
                body = (existing if not existing or existing.endswith("\n") else existing + "\n") + body
            path.write_text(body, encoding="utf-8")
            report = literature.verify_drafts(project.project_dir)
        return {"handle": self.handle_for(project.project_dir), "drafts_file": path.name, "mode": mode, **report}

    def build_evidence_sheet(self, project_id_or_dir: str | Path, *, force: bool = False) -> dict[str, Any]:
        """Build review_sheet.csv from the drafts that passed and return its text."""
        from chem_agent_bo.lab import literature

        project = self._evidence_project(project_id_or_dir)
        with _project_lock_or_busy(project.project_dir, "build the review sheet"):
            result = literature.build_sheet(project.project_dir, force=force)
            csv_text = Path(result["sheet_path"]).read_text(encoding="utf-8-sig")
        return {
            "handle": self.handle_for(project.project_dir),
            "sheet_file": Path(result["sheet_path"]).name,
            "csv": csv_text,
            **{key: result[key] for key in ("row_count", "skipped", "with_checks")},
        }

    def accept_uploaded_evidence_sheet(self, project_id_or_dir: str | Path, *, sheet_csv: str | None) -> dict[str, Any]:
        """Keep the filled-in sheet as evidence_work/review_sheet_uploaded_<time>.csv and import its accepted rows."""
        from chem_agent_bo.lab import literature

        text = str(sheet_csv or "").lstrip("﻿")
        if not text.strip():
            raise ValueError("The review sheet is empty.")
        _check_upload_size(text, "review sheet")
        project = self._evidence_project(project_id_or_dir)
        base = literature.work_dir(project.project_dir)
        if not (base / "context.json").exists():
            raise literature.LiteratureError("No papers have been added to this project yet, so no sheet can be accepted.")
        with _project_lock_or_busy(project.project_dir, "accept the review sheet"):
            path = _unique_file(base / f"review_sheet_uploaded_{_timestamp_for_path()}.csv")
            with path.open("w", encoding="utf-8-sig", newline="") as handle:
                handle.write(text)
        # Not under the lock: accept_evidence_sheet imports through import_evidence, which takes it.
        result = self.accept_evidence_sheet(project_id_or_dir, sheet_path=path)
        return {**result, "uploaded_sheet": path.name}

    def evidence_work_status(self, project_id_or_dir: str | Path) -> dict[str, Any]:
        """Where the paper-to-card work of a project stands: papers, drafts, last check, sheet, accepted cards."""
        from chem_agent_bo.lab import literature

        project = self._evidence_project(project_id_or_dir)
        base = literature.work_dir(project.project_dir)
        progress = literature.drafting_progress(project.project_dir) if (base / "drafts").is_dir() else {}
        papers = [
            {key: value for key, value in _slim_paper_record(record).items() if key != "packets"}
            | {"packet_count": len(record.get("packets") or []),
               "drafting": progress.get(record["source_id"], "not_drafted")}
            for record in literature.read_manifest(project.project_dir)
        ]
        drafts = [
            {"file": path.name, "lines": sum(1 for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip())}
            for path in sorted((base / "drafts").glob("*.jsonl"))
        ]
        verified_records = literature._read_jsonl(base / "verified.jsonl")
        verified = None
        if verified_records:
            verified = {"checked": len(verified_records)}
            for status in ("ok", "rejected", "duplicate", "skipped"):
                verified[status] = sum(1 for item in verified_records if item.get("status") == status)
        # The chemist's decisions are in the sheet they uploaded, not in the one TRACE built; a sheet built after
        # the last upload starts a new round, so its (empty) decisions are the current ones.
        uploads = sorted(base.glob("review_sheet_uploaded_*.csv"), key=lambda path: (path.stat().st_mtime, path.name))
        built = base / literature.SHEET_NAME
        current = uploads[-1] if uploads else None
        if built.exists() and (current is None or built.stat().st_mtime > current.stat().st_mtime):
            current = built
        sheet = None
        if current is not None:
            decisions = [str(row.get("decision") or "").strip().lower() for row in literature._read_sheet_rows(current)]
            accept, reject = decisions.count("accept"), decisions.count("reject")
            sheet = {
                "file": current.name,
                "rows": len(decisions),
                "accept": accept,
                "reject": reject,
                "undecided": len(decisions) - accept - reject,
            }
        # accepted.jsonl logs every accepted card; a card later removed (an undo, a replace) is no longer counted.
        logged = {str(item.get("card_id")) for item in literature._read_jsonl(base / "accepted.jsonl")}
        in_project = {card.card_id for card in EvidenceStore.load(project.evidence_path).cards}
        return {
            "handle": self.handle_for(project.project_dir),
            "started": (base / "context.json").exists(),
            "papers": papers,
            # Ready papers with no draft line yet (in the order they were added): what "continue" drafts next.
            "not_drafted": [paper.get("label") or paper["source_id"] for paper in papers
                            if paper.get("status") == "ready" and paper["drafting"] == "not_drafted"],
            "drafts": drafts,
            "verified": verified,
            "sheet": sheet,
            "uploaded_sheets": [path.name for path in uploads],
            "accepted_cards": len(logged & in_project),
            "accepted_removed": len(logged - in_project),
        }

    def evidence_preview(self, project_id_or_dir: str | Path) -> dict[str, Any]:
        """Which evidence cards an ask would show the controller, and why the others never are."""
        project = LabProject(self.project_path(project_id_or_dir))
        config = project.load_config()
        design_space = project.load_design_space()
        # What the agent config allows: how many cards an ask retrieves, how many the decision
        # engine reads, and how much of each card's text reaches the prompt.
        top_k, read_items, card_chars, top_k_source = 5, 5, 400, "default"
        try:
            agent_config = _load_agentic_config(config.agent_config_path, project_dir=project.project_dir)
            top_k = int(agent_config.orchestrator.knowledge_top_k or 5)
            read_items = int(agent_config.prompt.decision_engine_knowledge_max_items)
            card_chars = int(agent_config.prompt.decision_engine_knowledge_max_chars)
            top_k_source = "agent config"
        except (FileNotFoundError, ValueError, OSError, TypeError, AttributeError):
            pass
        store = EvidenceStore.load(project.evidence_path)
        preview = retrieval_preview(
            store,
            variables=design_space.variable_names,
            reaction_scope=config.reaction_scope,
            top_k=top_k,
            selection=config.evidence_selection,
        )
        by_id = {card.card_id: card for card in store.cards}
        for group in ("retrieved", "not_shown", "never_retrieved"):
            for item in preview[group]:
                card = by_id[item["card_id"]]
                item["source"] = card.source[:160]
                item["reaction_scope"] = card.reaction_scope
        # The text of a retrieved card as the decision engine passes it on: cut at card_chars, and
        # only the first read_items cards are read at all.
        for item in preview["retrieved"]:
            content = LabEvidenceProvider._card_to_unit(by_id[item["card_id"]], rank=item["rank"])["content"]
            item["prompt_text"] = content[:card_chars] + ("..." if len(content) > card_chars else "")
            item["hidden_chars"] = max(0, len(content) - card_chars)
            item["read_by_agent"] = item["rank"] <= read_items
        return {
            "handle": self.handle_for(project.project_dir),
            "reaction_scope": config.reaction_scope,
            "target_nodes": list(LAB_EVIDENCE_TARGET_NODES),
            "top_k_source": top_k_source,
            "prompt_card_chars": card_chars,
            "prompt_max_items": read_items,
            "warnings": _evidence_preview_warnings(
                preview,
                selection=config.evidence_selection,
                variables=design_space.variable_names,
                top_k=top_k,
                read_items=read_items,
                summaries={item["card_id"]: by_id[item["card_id"]].summary for item in preview["retrieved"]},
            ),
            **preview,
        }

    def unregister_project(self, handle: str) -> dict[str, Any]:
        """Forget a registered project; its folder and files are left untouched."""
        if self.registry is None:
            raise ValueError("No projects root configured, so there is no registry.")
        entry = self.registry.remove(handle)
        return {"handle": handle, "project_dir": entry.get("path", ""), "files_changed": False}

    def delete_project(self, handle: str) -> dict[str, Any]:
        """Remove a project that lives in the projects root: its folder moves to `_backups/`.

        A registered (in-place) project is not deleted here: its files belong to whoever
        registered it, so the caller is pointed at `/registration` instead.
        """
        if self.projects_root is None:
            raise ValueError("No projects root configured.")
        handle = validate_handle(handle)
        if self.registry is not None and self.registry.resolve(handle) is not None:
            raise ValueError(
                f"`{handle}` is a registered project whose files live outside the projects root; "
                f"unregister it with DELETE /api/projects/{handle}/registration instead."
            )
        folder = self.projects_root / handle
        if not (folder / "project.yaml").exists():
            raise FileNotFoundError(f"No project `{handle}` in the projects root.")
        with _project_lock_or_busy(folder, "delete the project"):
            backup_dir = _unique_backup_dir(
                self.projects_root / "_backups" / f"deleted_{handle}_{_timestamp_for_path()}"
            )
            backup_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(folder), str(backup_dir))
        return {"handle": handle, "deleted": True, "backup_dir": str(backup_dir)}

    def remove_all_projects(
        self,
        *,
        keep: list[str] | None = None,
        dry_run: bool = True,
        purge: bool = False,
    ) -> dict[str, Any]:
        """Administrator clean-up: remove every project of the projects root at once.

        Projects in the root move to `_backups/remove_all_<time>/` (deleted outright with
        `purge`); registered projects are only unregistered, their files are not touched;
        anything else in the root is listed and left alone. All or nothing: when any project
        has an ask running, nothing changes. `dry_run` (the default) only lists.
        """
        if self.projects_root is None or self.registry is None:
            raise ValueError("No projects root configured.")
        keep_set = {str(name) for name in (keep or [])}
        root = self.projects_root
        native: list[Path] = []
        skipped: list[str] = []
        if root.exists():
            for path in sorted(root.iterdir()):
                if path.name == "_backups" or path.name == REGISTRY_FILENAME or path.name.startswith("."):
                    continue
                if path.is_dir() and (path / "project.yaml").exists():
                    native.append(path)
                else:
                    skipped.append(path.name)
        registered = self.registry.entries()

        def _size(folder: Path) -> int:
            return sum(item.stat().st_size for item in folder.rglob("*") if item.is_file())

        removed = [{"handle": path.name, "bytes": _size(path)} for path in native if path.name not in keep_set]
        unregistered = [{"handle": handle, "project_dir": entry.get("path", "")}
                        for handle, entry in registered.items() if handle not in keep_set]
        kept = sorted(keep_set & ({path.name for path in native} | set(registered)))
        result: dict[str, Any] = {
            "dry_run": bool(dry_run), "purge": bool(purge), "removed": removed,
            "unregistered": unregistered, "kept": kept, "skipped": skipped, "backup_dir": "",
        }
        if dry_run:
            return result

        targets = [path for path in native if path.name not in keep_set]
        locked: list[threading.Lock] = []
        busy: list[str] = []
        lock_dirs = [*targets, *(Path(str(entry.get("path") or "")) for handle, entry in registered.items()
                                 if handle not in keep_set and entry.get("path"))]
        try:
            for folder in lock_dirs:
                lock = _project_ask_lock(folder)
                if lock.acquire(blocking=False):
                    locked.append(lock)
                else:
                    busy.append(folder.name)
            if busy:
                raise ProjectBusyError(
                    f"An ask is running for {', '.join(sorted(busy))}; nothing was removed. Try again after it finishes."
                )
            if targets and not purge:
                backup_dir = _unique_backup_dir(root / "_backups" / f"remove_all_{_timestamp_for_path()}")
                backup_dir.mkdir(parents=True)
                for folder in targets:
                    shutil.move(str(folder), str(backup_dir / folder.name))
                result["backup_dir"] = str(backup_dir)
            elif targets:
                for folder in targets:
                    shutil.rmtree(folder)
            for item in unregistered:
                self.registry.remove(item["handle"])
        finally:
            for lock in locked:
                lock.release()
        return result

    def project_summary(self, project_id_or_dir: str | Path) -> dict[str, Any]:
        project_dir = self.project_path(project_id_or_dir)
        return {
            **LabProject(project_dir).summary(),
            "handle": self.handle_for(project_dir),
            "project_dir": str(project_dir),
        }

    def create_project(
        self,
        project_id_or_dir: str | Path,
        *,
        config: ProjectConfig,
        design_space: DesignSpace,
        overwrite: bool = False,
    ) -> LabProject:
        if self.registry is not None and not Path(project_id_or_dir).is_absolute():
            registered = self.registry.resolve(str(project_id_or_dir))
            if registered is not None:
                raise FileExistsError(
                    f"`{project_id_or_dir}` is the handle of a registered project ({registered}); "
                    "choose another project id."
                )
        return LabProject.create(
            self.project_path(project_id_or_dir),
            config=config,
            design_space=design_space,
            overwrite=overwrite,
        )

    def reset_project(
        self,
        project_id_or_dir: str | Path,
        *,
        backup: bool = True,
        keep_historical: bool = False,
    ) -> dict[str, Any]:
        """Reset run state for one lab project while preserving its setup files.

        This is intended for local debugging. It keeps `project.yaml`,
        `design_space.csv`, and evidence cards, clears recommendations,
        traces, and local third-party logs, and can optionally preserve
        rows with `source=historical`.
        """

        project = LabProject(self.project_path(project_id_or_dir))
        config = project.load_config()
        _ = project.load_design_space()
        backup_dir: Path | None = None
        if backup:
            backup_root = project.project_dir.parent / "_backups"
            backup_root.mkdir(parents=True, exist_ok=True)
            backup_dir = _unique_backup_dir(
                backup_root / f"{config.project_id}_reset_{_timestamp_for_path()}"
            )
            shutil.copytree(project.project_dir, backup_dir)

        removed_files: list[str] = []
        for pattern in (
            "recommendations_round_*.csv",
            "recommendations_round_*.json",
            "trace_round_*.jsonl",
        ):
            for path in project.project_dir.glob(pattern):
                if path.is_file():
                    removed_files.append(str(path))
                    path.unlink()

        observations = project.load_observations()
        kept_rows = observations.historical_rows() if keep_historical else []
        project.write_observations(ObservationTable(kept_rows))
        log_path = project.project_dir / "logs" / "third_party.log"
        if log_path.exists():
            log_path.write_text("", encoding="utf-8")
        return {
            "project_id": config.project_id,
            "backup_dir": "" if backup_dir is None else str(backup_dir),
            "removed_files": removed_files,
            "cleared_observations": len(observations.rows) - len(kept_rows) > 0,
            "keep_historical": bool(keep_historical),
            "preserved_historical_observation_count": len(kept_rows),
            "removed_observation_count": len(observations.rows) - len(kept_rows),
            "summary": LabProject(project.project_dir).summary(),
            "preserved_files": [
                str(project.config_path),
                str(project.design_space_path),
                str(project.evidence_path),
            ],
        }

    def ask(
        self,
        project_id_or_dir: str | Path,
        *,
        batch_size: int | None = None,
        planner_name: str | None = None,
        controller_mode: str | None = None,
        agent_config_path: str | None = None,
        planner_use_descriptors: bool | None = None,
        llm: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Generate the next recommendation batch; one ask per project at a time.

        `llm` ({api_key, base_url?, model?}) runs the agentic steps on the caller's own LLM key instead of
        the server's OPENAI_API_KEY; it is used for this request only and never written anywhere."""
        llm = _normalize_llm(llm)
        project = LabProject(self.project_path(project_id_or_dir))
        lock = _project_ask_lock(project.project_dir)
        if not lock.acquire(blocking=False):
            raise ProjectBusyError(
                f"An ask is already running for project `{project.project_dir.name}`; "
                "wait for it to finish before requesting another batch."
            )
        try:
            return self._ask_unlocked(
                project,
                batch_size=batch_size,
                planner_name=planner_name,
                controller_mode=controller_mode,
                agent_config_path=agent_config_path,
                planner_use_descriptors=planner_use_descriptors,
                llm=llm,
            )
        finally:
            lock.release()

    def _ask_unlocked(
        self,
        project: LabProject,
        *,
        batch_size: int | None,
        planner_name: str | None,
        controller_mode: str | None,
        agent_config_path: str | None,
        planner_use_descriptors: bool | None,
        llm: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        config = project.load_config()
        design_space = project.load_design_space()
        observations = project.load_observations()
        active_variables = design_space.variable_names
        condition_variables = design_space.condition_names
        effective_batch_size = max(1, int(batch_size or config.batch_size))
        effective_planner_name = str(planner_name or config.planner_name).strip().lower()
        effective_controller_mode = str(
            controller_mode or config.controller_mode or "agentic"
        ).strip().lower()
        if effective_controller_mode not in {"agentic", "bo_only"}:
            raise ValueError(
                "Lab controller_mode must be `agentic` or `bo_only`; "
                f"got `{effective_controller_mode}`."
            )
        if effective_planner_name not in LAB_SUPPORTED_PLANNERS:
            raise ValueError(
                f"Lab mode supports {sorted(LAB_SUPPORTED_PLANNERS)} in the first release; "
                f"got `{effective_planner_name}`."
            )
        # Atlas from project.yaml on a large space may take many minutes or never finish: this ask
        # runs chunked_gp instead and says so. An ask that names atlas explicitly keeps it.
        planner_switched: dict[str, Any] | None = None
        if not planner_name and effective_planner_name == "atlas":
            combinations = _estimated_design_space_size(design_space)
            if combinations is not None and combinations > ATLAS_LARGE_SPACE:
                effective_planner_name = "chunked_gp"
                planner_switched = {
                    "from": "atlas",
                    "to": "chunked_gp",
                    "combinations": combinations,
                    "message": (
                        f"project.yaml asks for Atlas, which can take many minutes or not finish on "
                        f"{combinations:,} combinations; this round used chunked_gp. Set planner_name: "
                        "chunked_gp to make it permanent, or pass planner_name atlas to force Atlas."
                    ),
                }
        requested_planner_descriptors = (
            bool(config.planner_use_descriptors)
            if planner_use_descriptors is None
            else bool(planner_use_descriptors)
        )
        descriptor_eligibility = design_space.planner_descriptor_eligibility(
            variable_names=active_variables,
        )
        effective_planner_descriptors = (
            requested_planner_descriptors
            and effective_planner_name in LAB_DESCRIPTOR_PLANNERS
            and bool(descriptor_eligibility.get("eligible"))
        )
        if requested_planner_descriptors and effective_planner_name in LAB_DESCRIPTOR_PLANNERS:
            descriptor_error = _descriptor_ineligibility_error(descriptor_eligibility)
            if descriptor_error:
                raise ValueError(descriptor_error)

        param_space = design_space.param_space(
            include_descriptors=effective_planner_descriptors,
        )
        value_space = _value_space(config.objective_name)
        campaign = _campaign_from_observations(
            observations=observations,
            design_space=design_space,
            param_space=param_space,
            value_space=value_space,
            variable_names=active_variables,
            objective_name=config.objective_name,
        )
        # Failed and skipped conditions are excluded too (unless repeat_failed_conditions), so a
        # condition that failed is not proposed again round after round.
        banned_keys = _observation_candidate_keys(
            observations, design_space, active_variables,
            include_failed=not config.repeat_failed_conditions,
        )
        banned_keys.update(_pending_recommendation_keys(project, design_space, active_variables))
        constraints = (
            [_exclude_candidate_keys(active_variables, banned_keys, design_space=design_space)]
            if banned_keys
            else []
        )
        constraint_signature = f"lab_exclude:{len(banned_keys)}"
        round_id = project.next_round_id()
        candidate_pool_size = effective_batch_size
        agent_config: AgenticBOConfig | None = None
        if effective_controller_mode == "agentic":
            agent_config = _load_agentic_config(
                agent_config_path or config.agent_config_path,
                project_dir=project.project_dir,
            )
            candidate_pool_size = max(
                effective_batch_size,
                int(agent_config.orchestrator.shortlist_candidate_pool_size or 12),
                12,
            )
        finite_space_size = _estimated_design_space_size(design_space)
        if finite_space_size is not None:
            remaining = int(finite_space_size) - len(banned_keys)
            if remaining <= 0:
                raise RuntimeError(
                    "No feasible lab candidates remain after excluding completed, failed, "
                    "skipped and pending recommendations."
                )
            candidate_pool_size = min(candidate_pool_size, remaining)
            effective_batch_size = min(effective_batch_size, remaining)

        planner_error = ""
        requested_planner_name = effective_planner_name
        # Invalid options (e.g. a hand-edited project.yaml) fail the ask here with a
        # clear error instead of falling back to random candidates.
        planner_options = validate_planner_options(config.planner_options).get(effective_planner_name, {})
        third_party_log_path = project.project_dir / "logs" / "third_party.log"
        with capture_third_party_output(
            enabled=True,
            log_path=third_party_log_path,
            label=f"lab_planner_init:{round_id}:{effective_planner_name}",
        ):
            planner = build_planner(
                effective_planner_name,
                env=_LabPlannerEnv(goal=config.goal),
                init_budget=0,
                seed=config.seed,
                known_constraints=constraints,
                use_descriptors=effective_planner_descriptors,
                acquisition_type=config.acquisition_function,
                planner_options=planner_options,
            )
        try:
            with capture_third_party_output(
                enabled=True,
                log_path=third_party_log_path,
                label=f"lab_ask:{round_id}:{effective_planner_name}",
            ):
                raw_candidates = planner.suggest_shortlist(
                    observations=campaign.observations,
                    subspace=param_space,
                    shortlist_size=candidate_pool_size,
                    known_constraints=constraints,
                    known_constraints_signature=constraint_signature,
                )
        except Exception as exc:  # noqa: BLE001
            if effective_planner_name == "random":
                raise
            planner_error = f"{type(exc).__name__}: {exc}"
            if not config.allow_random_fallback:
                raise RuntimeError(
                    f"The {effective_planner_name} planner failed ({planner_error}); "
                    "no recommendations were written. Set `allow_random_fallback: true` "
                    "in project.yaml to accept random candidates instead."
                ) from exc
            with capture_third_party_output(
                enabled=True,
                log_path=third_party_log_path,
                label=f"lab_planner_init:{round_id}:random_fallback",
            ):
                fallback = build_planner(
                    "random",
                    env=_LabPlannerEnv(goal=config.goal),
                    init_budget=0,
                    seed=config.seed,
                    known_constraints=constraints,
                    use_descriptors=False,
                )
            with capture_third_party_output(
                enabled=True,
                log_path=third_party_log_path,
                label="lab_ask:fallback:random",
            ):
                fallback_param_space = design_space.param_space(include_descriptors=False)
                raw_candidates = fallback.suggest_shortlist(
                    observations=campaign.observations,
                    subspace=fallback_param_space,
                    shortlist_size=candidate_pool_size,
                    known_constraints=constraints,
                    known_constraints_signature=constraint_signature,
                )
            effective_planner_name = "random"
            effective_planner_descriptors = False
            param_space = fallback_param_space

        evidence_store = EvidenceStore.load(project.evidence_path)
        evidence_cards = evidence_store.applicable(
            variables=active_variables,
            reaction_scope=config.reaction_scope,
            target_nodes=list(LAB_EVIDENCE_TARGET_NODES),
            max_items=5,
            selection=config.evidence_selection,
        )
        created_at = _now_iso()
        candidate_pool = _candidate_pool_items(
            raw_candidates=raw_candidates,
            param_space=param_space,
            design_space=design_space,
            variable_names=active_variables,
            static_conditions=design_space.static_conditions(),
            max_items=candidate_pool_size,
            proposed_by=(
                None if planner_error else planner.planner_diagnostics().get("pick_acquisitions")
            ),
            estimates=(
                None if planner_error else planner.planner_diagnostics().get("pick_estimates")
            ),
        )
        candidate_pool = _attach_descriptor_context(
            candidate_pool=candidate_pool,
            design_space=design_space,
            variable_names=active_variables,
        )
        if effective_controller_mode == "agentic":
            assert agent_config is not None
            decision_engine = _build_decision_engine(agent_config, llm)
            runtime = _build_lab_controller_runtime(
                agent_config=agent_config,
                decision_engine=decision_engine,
                planner_name=effective_planner_name,
            )
            evidence_provider = LabEvidenceProvider(evidence_store)
            knowledge_units, knowledge_meta = evidence_provider.retrieve(
                variables=active_variables,
                reaction_scope=config.reaction_scope,
                target_nodes=list(LAB_EVIDENCE_TARGET_NODES),
                max_items=int(agent_config.orchestrator.knowledge_top_k or 5),
                selection=config.evidence_selection,
            )
            evidence_trace = {
                **knowledge_meta,
                "retrieved_units": knowledge_units,
            }
            decision = runtime.plan_batch(
                history=_history_from_observations(
                    observations=observations,
                    variable_names=active_variables,
                    objective_name=config.objective_name,
                    goal=config.goal,
                ),
                # The agent's prompts stay as they were: the model estimates go to the
                # recommendations (below), not to the shortlist the agent reads.
                candidate_pool=[
                    {key: value for key, value in item.items() if key != "model_estimate"}
                    for item in candidate_pool
                ],
                batch_size=effective_batch_size,
                search_space=param_space,
                search_space_meta=_lab_search_space_meta(
                    design_space,
                    planner_use_descriptors=effective_planner_descriptors,
                    planner_descriptor_eligibility=descriptor_eligibility,
                ),
                reaction_context=_lab_reaction_context(
                    config, observations=observations, variable_names=active_variables,
                ),
                goal=config.goal,
                objective_name=config.objective_name,
                iteration=len(project.load_batches()) + 1,
                observations=len(observations.completed_rows(config.objective_name)),
                total_budget=None,
                knowledge_units=knowledge_units,
                knowledge_meta=knowledge_meta,
                evidence_trace=evidence_trace,
            )
            recommendations, trace_records = _recommendations_from_decision(
                round_id=round_id,
                decision=decision,
                planner_name=effective_planner_name,
                planner_diagnostics=planner.planner_diagnostics(),
                planner_error=planner_error,
                created_at=created_at,
            )
        else:
            recommendations, trace_records = _bo_only_recommendations(
                round_id=round_id,
                candidate_pool=candidate_pool,
                batch_size=effective_batch_size,
                planner_name=effective_planner_name,
                planner_diagnostics=planner.planner_diagnostics(),
                planner_error=planner_error,
                evidence_cards=evidence_cards,
                created_at=created_at,
                objective_name=config.objective_name,
            )

        if not recommendations:
            raise RuntimeError("No feasible lab recommendations could be generated.")
        _attach_model_estimates(recommendations, candidate_pool, design_space, active_variables)

        batch = RecommendationBatch(
            round_id=round_id,
            recommendations=recommendations,
            trace_records=trace_records,
            created_at=created_at,
        )
        project.write_batch(batch, variable_names=condition_variables)
        return {
            "project": asdict(config),
            "round_id": round_id,
            "recommendations": recommendations,
            "trace_path": str(project.trace_path(round_id)),
            "recommendations_json_path": str(project.recommendation_json_path(round_id)),
            "recommendations_csv_path": str(project.recommendation_csv_path(round_id)),
            "third_party_log_path": str(third_party_log_path),
            "oracle_evaluation_disabled": True,
            "controller_mode": effective_controller_mode,
            "llm_source": _llm_source(llm) if effective_controller_mode == "agentic" else "none",
            **_llm_report(decision_engine if effective_controller_mode == "agentic" else None),
            "planner_use_descriptors": effective_planner_descriptors,
            "planner_descriptor_eligibility": descriptor_eligibility,
            "planner_fallback": _planner_fallback_summary(
                requested_planner_name=requested_planner_name,
                planner_error=planner_error,
            ),
            "planner_warnings": (
                ([planner_switched["message"]] if planner_switched else [])
                + _planner_warnings(planner.planner_diagnostics())
            ),
            **({"planner_switched": planner_switched} if planner_switched else {}),
        }

    def update_project_config(
        self,
        project_id_or_dir: str | Path,
        updates: dict[str, Any],
    ) -> dict[str, Any]:
        """Change editable settings in project.yaml.

        Observations, the design space and recommendation batches are never touched.
        The previous project.yaml is backed up to `_backups/`, and the change is
        refused while an ask is running on the project. `planner_options` is merged
        into the current value; `null` removes a planner or option.
        """
        if not isinstance(updates, dict) or not updates:
            raise ValueError("Send at least one setting to change.")
        locked = sorted(set(updates) & set(LOCKED_CONFIG_FIELDS))
        if locked:
            raise ValueError(
                f"{', '.join(locked)} can't be changed: the project's observations depend on "
                "them. Create a new project instead."
            )
        unknown = sorted(set(updates) - set(EDITABLE_CONFIG_FIELDS))
        if unknown:
            raise ValueError(
                f"Unknown or non-editable settings: {', '.join(unknown)}. "
                f"Editable settings: {', '.join(EDITABLE_CONFIG_FIELDS)}."
            )
        project = LabProject(self.project_path(project_id_or_dir))
        lock = _project_ask_lock(project.project_dir)
        if not lock.acquire(blocking=False):
            raise ProjectBusyError(
                f"An ask is running for project `{project.project_dir.name}`; "
                "change its settings after the ask finishes."
            )
        try:
            current = project.load_config()
            values = _parse_config_updates(updates, current=current)
            updated = replace(current, **values).normalized()
            _validate_project_config(updated, project_dir=project.project_dir)
            changed = {
                name: {"old": getattr(current, name), "new": getattr(updated, name)}
                for name in values
                if getattr(current, name) != getattr(updated, name)
            }
            backup_path = ""
            if changed:
                backup_dir = _unique_backup_dir(
                    project.project_dir.parent
                    / "_backups"
                    / f"{current.project_id}_config_{_timestamp_for_path()}"
                )
                backup_dir.mkdir(parents=True)
                shutil.copy2(project.config_path, backup_dir / "project.yaml")
                backup_path = str(backup_dir / "project.yaml")
                project.write_config(updated)
            return {
                "project": asdict(updated if changed else current),
                "changed": changed,
                "backup_path": backup_path,
            }
        finally:
            lock.release()

    def import_observations(
        self,
        project_id_or_dir: str | Path,
        *,
        rows: list[dict[str, Any]],
        source: str = "historical",
        allow_duplicates: bool = False,
    ) -> dict[str, Any]:
        """Import measured lab observations that did not originate from TRACE recommendations.

        Refused while an ask runs on the project, which reads the observations.
        """
        project_dir = self.project_path(project_id_or_dir)
        with _project_lock_or_busy(project_dir, "import observations"):
            return self._import_observations_unlocked(
                project_dir, rows=rows, source=source, allow_duplicates=allow_duplicates
            )

    def _import_observations_unlocked(
        self,
        project_dir: Path,
        *,
        rows: list[dict[str, Any]],
        source: str,
        allow_duplicates: bool,
    ) -> dict[str, Any]:
        if not rows:
            raise ValueError("import_observations requires at least one row.")
        project = LabProject(project_dir)
        config = project.load_config()
        design_space = project.load_design_space()
        observations = project.load_observations()
        variable_names = design_space.variable_names
        condition_variables = design_space.condition_names
        imported: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        seen_keys = _observation_candidate_keys(observations, design_space, variable_names)
        existing_count = len(observations.rows)
        for raw_index, raw in enumerate(rows, start=1):
            normalized = _normalize_imported_observation(
                raw,
                row_index=raw_index,
                config=config,
                design_space=design_space,
                default_source=source,
                next_observation_index=len(observations.rows) + 1,
            )
            candidate_key = _optimization_key(design_space, normalized, variable_names)
            if candidate_key in seen_keys and not allow_duplicates:
                skipped.append(
                    {
                        "row_index": raw_index,
                        "reason": "duplicate_candidate",
                        "candidate_key": list(candidate_key),
                    }
                )
                continue
            observations.rows.append(normalized)
            imported.append(normalized)
            if str(normalized.get("status") or "").strip().lower() not in {"failed", "skipped"}:
                seen_keys.add(candidate_key)
        if imported:
            project.write_observations(observations)
        return {
            "project_id": config.project_id,
            "imported": imported,
            "skipped": skipped,
            "imported_count": len(imported),
            "skipped_count": len(skipped),
            "source": source,
            "observation_count": len(observations.rows),
            "previous_observation_count": existing_count,
            "completed_observation_count": len(observations.completed_rows(config.objective_name)),
            "best_so_far": observations.best_so_far(
                objective_name=config.objective_name,
                goal=config.goal,
            ),
            "summary": LabProject(project.project_dir).summary(),
        }

    def tell(
        self,
        project_id_or_dir: str | Path,
        *,
        results: list[dict[str, Any]],
        reflect_results: bool = True,
        llm: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not results:
            raise ValueError("tell requires at least one result row.")
        llm = _normalize_llm(llm)
        project = LabProject(self.project_path(project_id_or_dir))
        config = project.load_config()
        design_space = project.load_design_space()
        observations = project.load_observations()
        variable_names = design_space.variable_names
        condition_variables = design_space.condition_names
        batches = project.load_batches()
        batches_by_round = {batch.round_id: batch for batch in batches}
        recommendation_index: dict[str, tuple[RecommendationBatch, dict[str, Any]]] = {}
        for batch in batches:
            for recommendation in batch.recommendations:
                recommendation_index[str(recommendation.get("recommendation_id"))] = (
                    batch,
                    recommendation,
                )
        terminal_observations = {
            str(row.get("recommendation_id") or "").strip(): row
            for row in observations.rows
            if str(row.get("recommendation_id") or "").strip()
            and str(row.get("status") or "").strip().lower() in {"completed", "failed", "skipped"}
        }
        runtime: ControllerRuntime | None = None
        knowledge_units: list[dict[str, Any]] = []
        knowledge_meta: dict[str, Any] = {}
        param_space = design_space.param_space()
        agentic_mode = str(config.controller_mode or "agentic").strip().lower() == "agentic"
        decision_engine = None
        if reflect_results and agentic_mode:
            agent_config = _load_agentic_config(
                config.agent_config_path,
                project_dir=project.project_dir,
            )
            decision_engine = _build_decision_engine(agent_config, llm)
            runtime = _build_lab_controller_runtime(
                agent_config=agent_config,
                decision_engine=decision_engine,
                planner_name=config.planner_name,
            )
            evidence_provider = LabEvidenceProvider(EvidenceStore.load(project.evidence_path))
            knowledge_units, knowledge_meta = evidence_provider.retrieve(
                variables=variable_names,
                reaction_scope=config.reaction_scope,
                target_nodes=list(LAB_EVIDENCE_TARGET_NODES),
                max_items=int(agent_config.orchestrator.knowledge_top_k or 5),
                selection=config.evidence_selection,
            )

        appended: list[dict[str, Any]] = []
        reflections: list[dict[str, Any]] = []
        pending_reflection_ids: list[str] = []
        submitted_ids: set[str] = set()
        for raw in results:
            recommendation_id = str(raw.get("recommendation_id") or "").strip()
            if not recommendation_id:
                raise ValueError("Each lab result must include recommendation_id.")
            if recommendation_id in submitted_ids:
                raise ValueError(f"Duplicate result row for `{recommendation_id}` in one tell request.")
            submitted_ids.add(recommendation_id)
            found = recommendation_index.get(recommendation_id)
            if found is None:
                raise ValueError(f"Unknown recommendation_id `{recommendation_id}`.")
            batch, recommendation = found
            candidate = dict(recommendation.get("candidate") or {})
            status = str(raw.get("status") or "completed").strip().lower()
            if status not in {"completed", "failed", "skipped", "pending"}:
                raise ValueError(f"Unsupported lab result status `{status}`.")
            existing = terminal_observations.get(recommendation_id)
            if existing is not None and status in {"completed", "failed", "skipped"}:
                raise ValueError(
                    f"Recommendation `{recommendation_id}` already has a "
                    f"{existing.get('status', 'recorded')} observation."
                )
            recommendation_status = str(recommendation.get("status") or "pending").strip().lower()
            if recommendation_status in {"completed", "failed", "skipped"} and status in {
                "completed",
                "failed",
                "skipped",
            }:
                raise ValueError(
                    f"Recommendation `{recommendation_id}` is already marked "
                    f"{recommendation_status}."
                )
            # Chain with `or` on the *cleaned strings*, not the raw values -- a genuine
            # 0/0.0 result is falsy in Python and would otherwise be treated as "missing",
            # incorrectly falling through to the next key (or to `float()` on an empty string).
            objective_value = _clean(raw.get(config.objective_name)) or _clean(raw.get("result"))
            if status == "completed":
                try:
                    objective_value = str(float(objective_value))
                except ValueError as exc:
                    raise ValueError(
                        f"Completed result for `{recommendation_id}` requires numeric "
                        f"`{config.objective_name}`."
                    ) from exc
            elif status == "failed" and objective_value:
                # A failed run reported with a number (e.g. yield 0: no product) is a real
                # measurement; the optimizer learns from it (ObservationTable.model_rows).
                try:
                    objective_value = str(float(objective_value))
                except ValueError as exc:
                    raise ValueError(
                        f"Failed result for `{recommendation_id}`: `{config.objective_name}` must be a "
                        "number or left out."
                    ) from exc
            else:
                objective_value = ""  # skipped, or failed without a measurement
            row = {
                "observation_id": f"obs_{len(observations.rows) + 1:05d}",
                "round_id": batch.round_id,
                "recommendation_id": recommendation_id,
                "source": "recommendation",
                "stage": str(raw.get("stage") or "lab_recommendation"),
                **{name: candidate.get(name, "") for name in condition_variables},
                config.objective_name: objective_value,
                "status": status,
                "failure_reason": str(raw.get("failure_reason") or ""),
                "notes": str(raw.get("notes") or ""),
                "observed_at": str(raw.get("observed_at") or _now_iso()),
                "chemist_override": str(raw.get("chemist_override") or ""),
            }
            observations.rows.append(row)
            appended.append(row)
            recommendation["status"] = status
            recommendation["result"] = objective_value
            recommendation["failure_reason"] = row["failure_reason"]
            recommendation["notes"] = row["notes"]
            recommendation["observed_at"] = row["observed_at"]
            if status == "completed" and runtime is not None:
                reflection_record = self._reflect_completed_recommendation(
                    runtime=runtime,
                    batch=batch,
                    recommendation=recommendation,
                    recommendation_id=recommendation_id,
                    candidate=candidate,
                    result=float(objective_value),
                    observations=observations,
                    variable_names=variable_names,
                    objective_name=config.objective_name,
                    goal=config.goal,
                    design_space=design_space,
                    param_space=param_space,
                    knowledge_units=knowledge_units,
                    knowledge_meta=knowledge_meta,
                )
                reflections.append(reflection_record)
            elif status == "completed" and agentic_mode:
                pending_reflection_ids.append(recommendation_id)

        project.write_observations(observations)
        for batch in batches_by_round.values():
            project.write_batch(batch, variable_names=condition_variables)
        reflection_errors = _reflection_errors(reflections)
        reflection_status = "none"
        if reflections:
            if not reflection_errors:
                reflection_status = "completed"
            elif len(reflection_errors) == len(reflections):
                reflection_status = "failed"
            else:
                reflection_status = "partial"
        elif pending_reflection_ids:
            reflection_status = "deferred"
        return {
            "project_id": config.project_id,
            "appended": appended,
            "observation_count": len(observations.rows),
            "completed_observation_count": len(observations.completed_rows(config.objective_name)),
            "best_so_far": observations.best_so_far(
                objective_name=config.objective_name,
                goal=config.goal,
            ),
            "reflections": reflections,
            "reflection_status": reflection_status,
            "reflection_errors": reflection_errors,
            "reflection_recommendation_ids": pending_reflection_ids,
            "llm_source": _llm_source(llm) if agentic_mode else "none",
            **_llm_report(decision_engine),
        }

    def reflect_completed_recommendations(
        self,
        project_id_or_dir: str | Path,
        *,
        recommendation_ids: list[str] | None = None,
        llm: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append delayed reflection records for completed lab recommendations."""
        llm = _normalize_llm(llm)

        project = LabProject(self.project_path(project_id_or_dir))
        config = project.load_config()
        if str(config.controller_mode or "agentic").strip().lower() != "agentic":
            return {"project_id": config.project_id, "reflections": [], "skipped": "bo_only"}

        design_space = project.load_design_space()
        observations = project.load_observations()
        variable_names = design_space.variable_names
        condition_variables = design_space.condition_names
        completed_by_rec = {
            str(row.get("recommendation_id") or ""): row
            for row in observations.completed_rows(config.objective_name)
            if str(row.get("recommendation_id") or "")
        }
        target_ids = list(recommendation_ids or completed_by_rec.keys())
        if not target_ids:
            return {"project_id": config.project_id, "reflections": []}

        batches = project.load_batches()
        recommendation_index: dict[str, tuple[RecommendationBatch, dict[str, Any]]] = {}
        for batch in batches:
            for recommendation in batch.recommendations:
                recommendation_index[str(recommendation.get("recommendation_id"))] = (
                    batch,
                    recommendation,
                )

        agent_config = _load_agentic_config(
            config.agent_config_path,
            project_dir=project.project_dir,
        )
        decision_engine = _build_decision_engine(agent_config, llm)
        runtime = _build_lab_controller_runtime(
            agent_config=agent_config,
            decision_engine=decision_engine,
            planner_name=config.planner_name,
        )
        evidence_provider = LabEvidenceProvider(EvidenceStore.load(project.evidence_path))
        knowledge_units, knowledge_meta = evidence_provider.retrieve(
            variables=variable_names,
            reaction_scope=config.reaction_scope,
            target_nodes=list(LAB_EVIDENCE_TARGET_NODES),
            max_items=int(agent_config.orchestrator.knowledge_top_k or 5),
            selection=config.evidence_selection,
        )
        param_space = design_space.param_space()
        reflections: list[dict[str, Any]] = []
        for recommendation_id in target_ids:
            found = recommendation_index.get(str(recommendation_id))
            observed = completed_by_rec.get(str(recommendation_id))
            if found is None or observed is None:
                continue
            batch, recommendation = found
            if recommendation.get("reflection"):
                continue
            try:
                result = float(observed[config.objective_name])
            except (TypeError, ValueError):
                continue
            record = self._reflect_completed_recommendation(
                runtime=runtime,
                batch=batch,
                recommendation=recommendation,
                recommendation_id=str(recommendation_id),
                candidate=dict(recommendation.get("candidate") or {}),
                result=result,
                observations=observations,
                variable_names=variable_names,
                objective_name=config.objective_name,
                goal=config.goal,
                design_space=design_space,
                param_space=param_space,
                knowledge_units=knowledge_units,
                knowledge_meta=knowledge_meta,
            )
            reflections.append(record)

        if reflections:
            for batch in batches:
                project.write_batch(batch, variable_names=condition_variables)
        return {
            "project_id": config.project_id,
            "reflections": reflections,
            "reflection_count": len(reflections),
            "reflection_errors": _reflection_errors(reflections),
        }

    def _reflect_completed_recommendation(
        self,
        *,
        runtime: ControllerRuntime,
        batch: RecommendationBatch,
        recommendation: dict[str, Any],
        recommendation_id: str,
        candidate: dict[str, Any],
        result: float,
        observations: ObservationTable,
        variable_names: list[str],
        objective_name: str,
        goal: str,
        design_space: DesignSpace,
        param_space: ParameterSpace,
        knowledge_units: list[dict[str, Any]],
        knowledge_meta: dict[str, Any],
    ) -> dict[str, Any]:
        try:
            reflection = runtime.reflect_after_result(
                history=_history_from_observations(
                    observations=observations,
                    variable_names=variable_names,
                    objective_name=objective_name,
                    goal=goal,
                ),
                candidate=candidate,
                result=result,
                action_package=dict(recommendation.get("action_package") or {}),
                semantic_assessment=dict(recommendation.get("semantic_assessment") or {}),
                search_space=param_space,
                search_space_meta=_lab_search_space_meta(design_space),
                goal=goal,
                objective_name=objective_name,
                iteration=len(observations.rows),
                observations=len(observations.completed_rows(objective_name)),
                total_budget=None,
                knowledge_units=knowledge_units,
                knowledge_meta=knowledge_meta,
            )
            recommendation["reflection"] = reflection
            recommendation.pop("reflection_error", None)
            reflection_record = {
                "run_mode": "lab_tell",
                "event": "tell_reflection",
                "round_id": batch.round_id,
                "recommendation_id": recommendation_id,
                "candidate": candidate,
                "result": result,
                "reflection": reflection,
                "oracle_evaluation_disabled": True,
                "created_at": _now_iso(),
            }
        except Exception as exc:  # noqa: BLE001
            # The measured result is already recorded; keep the failure visible on the
            # recommendation so the UI/CLI can show it. A later reflection clears it.
            recommendation["reflection_error"] = f"{type(exc).__name__}: {exc}"
            reflection_record = {
                "run_mode": "lab_tell",
                "event": "tell_reflection_error",
                "round_id": batch.round_id,
                "recommendation_id": recommendation_id,
                "candidate": candidate,
                "result": result,
                "error": f"{type(exc).__name__}: {exc}",
                "oracle_evaluation_disabled": True,
                "created_at": _now_iso(),
            }
        batch.trace_records.append(reflection_record)
        return reflection_record


def read_results_csv(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _normalize_imported_observation(
    raw: dict[str, Any],
    *,
    row_index: int,
    config: ProjectConfig,
    design_space: DesignSpace,
    default_source: str,
    next_observation_index: int,
) -> dict[str, Any]:
    # Clean each candidate to a string before `or`-chaining -- a genuine 0/0.0 result is
    # falsy in Python, so chaining on the raw values would treat it as "missing" and fall
    # through to the next key (or ultimately fail the float() conversion below).
    objective_value = (
        _clean(_row_value(raw, config.objective_name))
        or _clean(_row_value(raw, "result"))
        or _clean(_row_value(raw, "objective"))
    )
    status = _clean(_row_value(raw, "status")).lower()
    if not status:
        status = "completed" if objective_value else "failed"
    if status not in {"completed", "failed", "skipped", "pending"}:
        raise ValueError(f"Historical row {row_index} has unsupported status `{status}`.")
    if status == "completed":
        try:
            objective_value = str(float(objective_value))
        except ValueError as exc:
            raise ValueError(
                f"Historical row {row_index} requires numeric `{config.objective_name}` "
                "for completed status."
            ) from exc
    else:
        objective_value = ""

    condition_values: dict[str, str] = {}
    static_conditions = design_space.static_conditions()
    active_names = set(design_space.variable_names)
    for name in design_space.condition_names:
        value = _clean(_row_value(raw, name))
        if not value and name in static_conditions:
            value = static_conditions[name]
        if name in active_names:
            condition_values[name] = _canonical_design_value(
                design_space,
                name,
                value,
                strict=True,
                row_index=row_index,
            )
        elif value:
            condition_values[name] = _canonical_design_value(
                design_space,
                name,
                value,
                strict=False,
                row_index=row_index,
            )
        else:
            condition_values[name] = ""

    observation = {
        "observation_id": _clean(_row_value(raw, "observation_id"))
        or f"obs_{next_observation_index:05d}",
        "round_id": _clean(_row_value(raw, "round_id")) or "historical",
        "recommendation_id": _clean(_row_value(raw, "recommendation_id")),
        "source": _clean(_row_value(raw, "source")) or _clean(default_source) or "historical",
        "stage": _clean(_row_value(raw, "stage")) or "historical",
        **condition_values,
        config.objective_name: objective_value,
        "status": status,
        "failure_reason": _clean(_row_value(raw, "failure_reason")),
        "notes": _clean(_row_value(raw, "notes")),
        "observed_at": _clean(_row_value(raw, "observed_at")) or _now_iso(),
        "chemist_override": _clean(_row_value(raw, "chemist_override")),
    }
    consumed = {
        "observation_id",
        "round_id",
        "recommendation_id",
        "source",
        "stage",
        "status",
        "result",
        "objective",
        config.objective_name,
        "failure_reason",
        "notes",
        "observed_at",
        "chemist_override",
        *design_space.condition_names,
    }
    consumed_keys = {_normalize_key(key) for key in consumed}
    for key, value in raw.items():
        if _normalize_key(key) in consumed_keys:
            continue
        if _clean(value):
            observation[str(key)] = value
    return observation


def _row_value(row: dict[str, Any], key: str) -> Any:
    if key in row:
        return row.get(key)
    wanted = _normalize_key(key)
    for candidate_key, value in row.items():
        if _normalize_key(candidate_key) == wanted:
            return value
    return ""


def _canonical_design_value(
    design_space: DesignSpace,
    variable_name: str,
    value: str,
    *,
    strict: bool,
    row_index: int,
) -> str:
    variable = _find_design_variable(design_space, variable_name)
    if variable is None:
        if strict:
            raise ValueError(f"Historical row {row_index} references unknown variable `{variable_name}`.")
        return value
    if variable.kind == "continuous":
        if not value:
            raise ValueError(f"Historical row {row_index} is missing `{variable_name}`.")
        numeric = _parse_numeric_value(value)
        if numeric is None:
            raise ValueError(
                f"Historical row {row_index} has non-numeric value `{value}` "
                f"for continuous variable `{variable_name}`."
            )
        numeric = _round_numeric_for_variable(variable, numeric)
        if variable.low is not None and numeric < float(variable.low):
            raise ValueError(f"Historical row {row_index} has `{variable_name}` below its range.")
        if variable.high is not None and numeric > float(variable.high):
            raise ValueError(f"Historical row {row_index} has `{variable_name}` above its range.")
        return _format_numeric_with_unit(numeric, variable.unit)

    if not value:
        if strict:
            raise ValueError(f"Historical row {row_index} is missing `{variable_name}`.")
        return value
    matched = _match_design_option(variable, value)
    if matched is not None:
        if variable.kind == "discrete_numeric":
            return _display_design_option(variable, matched)
        if variable.optimization_active:
            return str(matched.value)
        return _display_design_option(variable, matched)
    if strict:
        raise ValueError(
            f"Historical row {row_index} value `{value}` is not in design-space "
            f"options for `{variable_name}`."
        )
    return value


def _find_design_variable(design_space: DesignSpace, variable_name: str):
    for variable in design_space.variables:
        if variable.name == variable_name:
            return variable
    return None


def _match_design_option(variable: Any, value: str):
    normalized = _normalize_condition_value(value)
    for option in variable.options:
        candidates = {
            str(option.value),
            _display_design_option(variable, option),
        }
        for candidate in candidates:
            if _normalize_condition_value(candidate) == normalized:
                return option
    return None


def _display_design_option(variable: Any, option: Any) -> str:
    unit = _clean(getattr(option, "unit", "") or getattr(variable, "unit", ""))
    raw = str(getattr(option, "value", ""))
    if unit and raw.strip().lower().endswith(unit.lower()):
        return raw
    return f"{raw} {unit}".strip() if unit else raw


def _normalize_key(value: Any) -> str:
    return str(value or "").strip().lower().replace(" ", "_")


def _normalize_condition_value(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().split())


def _format_float(value: float) -> str:
    if value.is_integer():
        return str(int(value))
    return str(value)


def _parse_numeric_value(value: Any) -> float | None:
    text = _clean(value)
    if not text:
        return None
    token = text.split()[0]
    try:
        return float(token)
    except ValueError:
        return None


def _round_numeric_for_variable(variable: Any, value: float) -> float:
    numeric = float(value)
    low = getattr(variable, "low", None)
    high = getattr(variable, "high", None)
    step = getattr(variable, "step", None)
    if step:
        base = float(low) if low is not None else 0.0
        numeric = base + round((numeric - base) / float(step)) * float(step)
    if low is not None:
        numeric = max(float(low), numeric)
    if high is not None:
        numeric = min(float(high), numeric)
    return numeric


def _format_numeric_with_unit(value: float | None, unit: str = "") -> str:
    if value is None:
        return ""
    raw = _format_float(float(value))
    unit_text = _clean(unit)
    return f"{raw} {unit_text}" if unit_text else raw


def _parse_config_updates(updates: dict[str, Any], *, current: ProjectConfig) -> dict[str, Any]:
    """Check raw setting values strictly, before normalization could silently coerce them."""
    values: dict[str, Any] = {}
    for name, value in updates.items():
        if name in {"batch_size", "seed"}:
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer; got {value!r}.")
            if name == "batch_size" and value < 1:
                raise ValueError("batch_size must be at least 1.")
            values[name] = value
        elif name in {"planner_use_descriptors", "allow_random_fallback", "repeat_failed_conditions"}:
            if not isinstance(value, bool):
                raise ValueError(f"{name} must be true or false; got {value!r}.")
            values[name] = value
        elif name == "planner_options":
            values[name] = validate_planner_options(_merge_planner_options(current.planner_options, value))
        elif name == "controller_mode":
            mode = str(value or "").strip().lower()
            if mode not in {"agentic", "bo_only"}:
                raise ValueError(f"controller_mode must be `agentic` or `bo_only`; got {value!r}.")
            values[name] = mode
        elif name == "evidence_selection":
            choice = str(value or "").strip().lower()
            if choice not in SELECTION_MODES:
                raise ValueError(f"evidence_selection must be one of {list(SELECTION_MODES)}; got {value!r}.")
            values[name] = choice
        else:
            if not isinstance(value, str) or (name != "reaction_scope" and not value.strip()):
                raise ValueError(f"{name} must be a non-empty string; got {value!r}.")
            values[name] = value.strip()
    return values


def _merge_planner_options(current: Any, update: Any) -> Any:
    """Merge a partial planner_options change into the current value; null removes an entry."""
    if update is None:
        return {}
    if not isinstance(update, dict):
        return update  # validation reports the type error
    merged: dict[str, Any] = {
        str(name).strip().lower(): dict(options)
        for name, options in dict(current or {}).items()
        if isinstance(options, dict)
    }
    for planner, options in update.items():
        name = str(planner).strip().lower()
        if options is None:
            merged.pop(name, None)
            continue
        if not isinstance(options, dict):
            merged[name] = options  # validation reports the type error
            continue
        target = merged.setdefault(name, {})
        for key, value in options.items():
            if value is None:
                target.pop(key, None)
            else:
                target[key] = value
        if not target:
            merged.pop(name, None)
    return merged


def _validate_project_config(config: ProjectConfig, *, project_dir: Path) -> None:
    """Check that a whole project config can run: planner, acquisition, options, agent config."""
    if config.planner_name not in LAB_SUPPORTED_PLANNERS:
        raise ValueError(
            f"planner_name must be one of {sorted(LAB_SUPPORTED_PLANNERS)}; got `{config.planner_name}`."
        )
    supported = supported_acquisitions(config.planner_name)
    if supported is not None:
        normalize_acquisition_type(
            config.acquisition_function,
            supported=supported,
            planner_name=config.planner_name,
        )
    validate_planner_options(config.planner_options)
    if config.evidence_selection not in SELECTION_MODES:
        raise ValueError(
            f"evidence_selection must be one of {list(SELECTION_MODES)}; got `{config.evidence_selection}`."
        )
    if config.controller_mode == "agentic":
        try:
            _resolve_agent_config_path(config.agent_config_path, project_dir=project_dir)
        except FileNotFoundError as exc:
            raise ValueError(str(exc)) from exc


def _evidence_preview_warnings(
    preview: dict[str, Any],
    *,
    selection: str,
    variables: list[str],
    top_k: int,
    read_items: int,
    summaries: dict[str, str],
) -> list[str]:
    """Plain-language problems between the evidence settings and the agent config's limits."""
    warnings = []
    same: dict[str, list[str]] = {}
    for card_id, summary in summaries.items():
        same.setdefault(" ".join(str(summary).lower().split()), []).append(card_id)
    for card_ids in same.values():
        if len(card_ids) > 1:
            warnings.append(
                f"Cards {', '.join(card_ids)} have the same summary, so they take {len(card_ids)} of the "
                "retrieved slots for one finding. Merge them or reword one."
            )
    if top_k > read_items:
        warnings.append(
            f"knowledge_top_k is {top_k} but decision_engine_knowledge_max_items is {read_items}: "
            f"cards ranked below {read_items} are retrieved but never read by the agent."
        )
    if selection == "per_variable":
        slotted = {
            variable
            for group in ("retrieved", "not_shown")
            for item in preview[group]
            for variable in item.get("slots", [])
        }
        reachable = min(top_k, read_items)
        if len(slotted) > reachable:
            warnings.append(
                f"{len(slotted)} of {len(variables)} optimized variables have a card of their own, but only "
                f"{reachable} cards are retrieved and read. Raise knowledge_top_k (orchestrator) and "
                "decision_engine_knowledge_max_items (prompt) in the agent config to at least "
                f"{len(slotted)}."
            )
    cut = [item["card_id"] for item in preview["retrieved"] if item.get("hidden_chars")]
    if cut:
        warnings.append(
            f"{len(cut)} of the {len(preview['retrieved'])} retrieved cards are longer than the prompt keeps; "
            "the cut text (usually the transferability note and the excerpt) is not seen by the agent."
        )
    return warnings


def _load_agentic_config(path: str | Path, *, project_dir: Path) -> AgenticBOConfig:
    return load_agentic_bo_config(_resolve_agent_config_path(path, project_dir=project_dir))


def _resolve_agent_config_path(path: str | Path, *, project_dir: Path) -> Path:
    """Resolve a relative agent config path against the project folder, then the repo.

    Project-relative paths (e.g. `agent_bo.yaml`) keep a project working after it is
    moved out of `runs/lab_projects`; repo-relative ones (e.g. `configs/agent_bo.yaml`)
    keep working as before.
    """
    raw = Path(path)
    if raw.is_absolute():
        return raw
    candidates = [Path(project_dir) / raw, PROJECT_ROOT / raw]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    tried = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(f"Agent config `{path}` not found; tried: {tried}.")


def _resolve_api_base(config: AgenticBOConfig) -> str | None:
    return (
        config.runtime.api_base
        or os.getenv("OPENAI_BASE_URL")
        or os.getenv("OPENAI_BASE_URL")
    )


def _normalize_llm(llm: Any) -> dict[str, str] | None:
    """A caller-supplied LLM ({api_key, base_url?, model?}), checked; None when absent."""
    if llm in (None, {}):
        return None
    if not isinstance(llm, dict):
        raise ValueError("`llm` must be an object {api_key, base_url?, model?}.")
    unknown = sorted(set(llm) - {"api_key", "base_url", "model"})
    if unknown:
        raise ValueError(f"`llm` has unknown fields: {', '.join(unknown)}.")
    cleaned = {key: str(value).strip() for key, value in llm.items() if value not in (None, "")}
    if not cleaned.get("api_key"):
        raise ValueError("`llm.api_key` is required when `llm` is given.")
    return cleaned


def _llm_source(llm: dict[str, str] | None) -> str:
    """Which key the agentic steps used: the caller's (`request`) or the server's OPENAI_API_KEY."""
    return "request" if llm else "server"


def _build_decision_engine(config: AgenticBOConfig, llm: dict[str, str] | None = None):
    try:
        from chem_agent_bo.agent.decision_engine import DecisionEngine
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "Agentic lab mode requires DecisionEngine dependencies such as "
            "langchain and langchain-openai. Use controller_mode=bo_only or "
            "install the agent dependencies."
        ) from exc

    runtime_cfg = config.runtime
    llm = llm or {}
    # With a caller's own endpoint/model, the configured fallback model may not exist there: no fallback.
    own_model = bool(llm.get("model"))
    return DecisionEngine(
        api_key=llm.get("api_key"),
        model_name=llm.get("model") or runtime_cfg.model_name,
        temperature=runtime_cfg.temperature,
        api_base=llm.get("base_url") or _resolve_api_base(config),
        timeout_sec=runtime_cfg.llm_timeout_sec,
        request_max_retries=runtime_cfg.llm_request_max_retries,
        structured_retry_attempts=runtime_cfg.llm_structured_retry_attempts,
        retry_backoff_sec=runtime_cfg.llm_retry_backoff_sec,
        retry_max_backoff_sec=runtime_cfg.llm_retry_max_backoff_sec,
        retry_jitter_sec=runtime_cfg.llm_retry_jitter_sec,
        fallback_model_name=None if own_model else runtime_cfg.llm_fallback_model_name,
        fallback_attempts=runtime_cfg.llm_fallback_attempts,
        fail_on_nonretryable_error=runtime_cfg.llm_fail_on_nonretryable_error,
        pricing_profile=runtime_cfg.llm_pricing_profile,
        input_cost_per_1m=runtime_cfg.llm_input_cost_per_1m,
        output_cost_per_1m=runtime_cfg.llm_output_cost_per_1m,
        cached_input_cost_per_1m=runtime_cfg.llm_cached_input_cost_per_1m,
        prompt_config=config.prompt,
        use_responses_api=runtime_cfg.use_responses_api,
        reasoning_effort=runtime_cfg.reasoning_effort,
        disable_response_storage=runtime_cfg.disable_response_storage,
    )


def _llm_report(decision_engine: Any) -> dict[str, Any]:
    """Model actually used by the agentic steps, and the parameters it rejected (left out of the retried calls)."""
    if decision_engine is None:
        return {}
    adjustments = [f"{param} was rejected by model {decision_engine.model_name} and left out of the retried calls."
                   for param in getattr(decision_engine, "dropped_params", []) or []]
    return {"llm_model": decision_engine.model_name, "llm_adjustments": adjustments}


def _build_lab_controller_runtime(
    *,
    agent_config: AgenticBOConfig,
    decision_engine: DecisionEngine,
    planner_name: str,
) -> ControllerRuntime:
    orchestrator_cfg = agent_config.orchestrator
    runtime_config = ControllerRuntimeConfig(
        planner_name=planner_name,
        planner_action_policies=dict(orchestrator_cfg.planner_action_policies or {}),
        enable_action_package_v2=bool(orchestrator_cfg.enable_action_package_v2),
        enable_action_package_v06=bool(orchestrator_cfg.enable_action_package_v06),
        verification_mode=str(orchestrator_cfg.verification_mode or "advisory"),
        controller_reflection_input_mode=str(
            orchestrator_cfg.controller_reflection_input_mode or "full"
        ),
        lab_mode=True,
    )
    return ControllerRuntime(
        decision_engine=decision_engine,
        config=runtime_config,
        action_policy=ActionCapabilityPolicy.for_lab(),
    )


_FAILED_CONTEXT_LIMIT = 20  # latest failed/skipped runs shown to the agent


def _lab_reaction_context(
    config: ProjectConfig,
    *,
    observations: ObservationTable | None = None,
    variable_names: list[str] | None = None,
) -> dict[str, Any]:
    context: dict[str, Any] = {
        "dataset": config.project_id,
        "reaction_type": config.reaction_name,
        "objective": config.objective_name,
        "goal": config.goal,
        "backend": "real_lab_ask_tell",
    }
    # The agent's history holds completed runs only (it ranks them to find the best), so the
    # failed and skipped ones are listed here: they are not proposed again, and the agent can
    # read why they failed.
    failed = (observations.failed_rows() if observations is not None else [])[-_FAILED_CONTEXT_LIMIT:]
    if failed:
        context["failed_conditions"] = [
            {
                "candidate": {name: row.get(name, "") for name in (variable_names or [])},
                "status": str(row.get("status") or "").strip().lower(),
                **({config.objective_name: row[config.objective_name]}
                   if _clean(row.get(config.objective_name)) else {}),
                **({"failure_reason": row["failure_reason"]} if _clean(row.get("failure_reason")) else {}),
            }
            for row in failed
        ]
        context["failed_conditions_policy"] = (
            "these conditions may be proposed again (repeat_failed_conditions)"
            if config.repeat_failed_conditions
            else "these conditions are excluded from new batches"
        )
    return context


def _lab_search_space_meta(
    design_space: DesignSpace,
    *,
    planner_use_descriptors: bool = False,
    planner_descriptor_eligibility: dict[str, Any] | None = None,
) -> dict[str, Any]:
    valid_values = {
        variable.name: variable.option_values()
        for variable in design_space.variables
        if variable.optimization_active and variable.kind != "continuous"
    }
    continuous_ranges = {
        variable.name: {
            "low": variable.low,
            "high": variable.high,
            "step": variable.step,
            "unit": variable.unit,
        }
        for variable in design_space.variables
        if variable.optimization_active and variable.kind == "continuous"
    }
    key_dimensions = list(design_space.variable_names[:3])
    return {
        "dataset_name": "real_lab_project",
        "backend": "real_lab_ask_tell",
        "feature_columns": list(design_space.variable_names),
        "condition_columns": list(design_space.condition_names),
        "valid_values_per_col": valid_values,
        "continuous_ranges": continuous_ranges,
        "fixed_conditions": design_space.fixed_conditions(),
        "controlled_conditions": design_space.controlled_conditions(),
        "static_conditions": design_space.static_conditions(),
        "descriptor_status": {
            "controller_metadata_enabled": True,
            "candidate_descriptor_profiles_enabled": True,
            "planner_descriptor_mode": "enabled" if planner_use_descriptors else "disabled",
            "planner_descriptor_reason": (
                "Atlas descriptor optimization is enabled for this ask."
                if planner_use_descriptors
                else "Descriptors are exposed to TRACE controller and trace; "
                "Atlas descriptor optimization remains disabled unless explicitly enabled and eligible."
            ),
            "planner_descriptor_eligibility": planner_descriptor_eligibility
            or design_space.planner_descriptor_eligibility(
                variable_names=design_space.variable_names,
            ),
        },
        "descriptor_overview": design_space.descriptor_overview(
            variable_names=design_space.variable_names,
        ),
        "stages": design_space.describe().get("stages", []),
        "key_dimensions": key_dimensions,
        "scaffold_dims": key_dimensions,
        "candidate_count": None,
        "oracle_evaluation_disabled": True,
    }


def _planner_fallback_summary(*, requested_planner_name: str, planner_error: str) -> dict[str, Any]:
    if not planner_error:
        return {"used": False}
    return {
        "used": True,
        "requested_planner": requested_planner_name,
        "error": planner_error,
        "warning": (
            f"The {requested_planner_name} planner failed, so this batch contains random "
            "candidates, not Bayesian-optimization recommendations."
        ),
    }


def _reflection_errors(records: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [
        {"recommendation_id": str(record.get("recommendation_id")), "error": str(record.get("error") or "")}
        for record in records
        if record.get("event") == "tell_reflection_error"
    ]


def _table_rows(
    rows: list[dict[str, Any]] | None,
    csv_text: str | None,
    *,
    name: str,
) -> list[dict[str, Any]]:
    """Rows given either as JSON objects or as CSV text (exactly one of the two)."""
    has_rows = bool(rows)
    has_csv = bool(str(csv_text or "").strip())
    if has_rows == has_csv:
        raise ValueError(f"Give the {name} either as rows or as CSV text (exactly one).")
    if has_rows:
        return [dict(row) for row in rows or []]
    text = str(csv_text)
    _check_upload_size(text, name)
    return [dict(row) for row in csv.DictReader(io.StringIO(text.lstrip("﻿")))]


def _check_upload_size(text: str | None, name: str) -> None:
    if text and len(str(text).encode("utf-8")) > MAX_UPLOAD_PART_BYTES:
        raise ValueError(f"The {name} is larger than {MAX_UPLOAD_PART_BYTES // (1024 * 1024)} MB.")


def _rewrite_project_yaml(
    folder: Path, *, drop: list[str], updates: dict[str, Any]
) -> tuple[Path | None, dict[str, Any]]:
    """Before registering: remove unknown settings (`drop`) and change editable ones (`updates`) in
    project.yaml after one backup. Returns the backup path and {setting: {old, new}}."""
    if not drop and not updates:
        return None, {}
    path = folder / "project.yaml"
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"{path} is not a mapping of settings.")
    known = {item.name for item in fields(ProjectConfig)}
    for key in drop:
        if key in known:
            raise ValueError(f"`{key}` is a TRACE setting; change it with set_config instead of dropping it.")
        if key not in payload:
            raise ValueError(f"`{key}` is not in {path}.")
    values: dict[str, Any] = {}
    if updates:
        locked = sorted(set(updates) & set(LOCKED_CONFIG_FIELDS))
        if locked:
            raise ValueError(f"{', '.join(locked)} can't be changed: the project's observations depend on them.")
        unknown = sorted(set(updates) - set(EDITABLE_CONFIG_FIELDS))
        if unknown:
            raise ValueError(
                f"Unknown or non-editable settings in set_config: {', '.join(unknown)}. "
                f"Editable settings: {', '.join(EDITABLE_CONFIG_FIELDS)}."
            )
        try:
            current = ProjectConfig(**{key: value for key, value in payload.items() if key in known})
        except Exception:  # noqa: BLE001 -- a malformed value is reported by the check
            current = ProjectConfig(project_id=folder.name)
        values = _parse_config_updates(updates, current=current)
    backup_dir = _unique_backup_dir(folder.parent / "_backups" / f"{folder.name}_config_{_timestamp_for_path()}")
    backup_dir.mkdir(parents=True)
    backup = backup_dir / "project.yaml"
    shutil.copy2(path, backup)
    kept = {key: value for key, value in payload.items() if key not in set(drop)}
    changes = {name: {"old": kept.get(name), "new": value} for name, value in values.items() if kept.get(name) != value}
    kept.update(values)
    path.write_text(yaml.safe_dump(kept, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return backup, changes


def _existing_absolute_folder(path: str | Path) -> Path:
    folder = Path(str(path or "").strip())
    if not str(path or "").strip() or not folder.is_absolute():
        raise ValueError(f"Give an absolute folder path on the server; got `{path}`.")
    if not folder.is_dir():
        raise FileNotFoundError(f"Folder not found: {folder}")
    return folder.resolve()


def _project_listing(handle: str, project_dir: Path, *, registered: bool) -> dict[str, Any]:
    base = {"handle": handle, "project_dir": str(project_dir), "registered": registered}
    if not (project_dir / "project.yaml").exists():
        return {**base, "available": False, "error": f"No project.yaml at {project_dir}."}
    try:
        return {**LabProject(project_dir).summary(), **base, "available": True}
    except Exception as exc:  # noqa: BLE001 -- one broken project must not hide the others
        return {**base, "available": True, "error": f"{type(exc).__name__}: {exc}"}


def _planner_warnings(planner_diagnostics: dict[str, Any] | None) -> list[str]:
    return [str(item) for item in (planner_diagnostics or {}).get("warnings") or []]


def _descriptor_ineligibility_error(eligibility: dict[str, Any]) -> str:
    """Why requested descriptor features can't be used; empty when they can.

    The ask stops instead of switching to one-hot encoding, which silently gives a
    much weaker model (e.g. options with identical descriptors become one point).
    """
    if eligibility.get("eligible"):
        return ""
    reasons: list[str] = []
    for variable, groups in (eligibility.get("duplicate_descriptor_variables") or {}).items():
        same = "; ".join(" = ".join(group) for group in groups)
        reasons.append(f"`{variable}` has options with identical descriptor rows ({same})")
    missing = eligibility.get("missing_descriptor_variables") or []
    if missing:
        reasons.append(
            f"no complete numeric descriptors for {', '.join(f'`{name}`' for name in missing)} (numeric "
            "variables use their own values; each categorical one needs a descriptor table)"
        )
    if not reasons:
        reasons.append("no categorical variable has descriptors")
    return (
        "planner_use_descriptors is true, but descriptor features can't be used: "
        + "; ".join(reasons)
        + ". Fix the descriptor values in design_space.csv, or set planner_use_descriptors: false "
        "to run with one-hot encoding."
    )


def _estimated_design_space_size(design_space: DesignSpace) -> int | None:
    size = 1
    for variable in design_space.variables:
        if not variable.optimization_active:
            continue
        if variable.kind == "continuous":
            return None
        size *= max(1, len(variable.options))
    return size


def _history_from_observations(
    *,
    observations: ObservationTable,
    variable_names: list[str],
    objective_name: str,
    goal: str,
) -> list[dict[str, Any]]:
    history: list[dict[str, Any]] = []
    best: float | None = None
    for idx, row in enumerate(observations.completed_rows(objective_name), start=1):
        result = float(row[objective_name])
        improved = (
            best is None
            or (result < best if goal == "minimize" else result > best)
        )
        best = result if best is None else (min(best, result) if goal == "minimize" else max(best, result))
        candidate = {name: row.get(name, "") for name in variable_names}
        history.append(
            {
                "iteration": idx,
                "stage": "lab_observation",
                "trigger_reasons": ["lab_measured_result"],
                "controller_mode": "lab_tell",
                "intervention_type": "lab_tell",
                "subspace_active": False,
                "active_variables": list(variable_names),
                "candidate": candidate,
                "result": result,
                "improved_best": improved,
                "best_result": best,
                "feasibility_action": "accept",
            }
        )
    return history


def _candidate_pool_items(
    *,
    raw_candidates: list[Any],
    param_space: ParameterSpace,
    design_space: DesignSpace,
    variable_names: list[str],
    static_conditions: dict[str, str] | None = None,
    max_items: int,
    proposed_by: list[str] | None = None,
    estimates: list[dict[str, float]] | None = None,
) -> list[dict[str, Any]]:
    """Build the planner shortlist; `proposed_by[i]` tags raw candidate i with the
    acquisition(s) that proposed it (chunked_gp), and is shown to the LLM. `estimates[i]` is the
    model's prediction for it (chunked_gp), kept as `model_estimate` for the recommendation."""
    items: list[dict[str, Any]] = []
    seen: set[tuple[str, ...]] = set()
    static = dict(static_conditions or {})
    tags = list(proposed_by or [])
    predictions = list(estimates or [])
    for raw_index, raw_candidate in enumerate(raw_candidates):
        optimizer_candidate = _candidate_to_dict(raw_candidate, param_space)
        candidate = _lab_display_candidate(
            design_space,
            {**optimizer_candidate, **static},
            condition_names=design_space.condition_names,
        )
        key = _optimization_key(design_space, candidate, variable_names)
        if key in seen:
            continue
        seen.add(key)
        index = len(items)
        items.append(
            {
                "candidate_index": index,
                "bo_rank": index + 1,
                "main_pool_rank": index + 1,
                "is_main_bo_top1": index == 0,
                "shortlist_source": "planner_shortlist",
                "pool_source": "main_pool",
                "candidate": candidate,
            }
        )
        if raw_index < len(tags) and tags[raw_index]:
            items[-1]["proposed_by"] = str(tags[raw_index])
        if raw_index < len(predictions) and isinstance(predictions[raw_index], dict):
            items[-1]["model_estimate"] = dict(predictions[raw_index])
        if len(items) >= max(1, int(max_items)):
            break
    return items


def _attach_model_estimates(
    recommendations: list[dict[str, Any]],
    candidate_pool: list[dict[str, Any]],
    design_space: DesignSpace,
    variable_names: list[str],
) -> None:
    """Give each recommendation the planner's prediction for its condition (chunked_gp), so "why
    this one?" can be answered with a predicted value and its uncertainty."""
    by_key: dict[tuple[str, ...], dict[str, Any]] = {}
    for item in candidate_pool:
        if item.get("model_estimate"):
            try:
                by_key[_optimization_key(design_space, item["candidate"], variable_names)] = item["model_estimate"]
            except ValueError:
                continue
    if not by_key:
        return
    for recommendation in recommendations:
        try:
            estimate = by_key.get(_optimization_key(design_space, recommendation.get("candidate") or {}, variable_names))
        except ValueError:
            continue
        if estimate:
            recommendation["model_estimate"] = dict(estimate)


def _attach_descriptor_context(
    *,
    candidate_pool: list[dict[str, Any]],
    design_space: DesignSpace,
    variable_names: list[str],
) -> list[dict[str, Any]]:
    if not candidate_pool:
        return candidate_pool
    anchor = dict(candidate_pool[0].get("candidate") or {})
    enriched: list[dict[str, Any]] = []
    for item in candidate_pool:
        candidate = dict(item.get("candidate") or {})
        descriptor_profile = design_space.candidate_descriptor_profile(
            candidate,
            variable_names=variable_names,
        )
        descriptor_contrast = design_space.candidate_descriptor_contrast(
            candidate,
            anchor,
            variable_names=variable_names,
        )
        enriched.append(
            {
                **item,
                "descriptor_profile": descriptor_profile,
                "descriptor_contrast_to_anchor": descriptor_contrast,
                "descriptor_signal": _descriptor_signal_summary(
                    descriptor_profile,
                    descriptor_contrast,
                ),
            }
        )
    return enriched


def _recommendations_from_decision(
    *,
    round_id: str,
    decision,
    planner_name: str,
    planner_diagnostics: dict[str, Any],
    planner_error: str,
    created_at: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    evidence_refs = list(
        (decision.evidence_trace or {}).get("retrieved_card_ids")
        or [
            item.get("id")
            for item in (decision.evidence_trace or {}).get("retrieved_units", [])
            if item.get("id")
        ]
    )
    recommendations: list[dict[str, Any]] = []
    trace_records: list[dict[str, Any]] = []
    for rank, candidate in enumerate(decision.selected_candidates, start=1):
        recommendation_id = f"{round_id}_rec_{rank:03d}"
        trace_record = (
            decision.trace_records[rank - 1]
            if rank - 1 < len(decision.trace_records)
            else {}
        )
        semantic = (
            decision.semantic_assessments[rank - 1]
            if rank - 1 < len(decision.semantic_assessments)
            else {}
        )
        verification = (
            decision.verification_passes[rank - 1]
            if rank - 1 < len(decision.verification_passes)
            else None
        )
        relation = dict(trace_record.get("relation_to_measured") or {})
        consistency_warnings: list[str] = []
        if relation and not relation.get("exact_duplicate_of") and claims_repeat(semantic.get("soft_comment")):
            closest = relation.get("closest_measured") or {}
            consistency_warnings.append(
                f"The semantic assessment calls {recommendation_id} a repeat of a measured experiment, but it differs "
                f"from the closest measured run (iteration {closest.get('iteration')}): {describe_differences(relation)}. "
                "That comment was left out of the rationale."
            )
            semantic = {**semantic, "consistency_warnings": consistency_warnings}
        rationale = _build_agentic_rationale(
            controller_plan=decision.controller_plan,
            action_package=decision.action_package,
            semantic_assessment={**semantic, "soft_comment": ""} if consistency_warnings else semantic,
            relation=relation,
            evidence_refs=evidence_refs,
            planner_error=planner_error,
            batch_role=str(trace_record.get("batch_role") or ""),
            batch_role_reason=str(trace_record.get("batch_role_reason") or ""),
            batch_contract=dict(decision.batch_contract or {}),
            batch_slot=dict(trace_record.get("batch_slot") or {}),
            descriptor_contrast=dict(trace_record.get("descriptor_contrast_to_anchor") or {}),
            descriptor_signal=dict(trace_record.get("descriptor_signal") or {}),
        )
        recommendation = {
            "round_id": round_id,
            "recommendation_id": recommendation_id,
            "rank": rank,
            "status": "pending",
            "candidate": candidate,
            "rationale": rationale,
            "planner_name": planner_name,
            "planner_error": planner_error,
            "planner_warnings": _planner_warnings(planner_diagnostics) + consistency_warnings,
            "proposed_by": str(trace_record.get("proposed_by") or ""),
            "relation_to_measured": relation,
            "batch_role": trace_record.get("batch_role", ""),
            "batch_role_reason": trace_record.get("batch_role_reason", ""),
            "batch_slot": trace_record.get("batch_slot", {}),
            "batch_contract": decision.batch_contract or {},
            "batch_validation_report": decision.batch_validation_report or {},
            "selection_trace": trace_record.get("selection_trace", {}),
            "controller_action": decision.action_package.get(
                "executed_execution_action",
                decision.controller_plan.get("executed_execution_action", "direct_bo_pick"),
            ),
            "requested_controller_action": decision.action_package.get(
                "requested_execution_action",
                decision.controller_plan.get("requested_execution_action"),
            ),
            "action_package": decision.action_package,
            "controller_plan": decision.controller_plan,
            "semantic_assessment": semantic,
            "verification_pass": verification,
            "descriptor_profile": trace_record.get("descriptor_profile", {}),
            "descriptor_contrast_to_anchor": trace_record.get(
                "descriptor_contrast_to_anchor",
                {},
            ),
            "descriptor_signal": trace_record.get("descriptor_signal", {}),
            "evidence_refs": evidence_refs,
            "created_at": created_at,
            "result": "",
            "failure_reason": "",
            "notes": "",
        }
        trace = {
            **trace_record,
            "run_mode": "lab_ask",
            "round_id": round_id,
            "recommendation_id": recommendation_id,
            "planner_name": planner_name,
            "planner_diagnostics": planner_diagnostics,
            "planner_error": planner_error,
            "oracle_evaluation_disabled": True,
            "evidence_refs": evidence_refs,
            "skill_trace": decision.skill_trace,
            "diagnosis": decision.diagnosis,
            "hypothesis_action": decision.hypothesis_action,
            "coverage_insight": decision.coverage_insight,
            "action_capability": decision.action_capability,
            "rerank_action": decision.rerank_action,
            "descriptor_profile": trace_record.get("descriptor_profile", {}),
            "descriptor_contrast_to_anchor": trace_record.get(
                "descriptor_contrast_to_anchor",
                {},
            ),
            "descriptor_signal": trace_record.get("descriptor_signal", {}),
            "batch_contract": decision.batch_contract or {},
            "batch_validation_report": decision.batch_validation_report or {},
            "created_at": created_at,
        }
        recommendations.append(recommendation)
        trace_records.append(trace)
    return recommendations, trace_records


def _bo_only_recommendations(
    *,
    round_id: str,
    candidate_pool: list[dict[str, Any]],
    batch_size: int,
    planner_name: str,
    planner_diagnostics: dict[str, Any],
    planner_error: str,
    evidence_cards: list[Any],
    created_at: str,
    objective_name: str = "result",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    recommendations: list[dict[str, Any]] = []
    trace_records: list[dict[str, Any]] = []
    for item in candidate_pool[: max(1, int(batch_size))]:
        rank = len(recommendations) + 1
        recommendation_id = f"{round_id}_rec_{rank:03d}"
        candidate = dict(item["candidate"])
        descriptor_profile = dict(item.get("descriptor_profile") or {})
        descriptor_contrast = dict(item.get("descriptor_contrast_to_anchor") or {})
        descriptor_signal = dict(item.get("descriptor_signal") or {})
        evidence_refs = [card.card_id for card in evidence_cards if card.card_id]
        rationale = _build_lab_rationale(
            planner_name=planner_name,
            evidence_cards=evidence_cards,
            planner_error=planner_error,
        ) + _estimate_sentence(item, planner_name, planner_diagnostics, objective_name)
        trace = {
            "run_mode": "lab_ask",
            "round_id": round_id,
            "recommendation_id": recommendation_id,
            "rank": rank,
            "candidate": candidate,
            "controller_action": "keep_planner_batch",
            "controller_boundary": "recommend_only_wait_for_measured_result",
            "oracle_evaluation_disabled": True,
            "evidence_refs": evidence_refs,
            "planner_diagnostics": planner_diagnostics,
            "planner_error": planner_error,
            "proposed_by": str(item.get("proposed_by") or ""),
            "descriptor_profile": descriptor_profile,
            "descriptor_contrast_to_anchor": descriptor_contrast,
            "descriptor_signal": descriptor_signal,
            "created_at": created_at,
        }
        recommendation = {
            "round_id": round_id,
            "recommendation_id": recommendation_id,
            "rank": rank,
            "status": "pending",
            "candidate": candidate,
            "rationale": rationale,
            "planner_name": planner_name,
            "planner_error": planner_error,
            "planner_warnings": _planner_warnings(planner_diagnostics),
            "proposed_by": str(item.get("proposed_by") or ""),
            "controller_action": "keep_planner_batch",
            "descriptor_profile": descriptor_profile,
            "descriptor_contrast_to_anchor": descriptor_contrast,
            "descriptor_signal": descriptor_signal,
            "evidence_refs": evidence_refs,
            "created_at": created_at,
            "result": "",
            "failure_reason": "",
            "notes": "",
        }
        recommendations.append(recommendation)
        trace_records.append(trace)
    return recommendations, trace_records


def _build_agentic_rationale(
    *,
    controller_plan: dict[str, Any],
    action_package: dict[str, Any],
    semantic_assessment: dict[str, Any],
    evidence_refs: list[str],
    planner_error: str,
    batch_role: str = "",
    batch_role_reason: str = "",
    batch_contract: dict[str, Any] | None = None,
    batch_slot: dict[str, Any] | None = None,
    descriptor_contrast: dict[str, Any] | None = None,
    descriptor_signal: dict[str, Any] | None = None,
    relation: dict[str, Any] | None = None,
) -> str:
    action = (
        action_package.get("executed_execution_action")
        or controller_plan.get("executed_execution_action")
        or "direct_bo_pick"
    )
    role_label = batch_role.replace("_", " ") if batch_role else "batch member"
    role_article = "an" if role_label[:1].lower() in {"a", "e", "i", "o", "u"} else "a"
    contract = dict(batch_contract or {})
    slot = dict(batch_slot or {})
    pieces = [
        f"TRACE selected this condition as {role_article} {role_label} using {action} under lab ask/tell mode."
    ]

    def _append_unique(text: str, *, prefix: str = "") -> None:
        text = str(text or "").strip()
        if not text:
            return
        sentence = prefix + text.rstrip(".") + "."
        normalized = " ".join(sentence.lower().split())
        existing = {" ".join(piece.lower().split()) for piece in pieces}
        if normalized not in existing:
            pieces.append(sentence)

    batch_strategy = str(contract.get("batch_strategy") or "").strip()
    _append_unique(batch_strategy, prefix="Batch strategy: ")
    slot_purpose = str(slot.get("batch_slot_purpose") or "").strip()
    _append_unique(slot_purpose)
    _append_unique(batch_role_reason)
    slot_rationale = str(slot.get("batch_slot_rationale") or "").strip()
    _append_unique(slot_rationale)
    slot_risk = str(slot.get("batch_slot_risk_note") or "").strip()
    _append_unique(slot_risk, prefix="Risk note: ")
    descriptor_sentence = _descriptor_contrast_sentence(
        descriptor_contrast or {},
        descriptor_signal or {},
    )
    if descriptor_sentence:
        pieces.append(descriptor_sentence)
    relation_text = relation_sentence(relation or {})
    if relation_text:
        pieces.append(relation_text)
    if not slot_rationale:
        reasoning = str(controller_plan.get("reasoning") or "").strip()
        if reasoning:
            pieces.append(reasoning)
    soft_comment = str(semantic_assessment.get("soft_comment") or "").strip()
    if soft_comment:
        pieces.append(soft_comment)
    if evidence_refs:
        pieces.append("Scoped evidence refs: " + ", ".join(evidence_refs) + ".")
    if planner_error:
        pieces.append(f"Planner fallback was used after: {planner_error}.")
    return " ".join(pieces)


def _descriptor_signal_summary(
    descriptor_profile: dict[str, Any],
    descriptor_contrast: dict[str, Any],
) -> dict[str, Any]:
    contrasted_variables = [
        name
        for name, payload in descriptor_contrast.items()
        if isinstance(payload, dict) and payload.get("top_descriptor_deltas")
    ]
    profiled_variables = [
        name
        for name, payload in descriptor_profile.items()
        if isinstance(payload, dict) and payload.get("numeric_descriptor_count", 0)
    ]
    return {
        "profiled_variables": profiled_variables,
        "contrasted_variables": contrasted_variables,
        "has_descriptor_contrast": bool(contrasted_variables),
    }


def _descriptor_contrast_sentence(
    descriptor_contrast: dict[str, Any],
    descriptor_signal: dict[str, Any],
) -> str:
    if not descriptor_signal.get("has_descriptor_contrast"):
        return ""
    phrases: list[str] = []
    for variable, payload in descriptor_contrast.items():
        if not isinstance(payload, dict):
            continue
        deltas = payload.get("top_descriptor_deltas") or {}
        if not deltas:
            continue
        names = list(deltas.keys())[:2]
        from_value = payload.get("from", "")
        to_value = payload.get("to", "")
        if names:
            phrases.append(
                f"{variable} {from_value} -> {to_value} shifts {', '.join(names)}"
            )
        if len(phrases) >= 2:
            break
    if not phrases:
        return ""
    return "Descriptor contrast relative to the planner anchor: " + "; ".join(phrases) + "."


def _campaign_from_observations(
    *,
    observations: ObservationTable,
    design_space: DesignSpace,
    param_space: ParameterSpace,
    value_space: ParameterSpace,
    variable_names: list[str],
    objective_name: str,
) -> Campaign:
    campaign = Campaign()
    campaign.set_param_space(param_space)
    campaign.set_value_space(value_space)
    # Completed runs plus failed runs reported with a number: a measured failure tells the
    # model that region is poor.
    for row in observations.model_rows(objective_name):
        candidate = _optimizer_candidate_values(
            design_space,
            row,
            variable_names=variable_names,
        )
        value = float(row[objective_name])
        vector = ParameterVector().from_dict(candidate, param_space=param_space)
        campaign.add_observation(vector, value)
    return campaign


def _value_space(objective_name: str) -> ParameterSpace:
    space = ParameterSpace()
    space.add(ParameterContinuous(name=objective_name, low=0.0, high=100.0))
    return space


def _candidate_to_dict(sample: Any, param_space: ParameterSpace) -> dict[str, Any]:
    if hasattr(sample, "to_dict"):
        try:
            data = sample.to_dict()
            return {param.name: _json_safe(data[param.name]) for param in param_space}
        except Exception:  # noqa: BLE001
            pass
    if isinstance(sample, dict):
        return {param.name: _json_safe(sample.get(param.name)) for param in param_space}
    return {param.name: _json_safe(getattr(sample, param.name)) for param in param_space}


def _lab_display_candidate(
    design_space: DesignSpace,
    candidate: dict[str, Any],
    *,
    condition_names: list[str],
) -> dict[str, str]:
    display: dict[str, str] = {}
    for name in condition_names:
        variable = _find_design_variable(design_space, name)
        value = candidate.get(name, "")
        if variable is None:
            display[name] = _clean(value)
            continue
        if variable.kind == "continuous":
            numeric = _parse_numeric_value(value)
            if numeric is None:
                display[name] = _clean(value)
                continue
            rounded = _round_numeric_for_variable(variable, numeric)
            display[name] = _format_numeric_with_unit(rounded, variable.unit)
            continue
        if variable.kind == "discrete_numeric":
            option = _match_design_option(variable, _clean(value))
            if option is not None:
                display[name] = _display_design_option(variable, option)
            else:
                numeric = _parse_numeric_value(value)
                display[name] = (
                    _format_numeric_with_unit(numeric, variable.unit)
                    if numeric is not None
                    else _clean(value)
                )
            continue
        option = _match_design_option(variable, _clean(value))
        if option is not None:
            display[name] = str(option.value)
        else:
            display[name] = _clean(value)
    return display


def _optimizer_candidate_values(
    design_space: DesignSpace,
    candidate: dict[str, Any],
    *,
    variable_names: list[str],
) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for name in variable_names:
        variable = _find_design_variable(design_space, name)
        raw_value = candidate.get(name, "")
        if variable is None:
            values[name] = raw_value
            continue
        if variable.kind == "continuous":
            numeric = _parse_numeric_value(raw_value)
            if numeric is None:
                raise ValueError(f"Continuous variable `{name}` requires a numeric value.")
            values[name] = _round_numeric_for_variable(variable, numeric)
            continue
        option = _match_design_option(variable, _clean(raw_value))
        values[name] = str(option.value) if option is not None else _clean(raw_value)
    return values


def _optimization_key(
    design_space: DesignSpace,
    candidate: dict[str, Any],
    variable_names: list[str],
) -> tuple[str, ...]:
    values = _optimizer_candidate_values(
        design_space,
        candidate,
        variable_names=variable_names,
    )
    return tuple(_normalize_condition_value(values.get(name, "")) for name in variable_names)


def _observation_candidate_keys(
    observations: ObservationTable,
    design_space: DesignSpace,
    variable_names: list[str],
    *,
    include_failed: bool = False,
) -> set[tuple[str, ...]]:
    """Condition keys of the observed runs. `include_failed` adds failed and skipped runs (an ask
    excludes those too); the import duplicate check leaves them out, so a retry can be imported."""
    keys: set[tuple[str, ...]] = set()
    for row in observations.rows:
        if not include_failed and str(row.get("status", "")).strip().lower() in {"failed", "skipped"}:
            continue
        try:
            keys.add(_optimization_key(design_space, row, variable_names))
        except ValueError:
            continue
    return keys


def _json_safe(value: Any) -> Any:
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:  # noqa: BLE001
            pass
    return value


def _pending_recommendation_keys(
    project: LabProject,
    design_space: DesignSpace,
    variable_names: list[str],
) -> set[tuple[str, ...]]:
    keys: set[tuple[str, ...]] = set()
    for batch in project.load_batches():
        for recommendation in batch.recommendations:
            if str(recommendation.get("status") or "pending").lower() != "pending":
                continue
            candidate = recommendation.get("candidate") or {}
            try:
                keys.add(_optimization_key(design_space, candidate, variable_names))
            except ValueError:
                continue
    return keys


def _exclude_candidate_keys(
    variable_names: list[str],
    banned_keys: set[tuple[str, ...]],
    *,
    design_space: DesignSpace,
):
    banned = set(banned_keys)

    def _constraint(values: Any) -> bool:
        if hasattr(values, "to_dict"):
            data = values.to_dict()
        elif isinstance(values, dict):
            data = values
        elif hasattr(values, "tolist"):
            raw_values = values.tolist()
            if raw_values and isinstance(raw_values[0], list):
                raw_values = raw_values[0]
            data = {
                name: raw_values[index] if index < len(raw_values) else ""
                for index, name in enumerate(variable_names)
            }
        elif isinstance(values, (list, tuple)):
            data = {
                name: values[index] if index < len(values) else ""
                for index, name in enumerate(variable_names)
            }
        else:
            data = {name: getattr(values, name) for name in variable_names}
        try:
            key = _optimization_key(design_space, data, variable_names)
        except ValueError:
            return False
        return key not in banned

    return ExclusionConstraint(
        variable_names=variable_names,
        excluded_keys=banned,
        normalize_value=_normalize_condition_value,
        check=_constraint,
    )


def _estimate_sentence(
    item: dict[str, Any],
    planner_name: str,
    planner_diagnostics: dict[str, Any] | None,
    objective_name: str,
) -> str:
    """One sentence on why the planner picked this condition (bo_only has no agent to explain it)."""
    estimate = item.get("model_estimate") or {}
    proposer = str(item.get("proposed_by") or "").strip().lower()
    if estimate:
        text = (
            f" Model prediction for this condition: {objective_name} ≈ {float(estimate['predicted']):.3g} "
            f"± {float(estimate['uncertainty']):.3g} (1 sd)"
        )
        if proposer and proposer != "random":
            text += f"; picked by {proposer.upper()}, which weighs the prediction against its uncertainty"
        return text + "."
    if (planner_diagnostics or {}).get("selection_mode") == "random_initial_design":
        return " Seeded random initial design: fewer than two different results so far, so no model prediction yet."
    if planner_name != "chunked_gp":
        return f" The {planner_name} planner gives no per-condition prediction."
    return ""


def _build_lab_rationale(
    *,
    planner_name: str,
    evidence_cards: list[Any],
    planner_error: str,
) -> str:
    base = (
        f"{planner_name} proposed this condition under lab ask/tell mode; "
        "TRACE records the recommendation and waits for a measured result."
    )
    if planner_error:
        base += f" Planner fallback was used after: {planner_error}."
    if evidence_cards:
        refs = ", ".join(card.card_id for card in evidence_cards if card.card_id)
        if refs:
            base += f" Scoped evidence available: {refs}."
    return base


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_evidence_cards(project: LabProject, config: Any, cards: list[Any]) -> tuple[Path, str]:
    """Back up the project's evidence file (and project.yaml when a CSV evidence file is converted to
    evidence_cards.jsonl), then write `cards`. Call with the project lock held. Returns (backup_dir, converted_from)."""
    backup_dir = _unique_backup_dir(
        project.project_dir.parent / "_backups" / f"{project.project_dir.name}_evidence_{_timestamp_for_path()}"
    )
    backup_dir.mkdir(parents=True)
    old_path = project.evidence_path
    if old_path.exists():
        shutil.copy2(old_path, backup_dir / old_path.name)
    converted_from = ""
    if not config.evidence_file.lower().endswith(".jsonl"):
        shutil.copy2(project.config_path, backup_dir / "project.yaml")
        converted_from = config.evidence_file
        project.write_config(replace(config, evidence_file="evidence_cards.jsonl"))
    EvidenceStore(cards).write_jsonl(project.evidence_path)
    return backup_dir, converted_from


def _timestamp_for_path() -> str:
    # Local time, like the evidence work files (literature.py) and the FounDryClaw tool's files, so names line up.
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _unique_backup_dir(base: Path) -> Path:
    if not base.exists():
        return base
    for index in range(2, 1000):
        candidate = base.parent / f"{base.name}_{index}"
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Could not allocate a unique backup directory near {base}.")


def _unique_file(path: Path) -> Path:
    """`path`, or `<stem>_2<suffix>`, `<stem>_3<suffix>`, ... when it is taken."""
    if not path.exists():
        return path
    for index in range(2, 1000):
        candidate = path.with_name(f"{path.stem}_{index}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Could not allocate a unique file name near {path}.")


_UNSAFE_FILE_CHARS = re.compile(r'[\x00-\x1f<>:"/\\|?*]')


def _paper_file_name(name: Any, index: int) -> str:
    """A safe file name for an uploaded paper: the base name only, ending in .pdf."""
    base = Path(str(name or "").replace("\\", "/")).name
    base = _UNSAFE_FILE_CHARS.sub("_", base).strip(" .")
    if not base:
        base = f"paper_{index}.pdf"
    if not base.lower().endswith(".pdf"):
        base += ".pdf"
    if len(base) > 150:
        base = base[:146].rstrip(" .") + ".pdf"
    return base


def _slim_paper_record(record: dict[str, Any]) -> dict[str, Any]:
    """A paper's manifest record without the server-side path and hash."""
    keys = ("source_id", "label", "file", "status", "title", "page_count", "doi", "references_from_page", "tables",
            "readable_tables", "packets", "note", "error")
    return {key: record[key] for key in keys if key in record}


def _clean(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


class _LabPlannerEnv:
    def __init__(self, *, goal: str) -> None:
        self.goal = goal
