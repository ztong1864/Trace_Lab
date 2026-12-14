"""Evidence cards from papers over HTTP: papers, packets, drafts, review sheet, accept, progress."""

import base64
import csv
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from chem_agent_bo.lab import literature
from chem_agent_bo.lab import service as lab_service
from chem_agent_bo.lab.api import create_app
from chem_agent_bo.lab.service import LabBOService

from test_lab_evidence_workflow import _LONG, _minimal_pdf
from test_lab_mode import _create_small_project

HAS_PDFTOTEXT = bool(shutil.which("pdftotext"))
QUOTE = "Table 1 entry 1 toluene gave 87% yield with Fe(NO3)3 and TEMPO at 25 C."
GOOD_DRAFT = {
    "finding_id": "toluene",
    "page": 1,
    "quote": QUOTE,
    "summary": "Toluene gave 87% yield of the lactone with Fe(NO3)3 and TEMPO at 25 C in Table 1, entry 1.",
    "variable_scope": ["Solvent"],
    "proposed_mapping_status": "same_reaction_family",
    "confidence": 0.8,
    "transferability_note": "A simple diol at 25 C; the project uses another diol and temperature.",
}
BAD_DRAFT = dict(
    GOOD_DRAFT,
    finding_id="water",
    quote="Water gave 12% yield in this solvent screen with no catalyst present at all.",
    summary="Water gave 12% yield of the lactone in the solvent screen without any catalyst present.",
)
# "~" becomes byte 0xAE, the "fi" ligature in the standard encoding of the test PDF's font: pdftotext reads "ﬁ"
# (U+FB01), a character GBK -- the code page Excel's plain "CSV" uses on Chinese Windows -- cannot store.
LIGATURE_TEXT = "After the ~rst run the catalyst gave 87% yield of the lactone in toluene at 25 C under oxygen."
LIGATURE_QUOTE = LIGATURE_TEXT.replace("~", "ﬁ")
LIGATURE_DRAFT = dict(
    GOOD_DRAFT,
    finding_id="first_run",
    quote=LIGATURE_QUOTE,
    summary="After the first run the catalyst gave 87% yield of the lactone in toluene at ∼25 C.",
    transferability_note="A simple diol at 25 C, eﬀectively room temperature; the project runs warmer.",
)


def _excel_plain_csv(text: str) -> str:
    """What comes back from Excel's plain "CSV" save on Chinese Windows: GBK, unknown characters as '?'."""
    return text.encode("gbk", errors="replace").decode("gb18030")


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


# A page of ordinary sentences for the digest and page-view test. The test PDF wraps its text at 80 characters, as a
# real paper does, and pdftotext then returns those lines differently: the xpdf build Git ships (a developer's PC) joins
# them into one paragraph, Poppler (the server's image) keeps every visual line. _LONG cannot show that both give the
# same sentences: it repeats one sentence that ends in "25 C." (a unit, not a sentence end), so it is one long
# "sentence" that only the xpdf output lets through. Sentences that end in a plain full stop are split the same way
# from either output.
_PROSE_PAGE = (
    "The oxidation of diol 1a in toluene gave lactone 2a in 87% yield under the standard conditions. "
    "Replacing TEMPO with 4-OH-TEMPO lowered the yield to 52% after 12 h. "
    "Under air instead of oxygen, only 38% of 2a was obtained. "
    "Without KCl, no lactone was detected."
)


class _EvidenceApi(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "root"
        self.project = _create_small_project(
            LabBOService(projects_root=self.root), "ev", reaction_scope="oxidative lactonization of diols"
        )
        self.work = literature.work_dir(self.project.project_dir)
        self.client = TestClient(create_app(self.root))
        self.paper = _minimal_pdf([_LONG + " doi 10.1002/cjoc.202200768.", _LONG])

    def post(self, suffix, payload=None):
        return self.client.post(f"/api/projects/ev/evidence/{suffix}", json=payload or {})

    def add_papers(self, *named):
        response = self.post("papers", {"papers": [{"name": name, "content_b64": _b64(data)} for name, data in named]})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def card_count(self):
        return self.client.get("/api/projects/ev/evidence").json()["count"]


@unittest.skipUnless(HAS_PDFTOTEXT, "pdftotext (poppler) is not installed")
class PaperRoundTripTests(_EvidenceApi):
    def ready_source(self):
        result = self.add_papers(("Fe(NO3)3+TEMPO-rt°.pdf", self.paper))
        self.assertEqual(result["ready_count"], 1)
        return result["papers"][0]["source_id"]

    def drafts(self, source_id, *drafts, name="round1", mode="replace"):
        jsonl = "".join(json.dumps(dict(item, source_id=source_id)) + "\n" for item in drafts)
        return self.post("drafts", {"jsonl": jsonl, "name": name, "mode": mode})

    def filled(self, csv_text, decision="accept", **edits):
        rows = list(csv.DictReader(io.StringIO(csv_text.lstrip("﻿"))))
        for row in rows:
            row["decision"] = decision
            row.update(edits)
        out = io.StringIO()
        writer = csv.DictWriter(out, fieldnames=literature.SHEET_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
        return out.getvalue()

    def test_papers_are_prepared_once_and_their_packets_come_back(self):
        result = self.add_papers(("good.pdf", self.paper), ("scan.pdf", _minimal_pdf(["", ""])))
        by_file = {item["file"]: item for item in result["papers"]}
        self.assertEqual(by_file["good.pdf"]["status"], "ready")
        self.assertEqual(by_file["good.pdf"]["doi"], "10.1002/cjoc.202200768")
        self.assertEqual(by_file["scan.pdf"]["status"], "needs_ocr")
        self.assertNotIn("path", by_file["good.pdf"], "server paths stay on the server")
        self.assertTrue((self.work / "pdfs" / "good.pdf").exists())

        again = self.add_papers(("renamed copy.pdf", self.paper))
        self.assertTrue(again["papers"][0]["already_added"])
        self.assertEqual(again["papers"][0]["source_id"], by_file["good.pdf"]["source_id"])
        self.assertEqual(len(literature.read_manifest(self.project.project_dir)), 2)
        self.assertFalse((self.work / "pdfs" / "renamed copy.pdf").exists())

        packets = self.client.get(
            "/api/projects/ev/evidence/packets", params={"source_id": by_file["good.pdf"]["source_id"]}
        )
        self.assertEqual(packets.status_code, 200, packets.text)
        body = packets.json()
        self.assertEqual({item["name"] for item in body["context"]["variables"]}, {"Catalyst", "Solvent", "Base"})
        self.assertIn("=== PAGE 1 (reading order) ===", body["packets"][0]["text"])
        self.assertIn("87% yield", body["packets"][0]["text"])

        missing = self.client.get("/api/projects/ev/evidence/packets", params={"source_id": "nope"})
        self.assertEqual(missing.status_code, 404)
        scanned = self.client.get(
            "/api/projects/ev/evidence/packets", params={"source_id": by_file["scan.pdf"]["source_id"]}
        )
        self.assertEqual(scanned.status_code, 400)
        self.assertIn("needs_ocr", scanned.json()["detail"])

    def test_digests_pages_and_the_papers_left_to_draft(self):
        paper = _minimal_pdf([_LONG + " doi 10.1002/cjoc.202200768.", _PROSE_PAGE])
        added = self.add_papers(("good.pdf", paper), ("scan.pdf", _minimal_pdf(["", ""])))
        self.assertEqual([item["label"] for item in added["papers"]], ["P1", "P2"])
        source_id = added["papers"][0]["source_id"]

        digests = self.client.get("/api/projects/ev/evidence/digests")
        self.assertEqual(digests.status_code, 200, digests.text)
        body = digests.json()
        self.assertEqual({item["name"] for item in body["context"]["variables"]}, {"Catalyst", "Solvent", "Base"})
        ready, scanned = body["papers"]
        self.assertTrue(ready["digest"].startswith(f"=== PAPER P1 | source_id {source_id} ==="))
        self.assertIn("87% yield", ready["digest"])
        self.assertEqual(ready["drafting"], "not_drafted")
        self.assertNotIn("digest", scanned, "a scanned paper has no text to digest")
        self.assertTrue((self.work / "digests" / f"{source_id}.txt").exists())

        one = self.client.get("/api/projects/ev/evidence/digests", params={"source_ids": "p1"}).json()
        self.assertEqual([item["source_id"] for item in one["papers"]], [source_id])
        missing = self.client.get("/api/projects/ev/evidence/digests", params={"source_ids": "P1,P7"})
        self.assertEqual(missing.status_code, 404)
        self.assertIn("`P7`", missing.json()["detail"])

        page = self.client.get("/api/projects/ev/evidence/page", params={"source_id": "P1", "page": 2})
        self.assertEqual(page.status_code, 200, page.text)
        self.assertEqual((page.json()["source_id"], page.json()["label"]), (source_id, "P1"))
        self.assertIn("page 2 of 2", page.json()["text"])
        self.assertIn("87% yield", page.json()["text"])
        self.assertEqual(self.client.get("/api/projects/ev/evidence/page", params={"source_id": "P1", "page": 3}).status_code, 400)
        self.assertEqual(self.client.get("/api/projects/ev/evidence/page", params={"source_id": "P2", "page": 1}).status_code, 400)
        self.assertEqual(self.client.get("/api/projects/ev/evidence/page", params={"source_id": "P9", "page": 1}).status_code, 404)

        self.assertEqual(self.client.get("/api/projects/ev/evidence/work").json()["not_drafted"], ["P1"])
        report = self.post("drafts", {"jsonl": json.dumps({"source_id": "P1", "no_findings": "Only a solvent screen."})})
        self.assertEqual(report.status_code, 200, report.text)
        self.assertEqual((report.json()["no_findings"], report.json()["rejected"]), (1, 0))
        status = self.client.get("/api/projects/ev/evidence/work").json()
        self.assertEqual(status["not_drafted"], [])
        self.assertEqual([paper["drafting"] for paper in status["papers"]], ["no_findings", "not_drafted"])
        self.assertEqual(status["verified"]["skipped"], 1)

    def test_same_paper_twice_in_one_request_is_stored_once(self):
        result = self.add_papers(("a.pdf", self.paper), ("b.pdf", self.paper))
        statuses = [item["status"] for item in result["papers"]]
        self.assertEqual(statuses, ["ready", "duplicate"])
        self.assertEqual(len(literature.read_manifest(self.project.project_dir)), 1)

    def test_from_paper_to_imported_card(self):
        source_id = self.ready_source()
        checked = self.drafts(source_id, GOOD_DRAFT, BAD_DRAFT, name="../round1")
        self.assertEqual(checked.status_code, 200, checked.text)
        report = checked.json()
        self.assertEqual((report["checked"], report["ok"], report["rejected"]), (2, 1, 1))
        self.assertIn("quote_not_found", report["by_code"])
        self.assertEqual(report["drafts_file"], "round1.jsonl")
        self.assertEqual([path.name for path in (self.work / "drafts").iterdir()], ["round1.jsonl"])
        self.assertFalse((self.work / "round1.jsonl").exists())

        sheet = self.post("sheet")
        self.assertEqual(sheet.status_code, 200, sheet.text)
        self.assertEqual((sheet.json()["row_count"], sheet.json()["skipped"]), (1, 1))
        self.assertIn(f"{source_id}_toluene", sheet.json()["csv"])

        accepted = self.post("accept", {"sheet_csv": self.filled(sheet.json()["csv"])})
        self.assertEqual(accepted.status_code, 200, accepted.text)
        result = accepted.json()
        self.assertEqual((result["accepted"], result["imported_count"]), (1, 1))
        self.assertEqual(result["card_ids"], [f"{source_id}_toluene"])
        self.assertTrue(Path(result["backup_dir"]).exists())
        self.assertTrue(result["uploaded_sheet"].startswith("review_sheet_uploaded_"))
        self.assertTrue((self.work / result["uploaded_sheet"]).exists())
        self.assertEqual(self.card_count(), 1)

        again = self.post("accept", {"sheet_csv": self.filled(sheet.json()["csv"])})
        self.assertEqual(again.status_code, 400, "the same card cannot be imported twice")
        self.assertIn("already exist", json.dumps(again.json()["detail"]))
        self.assertEqual(self.card_count(), 1)

        status = self.client.get("/api/projects/ev/evidence/work").json()
        self.assertTrue(status["started"])
        self.assertEqual([paper["status"] for paper in status["papers"]], ["ready"])
        self.assertEqual(status["drafts"], [{"file": "round1.jsonl", "lines": 2}])
        self.assertEqual((status["verified"]["ok"], status["verified"]["rejected"]), (1, 1))
        latest_upload = status["uploaded_sheets"][-1]
        self.assertEqual(len(status["uploaded_sheets"]), 2)
        self.assertEqual(
            status["sheet"], {"file": latest_upload, "rows": 1, "accept": 1, "reject": 0, "undecided": 0},
            "the decisions are read from the chemist's latest uploaded sheet",
        )
        self.assertEqual((status["accepted_cards"], status["accepted_removed"]), (1, 0))

        undo = self.client.post(
            "/api/projects/ev/evidence/import",
            json={"mode": "replace", "cards": [{"card_id": "old_card", "summary": "A card from before, restored by undo."}]},
        )
        self.assertEqual(undo.status_code, 200, undo.text)
        status = self.client.get("/api/projects/ev/evidence/work").json()
        self.assertEqual((status["accepted_cards"], status["accepted_removed"]), (0, 1), "an undone card is not counted")

        rebuilt = self.post("sheet", {"force": True})
        self.assertEqual(rebuilt.status_code, 200, rebuilt.text)
        status = self.client.get("/api/projects/ev/evidence/work").json()
        self.assertEqual(status["sheet"]["file"], literature.SHEET_NAME, "a sheet built after the upload is a new round")
        self.assertEqual(status["sheet"]["accept"], 0)

    def test_append_adds_to_the_same_drafts_file(self):
        source_id = self.ready_source()
        self.drafts(source_id, GOOD_DRAFT)
        report = self.drafts(source_id, BAD_DRAFT, mode="append").json()
        self.assertEqual(report["checked"], 2)
        report = self.drafts(source_id, GOOD_DRAFT).json()
        self.assertEqual(report["checked"], 1, "replace starts the file over")

    def test_an_edited_quote_stops_the_whole_import(self):
        source_id = self.ready_source()
        self.drafts(source_id, GOOD_DRAFT)
        sheet = self.post("sheet").json()
        edited = self.filled(sheet["csv"], supporting_excerpt=QUOTE.replace("87%", "97%"))
        response = self.post("accept", {"sheet_csv": edited})
        self.assertEqual(response.status_code, 400)
        detail = response.json()["detail"]
        self.assertTrue(detail["problems"], detail)
        self.assertRegex(" ".join(detail["problems"]), "quote_not_found|quote_edited_not_verbatim")
        self.assertEqual(self.card_count(), 0)

    def test_a_sheet_with_decisions_is_only_replaced_with_force(self):
        source_id = self.ready_source()
        self.drafts(source_id, GOOD_DRAFT)
        sheet = self.post("sheet").json()
        (self.work / literature.SHEET_NAME).write_text(self.filled(sheet["csv"]), encoding="utf-8-sig")
        refused = self.post("sheet")
        self.assertEqual(refused.status_code, 400)
        self.assertIn("already has 1 decision", refused.json()["detail"])
        forced = self.post("sheet", {"force": True})
        self.assertEqual(forced.status_code, 200, forced.text)
        self.assertEqual(len(list(self.work.glob("review_sheet_2*.csv"))), 1, "the old sheet is kept")

    def test_undo_removes_only_the_cards_a_sheet_added_even_from_an_empty_project(self):
        self.assertEqual(self.card_count(), 0, "the project starts without evidence cards")
        source_id = self.ready_source()
        self.drafts(source_id, GOOD_DRAFT)
        accepted = self.post("accept", {"sheet_csv": self.filled(self.post("sheet").json()["csv"])}).json()
        card_id = f"{source_id}_toluene"
        self.assertEqual(accepted["card_ids"], [card_id])
        later = self.post("import", {"cards": [{"card_id": "later_card", "summary": "A card added after the sheet."}]})
        self.assertEqual(later.json()["card_ids"], ["later_card"], "import reports the ids it added")

        removed = self.post("remove", {"card_ids": [card_id, "missing_card", card_id]})
        self.assertEqual(removed.status_code, 200, removed.text)
        result = removed.json()
        self.assertEqual((result["removed"], result["not_found"], result["card_count"]), ([card_id], ["missing_card"], 1))
        self.assertTrue((Path(result["backup_dir"]) / "evidence_cards.jsonl").exists())
        put_back = result["removed_cards"]
        self.assertEqual([card["card_id"] for card in put_back], [card_id])
        self.assertIn("source_path", put_back[0], "removed cards come back with every field")
        cards = self.client.get("/api/projects/ev/evidence").json()["cards"]
        self.assertEqual([card["card_id"] for card in cards], ["later_card"], "a card added later stays")
        status = self.client.get("/api/projects/ev/evidence/work").json()
        self.assertEqual((status["accepted_cards"], status["accepted_removed"]), (0, 1))

        emptied = self.post("remove", {"card_ids": ["later_card"]})
        self.assertEqual((emptied.status_code, emptied.json()["card_count"]), (200, 0), emptied.text)
        self.assertEqual(self.card_count(), 0, "back to a project without cards")

        restored = self.post("import", {"cards": put_back, "mode": "append"})
        self.assertEqual(restored.status_code, 200, restored.text)
        every = self.client.get("/api/projects/ev/evidence", params={"include_hidden": "true"}).json()["cards"]
        self.assertEqual(every, put_back, "an append import of removed_cards puts the card back as it was")

    def ligature_sheet(self):
        paper = _minimal_pdf([LIGATURE_TEXT + " doi 10.1002/cjoc.202200768.", _LONG]).replace(b"~", b"\xae")
        source_id = self.add_papers(("ligature.pdf", paper))["papers"][0]["source_id"]
        report = self.drafts(source_id, LIGATURE_DRAFT).json()
        self.assertEqual(report["ok"], 1, report)
        return self.post("sheet").json()["csv"]

    def test_a_sheet_saved_as_plain_csv_by_excel_gets_its_characters_back(self):
        saved = _excel_plain_csv(self.filled(self.ligature_sheet()))
        self.assertIn("?rst run", saved)
        response = self.post("accept", {"sheet_csv": saved})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(
            sorted(response.json()["restored_cells"]),
            ["row 2 summary", "row 2 supporting_excerpt", "row 2 transferability_note"],
        )
        card = self.client.get("/api/projects/ev/evidence").json()["cards"][0]
        self.assertEqual(card["supporting_excerpt"], LIGATURE_QUOTE)
        self.assertIn("∼25 C", card["summary"])
        self.assertIn("eﬀectively", card["transferability_note"])

    def test_a_question_mark_that_cannot_be_put_back_says_how_to_save(self):
        edited = self.filled(self.ligature_sheet(), supporting_excerpt=LIGATURE_QUOTE.replace("ﬁrst", "?irst"))
        response = self.post("accept", {"sheet_csv": edited})
        self.assertEqual(response.status_code, 400)
        problems = " ".join(response.json()["detail"]["problems"])
        self.assertIn("CSV UTF-8", problems)
        self.assertEqual(self.card_count(), 0)


class RestoreReplacedCharactersTests(unittest.TestCase):
    def test_question_marks_where_the_original_had_other_characters_are_put_back(self):
        original = "aﬀording 98% yield at ∼23 °C"
        saved = _excel_plain_csv(original)
        self.assertEqual(saved, "a?ording 98% yield at ?23 °C")
        self.assertEqual(literature.restore_replaced_characters(saved, original), original)

    def test_two_question_marks_for_a_character_outside_the_bmp(self):
        original = "yield of the \U0001d6fc-amino acid"
        self.assertEqual(literature.restore_replaced_characters("yield of the ??-amino acid", original), original)

    def test_the_reviewers_own_edits_are_kept(self):
        original = "Toluene gave 87% yield at ∼25 C."
        edited = "Toluene gave the highest yield at ?25 C."
        self.assertEqual(
            literature.restore_replaced_characters(edited, original), "Toluene gave the highest yield at ∼25 C."
        )

    def test_other_question_marks_are_left_alone(self):
        for edited, original in (
            ("Why? 87%", "Why? 87%"),
            ("87? yield", "87% yield"),  # an ASCII character was replaced: that is an edit
            ("Is it ? or not", "Is it or not"),
            ("a ? from nowhere", ""),
        ):
            self.assertEqual(literature.restore_replaced_characters(edited, original), edited)


class PaperUploadRuleTests(_EvidenceApi):
    def test_bad_uploads_are_refused_before_anything_is_stored(self):
        cases = {
            "not a PDF": {"papers": [{"name": "notes.pdf", "content_b64": _b64(b"plain text")}]},
            "not valid base64": {"papers": [{"name": "x.pdf", "content_b64": "%%%"}]},
            "At most 10": {"papers": [{"name": f"p{i}.pdf", "content_b64": _b64(self.paper)} for i in range(11)]},
            "at least one paper": {"papers": []},
        }
        for expected, payload in cases.items():
            response = self.post("papers", payload)
            self.assertEqual(response.status_code, 400, expected)
            self.assertIn(expected, response.json()["detail"])
        self.assertFalse(self.work.exists())
        unknown = self.client.post(
            "/api/projects/nope/evidence/papers", json={"papers": [{"name": "a.pdf", "content_b64": _b64(self.paper)}]}
        )
        self.assertIn(unknown.status_code, (400, 404))

    def test_missing_pdftotext_is_a_clear_error(self):
        with mock.patch.dict("os.environ", {"PDFTOTEXT": ""}), mock.patch.object(
            literature.shutil, "which", return_value=None
        ), mock.patch.object(literature, "_git_bundled_pdftotext", return_value=[]):
            response = self.post("papers", {"papers": [{"name": "a.pdf", "content_b64": _b64(self.paper)}]})
        self.assertEqual(response.status_code, 400)
        self.assertIn("pdftotext", response.json()["detail"])
        self.assertFalse(self.work.exists())

    def test_drafts_and_sheets_need_papers_first(self):
        drafts = self.post("drafts", {"jsonl": json.dumps(GOOD_DRAFT)})
        self.assertEqual(drafts.status_code, 400)
        self.assertIn("add papers first", drafts.json()["detail"])
        accept = self.post("accept", {"sheet_csv": "decision,card_id\n"})
        self.assertEqual(accept.status_code, 400)
        self.assertEqual(self.post("sheet").status_code, 400)

    def test_progress_of_a_project_without_papers(self):
        status = self.client.get("/api/projects/ev/evidence/work")
        self.assertEqual(status.status_code, 200, status.text)
        self.assertEqual(
            status.json(),
            {"handle": "ev", "started": False, "papers": [], "not_drafted": [], "drafts": [], "verified": None,
             "sheet": None,
             "uploaded_sheets": [], "accepted_cards": 0, "accepted_removed": 0},
        )

    def test_include_hidden_lists_every_card_with_every_field(self):
        imported = self.post("import", {"cards": [
            {"card_id": "shown", "summary": "A card the UI shows."},
            {"card_id": "hidden", "summary": "Out of scope.", "mapping_status": "out_of_scope"},
        ]})
        self.assertEqual(imported.status_code, 200, imported.text)
        shown = self.client.get("/api/projects/ev/evidence").json()["cards"]
        every = self.client.get("/api/projects/ev/evidence", params={"include_hidden": "true"}).json()["cards"]
        self.assertEqual([card["card_id"] for card in shown], ["shown"])
        self.assertEqual([card["card_id"] for card in every], ["shown", "hidden"])
        self.assertIn("source_path", every[0])

    def test_removing_cards_needs_card_ids_that_exist(self):
        self.post("import", {"cards": [{"card_id": "kept", "summary": "A card that must survive bad removals."}]})
        for payload, expected in (({"card_ids": []}, "card_ids"), ({}, "card_ids"), ({"card_ids": ["nope"]}, "None of")):
            response = self.post("remove", payload)
            self.assertEqual(response.status_code, 400, payload)
            self.assertIn(expected, response.json()["detail"])
        self.assertEqual(self.card_count(), 1)
        unknown = self.client.post("/api/projects/nope/evidence/remove", json={"card_ids": ["kept"]})
        self.assertEqual(unknown.status_code, 404)

    def test_writes_wait_for_a_running_ask(self):
        literature.write_context(self.project.project_dir)
        lock = lab_service._project_ask_lock(self.project.project_dir)
        self.assertTrue(lock.acquire(blocking=False))
        self.addCleanup(lock.release)
        with mock.patch.object(literature, "find_pdftotext", return_value="pdftotext"):
            papers = self.post("papers", {"papers": [{"name": "a.pdf", "content_b64": _b64(self.paper)}]})
        responses = {
            "papers": papers,
            "drafts": self.post("drafts", {"jsonl": json.dumps(GOOD_DRAFT)}),
            "sheet": self.post("sheet"),
            "accept": self.post("accept", {"sheet_csv": "decision,card_id\n"}),
            "remove": self.post("remove", {"card_ids": ["any"]}),
        }
        for name, response in responses.items():
            self.assertEqual(response.status_code, 409, f"{name}: {response.text}")
            self.assertIn("An ask is running", response.json()["detail"])


if __name__ == "__main__":
    unittest.main()
