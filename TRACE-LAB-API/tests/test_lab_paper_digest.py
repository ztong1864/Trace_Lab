"""Paper digests: table rows rebuilt from the -layout text, the digest a drafter reads instead of the whole paper,
the page view, the `rows` text quotes are checked against, labels (P1, P2, ...) and `no_findings` lines."""

import tempfile
import unittest
from pathlib import Path

from chem_agent_bo.lab import literature, paper_digest
from chem_agent_bo.lab.service import LabBOService

from test_lab_evidence_workflow import _CONTEXT, _GOOD, _OnDiskProject
from test_lab_mode import _create_small_project

# Page 2 of a two-column paper as `pdftotext -layout` prints it: prose on the left, Table 1 on the right with its
# note, then prose under the table. "(Table 1, entry 7)" in the left column is a mention, not a caption.
_LEFT = [
    "The oxidative lactonization of diols is a useful",
    "route to lactones. We screened solvents and the",
    "catalyst loading first (Table 1, entry 7) and found",
    "that toluene was the best solvent for the reaction.",
    "",
    "Under the optimized conditions, butane-1,4-diol",
    "gave the lactone 2a in 87% yield at 25 °C after",
    "24 h with 10 mol% Fe(NO3)3·9H2O and TEMPO in air.",
    "Without TEMPO no product was formed at all, which",
    "shows that both catalysts are needed for the work.",
    "Other diols were then tested under these conditions",
    "and gave the lactones in good yields (Scheme 2).12",
    "Electron-poor substrates reacted more slowly than",
    "electron-rich ones under the same conditions too.",
    "A gram-scale run gave 2a in 80% yield after 36 h.",
    "",
    "",
    "",
    "",
    "",
    "",
    "",
]
_RIGHT = [
    "Table 1 Optimization of the reaction conditionsa",
    "",
    "Entry   Fe (mol%)   Solvent    Yieldb (%)",
    "1       10          DCE        59",
    "2       10          THF        17",
    "7       10          Toluene    87 (81c)",
    "11      5           Toluene    68",
    "a Reaction conditions: 1a (1.0 mmol), Fe(NO3)3·9H2O,",
    "TEMPO (10 mol%), solvent (2 mL), air, 25 °C, 24 h.",
    "b NMR yield. c Isolated yield.",
    "",
    "With these conditions in hand, the scope of the",
    "reaction was explored with a range of diols and",
    "most of them gave the lactones in good yields of",
    "70-90% (Scheme 2), as discussed in detail below.",
    "",
    "",
    "",
    "",
    "",
    "",
    "",
]
_TABLE_PAGE = "\n".join(f"{left:<56}{right}".rstrip() for left, right in zip(_LEFT, _RIGHT))
_TITLE = "Iron-Catalyzed Aerobic Oxidative Lactonization of 1,4-Diols with TEMPO"
_PAGE_1 = (
    f"{_TITLE}\nA. Author and B. Author\n"
    "Abstract: An iron nitrate and TEMPO system turns 1,4-diols into lactones in up to 87% yield in air at room "
    "temperature, with no other oxidant and only 10 mol% of each catalyst.\n"
)
# Page 2 in reading order: each column's lines in turn, the table's cells one per line.
_READING_2 = "\n".join(
    [line for line in _LEFT if line]
    + ["Table 1 Optimization of the reaction conditionsa", "Entry", "Fe (mol%)", "Solvent", "Yieldb (%)"]
    + [cell for row in _RIGHT[3:7] for cell in row.split()]
    + [line for line in _RIGHT[7:] if line]
)
_REFERENCES = "References\n12 C. Chemist, J. Org. Chem. 2020, 85, 1-10, gave 99% yield at 25 °C in 2 h."
_PICTURE_TABLE_PAGE = (
    "Table 2 Scope of the lactonization\n"
    "\n"
    "a Reaction conditions: diol (0.5 mmol), Fe(NO3)3·9H2O (10 mol%), TEMPO (10 mol%), toluene, air, 25 °C, 24 h.\n"
    "\n"
    "The scheme above shows every diol that was tried in this work and how each one of them behaved here.\n"
)


def _texts(layout=None, reading=None, references_from=3):
    layout = layout or [_PAGE_1, _TABLE_PAGE, _REFERENCES]
    reading = reading or [_PAGE_1, _READING_2, _REFERENCES]
    return paper_digest.page_texts(layout, reading, references_from=references_from)


_RECORD = {"source_id": "paper_ab12cd34", "label": "P1", "file": "Paper.pdf", "page_count": 3,
           "references_from_page": 3, "doi": "10.1002/cjoc.202200768", "title": _TITLE}


class TableRowsTests(unittest.TestCase):
    def test_a_right_column_table_gives_its_rows_and_note(self):
        tables = paper_digest.find_tables(_TABLE_PAGE, 2)
        self.assertEqual(len(tables), 1, "the mention `(Table 1, entry 7)` in a sentence is not a caption")
        table = tables[0]
        self.assertEqual(table["caption"], "Table 1 Optimization of the reaction conditionsa")
        self.assertEqual(table["rows"][0], "Entry | Fe (mol%) | Solvent | Yieldb (%)")
        self.assertIn("7 | 10 | Toluene | 87 (81c)", table["rows"])
        self.assertTrue(table["reliable"])
        self.assertTrue(table["footnote"].startswith("a Reaction conditions: 1a (1.0 mmol)"))
        self.assertTrue(table["footnote"].endswith("b NMR yield. c Isolated yield."))
        everything = " ".join(table["rows"]) + table["footnote"]
        self.assertNotIn("butane", everything, "the left column is not part of the table")
        self.assertNotIn("scope of the", everything, "the prose under the table is not part of it")

    def test_a_table_that_is_a_picture_keeps_its_caption_and_note(self):
        tables = paper_digest.find_tables(_PICTURE_TABLE_PAGE, 4)
        self.assertEqual(len(tables), 1)
        self.assertEqual(tables[0]["rows"], [])
        self.assertFalse(tables[0]["reliable"])
        self.assertIn("Reaction conditions: diol (0.5 mmol)", tables[0]["footnote"])

        texts = _texts([_PAGE_1, _PICTURE_TABLE_PAGE], [_PAGE_1, _PICTURE_TABLE_PAGE], references_from=None)
        digest = paper_digest.paper_digest({**_RECORD, "references_from_page": None, "page_count": 2}, texts,
                                           page_hint="evidence_page P1")
        self.assertIn("[p2 table] Table 2 Scope of the lactonization (the table itself is a picture)", digest)
        self.assertIn("[p2 note] a Reaction conditions: diol (0.5 mmol)", digest)

    def test_rows_text_has_the_caption_rows_and_note_one_per_line(self):
        rows = _texts()["rows"]
        self.assertEqual(rows[0], "")
        lines = rows[1].splitlines()
        self.assertEqual(lines[0], "Table 1 Optimization of the reaction conditionsa")
        self.assertIn("7 | 10 | Toluene | 87 (81c)", lines)
        self.assertTrue(lines[-1].startswith("a Reaction conditions"))


class DigestTests(unittest.TestCase):
    def setUp(self):
        self.texts = _texts()
        self.digest = paper_digest.paper_digest(_RECORD, self.texts, page_hint="evidence_page P1")

    def test_the_digest_names_the_paper_and_shows_abstract_rows_note_and_sentences(self):
        digest = self.digest
        self.assertTrue(digest.startswith("=== PAPER P1 | source_id paper_ab12cd34 ==="))
        self.assertIn("References from p3", digest)
        self.assertIn(f"title (guessed from page 1): {_TITLE}", digest)
        self.assertIn("-- abstract --", digest)
        self.assertIn("[p2 row] 7 | 10 | Toluene | 87 (81c)", digest)
        self.assertIn("[p2 note] a Reaction conditions:", digest)
        self.assertIn("[p2 ★] Under the optimized conditions, butane-1,4-diol gave the lactone 2a in 87% yield", digest)
        self.assertIn("[p2] A gram-scale run gave 2a in 80% yield after 36 h.", digest)
        self.assertNotIn("99% yield", digest, "the references are left out")

    def test_the_title_is_guessed_from_page_one(self):
        self.assertEqual(self.texts["title"], _TITLE)
        self.assertEqual(paper_digest.guess_title(["Received 1 May 2020\nshort\n"]), "")

    def test_a_long_paper_stays_under_the_cap_and_points_to_the_page_view(self):
        # A word of its own on each page: a line on many pages (digits aside) is a running head and left out.
        sentence = "Diol {word} gave the lactone in {n}% yield with 10 mol% catalyst at 25 °C in toluene for 24 h."
        letters = "abcdefghijklmnopqrstuvwxyz"
        pages = ["\n".join(sentence.format(word=letters[page // 26] + letters[page % 26], n=n + 10 * page)
                           for n in range(1, 10)) for page in range(40)]
        texts = paper_digest.page_texts(pages, pages)
        digest = paper_digest.paper_digest({**_RECORD, "references_from_page": None, "page_count": 40}, texts,
                                           page_hint="evidence_page P1")
        self.assertLessEqual(len(digest), paper_digest.PAPER_DIGEST_CHARS)
        self.assertIn("-- more sentences not shown on page(s)", digest)
        self.assertIn("evidence_page P1 N --", digest)
        self.assertNotIn("[p40]", digest)

    def test_the_page_view_has_every_row_and_sentence_of_the_page(self):
        view = paper_digest.page_view(self.texts, 2, label="P1 (paper_ab12cd34)")
        self.assertTrue(view.startswith("=== P1 (paper_ab12cd34) page 2 of 3"))
        self.assertIn("[p2 row] 2 | 10 | THF | 17", view)
        self.assertIn("[p2] Without TEMPO no product was formed at all, which shows that both catalysts are needed", view)
        self.assertIn("[p2] A gram-scale run gave 2a in 80% yield after 36 h.", view)
        with self.assertRaises(ValueError):
            paper_digest.page_view(self.texts, 4, label="P1")


class RowsQuoteTests(unittest.TestCase):
    """Quotes copied from a digest: rows joined by " | " are found in the `rows` text, sentences in the reading."""

    def setUp(self):
        texts = _texts()
        self.texts = {"layout": texts["layout"], "reading": texts["reading"], "rows": texts["rows"]}

    def check(self, quote, page=2):
        draft = {**_GOOD, "quote": quote, "page": page,
                 "summary": "Toluene gave 87% yield of the lactone 2a (81% isolated) at 25 °C in 24 h.",
                 "transferability_note": "Butane-1,4-diol at 1 mmol; the project uses another diol and scale."}
        record = literature.check_draft(draft, texts=self.texts, context=_CONTEXT, taken_card_ids=set(),
                                        existing_excerpts=[])
        literature.explain_quote_not_found(record, self.texts)
        return record

    def test_a_row_from_the_digest_is_found_word_for_word(self):
        located = literature.locate_quote("7 | 10 | Toluene | 87 (81c)", self.texts, 2)
        self.assertEqual((located["page"], located["variant"], located["mode"]), (2, "rows", "exact"))
        record = self.check("7 | 10 | Toluene | 87 (81c)")
        self.assertEqual(record["status"], "ok", record["errors"])

    def test_a_row_joined_with_its_note_is_found(self):
        record = self.check("7 | 10 | Toluene | 87 (81c) ... a Reaction conditions: 1a (1.0 mmol)")
        self.assertEqual(record["status"], "ok", record["errors"])

    def test_a_row_joined_with_a_sentence_says_why_it_is_not_found(self):
        record = self.check("7 | 10 | Toluene | 87 (81c) ... the lactone 2a in 87% yield at 25 °C after 24 h")
        self.assertEqual(record["status"], "rejected")
        error = next(item for item in record["errors"] if item["code"] == "quote_not_found")
        self.assertIn("separate text layouts", error["hint"])

    def test_pieces_from_two_pages_say_so(self):
        record = self.check("An iron nitrate and TEMPO system turns 1,4-diols into lactones ... "
                            "A gram-scale run gave 2a in 80% yield after 36 h.")
        error = next(item for item in record["errors"] if item["code"] == "quote_not_found")
        self.assertIn("not on one page (p1, p2)", error["hint"])

    def test_small_slips_in_a_quote_are_tidied(self):
        tidied = literature.tidy_quote("TEMPO in air....Without TEMPO no product was formed", self.texts)
        self.assertEqual(tidied, "TEMPO in air. ... Without TEMPO no product was formed")
        tidied = literature.tidy_quote("gave the lactones in good yields (Scheme 2). Electron-poor substrates", self.texts)
        self.assertEqual(tidied, "gave the lactones in good yields (Scheme 2).12 Electron-poor substrates")
        made_up = "Water gave 12% yield in this solvent screen with no catalyst."
        self.assertEqual(literature.tidy_quote(made_up, self.texts), made_up)


class LabelsAndNoFindingsTests(_OnDiskProject):
    def test_papers_get_labels_in_manifest_order_and_are_found_by_them(self):
        labels = [item["label"] for item in literature.read_manifest(self.dir)]
        self.assertEqual(labels, ["P1", "P2"])
        self.assertEqual(literature.find_source(self.dir, "p1")["source_id"], "paper_ab12cd34")
        self.assertEqual(literature.find_source(self.dir, "scan_00000000")["label"], "P2")
        self.assertIsNone(literature.find_source(self.dir, "P3"))

    def test_drafts_may_name_the_paper_by_label_and_say_it_has_no_findings(self):
        self._write(
            dict(_GOOD, source_id="P1", variable_scope=["Solvent"]),
            {"source_id": "P2", "no_findings": "A scanned paper about another reaction."},
            {"source_id": "P9", "no_findings": "Not a paper of this project."},
        )
        report = literature.verify_drafts(self.dir)
        statuses = [(item["source_id"], item["status"]) for item in report["records"]]
        self.assertEqual(statuses, [("paper_ab12cd34", "ok"), ("scan_00000000", "skipped"), ("P9", "rejected")])
        self.assertEqual((report["ok"], report["rejected"], report["no_findings"]), (1, 1, 1))
        self.assertEqual(report["records"][1]["no_findings"], "A scanned paper about another reaction.")
        self.assertEqual(report["records"][0]["card_id"], "paper_ab12cd34_f1")
        self.assertEqual(
            literature.drafting_progress(self.dir), {"paper_ab12cd34": "drafted", "scan_00000000": "no_findings", "P9": "no_findings"}
        )
        sheet = literature.build_sheet(self.dir)
        self.assertEqual((sheet["row_count"], sheet["skipped"]), (1, 1), "a no_findings line is not a left-out draft")


class PreparedLabelsTests(unittest.TestCase):
    def test_a_paper_keeps_its_label_and_a_new_one_gets_the_next(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = _create_small_project(LabBOService(projects_root=Path(tmp) / "root"), "ev",
                                            reaction_scope="oxidative lactonization of diols")
            records = [{"source_id": "a_1", "label": "P1"}, {"source_id": "b_2", "label": "P3"}]
            self.assertEqual(literature._next_label(records), "P4")
            self.assertEqual(literature._next_label([]), "P1")
            base = literature.work_dir(project.project_dir)
            base.mkdir(parents=True)
            (base / "sources.jsonl").write_text('{"source_id": "a_1", "status": "ready"}\n{"source_id": "b_2", "label": "P1"}\n',
                                               encoding="utf-8")
            labels = [item["label"] for item in literature.read_manifest(project.project_dir)]
            self.assertEqual(labels, ["P2", "P1"], "a stored label is kept; a paper without one gets the next free")


if __name__ == "__main__":
    unittest.main()
