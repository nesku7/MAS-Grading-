"""Inspector checks against facts recorded in the manual grading (Финален_доклад_оценки.xlsx)."""
import json

import pytest

from models import CriterionScore, SubmissionStatus
from tools import sandbox
from tools.excel_inspector import column_widths, empty_rows_and_columns, find_text, formatting_summary, read_cells, workbook_overview
from tools.pdf_inspector import pdf_overview, pdf_text
from tools.registry import grading_tools
from tools.submissions import classify, match_submissions



def test_named_cell_total_holds_text_not_value(cfg, fx):
    # Manual note: "в A2 е въведен текстът „Total“, а не стойността 159,863"
    cells = read_cells(fx.file("a_starter"), "Summary", "A2")["cells"]
    assert cells == [{"cell": "A2", "value": "Total"}]
    assert workbook_overview(fx.file("a_starter"))["defined_names"]["Total"] == "Produce!$F$18"


def test_edit_e7(cfg, fx):
    assert read_cells(fx.file("a_starter"), "Produce", "E7")["cells"][0]["value"] == 6694


def test_font_replaced_with_cambria(cfg, fx):
    assert set(formatting_summary(fx.file("a_starter"))["fonts"]) == {"Cambria"}


def test_find_replace_corn_partial(cfg, fx):
    # Manual note: "заменени са само 7 от 14 срещания"
    assert find_text(fx.file("a_cs2"), "corn")["occurrences"] == 14
    assert find_text(fx.file("a_cs2"), "sweetcorn")["occurrences"] == 7


def test_navigate_formulas(cfg, fx):
    cells = {c["cell"]: c for c in read_cells(fx.file("a_cs2"), "All Year", "J1:J2")["cells"]}
    assert cells["J1"]["formula"] == "=W_S_Total" and cells["J1"]["value"] == 155786


def test_pdf_fonts(cfg, fx):
    fonts = pdf_overview(fx.file("pdf_starter"))["embedded_fonts"]
    assert "Cambria" in fonts


def test_legacy_xls_and_csv_and_no_extension(cfg, fx):
    assert find_text(fx.file("xls_cs2"), "corn")["occurrences"] == 14
    assert workbook_overview(fx.file("csv_colonies"))["detected_format"] == "csv"
    assert workbook_overview(fx.file("noext_volunteers"))["sheet_names"] == ["VolunteersList"]


def test_widths_and_empty_rows(cfg, fx):
    assert column_widths(fx.file("a_colonies"))["column_widths"]["A"] == pytest.approx(20.71)
    assert empty_rows_and_columns(fx.file("a_beehive"), "Oct-Dec 18")["empty_columns_inside"] == []


def test_ocr_of_scanned_task_pdf(cfg):
    text = pdf_text("Module1.pdf", "3")["pages"][0]["text"]
    assert "Replace every entry of corn with sweetcorn" in text


def test_sandbox_blocks_outside_paths(cfg):
    with pytest.raises(FileNotFoundError):
        sandbox.resolve("../../../../etc/hosts")


def test_matcher(cfg, fx):
    assert classify("Cornerstone2_Mod1_X.xlsx", cfg.tasks) == "M1_Cornerstone2"
    assert classify("Cornerstone_beehive_data_starter Mod 2 X.xlsx", cfg.tasks) == "M2_Beehive"
    assert classify("Cornerstone_honeybee_colonies_starter X.xlsx", cfg.tasks) == "M2_Colonies"
    report = match_submissions(cfg)
    assert report.get(fx.student("missing"), "M1_Cornerstone2").status == SubmissionStatus.missing
    assert report.get(fx.student("ambiguous"), "M1_Cornerstone_Starter").status == SubmissionStatus.ambiguous
    assert not report.unmatched


def test_tool_errors_are_returned_not_raised(cfg, fx):
    tool = {t.name: t for t in grading_tools()}["read_cells"]
    out = json.loads(tool._func(fx.file("a_starter"), "NoSuchSheet", "A1"))
    assert "error" in out and "Summary" in out["error"]


def test_score_cannot_exceed_max():
    with pytest.raises(ValueError):
        CriterionScore(criterion_id="c1", points=3, max_points=2, evidence=["x"], reasoning="y")
