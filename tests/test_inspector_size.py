"""Tool replies stay small enough for a 9B model, and Excel details come out the way the task texts name them."""
import json

import openpyxl
import pytest
from openpyxl.styles import Font, PatternFill
from openpyxl.styles.colors import Color

from tools import excel_inspector as xi
from tools import registry


@pytest.fixture
def book(tmp_path, monkeypatch):
    from tools import sandbox

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "List"
    ws["A1"] = "Title"
    ws["A1"].font = Font(name="Verdana", color=Color(theme=5, tint=0.6))
    ws["A1"].fill = PatternFill("solid", fgColor=Color(theme=8, tint=0.8))
    for r in range(2, 60):
        for c in range(1, 9):
            ws.cell(row=r, column=c, value=f"v{r}{c}").font = Font(name="Cambria", bold=c <= 2)
    wb.save(tmp_path / "s.xlsx")
    old = sandbox._roots[:]
    sandbox.set_roots(tmp_path)
    yield "s.xlsx"
    sandbox._roots[:] = old


def test_formats_are_grouped_into_ranges(book):
    out = xi.read_cells(book, "List", "A2:H59", with_format=True)
    assert len(out["formats"]) == 2
    assert {tuple(g["cells"]) for g in out["formats"]} == {("A2:B59",), ("C2:H59",)}
    assert "format" not in out["cells"][0]


def test_theme_colours_are_named_like_excel(book):
    fmt = xi.read_cells(book, "List", "A1", with_format=True)["formats"][0]["format"]
    assert fmt["font"]["color"].startswith("Accent 2") and fmt["font"]["color"].endswith("Lighter 60%")
    assert fmt["fill"]["color"].startswith("Accent 5") and fmt["fill"]["color"].endswith("Lighter 80%")
    assert xi._family("FFB900") == "gold" and xi._family("0078D4") == "blue" and xi._family("107C10") == "dark green"


def test_ranges_join_rectangles():
    assert xi._ranges([(r, c) for r in range(3, 24) for c in range(1, 9)]) == ["A3:H23"]
    assert xi._ranges([(1, 1), (1, 2), (5, 3)]) == ["A1:B1", "C5"]


def test_repeated_call_is_refused_and_large_results_are_cut(book):
    tools = {t.name: t for t in registry.tools_for_files([book])}
    call = tools["read_cells"]._func
    first = call(file=book, sheet="List", cell_range="A2:H59")
    assert len(first) <= registry.MAX_RESULT_CHARS + 300 and "[CUT:" in first
    assert "Repeated call" in call(file=book, sheet="List", cell_range="A2:H59")
    assert "Repeated call" not in call(file=book, sheet="List", cell_range="A2:H3")
    other_agent = {t.name: t for t in registry.tools_for_files([book])}["read_cells"]._func
    assert "Repeated call" not in other_agent(file=book, sheet="List", cell_range="A2:H59")
    json.loads(call(file=book, sheet="List", cell_range="A1"))


def test_xls_defined_names_are_kept(cfg, fx):
    names = xi.workbook_overview(fx.file("xls_cs2"))["defined_names"]
    assert set(names) == {"S_A_Total", "W_S_Total"}  # Excel's own _FilterDatabase is left out
    assert all(v.startswith("'") and "!$" in v for v in names.values())


def test_freeze_panes_come_from_the_split_not_the_scroll_position(tmp_path):
    from tools import sandbox

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.freeze_panes = "A2"
    ws.sheet_view.pane.topLeftCell = "A26"  # frozen while scrolled down: Excel stores the scroll position here
    wb.save(tmp_path / "f.xlsx")
    old = sandbox._roots[:]
    sandbox.set_roots(tmp_path)
    try:
        sheet = xi.workbook_overview("f.xlsx")["sheets"][0]
    finally:
        sandbox._roots[:] = old
    assert (sheet["freeze_panes"], sheet["frozen_rows"], sheet["frozen_columns"]) == ("A2", 1, 0)
