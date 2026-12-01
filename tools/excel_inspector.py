"""Deterministic facts about Excel submissions, for the grading agents.

Every public function takes a file path relative to the sandbox roots and returns a small,
JSON-serialisable dict. The LLM never sees raw file bytes, only these facts.

.xls (legacy) and .csv files are converted in memory to an openpyxl workbook, so the same
functions work on them; the overview then says which details could not be carried over.
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

import openpyxl
from openpyxl.cell.cell import Cell, MergedCell
from openpyxl.utils import get_column_letter, range_boundaries
from openpyxl.workbook.workbook import Workbook

from tools.sandbox import resolve
from tools.submissions import detect_format

MAX_CELLS = 400
MAX_LIST = 60


# ---------------------------------------------------------------- loading

def _load(file: str, data_only: bool) -> tuple[Workbook, str, list[str]]:
    p = resolve(file)
    return _load_cached(str(p), p.stat().st_mtime, data_only)


@lru_cache(maxsize=32)
def _load_cached(path: str, _mtime: float, data_only: bool) -> tuple[Workbook, str, list[str]]:
    p = Path(path)
    fmt = detect_format(p)
    if fmt in ("xlsx", "xlsm"):
        # Load from bytes: openpyxl rejects valid workbooks whose name lacks an .xlsx extension.
        return openpyxl.load_workbook(io.BytesIO(p.read_bytes()), data_only=data_only), fmt, []
    if fmt == "xls":
        return _xls_to_openpyxl(p), fmt, [
            "Converted from legacy .xls: formulas are shown as values; fills, borders and styles are not carried over."
        ]
    if fmt == "csv":
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = p.stem[:31]
        with p.open(newline="", encoding="utf-8-sig", errors="replace") as fh:
            for row in csv.reader(fh):
                ws.append([_coerce(v) for v in row])
        return wb, fmt, ["CSV file: values only, a CSV cannot hold formatting, sheet names, widths or zoom."]
    raise ValueError(f"{p.name}: not a spreadsheet (detected {fmt})")


def _coerce(v: str) -> Any:
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


def _xls_to_openpyxl(p: Path) -> Workbook:
    import xlrd

    book = xlrd.open_workbook(p, formatting_info=True)
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for sh in book.sheets():
        ws = wb.create_sheet(sh.name[:31])
        for r in range(sh.nrows):
            for c in range(sh.ncols):
                cell = sh.cell(r, c)
                if cell.ctype == xlrd.XL_CELL_EMPTY:
                    continue
                value: Any = cell.value
                if cell.ctype == xlrd.XL_CELL_DATE:
                    value = xlrd.xldate.xldate_as_datetime(cell.value, book.datemode)
                elif cell.ctype == xlrd.XL_CELL_BOOLEAN:
                    value = bool(value)
                elif cell.ctype == xlrd.XL_CELL_ERROR:
                    value = xlrd.error_text_from_code.get(cell.value, "#ERR")
                out = ws.cell(row=r + 1, column=c + 1, value=value)
                xf = book.xf_list[cell.xf_index]
                font = book.font_list[xf.font_index]
                out.font = openpyxl.styles.Font(
                    name=font.name, size=font.height / 20, bold=bool(font.bold), italic=bool(font.italic)
                )
                out.number_format = book.format_map[xf.format_key].format_str
        for c, info in sh.colinfo_map.items():
            ws.column_dimensions[get_column_letter(c + 1)].width = round(info.width / 256, 2)
        for r1, r2, c1, c2 in sh.merged_cells:
            ws.merge_cells(start_row=r1 + 1, end_row=r2, start_column=c1 + 1, end_column=c2)
    for name in book.name_obj_list:
        if name.name.startswith("_") or name.hidden:  # Excel's own names such as _FilterDatabase
            continue
        try:
            wb.defined_names[name.name] = openpyxl.workbook.defined_name.DefinedName(
                name.name, attr_text=_xls_name_ref(book, name)
            )
        except Exception:  # noqa: BLE001 - a name xlrd cannot decode is left out
            continue
    return wb


def _xls_name_ref(book, name) -> str:
    """'Sheet'!$G$80 for a cell or range name (xlrd has no formula text for names)."""
    sh, r1, r2, c1, c2 = name.area2d()
    title = sh.name.replace("'", "''")
    ref = f"${get_column_letter(c1 + 1)}${r1 + 1}"
    if (r2 - r1, c2 - c1) != (1, 1):
        ref += f":${get_column_letter(c2)}${r2}"
    return f"'{title}'!{ref}"


def _sheet(wb: Workbook, sheet: str | None):
    if sheet is None:
        return wb.worksheets[0]
    if sheet in wb.sheetnames:
        return wb[sheet]
    low = {s.lower(): s for s in wb.sheetnames}
    if sheet.lower() in low:
        return wb[low[sheet.lower()]]
    raise KeyError(f"No sheet {sheet!r}; sheets are {wb.sheetnames}")


def _jsonable(v: Any) -> Any:
    if isinstance(v, (dt.datetime, dt.date, dt.time)):
        return v.isoformat()
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


# Theme colour slots in the order the file numbers them (Excel shows 0/1 and 2/3 swapped: "White, Background 1" ...).
_THEME_SLOTS = [("lt1", "Background 1"), ("dk1", "Text 1"), ("lt2", "Background 2"), ("dk2", "Text 2"),
                ("accent1", "Accent 1"), ("accent2", "Accent 2"), ("accent3", "Accent 3"),
                ("accent4", "Accent 4"), ("accent5", "Accent 5"), ("accent6", "Accent 6")]


@lru_cache(maxsize=64)
def _theme_rgb(theme_xml: bytes | None) -> dict[int, str]:
    """Theme index -> RGB hex, read from the workbook's own theme (colour names differ between themes)."""
    import re

    out: dict[int, str] = {}
    text = (theme_xml or b"").decode("utf-8", "replace")
    for i, (tag, _) in enumerate(_THEME_SLOTS):
        m = re.search(rf"<a:{tag}>\s*<a:(?:srgbClr val|sysClr [^>]*?lastClr)=\"([0-9A-Fa-f]{{6}})\"", text)
        if m:
            out[i] = m.group(1).upper()
    return out


def _family(rgb: str) -> str:
    """A plain colour name for an RGB hex, so 'Accent 5 (gold)' can be matched with a task text like 'Gold, Accent 5'."""
    import colorsys

    r, g, b = (int(rgb[i:i + 2], 16) / 255 for i in (0, 2, 4))
    h, light, sat = colorsys.rgb_to_hls(r, g, b)
    if sat < 0.15 or light < 0.08 or light > 0.95:
        return "black" if light < 0.15 else "white" if light > 0.92 else "gray"
    deg = h * 360
    for limit, name in ((15, "red"), (35, "orange"), (52, "gold"), (68, "yellow"), (160, "green"),
                        (195, "teal"), (255, "blue"), (290, "purple"), (335, "pink"), (361, "red")):
        if deg < limit:
            if name == "green" and light < 0.3:
                return "dark green"
            if name == "blue" and light < 0.25:
                return "dark blue"
            return name
    return "red"


def _shade(tint: float) -> str:
    return f", Lighter {round(tint * 100)}%" if tint > 0 else f", Darker {round(-tint * 100)}%"


def _color(c, theme: dict[int, str] | None = None) -> str | None:
    """Colours as Excel's colour picker names them: 'Accent 2 (blue), Lighter 60%' or '#0070C0 (blue)'."""
    if c is None:
        return None
    if c.type == "rgb" and isinstance(c.rgb, str):
        if c.rgb in ("00000000",) or len(c.rgb) < 6:
            return None
        rgb = c.rgb[-6:].upper()
        return f"#{rgb} ({_family(rgb)})"
    if c.type == "theme":
        slot = _THEME_SLOTS[c.theme][1] if 0 <= c.theme < len(_THEME_SLOTS) else f"theme {c.theme}"
        rgb = (theme or {}).get(c.theme)
        name = f"{slot} ({_family(rgb)}, #{rgb})" if rgb else slot
        return name + (_shade(c.tint) if c.tint else "")
    if c.type == "indexed":
        return f"indexed:{c.indexed}"
    return None


def _format(cell: Cell) -> dict[str, Any]:
    """Only what differs from Excel's defaults, so a formatted range stays small for the model."""
    f, a, b = cell.font, cell.alignment, cell.border
    wb = getattr(getattr(cell, "parent", None), "parent", None)
    theme = _theme_rgb(getattr(wb, "loaded_theme", None))
    font = {"name": f.name, "size": f.sz}
    font.update({k: v for k, v in (("bold", bool(f.b)), ("italic", bool(f.i)), ("underline", f.u),
                                   ("color", _color(f.color, theme))) if v})
    out: dict[str, Any] = {"font": font}
    if cell.number_format != "General":
        out["number_format"] = cell.number_format
    align = {k: v for k, v in (("horizontal", a.horizontal), ("vertical", a.vertical),
                               ("wrap", bool(a.wrap_text)), ("indent", a.indent)) if v}
    if align:
        out["align"] = align
    border = {}
    for side in ("left", "right", "top", "bottom"):
        edge = getattr(b, side)
        if edge.style:
            color = _color(edge.color, theme)
            border[side] = f"{edge.style}, {color}" if color else edge.style
    if border:
        out["border"] = border
    if cell.style and cell.style != "Normal":
        out["style"] = cell.style
    fill = cell.fill
    if fill is not None and fill.fill_type:
        out["fill"] = {"type": fill.fill_type, "color": _color(fill.fgColor, theme)}
    return out


def _ranges(coords: list[tuple[int, int]]) -> list[str]:
    """[(row, col), ...] -> ['A3:H23', 'B30'] (cells joined into rectangles where possible)."""
    from collections import defaultdict

    by_col: dict[int, list[int]] = defaultdict(list)
    for r, c in coords:
        by_col[c].append(r)
    by_rows: dict[tuple[int, int], list[int]] = defaultdict(list)
    for c, rows in sorted(by_col.items()):
        rows.sort()
        start = prev = rows[0]
        for r in rows[1:] + [None]:
            if r is not None and r == prev + 1:
                prev = r
                continue
            by_rows[(start, prev)].append(c)
            if r is not None:
                start = prev = r
    out = []
    for (r1, r2), cols in sorted(by_rows.items(), key=lambda kv: (kv[0][0], kv[1][0])):
        start = prev = cols[0]
        for c in cols[1:] + [None]:
            if c is not None and c == prev + 1:
                prev = c
                continue
            a, b = f"{get_column_letter(start)}{r1}", f"{get_column_letter(prev)}{r2}"
            out.append(a if a == b else f"{a}:{b}")
            if c is not None:
                start = prev = c
    return out


# ---------------------------------------------------------------- public tools

def _frozen(ws) -> dict[str, Any]:
    """Frozen rows/columns from the pane's split. openpyxl's ws.freeze_panes returns the pane's top-left cell, which is
    the SCROLL position of the lower pane (e.g. 'A26' when the top row was frozen while scrolled down), not the split."""
    pane = ws.sheet_view.pane
    if pane is None or pane.state not in ("frozen", "frozenSplit"):
        return {"freeze_panes": None, "frozen_rows": 0, "frozen_columns": 0}
    rows, cols = int(pane.ySplit or 0), int(pane.xSplit or 0)
    return {"freeze_panes": f"{get_column_letter(cols + 1)}{rows + 1}", "frozen_rows": rows, "frozen_columns": cols}


def workbook_overview(file: str) -> dict[str, Any]:
    """Sheets, sizes, defined names, freeze panes, zoom, merged cells and other structure of a workbook."""
    wb, fmt, warnings = _load(file, data_only=False)
    names = {}
    for n, dn in wb.defined_names.items():
        names[n] = dn.attr_text
    sheets = []
    for ws in wb.worksheets:
        for n, dn in getattr(ws, "defined_names", {}).items():
            names[f"{ws.title}!{n}"] = dn.attr_text
        view = ws.sheet_view
        info = {
            "name": ws.title,
            "state": ws.sheet_state,
            "used_range": ws.dimensions,
            "max_row": ws.max_row,
            "max_column": ws.max_column,
            **_frozen(ws),
            "zoom": view.zoomScale or 100,
            "zoom_set_explicitly": view.zoomScale is not None,
            "merged_ranges": [str(r) for r in ws.merged_cells.ranges][:MAX_LIST],
            "tables": list(ws.tables.keys()),
            "charts": len(getattr(ws, "_charts", [])),
            "images": len(getattr(ws, "_images", [])),
            "conditional_formats": len(ws.conditional_formatting),
            "data_validations": len(ws.data_validations.dataValidation) if ws.data_validations else 0,
            "auto_filter": ws.auto_filter.ref,
            "print_area": ws.print_area,
            "hidden_rows": [r for r, d in ws.row_dimensions.items() if d.hidden][:MAX_LIST],
            "hidden_columns": [c for c, d in ws.column_dimensions.items() if d.hidden][:MAX_LIST],
            "comments": sum(1 for row in ws.iter_rows() for c in row if c.comment),
        }
        sheets.append(info)
    return {
        "file": file,
        "detected_format": fmt,
        "has_macros": fmt == "xlsm",
        "sheet_names": wb.sheetnames,
        "defined_names": names,
        "sheets": sheets,
        "warnings": warnings,
    }


def read_cells(file: str, sheet: str, cell_range: str, with_format: bool = False) -> dict[str, Any]:
    """Values (and formulas) of a range like 'A1:H20' or 'B5'; set with_format=True for fonts, fills, alignment, borders, number formats."""
    wb_f, _, warnings = _load(file, data_only=False)
    wb_v, _, _ = _load(file, data_only=True)
    ws_f, ws_v = _sheet(wb_f, sheet), _sheet(wb_v, sheet)
    min_col, min_row, max_col, max_row = range_boundaries(cell_range.replace("$", ""))
    max_row = min(max_row or ws_f.max_row, ws_f.max_row)
    max_col = min(max_col or ws_f.max_column, ws_f.max_column)
    cells, truncated = [], False
    groups: dict[str, list[tuple[int, int]]] = {}
    for r in range(min_row, max_row + 1):
        for c in range(min_col, max_col + 1):
            cf = ws_f.cell(row=r, column=c)
            if isinstance(cf, MergedCell):
                continue
            if with_format and sum(map(len, groups.values())) < MAX_CELLS * 4:
                key = json.dumps(_format(cf), sort_keys=True, ensure_ascii=False)
                groups.setdefault(key, []).append((r, c))
            value = cf.value
            if value is None:
                continue
            if len(cells) >= MAX_CELLS:
                truncated = True
                continue
            entry: dict[str, Any] = {"cell": cf.coordinate}
            if isinstance(value, str) and value.startswith("="):
                entry["formula"] = value
                entry["value"] = _jsonable(ws_v.cell(row=r, column=c).value)
            else:
                entry["value"] = _jsonable(value)
            cells.append(entry)
    out = {"file": file, "sheet": ws_f.title, "range": cell_range, "cells": cells, "truncated": truncated}
    if with_format:
        # Cells with the same formatting are listed once as ranges, instead of repeating the format per cell
        # (51 rows × 8 columns used to be ~145 KB and overflowed the model's context).
        out["formats"] = [{"cells": _ranges(rc), "format": json.loads(k)} for k, rc in groups.items()]
    out["warnings"] = warnings
    return out


def sheet_preview(file: str, sheet: str | None = None, max_rows: int = 40, max_cols: int = 15) -> dict[str, Any]:
    """A compact grid of displayed values (row number + values), to see what a sheet contains."""
    wb, _, warnings = _load(file, data_only=True)
    ws = _sheet(wb, sheet)
    rows = []
    for r in range(1, min(ws.max_row, max_rows) + 1):
        vals = [_jsonable(ws.cell(row=r, column=c).value) for c in range(1, min(ws.max_column, max_cols) + 1)]
        while vals and vals[-1] is None:
            vals.pop()
        rows.append([r, vals])
    return {
        "file": file, "sheet": ws.title, "max_row": ws.max_row, "max_column": ws.max_column,
        "rows": rows, "truncated": ws.max_row > max_rows or ws.max_column > max_cols, "warnings": warnings,
    }


def find_text(file: str, text: str, match_case: bool = False, whole_cell: bool = False) -> dict[str, Any]:
    """Count and locate a text in all sheets (values and formulas), like Excel's Find All."""
    wb, _, _ = _load(file, data_only=False)
    needle = text if match_case else text.lower()
    hits, occurrences = [], 0
    for ws in wb.worksheets:
        for row in ws.iter_rows():
            for c in row:
                if c.value is None:
                    continue
                s = str(c.value)
                hay = s if match_case else s.lower()
                n = int(hay == needle) if whole_cell else hay.count(needle)
                if n:
                    occurrences += n
                    if len(hits) < MAX_LIST:
                        hits.append({"sheet": ws.title, "cell": c.coordinate, "value": s[:120], "count": n})
    sheets = Counter(h["sheet"] for h in hits)
    return {
        "file": file, "text": text, "occurrences": occurrences, "cells_listed": len(hits),
        "by_sheet": dict(sheets), "hits": hits, "truncated": len(hits) >= MAX_LIST,
    }


def formatting_summary(file: str, sheet: str | None = None) -> dict[str, Any]:
    """Counts of fonts, sizes, named styles and number formats over non-empty cells (all sheets if sheet is omitted)."""
    wb, _, warnings = _load(file, data_only=False)
    targets = [_sheet(wb, sheet)] if sheet else wb.worksheets
    fonts, sizes, styles, numfmts = Counter(), Counter(), Counter(), Counter()
    per_sheet_fonts = {}
    for ws in targets:
        sf = Counter()
        for row in ws.iter_rows():
            for c in row:
                if c.value is None or isinstance(c, MergedCell):
                    continue
                fonts[c.font.name] += 1
                sf[c.font.name] += 1
                sizes[c.font.sz] += 1
                styles[c.style] += 1
                numfmts[c.number_format] += 1
        per_sheet_fonts[ws.title] = dict(sf)
    return {
        "file": file, "fonts": dict(fonts), "fonts_by_sheet": per_sheet_fonts, "font_sizes": dict(sizes),
        "styles": dict(styles), "number_formats": dict(numfmts.most_common(20)), "warnings": warnings,
    }


def column_widths(file: str, sheet: str | None = None) -> dict[str, Any]:
    """Column widths (None = Excel default width) and custom row heights for the used range of a sheet."""
    wb, _, warnings = _load(file, data_only=False)
    ws = _sheet(wb, sheet)
    widths = {}
    for c in range(1, ws.max_column + 1):
        letter = get_column_letter(c)
        d = ws.column_dimensions.get(letter)
        widths[letter] = round(d.width, 2) if d is not None and d.customWidth and d.width else None
    # openpyxl groups identical adjacent columns (min..max) under the first letter
    for letter, d in ws.column_dimensions.items():
        if d.min and d.max and d.max > d.min and d.customWidth:
            for c in range(d.min, min(d.max, ws.max_column) + 1):
                widths[get_column_letter(c)] = round(d.width, 2)
    heights = {r: d.height for r, d in ws.row_dimensions.items() if d.height is not None}
    return {
        "file": file, "sheet": ws.title, "default_column_width": ws.sheet_format.defaultColWidth,
        "column_widths": widths, "custom_row_heights": dict(list(heights.items())[:MAX_LIST]), "warnings": warnings,
    }


def empty_rows_and_columns(file: str, sheet: str | None = None) -> dict[str, Any]:
    """Fully empty rows and columns inside the used range of a sheet (e.g. to check deleted blank rows)."""
    wb, _, _ = _load(file, data_only=False)
    ws = _sheet(wb, sheet)
    filled_rows, filled_cols = set(), set()
    for row in ws.iter_rows():
        for c in row:
            if c.value not in (None, "") and not isinstance(c, MergedCell):
                filled_rows.add(c.row)
                filled_cols.add(c.column)
    if not filled_rows:
        return {"file": file, "sheet": ws.title, "empty": True}
    rows = [r for r in range(min(filled_rows), max(filled_rows) + 1) if r not in filled_rows]
    cols = [get_column_letter(c) for c in range(min(filled_cols), max(filled_cols) + 1) if c not in filled_cols]
    return {
        "file": file, "sheet": ws.title,
        "data_rows": f"{min(filled_rows)}-{max(filled_rows)}",
        "data_columns": f"{get_column_letter(min(filled_cols))}-{get_column_letter(max(filled_cols))}",
        "empty_rows_inside": rows[:MAX_LIST], "empty_columns_inside": cols,
    }


TOOLS = [workbook_overview, read_cells, sheet_preview, find_text, formatting_summary, column_widths, empty_rows_and_columns]
