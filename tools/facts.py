"""Facts read by code before the agents start, so a small local model does not spend model calls on them.

In the first runs about half of all model calls only opened the file (pdf_overview, pdf_text, workbook_overview),
and the Reviewer repeated the same calls. Each such call re-sends the whole prompt (~6k tokens). The same
inspector functions run here once, deterministically, and their output goes into the task message that both
the Grader and the Reviewer see. The agents still have the tools for anything more specific.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from tools import excel_inspector, pdf_inspector

MAX_FILE_CHARS = 7000   # per PDF; a PDF export of these tasks is ~1-2k chars
MAX_SHEET_FILE_CHARS = 32000  # per workbook: structure + values + grouped formats + widths (~9k tokens, cached)
PREVIEW_ROWS, PREVIEW_COLS, MAX_SHEETS = 60, 12, 6


def kind(file: str) -> str:
    return "pdf" if Path(file).suffix.lower() == ".pdf" else "spreadsheet"


def _safe(fn: Callable, *args: Any) -> Any:
    try:
        return fn(*args)
    except Exception as e:  # noqa: BLE001 - shown to the agents like a tool error
        return {"error": f"{type(e).__name__}: {e}"}


def _pdf_facts(file: str) -> dict[str, Any]:
    ov = _safe(pdf_inspector.pdf_overview, file)
    tx = _safe(pdf_inspector.pdf_text, file, None)
    if "error" in ov:
        return ov
    pages = {p["page"]: p for p in ov["pages"]}
    for p in (tx.get("pages") or []) if isinstance(tx, dict) else []:
        pages[p["page"]]["text"] = p["text"]
        if p["source"] == "ocr":
            pages[p["page"]]["text_source"] = "ocr"
    return {"page_count": ov["page_count"], "embedded_fonts": ov["embedded_fonts"],
            "pages": [{k: v for k, v in p.items() if k not in ("text_chars",) and v != []} for p in pages.values()],
            **({"text_truncated": True} if isinstance(tx, dict) and tx.get("truncated") else {})}


def _workbook_facts(file: str) -> dict[str, Any]:
    """Structure, then per sheet: displayed values, formats grouped into ranges and column widths. Formatting tasks
    (fonts, fills, borders, alignment, number formats) are then answered from these facts instead of a chain of
    tool calls, each of which re-sends the whole conversation."""
    from openpyxl.utils import get_column_letter

    ov = _safe(excel_inspector.workbook_overview, file)
    if "error" in ov:
        return ov
    sheets = []
    for sh in ov["sheets"][:MAX_SHEETS]:
        name, rows, cols = sh["name"], min(sh["max_row"], PREVIEW_ROWS), min(sh["max_column"], PREVIEW_COLS)
        pv = _safe(excel_inspector.sheet_preview, file, name, PREVIEW_ROWS, PREVIEW_COLS)
        fm = _safe(excel_inspector.read_cells, file, name, f"A1:{get_column_letter(max(cols, 1))}{max(rows, 1)}", True)
        cw = _safe(excel_inspector.column_widths, file, name)
        sheets.append({
            "sheet": name,
            "values": [r for r in pv.get("rows", []) if r[1]] if "rows" in pv else pv,
            "values_cut": pv.get("truncated", False),
            "formats": fm.get("formats", fm),
            "column_widths": cw.get("column_widths", cw),
        })
    return {"overview": ov, "sheet_details": sheets}


def file_facts(file: str) -> dict[str, Any]:
    return _pdf_facts(file) if kind(file) == "pdf" else _workbook_facts(file)


def _dump(facts: dict[str, Any], limit: int = MAX_FILE_CHARS) -> str:
    text = json.dumps(facts, ensure_ascii=False, default=str, separators=(",", ":"))
    if len(text) > limit:
        text = text[:limit] + ' …(cut; use the tools for the rest)'
    return text


def facts_block(files: list[str]) -> tuple[str, dict[str, int]]:
    """Text for the task message, and the size per file (logged to the audit trail)."""
    parts, sizes = [], {}
    for f in files:
        pdf = kind(f) == "pdf"
        text = _dump(file_facts(f), MAX_FILE_CHARS if pdf else MAX_SHEET_FILE_CHARS)
        sizes[f] = len(text)
        tool = ("pdf_overview + pdf_text (all pages)" if pdf else
                f"workbook_overview + per sheet (first {PREVIEW_ROWS} rows, {PREVIEW_COLS} columns): sheet_preview "
                "values, read_cells formats grouped into ranges, column_widths")
        parts.append(f"### {f} — {tool}\n{text}")
    return "\n\n".join(parts), sizes
