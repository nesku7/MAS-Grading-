"""Expose the inspector functions to AutoGen agents as tools.

Each tool returns compact JSON. Errors (missing sheet, unreadable file) come back as
{"error": ...} instead of raising, so the agent can recover and the failure is still logged.
"""
from __future__ import annotations

import functools
import inspect
import json
from typing import Callable

from autogen_core.tools import FunctionTool

from tools import excel_inspector, pdf_inspector


def _as_json_tool(fn: Callable) -> Callable:
    @functools.wraps(fn)
    def wrapper(*args, **kwargs) -> str:
        try:
            result = fn(*args, **kwargs)
        except Exception as e:  # noqa: BLE001 - reported to the agent
            result = {"error": f"{type(e).__name__}: {e}"}
        return json.dumps(result, ensure_ascii=False, default=str)

    wrapper.__signature__ = inspect.signature(fn).replace(return_annotation=str)  # type: ignore[attr-defined]
    wrapper.__annotations__ = {**fn.__annotations__, "return": str}
    return wrapper


def _tools(fns: list[Callable]) -> list[FunctionTool]:
    return [FunctionTool(_as_json_tool(f), description=(f.__doc__ or f.__name__).strip(), name=f.__name__) for f in fns]


def excel_tools() -> list[FunctionTool]:
    return _tools(excel_inspector.TOOLS)


def pdf_tools() -> list[FunctionTool]:
    return _tools(pdf_inspector.TOOLS)


def grading_tools() -> list[FunctionTool]:
    return excel_tools() + pdf_tools()


def tools_for_files(files: list[str]) -> list[FunctionTool]:
    """Only the tools that fit the submitted file types. A PDF submission does not need the 7 workbook tools:
    their schemas cost ~1k prompt tokens on every model call and a small model sometimes calls them on a PDF."""
    from tools.facts import kind

    kinds = {kind(f) for f in files}
    return (excel_tools() if "spreadsheet" in kinds else []) + (pdf_tools() if "pdf" in kinds else []) or grading_tools()
