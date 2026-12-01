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


MAX_RESULT_CHARS = 12000  # ~3-4k tokens: one tool reply must never fill a 9B model's context
MAX_SAME_CALL = 1  # an identical call is answered once; a small model otherwise repeats it until it times out


def _as_json_tool(fn: Callable, seen: dict | None = None) -> Callable:
    @functools.wraps(fn)
    def wrapper(*args, **kwargs) -> str:
        if seen is not None:
            key = (fn.__name__, json.dumps([args, kwargs], sort_keys=True, default=str))
            seen[key] = seen.get(key, 0) + 1
            if seen[key] > MAX_SAME_CALL:
                return json.dumps({"error": f"Repeated call: {fn.__name__} was already called with exactly these "
                                   "arguments and its result is above. Do not call it again; use that result "
                                   "or give your answer now."})
        try:
            result = fn(*args, **kwargs)
        except Exception as e:  # noqa: BLE001 - reported to the agent
            result = {"error": f"{type(e).__name__}: {e}"}
        text = json.dumps(result, ensure_ascii=False, default=str)
        if len(text) > MAX_RESULT_CHARS:
            text = (text[:MAX_RESULT_CHARS] + f' … [CUT: the result was {len(text)} characters; only the start is '
                    'shown. Ask for a smaller range (e.g. one header row and one data row) to see the rest.]')
        return text

    wrapper.__signature__ = inspect.signature(fn).replace(return_annotation=str)  # type: ignore[attr-defined]
    wrapper.__annotations__ = {**fn.__annotations__, "return": str}
    return wrapper


def _tools(fns: list[Callable], seen: dict | None = None) -> list[FunctionTool]:
    return [FunctionTool(_as_json_tool(f, seen), description=(f.__doc__ or f.__name__).strip(), name=f.__name__)
            for f in fns]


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
    seen: dict = {}  # one agent's calls: identical repeats are refused (see MAX_SAME_CALL)
    fns = (excel_inspector.TOOLS if "spreadsheet" in kinds else []) + (pdf_inspector.TOOLS if "pdf" in kinds else [])
    return _tools(fns or excel_inspector.TOOLS + pdf_inspector.TOOLS, seen)
