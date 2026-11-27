"""Restrict tool file access to the configured folders.

LLM tool calls pass paths like "StudentA/Colonies_Student_A.xlsx" (relative to the
submissions root) or "Module1.pdf" (relative to the task PDF folder). Anything resolving
outside those folders is refused.
"""
from __future__ import annotations

from pathlib import Path

_roots: list[Path] = []


def set_roots(*roots: Path) -> None:
    _roots.clear()
    _roots.extend(Path(r).resolve() for r in roots)


def resolve(file: str) -> Path:
    if not _roots:
        raise RuntimeError("sandbox roots not configured; call tools.sandbox.set_roots() first")
    for root in _roots:
        p = (root / file).resolve()
        if p.is_relative_to(root) and p.is_file():
            return p
    raise FileNotFoundError(f"{file!r} not found under the allowed folders")
