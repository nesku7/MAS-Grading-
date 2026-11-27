"""Append-only JSONL audit trail for a grading run.

Written by code, not by an agent: every AutoGen message, tool call, tool result and final score
is recorded from the team's message stream, so the trail does not depend on what a model
chooses to report. The Auditor agent later reads this file.
"""
from __future__ import annotations

import json
import platform
import threading
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel

# Live listeners (e.g. the web UI): called with every record right after it is written to disk,
# so what the UI shows is exactly what the audit trail contains.
_listeners: list[Callable[[dict], None]] = []


def add_listener(fn: Callable[[dict], None]) -> None:
    _listeners.append(fn)


def remove_listener(fn: Callable[[dict], None]) -> None:
    if fn in _listeners:
        _listeners.remove(fn)


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    return obj


@dataclass
class AuditLogger:
    run_dir: Path
    run_id: str = field(default_factory=lambda: datetime.now().strftime("%Y%m%d-%H%M%S"))
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.run_dir / "audit.jsonl"

    def log(self, event: str, *, student: str | None = None, task_id: str | None = None, **data: Any) -> None:
        record = {
            "ts": datetime.now().isoformat(timespec="milliseconds"),
            "run_id": self.run_id,
            "event": event,
            "student": student,
            "task_id": task_id,
            **{k: _jsonable(v) for k, v in data.items()},
        }
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        if _listeners:
            live = json.loads(line)
            live["run_dir"] = self.run_dir.name
            for fn in list(_listeners):
                try:
                    fn(live)
                except Exception:  # noqa: BLE001 - a broken listener must never break grading
                    pass

    def bind(self, student: str | None = None, task_id: str | None = None) -> "BoundLogger":
        """A logger for one student/task. It also becomes the *current* logger of this asyncio context,
        so code that has no logger passed in (e.g. the model client) can still record what it does."""
        bound = BoundLogger(self, student, task_id)
        _current.set(bound)
        return bound

    def run_started(self, config: Any, model: str) -> None:
        self.log("run_started", model=model, python=platform.python_version(), config=config)


@dataclass
class BoundLogger:
    parent: AuditLogger
    student: str | None
    task_id: str | None

    def log(self, event: str, **data: Any) -> None:
        self.parent.log(event, student=self.student, task_id=self.task_id, **data)

    def log_agent_message(self, message: Any) -> None:
        """Record one item from an AutoGen team's run_stream (chat message, tool call, tool result, ...)."""
        if not isinstance(message, BaseModel):  # e.g. the final TaskResult wrapper is logged separately
            return
        payload = message.model_dump(mode="json")
        self.log(
            "agent_message",
            message_type=type(message).__name__,
            source=payload.get("source"),
            content=payload.get("content"),
            models_usage=payload.get("models_usage"),
        )


_current: ContextVar[BoundLogger | None] = ContextVar("audit_current", default=None)


def current() -> BoundLogger | None:
    """The logger most recently bound in this asyncio context (None outside a run)."""
    return _current.get()
