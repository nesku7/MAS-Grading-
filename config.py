"""Load config.yaml into typed objects. Paths are resolved relative to the config file."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent


class MatchRule(BaseModel):
    all: list[str] = Field(default_factory=list)
    any: list[str] = Field(default_factory=list)

    def matches(self, normalised_name: str) -> bool:
        if self.all and not all(k in normalised_name for k in self.all):
            return False
        if self.any and not any(k in normalised_name for k in self.any):
            return False
        return bool(self.all or self.any)


class TaskSpec(BaseModel):
    id: str
    module: int
    label: str
    short: str = ""
    points: float
    task_pdf: str
    section: str = ""
    match: MatchRule
    expected_formats: list[str] = Field(default_factory=list)
    grading_notes: list[str] = Field(default_factory=list)


class LLMConfig(BaseModel):
    backend: str = "ollama-cloud"
    model: str = "gpt-oss:120b"
    temperature: float = 0.0
    enforce_schema: bool = True
    backends: dict[str, dict[str, Any]] = Field(default_factory=dict)

    def settings(self) -> dict[str, Any]:
        """Settings for the active backend; a backend-level `model` overrides the top-level one."""
        s = {"model": self.model, "temperature": self.temperature}
        s.update(self.backends.get(self.backend, {}))
        return s


class Paths(BaseModel):
    submissions: Path
    task_pdfs: Path
    rubrics: Path
    runs: Path
    overrides: Path
    students: Path | None = None
    reference_report: Path | None = None


class AutorunConfig(BaseModel):
    """Grade new or re-submitted files on their own (see autorun.py). Off unless config.yaml turns it on."""
    enabled: bool = False
    poll_seconds: int = 60
    settle_minutes: float = 5
    notify: bool = True
    run_name: str = "grade-auto"


class Config(BaseModel):
    llm: LLMConfig
    paths: Paths
    language: str = "bg"
    autorun: AutorunConfig = Field(default_factory=AutorunConfig)
    tasks: list[TaskSpec]

    def task(self, task_id: str) -> TaskSpec:
        for t in self.tasks:
            if t.id == task_id:
                return t
        raise KeyError(f"Unknown task id {task_id!r}")

    @property
    def total_points(self) -> float:
        return sum(t.points for t in self.tasks)

    def student_names(self) -> dict[str, str]:
        """Folder name -> display name (falls back to the folder name)."""
        if self.paths.students and self.paths.students.exists():
            return yaml.safe_load(self.paths.students.read_text(encoding="utf-8")) or {}
        return {}

    def display_name(self, folder: str) -> str:
        return self.student_names().get(folder, folder)


def load_config(path: str | Path = ROOT / "config.yaml") -> Config:
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    base = path.parent
    for key, value in raw.get("paths", {}).items():
        if value is not None:
            raw["paths"][key] = (base / value).resolve()
    return Config.model_validate(raw)
