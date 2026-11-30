"""Compare a grading run with the teacher's earlier manual grades (paths.reference_report).

The manual report's "Разбивка по задачи" sheet has one row per student, task and subtask with the points given.
Its subtasks do not map one-to-one to rubric criteria, so the comparison is per student and task (the task total),
which is what ends up in the grade.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import openpyxl

from audit.checks import load_results
from config import Config


@dataclass
class TaskAgreement:
    task_id: str
    label: str
    pairs: list[tuple[str, float, float]] = field(default_factory=list)  # (student, ai, manual)

    @property
    def n(self) -> int:
        return len(self.pairs)

    @property
    def exact(self) -> int:
        return sum(abs(a - m) < 1e-9 for _, a, m in self.pairs)

    @property
    def mae(self) -> float:
        return sum(abs(a - m) for _, a, m in self.pairs) / self.n if self.n else 0.0

    @property
    def ai_total(self) -> float:
        return sum(a for _, a, _ in self.pairs)

    @property
    def manual_total(self) -> float:
        return sum(m for _, _, m in self.pairs)


def manual_points(cfg: Config) -> dict[tuple[str, str], float]:
    """(student folder, task id) -> manual points, summed over the subtask rows."""
    if not cfg.paths.reference_report or not Path(cfg.paths.reference_report).exists():
        raise FileNotFoundError("paths.reference_report is not set or missing in config.yaml")
    by_name = {name: folder for folder, name in cfg.student_names().items()}
    by_label = {t.label: t.id for t in cfg.tasks}
    out: dict[tuple[str, str], float] = defaultdict(float)
    wb = openpyxl.load_workbook(cfg.paths.reference_report, read_only=True, data_only=True)
    for row in wb["Разбивка по задачи"].iter_rows(min_row=2, values_only=True):
        name, label, subtask, points = row[0], row[2], row[4], row[5]
        if not label or label not in by_label or not subtask or not isinstance(points, (int, float)):
            continue  # skips the "– ОБЩО" total rows and anything unrecognised
        out[(by_name.get(name, name), by_label[label])] += points
    return dict(out)


def calibrate(cfg: Config, run_dir: Path, with_reviews: bool = False) -> list[TaskAgreement]:
    manual = manual_points(cfg)
    results = load_results(run_dir, with_reviews=with_reviews)
    by_task: dict[str, TaskAgreement] = {}
    for r in sorted(results, key=lambda r: (r.task_id, r.student)):
        if (r.student, r.task_id) not in manual:
            continue
        t = by_task.setdefault(r.task_id, TaskAgreement(r.task_id, cfg.task(r.task_id).label))
        t.pairs.append((r.student, r.points, manual[(r.student, r.task_id)]))
    return [by_task[t.id] for t in cfg.tasks if t.id in by_task]


def calibration_markdown(cfg: Config, rows: list[TaskAgreement], run_name: str, with_reviews: bool) -> str:
    lines = [f"# Calibration: {run_name} vs the manual grades",
             f"Scores: {'after teacher reviews' if with_reviews else 'as graded by the agents (before teacher reviews)'}.", "",
             "| Task | Students | Exact total | Mean abs. error | AI total | Manual total |", "|---|---|---|---|---|---|"]
    for t in rows:
        lines.append(f"| {t.label} | {t.n} | {t.exact}/{t.n} ({t.exact / t.n:.0%}) | {t.mae:.2f} | {t.ai_total:g} | {t.manual_total:g} |")
    for t in rows:
        diffs = [(s, a, m) for s, a, m in t.pairs if abs(a - m) > 1e-9]
        if diffs:
            lines += ["", f"## {t.label}: differences", "| Student | AI | Manual | AI − manual |", "|---|---|---|---|"]
            names = cfg.student_names()
            lines += [f"| {names.get(s, s)} | {a:g} | {m:g} | {a - m:+g} |" for s, a, m in diffs]
    return "\n".join(lines) + "\n"
