"""Rubric files and the human approval gate.

Drafts are written to rubrics/<task_id>.yaml with approved: false. The teacher reviews and edits
the YAML, then runs `python main.py approve <task_id>`. Approval stores a hash of the criteria
and notes; any later edit makes the rubric count as unapproved until it is approved again.
Grading only ever loads rubrics through `load_rubric(..., require_approved=True)`.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import yaml

from config import Config
from models import Rubric

HEADER = """# Rubric for {label} ({total:g} points)
# Drafted by {drafted_by} on {drafted_at}. Status: {status}.
#
# Review every criterion: points, check_method and partial_credit. Edit freely; points must add up to {total:g}.
# Then approve it:   .venv/bin/python main.py approve {task_id}
# Editing an approved rubric voids the approval until you approve it again.
"""


class RubricNotApproved(RuntimeError):
    pass


def rubric_path(cfg: Config, task_id: str) -> Path:
    return cfg.paths.rubrics / f"{task_id}.yaml"


def _status(r: Rubric) -> str:
    if not r.approved:
        return "DRAFT, not approved"
    if r.approved_hash != r.content_hash():
        return "EDITED AFTER APPROVAL, needs re-approval"
    return f"approved {r.approved_at:%Y-%m-%d %H:%M}"


def save_rubric(cfg: Config, rubric: Rubric, *, overwrite_approved: bool = False) -> Path:
    path = rubric_path(cfg, rubric.task_id)
    if path.exists() and not overwrite_approved:
        existing = read_rubric(path)
        if existing.approved:
            raise FileExistsError(f"{path.name} is approved; pass --force to replace it with a new draft")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():  # keep every replaced version, so a redraft or edit can always be undone
        history = path.parent / "history"
        history.mkdir(exist_ok=True)
        (history / f"{path.stem}-{datetime.now():%Y%m%d-%H%M%S}.yaml").write_bytes(path.read_bytes())
    header = HEADER.format(
        label=rubric.label, total=rubric.total_points, drafted_by=rubric.drafted_by or "teacher",
        drafted_at=f"{rubric.drafted_at:%Y-%m-%d %H:%M}" if rubric.drafted_at else "?",
        status=_status(rubric), task_id=rubric.task_id,
    )
    body = yaml.safe_dump(rubric.model_dump(mode="json"), allow_unicode=True, sort_keys=False, width=110)
    path.write_text(header + body, encoding="utf-8")
    return path


def read_rubric(path: Path) -> Rubric:
    return Rubric.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def load_rubric(cfg: Config, task_id: str, *, require_approved: bool = True) -> Rubric:
    path = rubric_path(cfg, task_id)
    if not path.exists():
        raise FileNotFoundError(f"No rubric for {task_id}; run: python main.py draft-rubrics --task {task_id}")
    rubric = read_rubric(path)
    if require_approved:
        if not rubric.approved:
            raise RubricNotApproved(f"{task_id}: rubric is a draft; review it and run: python main.py approve {task_id}")
        if rubric.approved_hash != rubric.content_hash():
            raise RubricNotApproved(f"{task_id}: rubric was edited after approval; re-run: python main.py approve {task_id}")
    return rubric


def approve(cfg: Config, task_id: str) -> Rubric:
    """Validate the (possibly hand-edited) rubric and mark it approved. Only called from the CLI."""
    rubric = load_rubric(cfg, task_id, require_approved=False)  # validation errors surface here
    expected = cfg.task(task_id).points
    if abs(rubric.total_points - expected) > 1e-6:
        raise ValueError(f"{task_id}: rubric total {rubric.total_points:g} != config points {expected:g}")
    rubric.approved = True
    rubric.approved_at = datetime.now()
    rubric.approved_hash = rubric.content_hash()
    save_rubric(cfg, rubric, overwrite_approved=True)
    return rubric


def status(cfg: Config) -> list[tuple[str, str]]:
    out = []
    for t in cfg.tasks:
        path = rubric_path(cfg, t.id)
        if not path.exists():
            out.append((t.id, "missing"))
            continue
        try:
            out.append((t.id, _status(read_rubric(path))))
        except Exception as e:  # noqa: BLE001
            out.append((t.id, f"INVALID: {e}".splitlines()[0]))
    return out


def format_rubric(r: Rubric) -> str:
    lines = [f"{r.label}  —  {r.total_points:g} points  —  {_status(r)}", ""]
    for c in r.criteria:
        lines.append(f"[{c.id}] {c.points:g} pt  {c.description}")
        lines.append(f"      check:   {c.check_method}")
        if c.evidence_needed:
            lines.append(f"      evidence: {'; '.join(c.evidence_needed)}")
        if c.partial_credit:
            lines.append(f"      partial: {c.partial_credit}")
    if r.notes:
        lines += ["", "Notes:"] + [f"  - {n}" for n in r.notes]
    return "\n".join(lines)
