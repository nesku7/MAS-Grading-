"""Find the work for automatic grading: submissions that are new or changed since they were last graded.

All automatic results go into one rolling run (runs/<autorun.run_name>). A (student, task) pair needs grading when
- it has no result there yet ("new"),
- its file content changed since it was graded ("re-submitted"; compared by SHA-256), or
- the task's approved rubric changed since it was graded ("rubric changed").
Only tasks with a rubric the teacher approved are graded; nothing is approved here. Missing submissions are not
graded automatically (no zeros before a deadline). A file counts only once it has not changed for
`settle_minutes`, so a file that is still being copied is never graded.
"""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import rubrics as rubric_store
from audit.checks import load_results
from config import Config
from models import SubmissionStatus
from tools.submissions import match_submissions, sha256


@dataclass
class Pending:
    student: str
    task_id: str
    reason: str  # new | re-submitted | rubric changed
    files: list[str]
    changed_at: float  # newest file modification time


@dataclass
class Scan:
    checked_at: float
    ready: list[Pending] = field(default_factory=list)
    settling: list[Pending] = field(default_factory=list)
    waiting_for_rubric: dict[str, int] = field(default_factory=dict)  # task id -> files waiting for approval

    @property
    def pairs(self) -> dict[tuple[str, str], str]:
        return {(p.student, p.task_id): p.reason for p in self.ready}

    def summary(self) -> str:
        parts = []
        if self.ready:
            parts.append(f"{len(self.ready)} ready to grade")
        if self.settling:
            parts.append(f"{len(self.settling)} new, waiting until the file stops changing")
        if self.waiting_for_rubric:
            parts.append("waiting for your rubric approval: " + ", ".join(
                f"{t} ({n})" for t, n in sorted(self.waiting_for_rubric.items())))
        return "; ".join(parts) or "nothing new"


_hash_cache: dict[tuple[str, int, float], str] = {}


def _hash(path: Path) -> str:
    st = path.stat()
    key = (str(path), st.st_size, st.st_mtime)
    if key not in _hash_cache:
        _hash_cache[key] = sha256(path)
    return _hash_cache[key]


def auto_run_dir(cfg: Config) -> Path:
    return cfg.paths.runs / cfg.autorun.run_name


def scan(cfg: Config, now: float | None = None) -> Scan:
    now = time.time() if now is None else now
    settle_s = cfg.autorun.settle_minutes * 60
    approved: dict[str, str | None] = {}
    for t in cfg.tasks:
        try:
            approved[t.id] = rubric_store.load_rubric(cfg, t.id, require_approved=True).approved_hash
        except (FileNotFoundError, rubric_store.RubricNotApproved):
            pass
    graded = {(r.student, r.task_id): r for r in load_results(auto_run_dir(cfg), with_reviews=False)}
    out, waiting = Scan(checked_at=now), Counter()
    for sub in match_submissions(cfg).submissions:
        if sub.status == SubmissionStatus.missing or not sub.file:
            continue
        files = [sub.file, *sub.alternates]
        paths = [cfg.paths.submissions / f for f in files]
        hashes = {f: _hash(p) for f, p in zip(files, paths)}
        prev = graded.get((sub.student, sub.task_id))
        if sub.task_id not in approved:
            if prev is None or prev.files_sha256 != hashes:
                waiting[sub.task_id] += 1
            continue
        if prev is None:
            reason = "new"
        elif prev.files_sha256 != hashes:
            reason = "re-submitted"
        elif prev.rubric_hash != approved[sub.task_id]:
            reason = "rubric changed"
        else:
            continue
        changed = max(p.stat().st_mtime for p in paths)
        item = Pending(sub.student, sub.task_id, reason, files, changed)
        (out.ready if reason == "rubric changed" or now - changed >= settle_s else out.settling).append(item)
    out.waiting_for_rubric = dict(waiting)
    return out
