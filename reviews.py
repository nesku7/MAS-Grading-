"""Teacher review of graded submissions: approve the AI grade, or change points per criterion.

Decisions are appended to <run>/teacher_reviews.jsonl (never rewritten) and mirrored to the run's
audit.jsonl, so the trail shows who changed what and when. results.jsonl keeps the agents' original
scores untouched; `apply_reviews` overlays the latest decision when results are read for the UI,
the audit checks, feedback and the Excel report.
"""
from __future__ import annotations

import json
from pathlib import Path

from audit.logger import AuditLogger
from models import CriterionChange, TaskResult, TeacherReview

REVIEWS_FILE = "teacher_reviews.jsonl"


class ReviewError(ValueError):
    pass


def latest_reviews(run_dir: Path) -> dict[tuple[str, str], TeacherReview]:
    """Latest decision per (student, task). A 'reset' record removes the decision."""
    path = run_dir / REVIEWS_FILE
    out: dict[tuple[str, str], TeacherReview] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        key = (rec["student"], rec["task_id"])
        if rec.get("decision") == "reset":
            out.pop(key, None)
        else:
            out[key] = TeacherReview.model_validate(rec["review"])
    return out


def apply_reviews(results: list[TaskResult], reviews: dict[tuple[str, str], TeacherReview]) -> list[TaskResult]:
    out = []
    for r in results:
        rev = reviews.get((r.student, r.task_id))
        if rev is None:
            out.append(r)
            continue
        new = {c.criterion_id: c.teacher_points for c in rev.changes}
        scores = [s.model_copy(update={"points": new[s.criterion_id]}) if s.criterion_id in new else s for s in r.scores]
        out.append(r.model_copy(update={"scores": scores, "teacher_review": rev, "needs_human_review": False}))
    return out


def record_review(
    run_dir: Path,
    result: TaskResult,
    decision: str,
    points: dict[str, float] | None = None,
    notes: dict[str, str] | None = None,
    comment: str = "",
) -> TeacherReview | None:
    """Validate and store one decision. `result` must be the agents' original (unreviewed) result."""
    if decision not in ("approved", "changed", "reset"):
        raise ReviewError(f"Unknown decision {decision!r}")
    review = None
    if decision != "reset":
        by_id = {s.criterion_id: s for s in result.scores}
        changes = []
        for cid, value in (points or {}).items():
            if cid not in by_id:
                raise ReviewError(f"Unknown criterion {cid!r} for {result.task_id}")
            s = by_id[cid]
            try:
                value = float(value)
            except (TypeError, ValueError):
                raise ReviewError(f"{cid}: points must be a number") from None
            if not 0 <= value <= s.max_points:
                raise ReviewError(f"{cid}: points must be between 0 and {s.max_points:g}")
            if abs(value - s.points) > 1e-9:
                changes.append(CriterionChange(criterion_id=cid, ai_points=s.points, teacher_points=value,
                                               note=(notes or {}).get(cid, "").strip()))
        if decision == "changed" and not changes:
            raise ReviewError("No points were changed. Use “Approve” to keep the AI grade.")
        if decision == "approved":
            changes = []
        review = TeacherReview(decision=decision, comment=comment.strip(), changes=changes, ai_points=result.points)
    record = {"student": result.student, "task_id": result.task_id, "decision": decision,
              "review": review.model_dump(mode="json") if review else None}
    with (run_dir / REVIEWS_FILE).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    AuditLogger(run_dir, run_id=run_dir.name).bind(student=result.student, task_id=result.task_id).log(
        "teacher_review", decision=decision, review=record["review"])
    return review
