"""Data models shared by tools, agents and reports.

The LLM agents return these as structured output, so every score carries its evidence and
reasoning. That is what makes the grading auditable.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


# ---------- Rubric (drafted by RubricDesigner, approved by the teacher) ----------

class Criterion(BaseModel):
    id: str = Field(description="Short stable id, e.g. 'c1'")
    description: str = Field(description="What the student had to do, in plain words")
    points: float = Field(gt=0)
    check_method: str = Field(
        description="How to verify it from the file, e.g. 'Summary!A2 value == 159863 and defined name Total exists'"
    )
    evidence_needed: list[str] = Field(
        default_factory=list, description="Facts the grader must collect, e.g. 'cell Summary!A2', 'embedded PDF fonts'"
    )
    partial_credit: str | None = Field(default=None, description="Rule for partial points, if any")


class Rubric(BaseModel):
    task_id: str
    label: str
    total_points: float
    approved: bool = False
    approved_at: datetime | None = None
    approved_hash: str | None = Field(default=None, description="Content hash at approval; edits afterwards void the approval")
    drafted_by: str = ""
    drafted_at: datetime | None = None
    source: str = Field(default="", description="Where the rubric came from (task PDF pages, teacher edits)")
    notes: list[str] = Field(default_factory=list, description="Grading decisions that apply to all students")
    criteria: list[Criterion]

    @model_validator(mode="after")
    def _points_add_up(self) -> "Rubric":
        if not self.criteria:
            raise ValueError("Rubric has no criteria")
        ids = [c.id for c in self.criteria]
        if len(set(ids)) != len(ids):
            raise ValueError(f"Criterion ids must be unique, got {ids}")
        s = round(sum(c.points for c in self.criteria), 4)
        if abs(s - self.total_points) > 1e-6:
            raise ValueError(f"Criteria points sum to {s}, expected {self.total_points}")
        return self

    def content_hash(self) -> str:
        """Hash of what graders use (criteria + notes), so any edit after approval is detectable."""
        import hashlib
        import json

        payload = {
            "total_points": self.total_points,
            "notes": self.notes,
            "criteria": [c.model_dump(mode="json") for c in self.criteria],
        }
        return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]


class RubricDraft(BaseModel):
    """What the RubricDesigner agent returns. Loose on purpose: code validates it and sends errors back."""

    criteria: list[Criterion]
    notes: list[str] = Field(default_factory=list)
    source: str = ""


# ---------- Submissions ----------

class SubmissionStatus(str, Enum):
    ok = "ok"
    ambiguous = "ambiguous"          # several candidate files; primary chosen by rule
    missing = "missing"
    format_mismatch = "format_mismatch"  # e.g. .xlsx where a PDF export was required


class Submission(BaseModel):
    student: str
    task_id: str
    status: SubmissionStatus
    file: str | None = None               # path relative to the submissions root
    file_format: str | None = None        # detected from content, not just the extension
    sha256: str | None = None
    alternates: list[str] = Field(default_factory=list)
    note: str | None = None


# ---------- Grading results ----------

class CriterionScore(BaseModel):
    criterion_id: str
    points: float = Field(ge=0)
    max_points: float = Field(gt=0)
    evidence: list[str] = Field(description="Concrete facts from tool output, e.g. \"Summary!A2 = 'Total' (text)\"")
    reasoning: str = Field(description="Why these evidence items lead to this score")
    confidence: Literal["high", "medium", "low"] = "high"

    @field_validator("evidence", mode="before")
    @classmethod
    def _one_fact_as_list(cls, v):
        return [v] if isinstance(v, str) else v  # small models sometimes write a single fact as a plain string

    @model_validator(mode="after")
    def _within_max(self) -> "CriterionScore":
        if self.points > self.max_points + 1e-9:
            raise ValueError(f"{self.criterion_id}: {self.points} > max {self.max_points}")
        return self


class GradeDraft(BaseModel):
    """What the Grader agent returns for one submission."""

    scores: list[CriterionScore]
    summary: str = Field(default="", description="2-3 sentences on the submission overall")


class CriterionChange(BaseModel):
    criterion_id: str
    ai_points: float
    teacher_points: float
    note: str = ""


class TeacherReview(BaseModel):
    """The teacher's decision on one graded submission (the human in the loop).

    approved: the AI scores stand as they are. changed: the teacher set some criteria to other points.
    The AI's original points are kept in `changes`, so nothing the agents decided is overwritten silently.
    """
    decision: Literal["approved", "changed"]
    comment: str = ""
    changes: list[CriterionChange] = Field(default_factory=list)
    ai_points: float = 0
    reviewed_at: datetime = Field(default_factory=datetime.now)


class TaskResult(BaseModel):
    student: str
    task_id: str
    file: str | None
    files_sha256: dict[str, str] = Field(default_factory=dict)
    rubric_hash: str | None = None
    model: str = ""
    scores: list[CriterionScore]
    summary: str = ""
    reviewer_approved: bool = False
    review_rounds: int = 0
    needs_human_review: bool = False
    review_reasons: list[str] = Field(default_factory=list)
    graded_at: datetime = Field(default_factory=datetime.now)
    teacher_review: TeacherReview | None = None  # filled in from teacher_reviews.jsonl when results are loaded

    @property
    def points(self) -> float:
        return sum(s.points for s in self.scores)

    @property
    def max_points(self) -> float:
        return sum(s.max_points for s in self.scores)
