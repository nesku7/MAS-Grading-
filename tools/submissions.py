"""Match each student's files to tasks.

Student filenames are inconsistent ("Cornerstone_Mode1.2.pdf", "Colonies_Name_Surname[1].xlsx",
a volunteers list with no extension), so matching is keyword-based on a normalised name, the
file type is detected from content, and anything unclear is flagged instead of guessed silently.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from config import Config, TaskSpec
from models import Submission, SubmissionStatus

IGNORED_PREFIXES = ("~$", ".")
IGNORED_SUBSTRINGS = ("оценка",)  # teacher's own grading notes, e.g. Colonies_<Name>_ОЦЕНКА.txt


def normalise(name: str) -> str:
    name = unicodedata.normalize("NFC", name).lower()
    name = re.sub(r"[\s\-\.\[\]\(\)]+", "_", name)
    return re.sub(r"_+", "_", name).strip("_")


def detect_format(path: Path) -> str:
    """Detect file type from its first bytes; the extension is only a fallback."""
    with path.open("rb") as fh:
        head = fh.read(8)
    if head.startswith(b"%PDF"):
        return "pdf"
    if head.startswith(b"PK"):
        try:
            with zipfile.ZipFile(path) as z:
                names = set(z.namelist())
        except zipfile.BadZipFile:
            return "unknown"
        if "xl/workbook.xml" in names:
            return "xlsm" if "xl/vbaProject.bin" in names else "xlsx"
        if "word/document.xml" in names:
            return "docx"
        return "zip"
    if head.startswith(bytes.fromhex("D0CF11E0A1B11AE1")):
        return "xls"  # legacy OLE2 workbook
    ext = path.suffix.lower().lstrip(".")
    return ext if ext in {"csv", "txt"} else "unknown"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_ignored(name: str) -> bool:
    low = name.lower()
    return name.startswith(IGNORED_PREFIXES) or any(s in low for s in IGNORED_SUBSTRINGS)


def classify(filename: str, tasks: list[TaskSpec]) -> str | None:
    """First task (in config order) whose keyword rule matches the normalised filename."""
    n = normalise(Path(filename).stem if Path(filename).suffix.lower() in {".xlsx", ".xlsm", ".xls", ".pdf", ".csv"} else filename)
    for t in tasks:
        if t.match.matches(n):
            return t.id
    return None


def _format_ok(fmt: str, task: TaskSpec) -> bool:
    if not task.expected_formats:
        return True
    aliases = {"xlsm": "xlsx"}
    return aliases.get(fmt, fmt) in task.expected_formats


@dataclass
class MatchReport:
    submissions: list[Submission] = field(default_factory=list)
    unmatched: dict[str, list[str]] = field(default_factory=dict)  # student -> files no task claimed

    def for_student(self, student: str) -> list[Submission]:
        return [s for s in self.submissions if s.student == student]

    def get(self, student: str, task_id: str) -> Submission:
        for s in self.submissions:
            if s.student == student and s.task_id == task_id:
                return s
        raise KeyError((student, task_id))

    @property
    def students(self) -> list[str]:
        return sorted({s.student for s in self.submissions})


def match_submissions(cfg: Config, root: Path | None = None) -> MatchReport:
    root = Path(root or cfg.paths.submissions)
    overrides = {}
    if cfg.paths.overrides.exists():
        overrides = yaml.safe_load(cfg.paths.overrides.read_text(encoding="utf-8")) or {}

    report = MatchReport()
    for student_dir in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))):
        student = student_dir.name
        files = sorted(f for f in student_dir.iterdir() if f.is_file() and not _is_ignored(f.name))
        by_task: dict[str, list[Path]] = {t.id: [] for t in cfg.tasks}
        unmatched = []
        for f in files:
            tid = classify(f.name, cfg.tasks)
            (by_task[tid] if tid else unmatched).append(f)
        if unmatched:
            report.unmatched[student] = [f.name for f in unmatched]

        student_over = overrides.get(student, {}) or {}
        for task in cfg.tasks:
            if task.id in student_over:
                report.submissions.append(_from_override(student_dir, task, student_over[task.id], root))
                continue
            cands = by_task[task.id]
            if not cands:
                report.submissions.append(Submission(student=student, task_id=task.id, status=SubmissionStatus.missing))
                continue
            fmts = {f: detect_format(f) for f in cands}
            # Prefer the expected format, then the most recently modified file.
            ranked = sorted(cands, key=lambda f: (_format_ok(fmts[f], task), f.stat().st_mtime), reverse=True)
            primary = ranked[0]
            status, note = SubmissionStatus.ok, None
            if len(ranked) > 1:
                status = SubmissionStatus.ambiguous
                note = f"{len(ranked)} candidate files; chose {primary.name} (expected format, then newest). Confirm or override."
            elif not _format_ok(fmts[primary], task):
                status = SubmissionStatus.format_mismatch
                note = f"Submitted {fmts[primary]}, task expects {'/'.join(task.expected_formats)}."
            report.submissions.append(
                Submission(
                    student=student,
                    task_id=task.id,
                    status=status,
                    file=str(primary.relative_to(root)),
                    file_format=fmts[primary],
                    sha256=sha256(primary),
                    alternates=[str(f.relative_to(root)) for f in ranked[1:]],
                    note=note,
                )
            )
    return report


def _from_override(student_dir: Path, task: TaskSpec, filename: str | None, root: Path) -> Submission:
    student = student_dir.name
    if filename is None:
        return Submission(student=student, task_id=task.id, status=SubmissionStatus.missing, note="override: not submitted")
    f = student_dir / filename
    if not f.is_file():
        raise FileNotFoundError(f"Override for {student}/{task.id} points to missing file {f}")
    fmt = detect_format(f)
    return Submission(
        student=student,
        task_id=task.id,
        status=SubmissionStatus.ok if _format_ok(fmt, task) else SubmissionStatus.format_mismatch,
        file=str(f.relative_to(root)),
        file_format=fmt,
        sha256=sha256(f),
        note="override",
    )
