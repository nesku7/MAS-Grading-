"""Deterministic audit of a grading run, computed from audit.jsonl and results.jsonl.

No LLM involved. These checks back the transparency claims:
- every awarded point cites evidence that actually appears in a logged tool output (grounding);
- the Grader really used the tools, and tools did not just return errors;
- every (student, task) has a result, and failures are listed;
- per-criterion score distributions, to spot inconsistent or suspicious criteria.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

from config import Config
from models import TaskResult

# Standalone numbers only: "6694", "159,863", "20.71" — not the 80 in a cell reference like E80.
_NUM = re.compile(r"(?<![\w.])(?:\d{1,3}(?:[ ,]\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?![\w])")
_QUOTED = re.compile(r"[\"'„“”‘’«]([^\"'„“”‘’«»]{3,80})[\"'„“”‘’»]")


def load_events(run_dir: Path) -> list[dict]:
    path = run_dir / "audit.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_results(run_dir: Path, with_reviews: bool = True) -> list[TaskResult]:
    """Results of a run. By default the teacher's review decisions are applied on top (see reviews.py);
    with_reviews=False returns exactly what the agents produced."""
    path = run_dir / "results.jsonl"
    if not path.exists():
        return []
    latest: dict[tuple[str, str], TaskResult] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = TaskResult.model_validate_json(line)
            latest[(r.student, r.task_id)] = r  # a later line (regrade) replaces an earlier one
    results = list(latest.values())
    if with_reviews:
        from reviews import apply_reviews, latest_reviews

        results = apply_reviews(results, latest_reviews(run_dir))
    return results


def evidence_tokens(text: str) -> tuple[list[str], list[str]]:
    """Numbers (thousand separators removed, >= 2 digits) and quoted strings that an evidence line claims."""
    nums = []
    for m in _NUM.findall(text):
        n = re.sub(r"[ ,]", "", m)
        n = n[:-2] if n.endswith(".0") else n
        if len(n.replace(".", "")) >= 2:
            nums.append(n)
    quotes = [q.strip() for q in _QUOTED.findall(text) if q.strip()]
    return nums, quotes


def is_grounded(evidence: str, tool_text: str) -> bool | None:
    """True/False if the evidence has checkable tokens; None if it has nothing checkable."""
    nums, quotes = evidence_tokens(evidence)
    if not nums and not quotes:
        return None
    low = tool_text.lower()
    return any(n in tool_text for n in nums) or any(q.lower() in low for q in quotes)


@dataclass
class ResultAudit:
    student: str
    task_id: str
    points: float
    max_points: float
    grader_tool_calls: int = 0
    reviewer_tool_calls: int = 0
    tool_errors: int = 0
    review_rounds: int = 0
    reviewer_approved: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    evidence_checked: int = 0
    evidence_ungrounded: list[str] = field(default_factory=list)
    llm_used: bool = True


@dataclass
class Issue:
    severity: str  # "high" | "medium" | "info"
    student: str | None
    task_id: str | None
    message: str


@dataclass
class AuditFindings:
    results: list[ResultAudit]
    issues: list[Issue]
    criterion_stats: dict[str, dict[str, dict]]  # task -> criterion -> {max, mean, distribution}
    totals: dict

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=1, default=str)

    def issues_for(self, student: str, task_id: str) -> list[Issue]:
        return [i for i in self.issues if i.student == student and i.task_id == task_id]


def run_checks(cfg: Config, run_dir: Path, students: list[str] | None = None) -> AuditFindings:
    events = load_events(run_dir)
    results = load_results(run_dir)

    tool_text: dict[tuple, list[str]] = defaultdict(list)
    calls: Counter = Counter()
    errors: Counter = Counter()
    usage: dict[tuple, dict] = {}
    failed: dict[tuple, str] = {}
    for e in events:
        key = (e.get("student"), e.get("task_id"))
        mt = e.get("message_type")
        if mt == "ToolCallRequestEvent":
            calls[(*key, e.get("source"))] += len(e.get("content") or [])
        elif mt == "ToolCallExecutionEvent":
            for r in e.get("content") or []:
                content = str(r.get("content", ""))
                tool_text[key].append(content)
                if r.get("is_error") or content.startswith('{"error"'):
                    errors[key] += 1
        elif e["event"] == "graded":
            usage[key] = e.get("usage") or {}
        elif e["event"] == "grading_failed":
            failed[key] = e.get("error", "")

    audits, issues = [], []
    for r in results:
        key = (r.student, r.task_id)
        llm = r.model != "none"
        text = "\n".join(tool_text.get(key, []))
        a = ResultAudit(
            student=r.student, task_id=r.task_id, points=r.points, max_points=r.max_points,
            grader_tool_calls=calls[(*key, "grader")], reviewer_tool_calls=calls[(*key, "reviewer")],
            tool_errors=errors[key], review_rounds=r.review_rounds, reviewer_approved=r.reviewer_approved,
            prompt_tokens=usage.get(key, {}).get("prompt_tokens", 0),
            completion_tokens=usage.get(key, {}).get("completion_tokens", 0), llm_used=llm,
        )
        if llm:
            for s in r.scores:
                if s.points <= 0:
                    continue
                for ev in s.evidence:
                    g = is_grounded(ev, text)
                    if g is None:
                        continue
                    a.evidence_checked += 1
                    if not g:
                        a.evidence_ungrounded.append(f"[{s.criterion_id}] {ev}")
            if a.grader_tool_calls == 0:
                issues.append(Issue("high", r.student, r.task_id, "Grader made no tool calls: scores are not based on inspected facts."))
            if a.evidence_ungrounded:
                issues.append(Issue("high", r.student, r.task_id,
                                    f"{len(a.evidence_ungrounded)} evidence item(s) not found in any tool output: "
                                    + "; ".join(a.evidence_ungrounded[:3])))
            if r.reviewer_approved and a.reviewer_tool_calls == 0:
                issues.append(Issue("medium", r.student, r.task_id,
                                    "Reviewer approved without any tool calls of its own (not independently verified)."))
            if a.tool_errors:
                issues.append(Issue("medium", r.student, r.task_id, f"{a.tool_errors} tool call(s) returned errors."))
        for reason in r.review_reasons:
            issues.append(Issue("medium", r.student, r.task_id, reason))
        if r.teacher_review:
            tr = r.teacher_review
            done = f"{tr.reviewed_at:%Y-%m-%d %H:%M}"
            for i in issues:
                if i.student == r.student and i.task_id == r.task_id and i.severity in ("high", "medium"):
                    i.severity, i.message = "info", f"Resolved by teacher ({done}): {i.message}"
            what = "approved the AI grade" if tr.decision == "approved" else "changed " + ", ".join(
                f"{c.criterion_id} {c.ai_points:g}→{c.teacher_points:g}" for c in tr.changes)
            issues.append(Issue("info", r.student, r.task_id, f"Teacher {what} on {done}" + (f": {tr.comment}" if tr.comment else "")))
        audits.append(a)

    wanted = students or sorted({r.student for r in results} | {k[0] for k in failed if k[0]})
    have = {(r.student, r.task_id) for r in results}
    for st in wanted:
        for t in cfg.tasks:
            if (st, t.id) not in have:
                msg = f"No result. Grading failed: {failed[(st, t.id)]}" if (st, t.id) in failed else "No result (not graded in this run)."
                issues.append(Issue("high" if (st, t.id) in failed else "info", st, t.id, msg))

    stats: dict[str, dict[str, dict]] = defaultdict(dict)
    by_crit: dict[tuple, list] = defaultdict(list)
    maxes = {}
    for r in results:
        if r.model == "none":  # non-submissions say nothing about how hard a criterion is
            continue
        for s in r.scores:
            by_crit[(r.task_id, s.criterion_id)].append(s.points)
            maxes[(r.task_id, s.criterion_id)] = s.max_points
    for (tid, cid), pts in sorted(by_crit.items()):
        stats[tid][cid] = {
            "max": maxes[(tid, cid)], "n": len(pts), "mean": round(sum(pts) / len(pts), 2),
            "distribution": {f"{k:g}": v for k, v in sorted(Counter(pts).items())},
        }

    totals = {
        "results": len(results),
        "llm_graded": sum(a.llm_used for a in audits),
        "reviewer_approved": sum(a.reviewer_approved for a in audits if a.llm_used),
        "needs_review": len({(i.student, i.task_id) for i in issues if i.severity in ("high", "medium")}),
        "grader_tool_calls": sum(a.grader_tool_calls for a in audits),
        "reviewer_tool_calls": sum(a.reviewer_tool_calls for a in audits),
        "evidence_checked": sum(a.evidence_checked for a in audits),
        "evidence_ungrounded": sum(len(a.evidence_ungrounded) for a in audits),
        "prompt_tokens": sum(a.prompt_tokens for a in audits),
        "completion_tokens": sum(a.completion_tokens for a in audits),
        "failed": len(failed),
    }
    return AuditFindings(results=audits, issues=issues, criterion_stats=dict(stats), totals=totals)


def review_queue_markdown(cfg: Config, findings: AuditFindings) -> str:
    names = cfg.student_names()
    lines = ["# Review queue", "",
             "Items the system could not settle on its own. High = do not trust the score until checked.", ""]
    order = {"high": 0, "medium": 1, "info": 2}
    grouped: dict[tuple, list[Issue]] = defaultdict(list)
    for i in findings.issues:
        grouped[(i.student, i.task_id)].append(i)
    if not grouped:
        return "\n".join(lines + ["Nothing to review."]) + "\n"
    for (st, tid), items in sorted(grouped.items(), key=lambda kv: (min(order[i.severity] for i in kv[1]), kv[0])):
        worst = min(items, key=lambda i: order[i.severity]).severity
        lines.append(f"## [{worst.upper()}] {names.get(st, st)} ({st}) — {tid}")
        lines += [f"- ({i.severity}) {i.message}" for i in items]
        lines.append("")
    return "\n".join(lines)
