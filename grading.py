"""Grading orchestration: one Grader+Reviewer team per (student, task), all steps audited.

Order is task-major (all students for task 1, then task 2, ...) so the "precedents" (how partial
credit was decided for earlier students) build up per task and keep grading consistent.
Results are appended to results.jsonl as they finish, so an interrupted run can be resumed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from autogen_agentchat.base import TaskResult as AgentRunResult
from autogen_agentchat.messages import BaseChatMessage
from autogen_core.models import ChatCompletionClient
from pydantic import ValidationError

import rubrics as rubric_store
from agents.common import parse_json_reply
from agents.grader import APPROVED, build_task_message, build_team, is_approval
from llm import ModelTimeout
from audit.logger import AuditLogger, BoundLogger
from config import Config, TaskSpec
from models import CriterionScore, GradeDraft, Rubric, Submission, SubmissionStatus, TaskResult
from tools.submissions import match_submissions, sha256


class GradingError(RuntimeError):
    pass


def check_scores(draft: GradeDraft, rubric: Rubric) -> list[str]:
    """Rubric conformance problems in a Grader reply (empty list = fine)."""
    errors = []
    expected = {c.id: c.points for c in rubric.criteria}
    seen = [s.criterion_id for s in draft.scores]
    for cid in expected:
        if seen.count(cid) != 1:
            errors.append(f"criterion {cid} must have exactly one score (found {seen.count(cid)})")
    for s in draft.scores:
        if s.criterion_id not in expected:
            errors.append(f"unknown criterion id {s.criterion_id!r}; valid ids: {list(expected)}")
        elif abs(s.max_points - expected[s.criterion_id]) > 1e-9:
            errors.append(f"{s.criterion_id}: max_points must be {expected[s.criterion_id]:g}, not {s.max_points:g}")
        if s.points > 0 and not s.evidence:
            errors.append(f"{s.criterion_id}: points awarded without evidence")
    return errors


def _parse_grade(text: str, rubric: Rubric) -> GradeDraft:
    draft = parse_json_reply(text, GradeDraft)
    errors = check_scores(draft, rubric)
    if errors:
        raise ValueError("; ".join(errors))
    return draft


def precedent_lines(result: TaskResult) -> list[str]:
    """Short records of non-full-credit decisions, shown to later Grader/Reviewer turns."""
    out = []
    for s in result.scores:
        if s.points < s.max_points:
            out.append(f"{result.student} [{s.criterion_id}] {s.points:g}/{s.max_points:g}: {s.reasoning[:220]}")
    return out


def _missing_result(sub: Submission, rubric: Rubric) -> TaskResult:
    return TaskResult(
        student=sub.student, task_id=sub.task_id, file=None, rubric_hash=rubric.approved_hash, model="none",
        scores=[
            CriterionScore(
                criterion_id=c.id, points=0, max_points=c.points, evidence=["No file submitted for this task"],
                reasoning="Файлът не е предаден.", confidence="high",
            )
            for c in rubric.criteria
        ],
        summary="Not submitted.", reviewer_approved=True, review_rounds=0,
    )


@dataclass
class TeamClients:
    grader: ChatCompletionClient
    reviewer: ChatCompletionClient | None = None
    model: str = ""


async def grade_one(
    cfg: Config,
    task: TaskSpec,
    rubric: Rubric,
    sub: Submission,
    log: BoundLogger,
    clients: TeamClients,
    precedents: list[str],
    max_rounds: int = 3,
    max_repairs: int = 2,
) -> TaskResult:
    log.log("submission", submission=sub, rubric_hash=rubric.approved_hash)
    if sub.status == SubmissionStatus.missing:
        result = _missing_result(sub, rubric)
        log.log("graded", result=result, llm_used=False)
        return result

    files = [sub.file, *sub.alternates]
    hashes = {f: sha256(Path(cfg.paths.submissions) / f) for f in files}
    team, grader = build_team(rubric, precedents, cfg.language, clients.grader, clients.reviewer, max_rounds=max_rounds)

    last = {"grader": "", "reviewer": ""}
    rounds, usage = 0, {"prompt_tokens": 0, "completion_tokens": 0}
    async for item in team.run_stream(task=build_task_message(sub, task.expected_formats)):
        if isinstance(item, AgentRunResult):
            log.log("team_finished", stop_reason=item.stop_reason)
            continue
        log.log_agent_message(item)
        mu = getattr(item, "models_usage", None)
        if mu is not None:
            usage["prompt_tokens"] += mu.prompt_tokens
            usage["completion_tokens"] += mu.completion_tokens
        if isinstance(item, BaseChatMessage) and item.source in last:
            last[item.source] = item.to_text()
            rounds += item.source == "grader"

    approved = is_approval(last["reviewer"])
    reasons: list[str] = []

    text = last["grader"]
    draft = None
    for attempt in range(max_repairs + 1):
        try:
            draft = _parse_grade(text, rubric)
            break
        except (ValueError, ValidationError) as e:
            log.log("grade_rejected", attempt=attempt + 1, error=str(e))
            if attempt == max_repairs:
                raise GradingError(f"{sub.student}/{sub.task_id}: invalid grading output: {e}") from e
            repair = await grader.run(
                task=f"Your scores JSON was rejected by the validator: {e}\n"
                "Reply with the complete corrected JSON only (same scores unless the error requires a change)."
            )
            text = repair.messages[-1].to_text() if repair.messages else ""
            for m in repair.messages:
                log.log_agent_message(m)
            reasons.append("Scores JSON was repaired after the review; check the reviewer's verdict still applies.")

    if not approved:
        reasons.append(f"Reviewer did not approve after {rounds} grading round(s); last objection is in the audit log.")
    low = [s.criterion_id for s in draft.scores if s.confidence == "low"]
    if low:
        reasons.append(f"Low-confidence criteria: {', '.join(low)}")
    if sub.status != SubmissionStatus.ok:
        reasons.append(f"Submission {sub.status.value}: {sub.note}")

    result = TaskResult(
        student=sub.student, task_id=sub.task_id, file=sub.file, files_sha256=hashes,
        rubric_hash=rubric.approved_hash, model=clients.model, scores=draft.scores, summary=draft.summary,
        reviewer_approved=approved, review_rounds=rounds, needs_human_review=bool(reasons), review_reasons=reasons,
    )
    log.log("graded", result=result, llm_used=True, usage=usage)
    return result


@dataclass
class RunState:
    run_dir: Path
    results: list[TaskResult] = field(default_factory=list)

    @property
    def results_path(self) -> Path:
        return self.run_dir / "results.jsonl"

    def load(self) -> None:
        if self.results_path.exists():
            for line in self.results_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.results.append(TaskResult.model_validate_json(line))

    def done(self) -> set[tuple[str, str]]:
        return {(r.student, r.task_id) for r in self.results}

    def add(self, result: TaskResult) -> None:
        self.results.append(result)
        with self.results_path.open("a", encoding="utf-8") as fh:
            fh.write(result.model_dump_json() + "\n")


async def grade_run(
    cfg: Config,
    clients: TeamClients,
    run_dir: Path,
    students: list[str] | None = None,
    task_ids: list[str] | None = None,
    progress=print,
) -> RunState:
    tasks = [cfg.task(t) for t in task_ids] if task_ids else cfg.tasks
    # Fail early, listing every rubric that is not approved.
    problems, loaded = [], {}
    for t in tasks:
        try:
            loaded[t.id] = rubric_store.load_rubric(cfg, t.id, require_approved=True)
        except (FileNotFoundError, rubric_store.RubricNotApproved) as e:
            problems.append(str(e))
    if problems:
        raise rubric_store.RubricNotApproved("Cannot grade yet:\n  " + "\n  ".join(problems))

    report = match_submissions(cfg)
    wanted = students or report.students
    unknown = sorted(set(wanted) - set(report.students))
    if unknown:
        raise ValueError(f"Unknown student folder(s): {unknown}")

    state = RunState(run_dir)
    resumed = state.results_path.exists()
    state.load()
    audit = AuditLogger(run_dir, run_id=run_dir.name)
    audit.run_started(
        config={"backend": cfg.llm.backend, "tasks": [t.id for t in tasks], "students": wanted, "resumed": resumed,
                "rubric_hashes": {k: r.approved_hash for k, r in loaded.items()}},
        model=clients.model,
    )
    done = state.done()

    for task in tasks:
        rubric = loaded[task.id]
        precedents = [p for r in state.results if r.task_id == task.id for p in precedent_lines(r)]
        for student in wanted:
            if (student, task.id) in done:
                continue
            sub = report.get(student, task.id)
            log = audit.bind(student=student, task_id=task.id)
            try:
                result = await grade_one(cfg, task, rubric, sub, log, clients, precedents)
            except ModelTimeout as e:
                # The model server stopped answering; every next call would wait just as long. Stop here:
                # results so far are saved and the run can be resumed once the server is healthy again.
                log.log("grading_failed", error=str(e), stops_run=True)
                raise RuntimeError(f"{e} Ollama is probably stuck: quit and reopen it, then resume run {run_dir.name}.") from e
            except Exception as e:  # one bad submission (invalid reply, tool error, ...) must not stop the run
                log.log("grading_failed", error=f"{type(e).__name__}: {e}")
                progress(f"  ✗ {student:<10} {task.id:<24} FAILED: {e}")
                continue
            state.add(result)
            precedents.extend(precedent_lines(result))
            flag = "  needs review" if result.needs_human_review else ""
            progress(f"  {student:<10} {task.id:<24} {result.points:>5g} / {result.max_points:g}{flag}")

    (run_dir / "results.json").write_text(
        json.dumps([r.model_dump(mode="json") for r in state.results], ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return state
