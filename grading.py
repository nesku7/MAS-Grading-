"""Grading orchestration: one Grader+Reviewer team per (student, task), all steps audited.

Order is task-major (all students for task 1, then task 2, ...) so the "precedents" (how partial
credit was decided for earlier students) build up per task and keep grading consistent.
Results are appended to results.jsonl as they finish, so an interrupted run can be resumed.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from autogen_agentchat.base import TaskResult as AgentRunResult
from autogen_agentchat.messages import BaseChatMessage
from autogen_core.models import ChatCompletionClient
from pydantic import ValidationError

import rubrics as rubric_store
from agents.common import parse_json_reply
from agents.grader import APPROVED, build_task_message, build_team, is_approval
from llm import STOP_FILE, ModelTimeout, RunStopped, stop_requested
from audit.logger import AuditLogger, BoundLogger
from config import Config, TaskSpec
from models import CriterionScore, GradeDraft, Rubric, Submission, SubmissionStatus, TaskResult
from tools.facts import facts_block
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
    # The rubric is shown to the agents as "[c1] ...", and a small model sometimes copies the brackets into the id.
    # "[c1]", " c1 " and "C1" all mean criterion c1: normalise here instead of sending the reply back for repair.
    valid = {c.id.lower(): c.id for c in rubric.criteria}
    for s in draft.scores:
        s.criterion_id = valid.get(s.criterion_id.strip().strip("[]").strip().lower(), s.criterion_id)
    errors = check_scores(draft, rubric)
    if errors:
        raise ValueError("; ".join(errors))
    return draft


_UNVERIFIED = re.compile(r"не мога да (потвърдя|проверя)|не може да се (потвърди|провери)|cannot (verify|confirm)|"
                         r"can't (verify|confirm)|unable to (verify|confirm)", re.IGNORECASE)


def precedent_lines(result: TaskResult) -> list[str]:
    """Short records of decisions that later Grader/Reviewer turns should stay consistent with.

    Only trustworthy decisions become precedents, because the agents copy them: the Reviewer must have
    approved the result, and criteria with low confidence or an "I cannot verify" reasoning are left out
    (in the first run such lines spread a wrong zero to most students). Full-credit decisions are kept too,
    so the examples are not all deductions.
    """
    if not result.reviewer_approved or result.model == "none":
        return []
    out = []
    for s in result.scores:
        if s.confidence == "low" or _UNVERIFIED.search(s.reasoning):
            continue
        kind = "full" if s.points >= s.max_points else "partial" if s.points > 0 else "zero"
        out.append(f"{result.student} [{s.criterion_id}] {s.points:g}/{s.max_points:g} ({kind}): {s.reasoning[:200]}")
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
    facts, sizes = facts_block(files)
    log.log("facts_prepared", files=sizes, chars=len(facts))
    team, grader = build_team(rubric, precedents, cfg.language, clients.grader, clients.reviewer, max_rounds=max_rounds,
                              files=files)

    last = {"grader": "", "reviewer": ""}
    rounds, usage = 0, {"prompt_tokens": 0, "completion_tokens": 0}
    async for item in team.run_stream(task=build_task_message(sub, task.expected_formats, facts)):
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
    only: dict[tuple[str, str], str] | None = None,
    launched_at: float | None = None,
) -> RunState:
    """Grade every (student, task) of the selection that has no result in run_dir yet.

    `only` (used by automatic grading): exactly these (student, task) pairs, mapped to why ("new",
    "re-submitted", "rubric changed"). A pair that already has a result is graded again; the new line in
    results.jsonl replaces the old one, and an earlier teacher review of it is reset (it was about the old file).
    `launched_at` (time.time() when the job was started): a STOP file written before it is left over from an
    earlier Stop and is removed; one written after it is a Stop pressed while this run was starting up.
    """
    launched_at = time.time() if launched_at is None else launched_at
    if only:
        task_ids = [t.id for t in cfg.tasks if any(tid == t.id for _, tid in only)]
        students = sorted({s for s, _ in only})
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
                "rubric_hashes": {k: r.approved_hash for k, r in loaded.items()},
                **({"only": [{"student": s, "task_id": t, "reason": why} for (s, t), why in only.items()]} if only else {})},
        model=clients.model,
    )
    done = state.done()
    stop = run_dir / STOP_FILE
    if stop.exists() and stop.stat().st_mtime < launched_at:
        stop.unlink()  # an old Stop must not end a resumed run

    try:
        await _grade_tasks(cfg, clients, run_dir, tasks, loaded, report, wanted, state, audit, done, progress, only)
    except RunStopped:
        (run_dir / STOP_FILE).unlink(missing_ok=True)
        audit.log("run_stopped", results=len(state.results), reason="Stopped by the teacher from the UI")
        progress(f"Stopped. {len(state.results)} result(s) are saved; continue run {run_dir.name} to finish it.")
        _write_results_json(state)
        raise
    _write_results_json(state)
    return state


def _write_results_json(state: RunState) -> None:
    latest = {(r.student, r.task_id): r for r in state.results}  # a re-grade replaces the earlier result
    (state.run_dir / "results.json").write_text(
        json.dumps([r.model_dump(mode="json") for r in latest.values()], ensure_ascii=False, indent=1), encoding="utf-8"
    )


def _reset_teacher_review(run_dir: Path, state: RunState, student: str, task_id: str, why: str) -> None:
    from reviews import latest_reviews, record_review

    if (student, task_id) in latest_reviews(run_dir):
        old = next(r for r in reversed(state.results) if (r.student, r.task_id) == (student, task_id))
        record_review(run_dir, old, "reset", comment=f"Automatic re-grade ({why}); the earlier review was about the old file.")


_SERVICE_ERRORS = ("NotFoundError", "RateLimitError", "AuthenticationError", "PermissionDeniedError",
                   "APIConnectionError", "InternalServerError", "ServiceUnavailableError")


def _service_error(e: Exception | str) -> bool:
    """An error of the model API itself (AutoGen re-raises it as RuntimeError("<Type>: ...")): wrong model, rejected
    key, no quota or budget left (HTTP 401/402/403/404/429), no connection, server errors."""
    text = str(e).removeprefix("RuntimeError: ")
    if not isinstance(e, str) and type(e).__name__ in _SERVICE_ERRORS:
        return True
    if text.startswith(_SERVICE_ERRORS):
        return True
    return text.startswith("APIStatusError") and any(f"Error code: {c}" in text[:60] for c in (401, 402, 403, 404, 429))


async def _grade_tasks(cfg, clients, run_dir, tasks, loaded, report, wanted, state, audit, done, progress,
                       only: dict[tuple[str, str], str] | None = None) -> None:
    for task in tasks:
        rubric = loaded[task.id]
        # Precedents come from earlier results, except those being graded again (their file or rubric changed).
        precedents = [p for r in state.results if r.task_id == task.id and (r.student, r.task_id) not in (only or {})
                      for p in precedent_lines(r)]
        for student in wanted:
            pair = (student, task.id)
            if only is not None and pair not in only:
                continue
            if pair in done and only is None:
                continue
            if stop_requested(run_dir):
                raise RunStopped("Stopped by the teacher.")
            sub = report.get(student, task.id)
            log = audit.bind(student=student, task_id=task.id)
            regrade = only is not None and pair in done
            if regrade:
                _reset_teacher_review(run_dir, state, student, task.id, only[pair])
            try:
                result = await grade_one(cfg, task, rubric, sub, log, clients, precedents)
            except Exception as e:
                # AutoGen runs the agents in its own task and re-raises their errors as RuntimeError("<Type>: ..."),
                # so a Stop or a timeout from inside a model call arrives wrapped. Recognise both.
                if isinstance(e, RunStopped) or stop_requested(run_dir) or str(e).startswith("RunStopped"):
                    raise RunStopped("Stopped by the teacher.") from e
                if isinstance(e, ModelTimeout) or str(e).startswith("ModelTimeout"):
                    e = ModelTimeout(str(e))
                elif _service_error(e):
                    # Wrong model name, no quota left, rejected key, no connection: the same for every submission.
                    # Stop the run instead of failing all of them (and without counting it against any submission).
                    log.log("service_error", error=str(e)[:500], stops_run=True)
                    raise RuntimeError(f"The model API refused the request ({str(e)[:300]}). Fix the API settings "
                                       f"or quota, then resume run {run_dir.name}.") from e
                else:
                    log.log("grading_failed", error=f"{type(e).__name__}: {e}")  # one bad submission must not stop the run
                    progress(f"  ✗ {student:<10} {task.id:<24} FAILED: {e}")
                    continue
                # The model server stopped answering; every next call would wait just as long. Stop here:
                # results so far are saved and the run can be resumed once the server is healthy again.
                log.log("grading_failed", error=str(e), stops_run=True)
                raise RuntimeError(f"{e} Either the conversation grew too long for the model or Ollama is stuck "
                                   f"(if Ollama does not answer, quit and reopen it), then resume run {run_dir.name}.") from e
            if regrade:
                result.needs_human_review = True
                result.review_reasons.append(f"Graded again automatically ({only[pair]}); please review it again.")
            state.add(result)
            precedents.extend(precedent_lines(result))
            flag = "  needs review" if result.needs_human_review else ""
            progress(f"  {student:<10} {task.id:<24} {result.points:>5g} / {result.max_points:g}{flag}")
