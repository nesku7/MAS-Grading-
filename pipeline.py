"""The three long-running steps, shared by the CLI (main.py) and the web UI (webapp/).

Each step builds its own model client, writes its own audit trail, and reports progress
through `say` (print for the CLI, a live event for the UI).
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Callable

import rubrics as rubric_store
from audit.logger import AuditLogger
from config import Config

Say = Callable[[str], None]


async def draft_rubrics(cfg: Config, task_ids: list[str] | None = None, force: bool = False, say: Say = print) -> dict:
    from agents.rubric_designer import RubricDraftError, draft_rubric
    from llm import build_client
    from models import RubricDraft

    todo = []
    for tid in task_ids or [t.id for t in cfg.tasks]:
        path = rubric_store.rubric_path(cfg, tid)
        if path.exists() and not force:
            # Never replace a rubric silently: a draft may hold the teacher's corrections.
            state = "approved" if rubric_store.read_rubric(path).approved else "a draft"
            say(f"skip {tid}: a rubric already exists ({state}); tick 'replace existing' (--force) to redraft it")
            continue
        todo.append(cfg.task(tid))
    if not todo:
        return {"drafted": [], "failed": [], "run_dir": None}

    client = build_client(cfg, response_format=RubricDraft if cfg.llm.enforce_schema else None, agent="rubric_designer")
    audit = AuditLogger(cfg.paths.runs / f"rubrics-{datetime.now():%Y%m%d-%H%M%S}")
    model = cfg.llm.settings()["model"]
    audit.run_started(config={"backend": cfg.llm.backend, "job": "draft-rubrics", "tasks": [t.id for t in todo]}, model=model)
    drafted, failed = [], []
    try:
        for task in todo:
            say(f"drafting {task.id} ({task.points:g} pts) with {model} ...")
            try:
                rubric = await draft_rubric(cfg, task, audit.bind(task_id=task.id), client)
            except RubricDraftError as e:
                say(f"  FAILED: {e}")
                failed.append(task.id)
                continue
            path = rubric_store.save_rubric(cfg, rubric, overwrite_approved=force)
            say(f"  {len(rubric.criteria)} criteria -> rubrics/{path.name}")
            drafted.append(task.id)
    finally:
        await client.close()
    audit.log("job_finished", drafted=drafted, failed=failed)
    return {"drafted": drafted, "failed": failed, "run_dir": audit.run_dir.name}


async def grade(
    cfg: Config,
    students: list[str] | None = None,
    task_ids: list[str] | None = None,
    resume: Path | None = None,
    say: Say = print,
    only: dict[tuple[str, str], str] | None = None,
) -> dict:
    """`only`: grade exactly these (student, task) pairs, also again if graded before (automatic grading)."""
    import time

    launched_at = time.time()  # a Stop pressed from now on counts, even while the run is still starting
    from grading import TeamClients, grade_run
    from llm import build_client

    if only:
        task_ids = sorted({t for _, t in only})
    for tid in task_ids or [t.id for t in cfg.tasks]:
        rubric_store.load_rubric(cfg, tid, require_approved=True)  # raises before any model call

    run_dir = Path(resume).resolve() if resume else cfg.paths.runs / f"grade-{datetime.now():%Y%m%d-%H%M%S}"
    # One client per agent, so every model call in the audit trail names the agent that made it.
    clients = TeamClients(grader=build_client(cfg, agent="grader"), reviewer=build_client(cfg, agent="reviewer"),
                          model=cfg.llm.settings()["model"])
    say(f"Grading with {clients.model} -> {run_dir.name}")
    started = datetime.now()
    try:
        state = await grade_run(cfg, clients, run_dir, students=students, task_ids=task_ids, progress=say, only=only,
                                launched_at=launched_at)
    finally:
        await clients.grader.close()
        await clients.reviewer.close()
    AuditLogger(run_dir, run_id=run_dir.name).log("job_finished", results=len(state.results))
    latest = {(r.student, r.task_id): r for r in state.results}  # a re-grade replaces the earlier result
    out = {"run_dir": run_dir.name, "results": len(latest), "flagged": sum(r.needs_human_review for r in latest.values())}
    if only:
        mine = [latest[p] for p in only if p in latest and latest[p].graded_at >= started]  # graded in this job
        out["auto"] = {"asked": len(only), "graded": len(mine), "flagged": sum(r.needs_human_review for r in mine)}
    return out


async def report(cfg: Config, run_dir: Path, use_llm: bool = True, say: Say = print) -> dict:
    from report.build import build_outputs

    client = None
    if use_llm:
        from llm import build_client

        client = build_client(cfg, agent="feedback")
    say(f"Building outputs for {run_dir.name}{'' if client else ' (no LLM)'}")
    try:
        out = await build_outputs(cfg, run_dir, client, progress=say)
    finally:
        if client is not None:
            await client.close()
    AuditLogger(run_dir, run_id=run_dir.name).log("job_finished", job="report")
    return {"run_dir": run_dir.name, "files": {k: str(v) for k, v in out.items()}}
