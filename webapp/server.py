"""Local web UI: start jobs, watch agents and tool calls live, browse results.

The live feed is the audit trail itself: audit.logger calls our listener for every record it
writes, and we fan it out to browsers over Server-Sent Events. One job runs at a time (a local
model can only do one thing well at once). Binds to 127.0.0.1 only.
"""
from __future__ import annotations

import asyncio
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel

import pipeline
import rubrics as rubric_store
import reviews as review_store
from audit import logger as audit_logger
from audit.checks import load_events, load_results, run_checks
from config import Config
from tools import sandbox
from tools.submissions import match_submissions

STATIC = Path(__file__).resolve().parent / "static"
MAX_BUFFER = 6000


@dataclass
class Job:
    id: int
    type: str
    params: dict
    status: str = "running"  # running | done | failed | cancelled
    started: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    finished: str | None = None
    result: dict | None = None
    error: str | None = None


class ReviewRequest(BaseModel):
    student: str
    task_id: str
    decision: str  # approved | changed | reset
    points: dict[str, float] = {}
    notes: dict[str, str] = {}
    comment: str = ""


class JobRequest(BaseModel):
    type: str  # draft-rubrics | grade | report
    tasks: list[str] | None = None
    students: list[str] | None = None
    force: bool = False
    resume: str | None = None
    run: str | None = None
    use_llm: bool = True


class Hub:
    """Holds the current job, its event buffer, and the connected browsers."""

    def __init__(self) -> None:
        self.job: Job | None = None
        self.task: asyncio.Task | None = None
        self.buffer: list[dict] = []
        self.seq = 0
        self.subscribers: set[asyncio.Queue] = set()
        self.loop: asyncio.AbstractEventLoop | None = None

    def publish(self, record: dict) -> None:
        self.seq += 1
        record = {**record, "seq": self.seq}
        self.buffer.append(record)
        if len(self.buffer) > MAX_BUFFER:
            del self.buffer[: len(self.buffer) - MAX_BUFFER]
        for q in list(self.subscribers):
            q.put_nowait(record)

    def on_audit(self, record: dict) -> None:
        # Called synchronously from AuditLogger.log, on the server's event loop thread.
        if self.job and self.job.status == "running":
            self.publish(record)

    def say(self, message: str) -> None:
        self.publish({"event": "progress", "message": message, "ts": datetime.now().isoformat(timespec="milliseconds")})

    def job_event(self) -> None:
        self.publish({"event": "job", "job": asdict(self.job) if self.job else None})


def _safe_run_dir(cfg: Config, name: str) -> Path:
    p = (cfg.paths.runs / name).resolve()
    if not p.is_relative_to(cfg.paths.runs.resolve()) or not p.is_dir():
        raise HTTPException(404, f"No run {name!r}")
    return p


def create_app(cfg: Config) -> FastAPI:
    sandbox.set_roots(cfg.paths.submissions, cfg.paths.task_pdfs)
    hub = Hub()
    audit_logger.add_listener(hub.on_audit)
    app = FastAPI(title="Autograder")
    job_counter = {"n": 0}

    # ------------------------------------------------------------------ pages & state
    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (STATIC / "index.html").read_text(encoding="utf-8")

    @app.get("/api/state")
    def state() -> dict:
        names = cfg.student_names()
        report = match_submissions(cfg)
        return {
            "backend": cfg.llm.backend,
            "model": cfg.llm.settings()["model"],
            "host": cfg.llm.settings().get("host"),
            "total_points": cfg.total_points,
            "tasks": [t.model_dump(include={"id", "label", "short", "points", "module"}) for t in cfg.tasks],
            "students": [{"folder": s, "name": names.get(s, s)} for s in report.students],
            "rubrics": [{"task_id": tid, "status": st} for tid, st in rubric_store.status(cfg)],
            "job": asdict(hub.job) if hub.job else None,
            "runs": list_runs(),
        }

    @app.get("/api/health")
    async def health() -> dict:
        s = cfg.llm.settings()
        if cfg.llm.backend != "ollama-local":
            return {"ok": None, "message": f"{cfg.llm.backend}: not checked"}
        try:
            async with httpx.AsyncClient(timeout=3) as c:
                tags = (await c.get(f"{s['host']}/api/tags")).json()
                ps = (await c.get(f"{s['host']}/api/ps")).json()
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "message": f"Ollama not reachable at {s['host']}: {type(e).__name__}"}
        installed = [m["name"] for m in tags.get("models", [])]
        if s["model"] not in installed:
            return {"ok": False, "message": f"Model {s['model']} is not installed (ollama pull {s['model']})"}
        loaded = {m["name"]: m for m in ps.get("models", [])}
        m = loaded.get(s["model"])
        if m and m.get("expires_at"):
            # A model still listed well past its unload time means the runner is stuck ("Stopping..." forever).
            try:
                expired = (datetime.now().astimezone() - datetime.fromisoformat(m["expires_at"])).total_seconds()
            except ValueError:
                expired = 0
            if expired > 120 and not (hub.task and not hub.task.done()):
                return {"ok": False, "message": f"Ollama looks stuck: {s['model']} should have unloaded "
                                                f"{int(expired // 60)} min ago. Quit and reopen Ollama."}
        return {"ok": True, "message": f"{s['model']} installed" + (" and loaded" if m else "")}

    @app.get("/api/submissions")
    def submissions() -> dict:
        report = match_submissions(cfg)
        names = cfg.student_names()
        return {
            "submissions": [s.model_dump(mode="json") | {"name": names.get(s.student, s.student)} for s in report.submissions],
            "unmatched": report.unmatched,
        }

    # ------------------------------------------------------------------ rubrics
    @app.get("/api/rubrics/{task_id}")
    def get_rubric(task_id: str) -> dict:
        try:
            r = rubric_store.load_rubric(cfg, task_id, require_approved=False)
        except FileNotFoundError:
            raise HTTPException(404, f"No rubric for {task_id} yet: start a 'Draft rubrics' job")
        except ValueError as e:
            raise HTTPException(422, f"Rubric file is invalid: {e}")
        status = dict(rubric_store.status(cfg)).get(task_id)
        return {"rubric": r.model_dump(mode="json"), "status": status, "path": str(rubric_store.rubric_path(cfg, task_id))}

    @app.post("/api/rubrics/{task_id}/approve")
    def approve_rubric(task_id: str) -> dict:
        try:
            r = rubric_store.approve(cfg, task_id)
        except (FileNotFoundError, ValueError) as e:
            raise HTTPException(422, str(e))
        audit_logger.AuditLogger(cfg.paths.rubrics).log(
            "rubric_approved", task_id=r.task_id, hash=r.approved_hash, criteria=len(r.criteria),
            total=r.total_points, via="web UI",
        )
        return {"ok": True, "hash": r.approved_hash}

    # ------------------------------------------------------------------ jobs
    @app.post("/api/jobs")
    async def start_job(req: JobRequest) -> dict:
        if hub.task and not hub.task.done():
            raise HTTPException(409, "A job is already running")
        if req.type == "grade":
            for tid in req.tasks or [t.id for t in cfg.tasks]:
                try:
                    rubric_store.load_rubric(cfg, tid, require_approved=True)
                except (FileNotFoundError, rubric_store.RubricNotApproved) as e:
                    raise HTTPException(422, str(e))
            coro = pipeline.grade(cfg, req.students or None, req.tasks or None,
                                  _safe_run_dir(cfg, req.resume) if req.resume else None, say=hub.say)
        elif req.type == "draft-rubrics":
            coro = pipeline.draft_rubrics(cfg, req.tasks or None, req.force, say=hub.say)
        elif req.type == "report":
            if not req.run:
                raise HTTPException(422, "Choose a grading run")
            coro = pipeline.report(cfg, _safe_run_dir(cfg, req.run), req.use_llm, say=hub.say)
        else:
            raise HTTPException(422, f"Unknown job type {req.type!r}")

        job_counter["n"] += 1
        hub.buffer.clear()
        hub.job = Job(id=job_counter["n"], type=req.type, params=req.model_dump(exclude_none=True))
        hub.job_event()

        async def runner() -> None:
            try:
                hub.job.result = await coro
                hub.job.status = "done"
            except asyncio.CancelledError:
                hub.job.status = "cancelled"
            except Exception as e:  # noqa: BLE001 - shown in the UI
                hub.job.status, hub.job.error = "failed", f"{type(e).__name__}: {e}"
            hub.job.finished = datetime.now().isoformat(timespec="seconds")
            hub.job_event()

        hub.task = asyncio.create_task(runner())
        return asdict(hub.job)

    @app.post("/api/jobs/cancel")
    async def cancel_job() -> dict:
        if not hub.task or hub.task.done():
            raise HTTPException(409, "No job is running")
        hub.say("Cancelling… finished results are kept; a grading run can be resumed.")
        hub.task.cancel()
        return {"ok": True}

    @app.get("/api/events")
    async def events() -> StreamingResponse:
        q: asyncio.Queue = asyncio.Queue()
        backlog = list(hub.buffer)
        hub.subscribers.add(q)

        async def stream():
            try:
                yield "retry: 2000\n\n"
                yield f"data: {json.dumps({'event': 'job', 'job': asdict(hub.job) if hub.job else None, 'seq': 0})}\n\n"
                for rec in backlog:
                    yield f"data: {json.dumps(rec, ensure_ascii=False, default=str)}\n\n"
                while True:
                    try:
                        rec = await asyncio.wait_for(q.get(), timeout=15)
                        yield f"data: {json.dumps(rec, ensure_ascii=False, default=str)}\n\n"
                    except asyncio.TimeoutError:
                        yield ": keep-alive\n\n"
            finally:
                hub.subscribers.discard(q)

        return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    # ------------------------------------------------------------------ runs & results
    def list_runs() -> list[dict]:
        out = []
        if not cfg.paths.runs.exists():
            return out
        for d in sorted(cfg.paths.runs.iterdir(), reverse=True):
            if not d.is_dir() or not (d / "audit.jsonl").exists():
                continue
            kind = d.name.split("-", 1)[0]
            results = d / "results.jsonl"
            out.append({
                "name": d.name, "kind": kind,
                "results": sum(1 for _ in results.open(encoding="utf-8")) if results.exists() else 0,
                "has_report": (d / "report.xlsx").exists(),
            })
        return out

    @app.get("/api/runs")
    def runs() -> list[dict]:
        return list_runs()

    @app.get("/api/runs/{run}/results")
    def run_results(run: str) -> dict:
        d = _safe_run_dir(cfg, run)
        results = load_results(d)
        findings = run_checks(cfg, d) if results else None
        files = [str(p.relative_to(d)) for p in sorted(d.rglob("*")) if p.is_file() and p.suffix in (".xlsx", ".md", ".json")]
        model = next((e.get("model") for e in load_events(d) if e["event"] == "run_started"), None)
        rubric_desc = {}
        for t in cfg.tasks:
            try:
                rb = rubric_store.load_rubric(cfg, t.id, require_approved=False)
                rubric_desc[t.id] = {c.id: c.description for c in rb.criteria}
            except Exception:  # noqa: BLE001
                pass
        return {
            "run": run, "model": model,
            "results": [r.model_dump(mode="json") | {"points": r.points, "max_points": r.max_points} for r in results],
            "findings": json.loads(findings.to_json()) if findings else None,
            "criteria": rubric_desc,
            "files": files,
        }

    @app.post("/api/runs/{run}/reviews")
    def review(run: str, req: ReviewRequest) -> dict:
        """The teacher approves the AI grade for one submission, changes points, or undoes a decision."""
        d = _safe_run_dir(cfg, run)
        original = {(r.student, r.task_id): r for r in load_results(d, with_reviews=False)}
        result = original.get((req.student, req.task_id))
        if result is None:
            raise HTTPException(404, f"No result for {req.student} / {req.task_id} in {run}")
        try:
            rev = review_store.record_review(d, result, req.decision, req.points, req.notes, req.comment)
        except review_store.ReviewError as e:
            raise HTTPException(422, str(e)) from e
        return {"ok": True, "review": rev.model_dump(mode="json") if rev else None}

    @app.get("/api/runs/{run}/trace")
    def run_trace(run: str, student: str | None = None, task: str | None = None) -> list[dict]:
        d = _safe_run_dir(cfg, run)
        return [e for e in load_events(d)
                if (student is None or e.get("student") == student) and (task is None or e.get("task_id") == task)]

    @app.get("/api/runs/{run}/file/{path:path}")
    def run_file(run: str, path: str) -> Any:
        d = _safe_run_dir(cfg, run)
        p = (d / path).resolve()
        if not p.is_relative_to(d) or not p.is_file():
            raise HTTPException(404, "No such file")
        if p.suffix == ".xlsx":
            return FileResponse(p, filename=p.name)
        return FileResponse(p, media_type="text/plain; charset=utf-8")

    return app
