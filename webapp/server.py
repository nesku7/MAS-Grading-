"""Local web UI: start jobs, watch agents and tool calls live, browse results.

The live feed is the audit trail itself: audit.logger calls our listener for every record it
writes, and we fan it out to browsers over Server-Sent Events. One job runs at a time (a local
model can only do one thing well at once). Binds to 127.0.0.1 only.
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel

import autorun
import pipeline
import rubrics as rubric_store
import reviews as review_store
from audit import logger as audit_logger
from audit.logger import AuditLogger
from audit.checks import load_events, load_results, run_checks
from config import ROOT, Config
from llm import STOP_FILE, RunStopped
from tools import sandbox
from tools.submissions import match_submissions

STATIC = Path(__file__).resolve().parent / "static"
MAX_BUFFER = 6000
WATCH_ACTIVE_S = 120   # an audit file written to within this many seconds counts as a run in progress
WATCH_IDLE_S = 900     # a followed run with no new line for this long is shown as stopped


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
    external: bool = False  # a run started outside the UI (e.g. from the command line), followed via its audit file
    run: str | None = None
    auto: bool = False  # started by the AutoGrader (new or re-submitted files), not by a click


class ReviewRequest(BaseModel):
    student: str
    task_id: str
    decision: str  # approved | changed | reset
    points: dict[str, float] = {}
    notes: dict[str, str] = {}
    comment: str = ""


class RubricEdit(BaseModel):
    criteria: list[dict]
    notes: list[str] = []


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
        self.own_runs: set[str] = set()  # runs this process writes; the outside-run watcher must not follow them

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
        if record.get("run_dir"):
            self.own_runs.add(record["run_dir"])
            if self.job and self.job.status == "running" and not self.job.external:
                self.job.run = record["run_dir"]  # the run folder this job writes (Stop puts its STOP file there)
        if self.job and self.job.status == "running":
            self.publish(record)

    def say(self, message: str) -> None:
        self.publish({"event": "progress", "message": message, "ts": datetime.now().isoformat(timespec="milliseconds")})

    def job_event(self) -> None:
        self.publish({"event": "job", "job": asdict(self.job) if self.job else None})


class ExternalRunWatcher:
    """Follows a run that another process is writing (e.g. `main.py grade` in a terminal).

    The UI's live view normally gets events from the AuditLogger in this process. A run started elsewhere
    only exists as its audit.jsonl, so we tail that file and publish its lines the same way: the agent flow,
    step log and Now panel then work for it too.
    """

    def __init__(self, cfg: Config, hub: "Hub") -> None:
        self.cfg, self.hub = cfg, hub
        self.path: Path | None = None
        self.offset = 0
        self.last_growth = 0.0
        self.job_ids = 0

    def _candidate(self) -> Path | None:
        now = datetime.now().timestamp()
        best = None
        for f in self.cfg.paths.runs.glob("*/audit.jsonl"):
            try:
                m = f.stat().st_mtime
            except OSError:
                continue
            if f.parent.name in self.hub.own_runs:
                continue  # written by this server (a UI or automatic job), not by another process
            if now - m < WATCH_ACTIVE_S and (best is None or m > best[0]):
                best = (m, f)
        return best[1] if best else None

    def _read_new(self) -> list[dict]:
        with self.path.open("rb") as fh:
            fh.seek(self.offset)
            chunk = fh.read()
        end = chunk.rfind(b"\n")
        if end < 0:
            return []
        self.offset += end + 1
        out = []
        for line in chunk[: end + 1].decode("utf-8", errors="replace").splitlines():
            if line.strip():
                try:
                    out.append(json.loads(line) | {"run_dir": self.path.parent.name})
                except json.JSONDecodeError:
                    pass
        return out

    def tick(self) -> None:
        hub = self.hub
        if hub.task and not hub.task.done():
            return  # a job started in the UI is running; its events arrive directly
        following = hub.job is not None and hub.job.external and hub.job.status == "running"
        if not following:
            cand = self._candidate()
            if cand is None or (self.path == cand and hub.job and hub.job.external):
                return  # nothing new, or the run we already showed as finished
            first = cand.open(encoding="utf-8").readline()
            try:
                started = json.loads(first)
            except json.JSONDecodeError:
                return
            if started.get("event") != "run_started":
                return
            kind = (started.get("config") or {}).get("job") or cand.parent.name.split("-", 1)[0]
            self.path, self.offset, self.last_growth = cand, 0, datetime.now().timestamp()
            self.job_ids += 1
            hub.buffer.clear()
            hub.job = Job(id=-self.job_ids, type=kind, params={"run": cand.parent.name}, external=True, run=cand.parent.name,
                          started=started.get("ts", "")[:19])
            hub.job_event()
            hub.say(f"Following {cand.parent.name}, started outside the UI (read from its audit trail).")
        new = self._read_new()
        if new:
            self.last_growth = datetime.now().timestamp()
        for rec in new:
            hub.publish(rec)
            ev = rec.get("event")
            if ev in ("job_finished", "run_stopped") or (ev == "grading_failed" and rec.get("stops_run")):
                hub.job.status = {"job_finished": "done", "run_stopped": "cancelled"}.get(ev, "failed")
                hub.job.error = rec.get("error") if hub.job.status == "failed" else None
                hub.job.finished = rec.get("ts", "")[:19]
                hub.job_event()
                return
        if datetime.now().timestamp() - self.last_growth > WATCH_IDLE_S:
            hub.job.status, hub.job.error = "failed", f"No new step for {WATCH_IDLE_S // 60} min: the process may have stopped."
            hub.job.finished = datetime.now().isoformat(timespec="seconds")
            hub.job_event()


def notify(title: str, message: str) -> None:
    """macOS notification (Notification Center). Silently skipped where osascript is not available."""
    import subprocess

    def q(s: str) -> str:
        return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'

    try:
        subprocess.run(["osascript", "-e", f"display notification {q(message)} with title {q(title)}"],
                       timeout=5, check=False, capture_output=True)
    except (OSError, subprocess.SubprocessError):
        pass


class AutoGrader:
    """Starts a grading job by itself when new or re-submitted files appear (see autorun.py).

    It only grades: with approved rubrics, into one rolling run, and then waits for the teacher (results are
    flagged as usual; the report and feedback are built by the teacher). It never starts while another job or an
    outside run is active, never starts Ollama, and every decision is written to the auto run's audit trail.
    """

    def __init__(self, cfg: Config, hub: "Hub", launch, health) -> None:
        self.cfg, self.hub, self.launch, self.health = cfg, hub, launch, health
        self.enabled = cfg.autorun.enabled
        self.paused = False
        self.last_check: float = 0.0
        self.status = "starting" if self.enabled else "off (autorun.enabled in config.yaml)"
        self.scan: autorun.Scan | None = None
        self._last_logged: str | None = None

    def busy(self) -> bool:
        return bool((self.hub.task and not self.hub.task.done())
                    or (self.hub.job and self.hub.job.external and self.hub.job.status == "running"))

    def state(self) -> dict:
        s = self.scan
        return {"enabled": self.enabled, "paused": self.paused, "status": self.status,
                "last_check": datetime.fromtimestamp(self.last_check).isoformat(timespec="seconds") if self.last_check else None,
                "poll_seconds": self.cfg.autorun.poll_seconds, "settle_minutes": self.cfg.autorun.settle_minutes,
                "run": self.cfg.autorun.run_name,
                "ready": [asdict(p) for p in s.ready] if s else [], "settling": [asdict(p) for p in s.settling] if s else [],
                "waiting_for_rubric": s.waiting_for_rubric if s else {},
                "failed": [asdict(p) for p in s.failed] if s else []}

    def _log(self, event: str, **data) -> None:
        AuditLogger(autorun.auto_run_dir(self.cfg), run_id=self.cfg.autorun.run_name).log(event, **data)

    async def tick(self, now: float | None = None) -> None:
        now = time.time() if now is None else now
        if not self.enabled or self.paused:
            self.status = "paused" if self.paused else self.status
            return
        if self.busy():
            if not (self.hub.job and self.hub.job.auto):
                self.status = "waiting: another job is running"
            return
        if now - self.last_check < self.cfg.autorun.poll_seconds:
            return
        self.last_check = now
        scan = await asyncio.to_thread(autorun.scan, self.cfg, now)
        self.scan = scan
        summary = scan.summary()
        if summary != self._last_logged:  # log changes only, not every minute
            self._log("autorun_check", summary=summary, ready=len(scan.ready), settling=len(scan.settling),
                      waiting_for_rubric=scan.waiting_for_rubric)
            self._last_logged = summary
        if not scan.ready:
            self.status = f"watching · {summary}"
            return
        h = await self.health()
        if h.get("ok") is False:
            self.status = f"{len(scan.ready)} ready, but the model is not available: {h.get('message')} – waiting"
            return
        self._log("autorun_started", pairs=[{"student": p.student, "task_id": p.task_id, "reason": p.reason}
                                            for p in scan.ready])
        self.status = f"grading {len(scan.ready)} submission(s)"
        self.launch(scan.pairs)

    def finished(self, job: "Job") -> None:
        """Called when an automatic job ends: notify the teacher and show a banner in the UI."""
        info = (job.result or {}).get("auto") or {}
        if job.status == "done":
            msg = f"{info.get('graded', 0)} graded, {info.get('flagged', 0)} need your review."
        elif job.status == "cancelled":
            # Otherwise the next check would start the same work again at once. The teacher resumes it.
            self.paused = True
            msg = "Stopped. Finished results are kept; automatic grading is paused until you press Resume."
        else:
            msg = f"Failed: {job.error}"
        self.status = "paused" if self.paused else f"watching · last automatic run: {msg}"
        self.hub.publish({"event": "autorun_finished", "status": job.status, "message": msg, "run_dir": self.cfg.autorun.run_name,
                          "ts": datetime.now().isoformat(timespec="milliseconds"), **info})
        if self.cfg.autorun.notify:
            notify("Autograder", msg)


def _count_results(path: Path) -> int:
    """Graded (student, task) pairs; a re-grade replaces an earlier line, so it is not counted twice."""
    if not path.exists():
        return 0
    pairs = set()
    for line in path.open(encoding="utf-8"):
        if line.strip():
            try:
                r = json.loads(line)
                pairs.add((r.get("student"), r.get("task_id")))
            except json.JSONDecodeError:
                pass
    return len(pairs)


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
    watcher = ExternalRunWatcher(cfg, hub)
    app.state.watcher = watcher

    def launch_auto(pairs: dict) -> None:
        run_dir = autorun.auto_run_dir(cfg)
        run_dir.mkdir(parents=True, exist_ok=True)
        hub.own_runs.add(run_dir.name)
        _launch("grade", pipeline.grade(cfg, resume=run_dir, say=hub.say, only=pairs),
                {"type": "grade", "auto": True, "submissions": len(pairs)}, auto=True)

    autograder = AutoGrader(cfg, hub, launch_auto, lambda: health())
    app.state.autograder = autograder

    @app.on_event("startup")
    async def _watch_external_runs() -> None:
        async def loop() -> None:
            while True:
                try:
                    watcher.tick()
                except Exception as e:  # noqa: BLE001 - never let the watcher kill the server
                    hub.say(f"Run watcher error: {type(e).__name__}: {e}")
                try:
                    await autograder.tick()
                except Exception as e:  # noqa: BLE001
                    autograder.status = f"error: {type(e).__name__}: {e}"
                await asyncio.sleep(1)

        app.state.watch_task = asyncio.create_task(loop())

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

    async def _api_health(s: dict, key_env: str, base_url: str, name: str) -> dict:
        import os

        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
        key = os.getenv(key_env)
        if not key:
            return {"ok": False, "message": f"{key_env} is not set in autograder/.env"}
        try:
            async with httpx.AsyncClient(timeout=5) as c:
                r = await c.get(f"{base_url.rstrip('/')}/models", headers={"Authorization": f"Bearer {key}"})
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "message": f"{name} API not reachable: {type(e).__name__}"}
        if r.status_code in (401, 403):
            return {"ok": False, "message": f"{name} rejected the API key (check {key_env} in autograder/.env)"}
        if r.status_code != 200:
            return {"ok": False, "message": f"{name} API answered HTTP {r.status_code}"}
        ids = {m.get("id", "").removeprefix("models/") for m in r.json().get("data", [])}
        if s["model"] not in ids:
            return {"ok": False, "message": f"Model {s['model']} is not available for this key"}
        return {"ok": True, "message": f"{name} {s['model']} ready"}

    @app.get("/api/health")
    async def health() -> dict:
        s = cfg.llm.settings()
        if cfg.llm.backend == "gemini":
            return await _api_health(s, "GEMINI_API_KEY", s["base_url"], "Gemini")
        if cfg.llm.backend in ("openai", "aihub"):
            return await _api_health(s, s.get("key_env", "OPENAI_API_KEY"), s.get("base_url") or "https://api.openai.com/v1",
                                     "AI Hub" if cfg.llm.backend == "aihub" else "OpenAI")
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

    @app.put("/api/rubrics/{task_id}")
    def edit_rubric(task_id: str, req: RubricEdit) -> dict:
        try:
            cfg.task(task_id)
            r, changes = rubric_store.edit_rubric(cfg, task_id, req.criteria, req.notes)
        except KeyError:
            raise HTTPException(404, f"Unknown task {task_id}")
        except FileNotFoundError as e:
            raise HTTPException(404, str(e))
        except ValueError as e:
            raise HTTPException(422, str(e))
        audit_logger.AuditLogger(cfg.paths.rubrics).log(
            "rubric_edited", task_id=task_id, changes=changes, criteria=len(r.criteria), total=r.total_points,
            via="web UI", rubric=r.model_dump(mode="json"))
        return {"ok": True, "changes": changes, "status": dict(rubric_store.status(cfg)).get(task_id)}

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
        if hub.job and hub.job.external and hub.job.status == "running":
            raise HTTPException(409, f"{hub.job.run} (started outside the UI) is still running; wait until it finishes")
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

        return asdict(_launch(req.type, coro, req.model_dump(exclude_none=True)))

    def _launch(job_type: str, coro, params: dict, auto: bool = False) -> Job:
        job_counter["n"] += 1
        hub.buffer.clear()
        job = hub.job = Job(id=job_counter["n"], type=job_type, params=params, auto=auto,
                            run=cfg.autorun.run_name if auto else None)
        hub.job_event()

        async def runner() -> None:
            try:
                job.result = await coro
                job.status = "done"
            except (asyncio.CancelledError, RunStopped):
                job.status = "cancelled"
            except Exception as e:  # noqa: BLE001 - shown in the UI
                job.status, job.error = "failed", f"{type(e).__name__}: {e}"
            job.finished = datetime.now().isoformat(timespec="seconds")
            hub.job_event()
            if auto:
                autograder.finished(job)

        hub.task = asyncio.create_task(runner())
        return job

    @app.get("/api/autorun")
    def autorun_state() -> dict:
        return autograder.state()

    @app.post("/api/autorun/{action}")
    def autorun_toggle(action: str) -> dict:
        if action not in ("pause", "resume"):
            raise HTTPException(404, "Use pause or resume")
        if not autograder.enabled:
            raise HTTPException(409, "Automatic grading is off: set autorun.enabled: true in config.yaml and restart")
        autograder.paused = action == "pause"
        autograder.status = "paused" if autograder.paused else "watching"
        autograder.last_check = 0.0  # resume -> check right away
        return autograder.state()

    @app.post("/api/jobs/cancel")
    async def cancel_job() -> dict:
        if hub.job and hub.job.external and hub.job.status == "running":
            # Another process runs it: ask it to stop through a STOP file in the run folder. It checks the file
            # before each submission and every second during a model call.
            (_safe_run_dir(cfg, hub.job.run) / STOP_FILE).write_text(datetime.now().isoformat(timespec="seconds"))
            hub.say(f"Stop requested for {hub.job.run}; it stops within a few seconds. Finished results are kept.")
            return {"ok": True, "external": True}
        if not hub.task or hub.task.done():
            raise HTTPException(409, "No job is running")
        if hub.job and hub.job.type == "grade" and hub.job.run:
            # Cancelling our task does not reach the model call: AutoGen runs the agents in its own task. The STOP
            # file is checked inside every model call (each second), so the run ends within about a second.
            (cfg.paths.runs / hub.job.run / STOP_FILE).write_text(datetime.now().isoformat(timespec="seconds"))
            hub.say("Stopping… finished results are kept; the run can be continued later.")
            return {"ok": True}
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
        running = hub.job.run if hub.job and hub.job.status == "running" else None
        for d in cfg.paths.runs.iterdir():
            if not d.is_dir() or not (d / "audit.jsonl").exists():
                continue
            kind = d.name.split("-", 1)[0]
            results = d / "results.jsonl"
            updated = max(f.stat().st_mtime for f in (d / "audit.jsonl", results) if f.exists())
            out.append({
                "name": d.name, "kind": kind,
                "results": _count_results(results),
                "has_report": (d / "report.xlsx").exists(),
                "updated": datetime.fromtimestamp(updated).isoformat(timespec="seconds"),
                "running": d.name == running,
            })
        # Newest activity first (not by name: "grade-calibration-…" would sort above "grade-auto").
        out.sort(key=lambda r: r["updated"], reverse=True)
        out.sort(key=lambda r: not r["running"])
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
