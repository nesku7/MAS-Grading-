"""Automatic grading: what counts as new work, grading only those pairs, and when the server starts a run."""
import asyncio
import os

import pytest

import autorun
import grading
import rubrics
from models import CriterionScore, Rubric, TaskResult
from reviews import latest_reviews, record_review

TASK = "M2_Beehive"


@pytest.fixture
def auto_cfg(tmp_cfg, tmp_path):
    """A tiny submissions folder (one student, one Beehive workbook) and an approved Beehive rubric."""
    import openpyxl

    from tools import sandbox

    subs = tmp_path / "subs" / "S1"
    subs.mkdir(parents=True)
    wb = openpyxl.Workbook()
    wb.active["A1"] = "Hive"
    wb.save(subs / "Cornerstone_beehive_S1.xlsx")
    (subs / "Colonies_S1.csv").write_text("a,b\n1,2\n", encoding="utf-8")  # rubric not approved -> waits
    c = tmp_cfg.model_copy(deep=True)
    c.paths.submissions = tmp_path / "subs"
    c.paths.overrides = tmp_path / "none.yaml"
    c.autorun.settle_minutes = 5
    rubrics.save_rubric(c, Rubric(task_id=TASK, label="B", total_points=8,
                                  criteria=[{"id": "c1", "description": "d", "points": 8, "check_method": "m"}]))
    rubrics.approve(c, TASK)
    old = sandbox._roots[:]
    sandbox.set_roots(c.paths.submissions, c.paths.task_pdfs)
    yield c
    sandbox._roots[:] = old


def _mtime(cfg):
    return os.path.getmtime(cfg.paths.submissions / "S1" / "Cornerstone_beehive_S1.xlsx")


def _result(cfg, student="S1", files=None, points=6):
    sub = autorun.match_submissions(cfg).get(student, TASK)
    files = files or {f: autorun._hash(cfg.paths.submissions / f) for f in [sub.file, *sub.alternates]}
    return TaskResult(student=student, task_id=TASK, file=sub.file, files_sha256=files,
                      rubric_hash=rubrics.load_rubric(cfg, TASK).approved_hash, model="m", reviewer_approved=True,
                      scores=[CriterionScore(criterion_id="c1", points=points, max_points=8, evidence=["e"],
                                             reasoning="r", confidence="high")])


def _save(cfg, *results):
    run = autorun.auto_run_dir(cfg)
    run.mkdir(parents=True, exist_ok=True)
    with (run / "results.jsonl").open("a", encoding="utf-8") as fh:
        fh.writelines(r.model_dump_json() + "\n" for r in results)


def test_new_file_waits_until_it_stops_changing(auto_cfg):
    t = _mtime(auto_cfg)
    s = autorun.scan(auto_cfg, now=t + 10)
    assert [p.student for p in s.settling] == ["S1"] and not s.ready
    s = autorun.scan(auto_cfg, now=t + 301)
    assert [(p.student, p.task_id, p.reason) for p in s.ready] == [("S1", TASK, "new")]
    assert s.waiting_for_rubric == {"M2_Colonies": 1}  # never graded without the teacher's approval
    assert "waiting for your rubric approval" in s.summary()


def test_graded_file_is_not_pending_until_it_changes(auto_cfg):
    _save(auto_cfg, _result(auto_cfg))
    t = _mtime(auto_cfg)
    assert not autorun.scan(auto_cfg, now=t + 301).ready
    f = auto_cfg.paths.submissions / "S1" / "Cornerstone_beehive_S1.xlsx"
    f.write_bytes(f.read_bytes() + b"\0")  # re-submitted
    s = autorun.scan(auto_cfg, now=_mtime(auto_cfg) + 301)
    assert [p.reason for p in s.ready] == ["re-submitted"]


def test_rubric_change_regrades_without_settle_time(auto_cfg):
    r = _result(auto_cfg)
    r.rubric_hash = "old"
    _save(auto_cfg, r)
    assert [p.reason for p in autorun.scan(auto_cfg, now=_mtime(auto_cfg) + 1).ready] == ["rubric changed"]


def test_only_grades_the_given_pairs_and_resets_old_reviews(auto_cfg, monkeypatch):
    old = _result(auto_cfg, points=6)
    _save(auto_cfg, old)
    run = autorun.auto_run_dir(auto_cfg)
    record_review(run, old, "approved")
    assert ("S1", TASK) in latest_reviews(run)
    graded = []

    async def fake_grade_one(cfg, task, rubric, sub, log, clients, precedents, **kw):
        graded.append((sub.student, task.id, list(precedents)))
        return _result(cfg, points=8)

    monkeypatch.setattr(grading, "grade_one", fake_grade_one)
    state = asyncio.run(grading.grade_run(auto_cfg, grading.TeamClients(grader=None, model="m"), run,
                                          progress=lambda m: None, only={("S1", TASK): "re-submitted"}))
    assert [(s, t) for s, t, _ in graded] == [("S1", TASK)] and graded[0][2] == []  # own old result is no precedent
    assert ("S1", TASK) not in latest_reviews(run)  # the old approval was about the old file
    from audit.checks import load_results

    (new,) = load_results(run)  # the re-grade replaces the old result
    assert new.points == 8 and new.needs_human_review and "Graded again automatically" in new.review_reasons[-1]
    assert len(state.results) == 2  # both lines stay in results.jsonl (audit trail)


class _Hub:
    def __init__(self):
        self.task, self.job, self.published = None, None, []

    def publish(self, rec):
        self.published.append(rec)


def _grader(cfg, health_ok=True):
    from webapp.server import AutoGrader

    launched = []

    async def health():
        return {"ok": health_ok, "message": "Ollama not reachable" if not health_ok else "ok"}

    cfg.autorun.enabled = True
    return AutoGrader(cfg, _Hub(), launched.append, health), launched


def test_tick_starts_a_run_only_when_idle_and_not_paused(auto_cfg):
    g, launched = _grader(auto_cfg)
    later = _mtime(auto_cfg) + 301

    g.paused = True
    asyncio.run(g.tick(now=later))
    assert launched == [] and g.status == "paused"

    g.paused = False
    g.hub.task = asyncio.Future(loop=asyncio.new_event_loop())  # a job is running
    asyncio.run(g.tick(now=later))
    assert launched == [] and "another job" in g.status

    g.hub.task = None
    asyncio.run(g.tick(now=later))
    assert launched == [{("S1", TASK): "new"}] and g.status.startswith("grading")
    events = (autorun.auto_run_dir(auto_cfg) / "audit.jsonl").read_text(encoding="utf-8")
    assert '"autorun_check"' in events and '"autorun_started"' in events

    launched.clear()
    asyncio.run(g.tick(now=later + 1))  # within poll_seconds: no second check
    assert launched == []


def test_tick_waits_for_the_model_and_for_settling(auto_cfg):
    g, launched = _grader(auto_cfg, health_ok=False)
    asyncio.run(g.tick(now=_mtime(auto_cfg) + 10))
    assert launched == [] and "waiting until the file stops changing" in g.status
    g.last_check = 0
    asyncio.run(g.tick(now=_mtime(auto_cfg) + 301))
    assert launched == [] and "model is not available" in g.status


def test_finished_job_notifies_and_shows_a_banner(auto_cfg, monkeypatch):
    import webapp.server as server

    sent = []
    monkeypatch.setattr(server, "notify", lambda title, msg: sent.append(msg))
    g, _ = _grader(auto_cfg)
    job = server.Job(id=1, type="grade", params={}, status="done", auto=True,
                     result={"auto": {"asked": 2, "graded": 2, "flagged": 1}})
    g.finished(job)
    assert sent == ["2 graded, 1 need your review."]
    assert g.hub.published[-1]["event"] == "autorun_finished" and g.hub.published[-1]["flagged"] == 1


def test_launch_agent_runs_the_ui_at_login():
    import plistlib

    from main import LAUNCH_LABEL, launch_agent_plist

    p = plistlib.loads(launch_agent_plist(8765))
    assert p["Label"] == LAUNCH_LABEL and p["RunAtLoad"] and p["KeepAlive"]
    assert p["ProgramArguments"][-3:] == ["serve", "--port", "8765"]


def test_stop_from_inside_autogen_ends_the_run_not_just_the_submission(auto_cfg, monkeypatch):
    """AutoGen re-raises an agent's error as RuntimeError("RunStopped: ..."); it must still stop the whole run."""
    from llm import RunStopped

    async def stopped(*a, **k):
        raise RuntimeError("RunStopped: Stopped by the teacher.\nTraceback: ...")

    monkeypatch.setattr(grading, "grade_one", stopped)
    run = autorun.auto_run_dir(auto_cfg)
    with pytest.raises(RunStopped):
        asyncio.run(grading.grade_run(auto_cfg, grading.TeamClients(grader=None, model="m"), run,
                                      progress=lambda m: None, only={("S1", TASK): "new"}))
    events = (run / "audit.jsonl").read_text(encoding="utf-8")
    assert '"run_stopped"' in events and '"grading_failed"' not in events


def test_stop_pressed_while_the_run_starts_is_kept(auto_cfg, monkeypatch):
    import time

    from llm import RunStopped

    run = autorun.auto_run_dir(auto_cfg)
    run.mkdir(parents=True, exist_ok=True)
    launched = time.time() - 5
    (run / "STOP").write_text("pressed after launch")  # newer than the launch -> a real Stop

    async def never(*a, **k):
        raise AssertionError("must stop before grading")

    monkeypatch.setattr(grading, "grade_one", never)
    with pytest.raises(RunStopped):
        asyncio.run(grading.grade_run(auto_cfg, grading.TeamClients(grader=None, model="m"), run,
                                      progress=lambda m: None, only={("S1", TASK): "new"}, launched_at=launched))


def test_stop_pauses_automatic_grading(auto_cfg, monkeypatch):
    import webapp.server as server

    monkeypatch.setattr(server, "notify", lambda *a: None)
    g, launched = _grader(auto_cfg)
    g.finished(server.Job(id=1, type="grade", params={}, status="cancelled", auto=True))
    assert g.paused
    asyncio.run(g.tick(now=_mtime(auto_cfg) + 301))
    assert launched == []  # the stopped work is not restarted until the teacher resumes


def test_pair_that_failed_twice_is_skipped_until_its_file_changes(auto_cfg):
    import json
    from datetime import datetime

    t = _mtime(auto_cfg)
    run = autorun.auto_run_dir(auto_cfg)
    run.mkdir(parents=True, exist_ok=True)
    fail = {"event": "grading_failed", "student": "S1", "task_id": TASK, "error": "ModelTimeout"}
    with (run / "audit.jsonl").open("a", encoding="utf-8") as fh:
        for _ in range(autorun.MAX_FAILURES):
            fh.write(json.dumps({**fail, "ts": datetime.fromtimestamp(t + 60).isoformat()}) + "\n")
    s = autorun.scan(auto_cfg, now=t + 301)
    assert not s.ready and [p.student for p in s.failed] == ["S1"] and "failed attempts" in s.summary()
    os.utime(auto_cfg.paths.submissions / "S1" / "Cornerstone_beehive_S1.xlsx", (t + 120, t + 120))  # re-submitted
    s = autorun.scan(auto_cfg, now=t + 1000)
    assert [p.student for p in s.ready] == ["S1"] and not s.failed


def test_api_errors_stop_the_run_without_failing_submissions():
    assert grading._service_error(RuntimeError("RateLimitError: Error code: 429 quota"))
    assert grading._service_error(RuntimeError("NotFoundError: Error code: 404"))
    assert not grading._service_error(RuntimeError("ValueError: bad JSON"))


def test_budget_exceeded_is_an_api_error_not_a_bad_submission():
    assert grading._service_error(RuntimeError("APIStatusError: Error code: 402 - {'detail': 'Key spend budget exceeded.'}"))
    assert grading._service_error("RuntimeError: APIStatusError: Error code: 402\nTraceback: ...")
    assert not grading._service_error("RuntimeError: APIStatusError: Error code: 400 - bad request")
