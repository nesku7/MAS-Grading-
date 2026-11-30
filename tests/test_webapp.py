"""Web UI server: state, job guards, approval, run browsing and path safety (no model needed)."""
from fastapi.testclient import TestClient

import rubrics
from models import Criterion, Rubric
from webapp.server import create_app


def _client(tmp_cfg):
    return TestClient(create_app(tmp_cfg))


def test_state_and_index(tmp_cfg, fx):
    c = _client(tmp_cfg)
    assert "Autograder" in c.get("/").text
    s = c.get("/api/state").json()
    assert s["total_points"] == 106 and len(s["tasks"]) == 5
    assert {"folder": fx.student("a"), "name": fx.name("a")} in s["students"]
    assert all(r["status"] == "missing" for r in s["rubrics"])


def test_grade_job_refused_without_approved_rubric(tmp_cfg, fx):
    r = _client(tmp_cfg).post("/api/jobs", json={"type": "grade", "tasks": ["M2_Beehive"], "students": [fx.student("a")]})
    assert r.status_code == 422 and "No rubric for M2_Beehive" in r.json()["detail"]


def test_approve_via_ui_and_rubric_view(tmp_cfg):
    rubrics.save_rubric(tmp_cfg, Rubric(task_id="M2_Beehive", label="М2 – Beehive", total_points=8,
                                        criteria=[Criterion(id="c1", description="x", points=8, check_method="y")]))
    c = _client(tmp_cfg)
    assert c.get("/api/rubrics/M2_Beehive").json()["status"].startswith("DRAFT")
    assert c.post("/api/rubrics/M2_Beehive/approve").json()["ok"]
    assert rubrics.load_rubric(tmp_cfg, "M2_Beehive").approved
    assert '"via": "web UI"' in (tmp_cfg.paths.rubrics / "audit.jsonl").read_text(encoding="utf-8")


def test_runs_are_path_safe(tmp_cfg):
    (tmp_cfg.paths.runs / "grade-x").mkdir(parents=True)
    (tmp_cfg.paths.runs / "grade-x" / "audit.jsonl").write_text("", encoding="utf-8")
    c = _client(tmp_cfg)
    assert c.get("/api/runs").json()[0]["name"] == "grade-x"
    assert c.get("/api/runs/grade-x/results").json()["results"] == []
    assert c.get("/api/runs/..%2F..%2F/results").status_code == 404
    assert c.get("/api/runs/grade-x/file/..%2Faudit.jsonl").status_code == 404


def test_teacher_review_approve_change_and_undo(tmp_cfg):
    import json as _json

    from audit.checks import load_results
    from models import CriterionScore, TaskResult

    d = tmp_cfg.paths.runs / "grade-r"
    d.mkdir(parents=True)
    (d / "audit.jsonl").write_text("", encoding="utf-8")
    r = TaskResult(student="StudentA", task_id="M2_Beehive", file="StudentA/x.xlsx", model="m", needs_human_review=True,
                   review_reasons=["Low-confidence criteria: c1"],
                   scores=[CriterionScore(criterion_id="c1", points=1, max_points=2, evidence=["e"], reasoning="r"),
                           CriterionScore(criterion_id="c2", points=6, max_points=6, evidence=["e"], reasoning="r")])
    (d / "results.jsonl").write_text(r.model_dump_json() + "\n", encoding="utf-8")
    c = _client(tmp_cfg)
    url = "/api/runs/grade-r/reviews"
    body = {"student": "StudentA", "task_id": "M2_Beehive"}

    assert c.post(url, json=body | {"decision": "changed", "points": {"c1": 5}}).status_code == 422  # over max
    assert c.post(url, json=body | {"decision": "changed", "points": {"c1": 1}}).status_code == 422  # nothing changed
    assert c.post(url, json=body | {"decision": "changed", "points": {"c1": 2}, "notes": {"c1": "all rows ok"},
                                    "comment": "checked by hand"}).json()["ok"]
    got = c.get("/api/runs/grade-r/results").json()
    res = got["results"][0]
    assert res["points"] == 8 and res["needs_human_review"] is False
    assert res["teacher_review"]["changes"][0] == {"criterion_id": "c1", "ai_points": 1, "teacher_points": 2, "note": "all rows ok"}
    assert got["findings"]["totals"]["needs_review"] == 0
    assert load_results(d, with_reviews=False)[0].points == 7  # the agents' result is untouched

    c.post(url, json=body | {"decision": "reset"})
    assert c.get("/api/runs/grade-r/results").json()["results"][0]["points"] == 7
    c.post(url, json=body | {"decision": "approved"})
    assert c.get("/api/runs/grade-r/results").json()["results"][0]["teacher_review"]["decision"] == "approved"
    events = [_json.loads(line)["event"] for line in (d / "audit.jsonl").read_text(encoding="utf-8").splitlines()]
    assert events.count("teacher_review") == 3


def test_watcher_follows_a_run_started_outside_the_ui(tmp_cfg):
    import json as _json

    from webapp.server import ExternalRunWatcher, Hub

    run = tmp_cfg.paths.runs / "grade-cli"
    run.mkdir(parents=True)
    log = run / "audit.jsonl"
    lines = [{"ts": "2026-11-28T21:56:57.000", "event": "run_started", "config": {"tasks": ["T"], "students": ["S"]}},
             {"ts": "2026-11-28T21:56:58.000", "event": "submission", "student": "S", "task_id": "T"}]
    log.write_text("".join(_json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    hub = Hub()
    w = ExternalRunWatcher(tmp_cfg, hub)
    w.tick()
    assert hub.job.external and hub.job.run == "grade-cli" and hub.job.status == "running"
    assert [r["event"] for r in hub.buffer if r["event"] not in ("job", "progress")] == ["run_started", "submission"]
    with log.open("a", encoding="utf-8") as fh:
        fh.write(_json.dumps({"ts": "2026-11-28T21:57:30.000", "event": "graded", "student": "S", "task_id": "T"}) + "\n")
        fh.write('{"ts": "2026-11-28T21:57:31.000", "event": "job_fin')  # half-written line is not read yet
    w.tick()
    assert hub.buffer[-1]["event"] == "graded" and hub.job.status == "running"
    with log.open("a", encoding="utf-8") as fh:
        fh.write('ished"}\n')
    w.tick()
    assert hub.job.status == "done"
    w.tick()  # a finished run is not picked up again
    assert hub.job.status == "done" and sum(r["event"] == "run_started" for r in hub.buffer) == 1


def test_stop_button_stops_a_run_started_outside_the_ui(tmp_cfg):
    import json as _json

    run = tmp_cfg.paths.runs / "grade-cli"
    run.mkdir(parents=True)
    log = run / "audit.jsonl"
    log.write_text(_json.dumps({"ts": "2026-11-29T21:00:00.000", "event": "run_started", "config": {}}) + "\n", encoding="utf-8")
    app = create_app(tmp_cfg)
    c, w = TestClient(app), app.state.watcher
    w.tick()
    assert w.hub.job.external and w.hub.job.status == "running"
    assert c.post("/api/jobs/cancel").json() == {"ok": True, "external": True}
    assert (run / "STOP").exists()  # the grading process checks this file
    with log.open("a", encoding="utf-8") as fh:
        fh.write(_json.dumps({"ts": "2026-11-29T21:00:05.000", "event": "run_stopped", "results": 3}) + "\n")
    w.tick()
    assert w.hub.job.status == "cancelled"


def test_edit_rubric_in_the_ui_saves_a_draft_and_keeps_history(tmp_cfg):
    rubrics.save_rubric(tmp_cfg, Rubric(task_id="M2_Beehive", label="М2 – Beehive", total_points=8,
                                        criteria=[Criterion(id="c1", description="x", points=8, check_method="y")]))
    rubrics.approve(tmp_cfg, "M2_Beehive")
    c = _client(tmp_cfg)
    crit = lambda i, pts, **kw: {"id": i, "description": "d " + i, "points": pts, "check_method": "m", **kw}  # noqa: E731

    bad = c.put("/api/rubrics/M2_Beehive", json={"criteria": [crit("c1", 5)], "notes": []})
    assert bad.status_code == 422 and "add up to 5 points, but the task is worth 8" in bad.json()["detail"]
    empty = c.put("/api/rubrics/M2_Beehive", json={"criteria": [crit("c1", 8, check_method=" ")], "notes": []})
    assert empty.status_code == 422 and "check_method" in empty.json()["detail"]

    ok = c.put("/api/rubrics/M2_Beehive", json={
        "criteria": [crit("c1", 6, partial_credit="", evidence_needed=["A1", ""]), crit("c2", 2)],
        "notes": ["Case does not matter.", ""]}).json()
    assert ok["ok"] and ok["status"].startswith("DRAFT") and "added c2" in ok["changes"] and "notes changed" in ok["changes"]
    r = rubrics.load_rubric(tmp_cfg, "M2_Beehive", require_approved=False)
    assert not r.approved and r.notes == ["Case does not matter."] and r.criteria[0].evidence_needed == ["A1"]
    assert r.criteria[0].partial_credit is None
    assert len(list((tmp_cfg.paths.rubrics / "history").glob("M2_Beehive-*.yaml"))) >= 1  # old version kept
    assert '"rubric_edited"' in (tmp_cfg.paths.rubrics / "audit.jsonl").read_text(encoding="utf-8")
    same = c.put("/api/rubrics/M2_Beehive", json={"criteria": [crit("c1", 6, evidence_needed=["A1"]), crit("c2", 2)],
                                                 "notes": ["Case does not matter."]})
    assert same.status_code == 422 and "Nothing was changed" in same.json()["detail"]
