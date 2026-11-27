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
