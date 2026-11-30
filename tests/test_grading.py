"""Grader + Reviewer loop, offline: a replayed model issues real tool calls on real submissions."""
import asyncio
import json

import pytest
from autogen_core import FunctionCall
from autogen_core.models import CreateResult, RequestUsage
from autogen_ext.models.replay import ReplayChatCompletionClient

import rubrics
from audit.logger import AuditLogger
from grading import TeamClients, grade_one, grade_run, precedent_lines
from llm import DEFAULT_MODEL_INFO
from models import Criterion, Rubric
from tools.submissions import match_submissions

CRITERIA = [("c1", "Find & Replace corn → sweetcorn", 2), ("c2", "Navigate J1/J2", 4), ("c3", "E80 текст", 1), ("c4", "Convert to xlsx", 2)]


@pytest.fixture
def approved(tmp_cfg):
    r = Rubric(
        task_id="M1_Cornerstone2", label="М1 – Cornerstone2", total_points=9,
        criteria=[Criterion(id=i, description=d, points=p, check_method="see task") for i, d, p in CRITERIA],
    )
    rubrics.save_rubric(tmp_cfg, r)
    return rubrics.approve(tmp_cfg, "M1_Cornerstone2")


def tool_call(name, **args):
    return CreateResult(
        finish_reason="function_calls", usage=RequestUsage(prompt_tokens=10, completion_tokens=5), cached=False,
        content=[FunctionCall(id=f"call-{name}", name=name, arguments=json.dumps(args))],
    )


def grade_json(c1_points, drop=None):
    scores = [
        {"criterion_id": i, "points": c1_points if i == "c1" else p, "max_points": p,
         "evidence": [f"fact for {i}"], "reasoning": f"обосновка {i}", "confidence": "high"}
        for i, _, p in CRITERIA if i != drop
    ]
    return json.dumps({"scores": scores, "summary": "ok"}, ensure_ascii=False)


def replay(items):
    return ReplayChatCompletionClient(items, model_info=DEFAULT_MODEL_INFO)


def events(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_reviewer_catches_wrong_score_and_grader_fixes_it(tmp_cfg, approved, fx):
    FILE, A = fx.file("a_cs2"), fx.student("a")
    client = replay([
        tool_call("find_text", file=FILE, text="corn"),          # grader inspects
        grade_json(2),                                           # grader: wrongly full marks
        tool_call("find_text", file=FILE, text="sweetcorn"),     # reviewer checks independently
        "VERDICT: REVISE\nc1: only 7 of 14 'corn' replaced, expect 1/2",
        grade_json(1),                                           # grader corrects
        "VERDICT: APPROVED",
    ])
    run_dir = tmp_cfg.paths.runs / "grade-test"
    state = asyncio.run(grade_run(tmp_cfg, TeamClients(client, model="replay"), run_dir,
                                  students=[A], task_ids=["M1_Cornerstone2"], progress=lambda *_: None))
    (result,) = state.results
    assert result.points == 8 and result.max_points == 9
    assert result.reviewer_approved and result.review_rounds == 2 and not result.needs_human_review
    assert result.rubric_hash == approved.approved_hash and FILE in result.files_sha256
    assert precedent_lines(result)[0].startswith(f"{A} [c1] 1/2 (partial)")

    ev = events(run_dir / "audit.jsonl")
    types = [e.get("message_type") for e in ev if e["event"] == "agent_message"]
    assert "ToolCallRequestEvent" in types and "ToolCallExecutionEvent" in types
    tool_results = [e for e in ev if e.get("message_type") == "ToolCallExecutionEvent"]
    assert '\\"occurrences\\": 14' in json.dumps(tool_results[0]["content"])  # real inspector output was logged
    assert {e["source"] for e in ev if e["event"] == "agent_message"} >= {"grader", "reviewer"}
    assert ev[-1]["event"] == "graded"
    assert (run_dir / "results.json").exists()

    # Resume: nothing left to do, so the (now empty) model is never called.
    state2 = asyncio.run(grade_run(tmp_cfg, TeamClients(replay([]), model="replay"), run_dir,
                                   students=[A], task_ids=["M1_Cornerstone2"], progress=lambda *_: None))
    assert len(state2.results) == 1


def test_missing_submission_scores_zero_without_llm(tmp_cfg, approved, fx):
    sub = match_submissions(tmp_cfg).get(fx.student("missing"), "M1_Cornerstone2")
    log = AuditLogger(tmp_cfg.paths.runs / "m").bind(fx.student("missing"), "M1_Cornerstone2")
    result = asyncio.run(grade_one(tmp_cfg, tmp_cfg.task("M1_Cornerstone2"), approved, sub, log,
                                   TeamClients(replay([]), model="replay"), []))
    assert result.points == 0 and result.max_points == 9 and result.model == "none"


def test_invalid_output_is_repaired_and_unapproved_is_flagged(tmp_cfg, approved, fx):
    sub = match_submissions(tmp_cfg).get(fx.student("a"), "M1_Cornerstone2")
    audit = AuditLogger(tmp_cfg.paths.runs / "r")
    client = replay([
        grade_json(1, drop="c4"),                     # forgets a criterion
        "VERDICT: REVISE\nc4 has no score",
        grade_json(1),                                # repair turn after the round limit
    ])
    result = asyncio.run(grade_one(tmp_cfg, tmp_cfg.task("M1_Cornerstone2"), approved, sub,
                                   audit.bind(fx.student("a"), "M1_Cornerstone2"), TeamClients(client, model="replay"), [],
                                   max_rounds=1))
    assert result.points == 8 and not result.reviewer_approved and result.needs_human_review
    assert any("did not approve" in r for r in result.review_reasons)
    rejected = [e for e in events(audit.path) if e["event"] == "grade_rejected"]
    assert "criterion c4 must have exactly one score" in rejected[0]["error"]


def test_refuses_unapproved_rubrics(tmp_cfg):
    with pytest.raises(rubrics.RubricNotApproved, match="Cannot grade yet"):
        asyncio.run(grade_run(tmp_cfg, TeamClients(replay([])), tmp_cfg.paths.runs / "x", task_ids=["M2_Beehive"]))


def test_revise_that_quotes_approved_does_not_end_the_review():
    from autogen_agentchat.messages import TextMessage

    from agents.grader import reviewer_approved

    revise = "VERDICT: REVISE\nc1 is wrong. Once fixed I would answer VERDICT: APPROVED."
    assert not reviewer_approved([TextMessage(source="reviewer", content=revise)])
    assert reviewer_approved([TextMessage(source="reviewer", content="  VERDICT: APPROVED\nall good")])
    assert not reviewer_approved([TextMessage(source="grader", content="VERDICT: APPROVED")])
