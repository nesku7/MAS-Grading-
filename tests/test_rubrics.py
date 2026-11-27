"""RubricDesigner retry loop and the approval gate, run offline with AutoGen's replay client."""
import asyncio
import json

import pytest
import yaml
from autogen_ext.models.replay import ReplayChatCompletionClient

import rubrics
from agents.rubric_designer import RubricDraftError, build_prompt, draft_rubric
from audit.logger import AuditLogger


def _criteria(points):
    return [
        {
            "id": f"c{i + 1}", "description": f"Задача {i + 1}", "points": p,
            "check_method": "check something", "evidence_needed": ["cell X"], "partial_credit": None,
        }
        for i, p in enumerate(points)
    ]


def _reply(points):
    return json.dumps({"criteria": _criteria(points), "notes": ["assumption"], "source": "Module1.pdf p3"}, ensure_ascii=False)


def _events(audit):
    return [json.loads(line) for line in audit.path.read_text(encoding="utf-8").splitlines()]


def test_prompt_contains_section_text_and_structure(tmp_cfg):
    prompt = build_prompt(tmp_cfg, tmp_cfg.task("M1_Cornerstone2"))
    assert "File 2: Cornerstone2_starter.xls" in prompt
    assert "Replace every entry of corn with sweetcorn" in prompt  # OCR'd task text
    assert "All Year" in prompt and "W_S_Total" in prompt           # real sheet / name structure
    assert "exactly this): 9" in prompt


def test_wrong_total_is_sent_back_and_fixed(tmp_cfg):
    task = tmp_cfg.task("M1_Cornerstone2")
    audit = AuditLogger(tmp_cfg.paths.runs / "t1")
    client = ReplayChatCompletionClient([_reply([2, 4, 1, 1]), _reply([2, 4, 1, 2])])  # 8 pts, then 9
    rubric = asyncio.run(draft_rubric(tmp_cfg, task, audit.bind(task_id=task.id), client))
    assert rubric.total_points == 9 and len(rubric.criteria) == 4 and not rubric.approved
    events = _events(audit)
    rejected = [e for e in events if e["event"] == "rubric_draft_rejected"]
    assert len(rejected) == 1 and "sum to 8" in rejected[0]["error"]
    assert any(e["event"] == "agent_message" and e["source"] == "rubric_designer" for e in events)
    assert events[-1]["event"] == "rubric_drafted"


def test_gives_up_after_max_attempts(tmp_cfg):
    task = tmp_cfg.task("M2_Beehive")
    audit = AuditLogger(tmp_cfg.paths.runs / "t2")
    client = ReplayChatCompletionClient(["not json", _reply([1]), "```json\n{}\n```"])
    with pytest.raises(RubricDraftError):
        asyncio.run(draft_rubric(tmp_cfg, task, audit.bind(task_id=task.id), client))
    assert sum(e["event"] == "rubric_draft_rejected" for e in _events(audit)) == 3


def test_approval_gate(tmp_cfg):
    task = tmp_cfg.task("M1_Cornerstone2")
    audit = AuditLogger(tmp_cfg.paths.runs / "t3")
    client = ReplayChatCompletionClient([_reply([2, 4, 1, 2])])
    rubric = asyncio.run(draft_rubric(tmp_cfg, task, audit.bind(task_id=task.id), client))
    path = rubrics.save_rubric(tmp_cfg, rubric)
    assert path.read_text(encoding="utf-8").startswith("# Rubric for")

    with pytest.raises(rubrics.RubricNotApproved, match="draft"):
        rubrics.load_rubric(tmp_cfg, task.id)

    rubrics.approve(tmp_cfg, task.id)
    assert rubrics.load_rubric(tmp_cfg, task.id).approved

    # Redrafting over an approved rubric needs --force.
    with pytest.raises(FileExistsError):
        rubrics.save_rubric(tmp_cfg, rubric)

    # Teacher edits after approval (same total, points moved) -> approval is void.
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["criteria"][0]["points"], data["criteria"][3]["points"] = 1, 3
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    with pytest.raises(rubrics.RubricNotApproved, match="edited after approval"):
        rubrics.load_rubric(tmp_cfg, task.id)

    # A hand edit that breaks the total is rejected outright.
    data["criteria"][0]["points"] = 5
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ValueError, match="expected 9"):
        rubrics.approve(tmp_cfg, task.id)
