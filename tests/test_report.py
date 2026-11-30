"""Audit checks, Excel report, review queue, audit summary and feedback, offline."""
import asyncio
import json

import openpyxl
import pytest

from audit.checks import run_checks
from grading import TeamClients, grade_run
from report.build import build_outputs
from tests.test_grading import approved, grade_json, replay, tool_call  # noqa: F401 - fixture reuse


def grade_json_with(evidence_c1):
    data = json.loads(grade_json(1))
    data["scores"][0]["evidence"] = [evidence_c1]
    return json.dumps(data, ensure_ascii=False)


@pytest.fixture
def graded_run(tmp_cfg, approved, fx):  # noqa: F811
    client = replay([
        # student a: grounded evidence (14 and 7 come from the tool outputs)
        tool_call("find_text", file=fx.file("a_cs2"), text="corn"),
        grade_json_with("'corn' occurs 14 times, 'sweetcorn' 7 times"),
        "VERDICT: APPROVED",
        # student "missing": no file, no model calls
        # student "xls": evidence with a value no tool returned
        tool_call("workbook_overview", file=fx.file("xls_cs2")),
        grade_json_with("zoom set to 135%"),
        "VERDICT: APPROVED",
    ])
    run_dir = tmp_cfg.paths.runs / "grade-demo"
    asyncio.run(grade_run(tmp_cfg, TeamClients(client, model="replay"), run_dir,
                          students=[fx.student("a"), fx.student("missing"), fx.student("xls")], task_ids=["M1_Cornerstone2"], progress=lambda *_: None))
    return run_dir


def test_checks_flag_ungrounded_evidence_only_where_wrong(tmp_cfg, graded_run, fx):
    A, M, X = fx.student("a"), fx.student("missing"), fx.student("xls")
    f = run_checks(tmp_cfg, graded_run)
    by = {(a.student, a.task_id): a for a in f.results}
    assert by[(A, "M1_Cornerstone2")].evidence_ungrounded == []
    assert by[(A, "M1_Cornerstone2")].grader_tool_calls == 1
    assert by[(X, "M1_Cornerstone2")].evidence_ungrounded == ["[c1] zoom set to 135%"]
    assert not by[(M, "M1_Cornerstone2")].llm_used
    high = {(i.student, i.task_id) for i in f.issues if i.severity == "high"}
    assert (X, "M1_Cornerstone2") in high and (A, "M1_Cornerstone2") not in high
    # the .xls is a format mismatch -> also listed
    assert any(i.student == X and "format_mismatch" in i.message for i in f.issues)
    assert f.criterion_stats["M1_Cornerstone2"]["c1"]["distribution"] == {"1": 2}  # the missing one is excluded
    # the agents were given the file facts read by code, so an approval without extra tool calls is only noted
    assert any(i.student == A and i.severity == "info" and "file facts read by code" in i.message for i in f.issues)


def test_outputs_without_llm(tmp_cfg, graded_run, fx):
    a_name, m_name, x_name = fx.name("a"), fx.name("missing"), fx.name("xls")
    out = asyncio.run(build_outputs(tmp_cfg, graded_run, client=None, progress=lambda *_: None))
    wb = openpyxl.load_workbook(out["excel"])
    assert wb.sheetnames == ["Обобщение", "Разбивка по задачи", "Критерии и бележки", "За преглед", "Прозрачност"]

    s = wb["Обобщение"]
    assert [c.value for c in s[1]][:3] == ["Студент", "М1 файл 1\n(/9)", "М1 файл 2\n(/9)"]
    assert [s["A2"].value, s["A3"].value, s["A4"].value] == sorted([a_name, m_name, x_name])
    assert s["C2"].value.startswith("=SUMIFS('Разбивка по задачи'!$F:$F") and '"М1 – Cornerstone2"' in s["C2"].value

    b = wb["Разбивка по задачи"]
    rows = [r for r in b.iter_rows(min_row=2, values_only=True)]
    alex = [r for r in rows if r[0] == a_name and r[2] == "М1 – Cornerstone2"]
    assert sum(r[5] for r in alex) == 8 and [r[4] for r in alex][0] == "Find & Replace corn → sweetcorn"
    # the missing one: zero, and the file column says not submitted
    missing_rows = [r for r in rows if r[0] == m_name and r[2] == "М1 – Cornerstone2"]
    assert sum(r[5] for r in missing_rows) == 0 and missing_rows[0][3] == "— не е предаден —"
    # Tasks not graded in this run show up as such, not as silent zeros
    assert any(r[0] == a_name and r[4] == "— не е оценено —" for r in rows)

    queue = [r for r in wb["За преглед"].iter_rows(min_row=2, values_only=True)]
    assert queue[0][0] == x_name and queue[0][2] == "висока"

    q = out["queue"].read_text(encoding="utf-8")
    assert f"[HIGH] {x_name} ({fx.student('xls')})" in q and "zoom set to 135%" in q
    summary = out["summary"].read_text(encoding="utf-8")
    assert "not found: 1" in summary and "Auditor commentary" not in summary
    fb = (out["feedback"] / f"{a_name}.md").read_text(encoding="utf-8")
    assert "| М1 – Cornerstone2 | 8 / 9 |" in fb and "Коментар" not in fb and "обосновка c1" in fb


def test_outputs_with_llm_keep_numbers_from_code(tmp_cfg, graded_run, fx):
    client = replay(["Оценките са надеждни; провери един резултат ръчно."] + ["Браво! Опитай Find & Replace с Within: Workbook."] * 3)
    out = asyncio.run(build_outputs(tmp_cfg, graded_run, client=client, progress=lambda *_: None))
    summary = out["summary"].read_text(encoding="utf-8")
    assert "## Facts (computed by code)" in summary and "Auditor commentary (LLM" in summary
    fb = (out["feedback"] / f"{fx.name('xls')}.md").read_text(encoding="utf-8")
    assert "## Коментар" in fb and "Within: Workbook" in fb and "| М1 – Cornerstone2 | 8 / 9 |" in fb
    events = [json.loads(line) for line in (graded_run / "audit.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(e["event"] == "agent_message" and e["source"] == "auditor" for e in events)
    assert sum(e["event"] == "feedback_written" for e in events) == 3
    assert events[-1]["event"] == "report_finished"
