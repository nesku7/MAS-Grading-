"""Optimisations for a small local model: facts read by code up front, fewer tools, fixed context, timings."""
import asyncio

import openpyxl
import pymupdf

from agents.grader import build_task_message, build_team
from llm import _wrap_ollama_chat
from models import Rubric, Submission, SubmissionStatus
from tools import sandbox
from tools.facts import facts_block
from tools.registry import tools_for_files


def _files(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox, "_roots", [])  # restored after the test; other tests use the real roots
    doc = pymupdf.open()
    doc.new_page(width=842, height=595).insert_text((72, 72), "Total Profit\n159863", fontname="helv")
    doc.save(tmp_path / "s.pdf")
    wb = openpyxl.Workbook()
    wb.active["A1"] = "Qtr1"
    wb.save(tmp_path / "s.xlsx")
    sandbox.set_roots(tmp_path, tmp_path)
    return "s.pdf", "s.xlsx"


def test_facts_contain_pdf_text_fonts_and_workbook_structure(tmp_path, monkeypatch):
    pdf, xlsx = _files(tmp_path, monkeypatch)
    text, sizes = facts_block([pdf, xlsx])
    assert "159863" in text and "Helvetica" in text and "landscape" in text
    assert '"sheet_names":["Sheet"]' in text
    assert set(sizes) == {pdf, xlsx}


def test_tools_match_the_file_types():
    names = lambda files: {t.name for t in tools_for_files(files)}  # noqa: E731
    assert names(["a.pdf"]) == {"pdf_overview", "pdf_text", "pdf_find_text"}
    assert "pdf_text" not in names(["a.xlsx"]) and "read_cells" in names(["a.xlsx"])
    assert {"pdf_text", "read_cells"} <= names(["a.pdf", "b.xlsx"])


class _FakeClient:
    model_info = {"vision": False, "function_calling": True, "json_output": True, "structured_output": True,
                  "family": "unknown"}


def test_team_and_task_message_use_facts_and_stable_prompt_prefix(tmp_path):
    rubric = Rubric(task_id="T", label="T", total_points=1, criteria=[
        {"id": "c1", "description": "d", "points": 1, "check_method": "m"}])
    team, grader = build_team(rubric, ["S1 [c1] 1/1 (full): ok"], "en", _FakeClient(), files=["a.pdf"])
    system = grader._system_messages[0].content
    assert system.rstrip().endswith("- S1 [c1] 1/1 (full): ok")  # precedents last: the prefix stays cacheable
    reviewer = team._participants[1]
    gs = grader._system_messages[0].content
    head = gs[: gs.index("You are Grader")]
    assert reviewer._system_messages[0].content.startswith(head) and "[c1]" in head  # shared, cacheable opening
    assert {t.name for t in grader._tools} == {"pdf_overview", "pdf_text", "pdf_find_text"}
    sub = Submission(student="S1", task_id="T", status=SubmissionStatus.ok, file="a.pdf", file_format="pdf")
    msg = build_task_message(sub, ["pdf"], facts="### a.pdf\n{}")
    assert msg.endswith("### a.pdf\n{}") and "no need to read them again" in msg


def test_ollama_options_context_keep_alive_and_timings(tmp_path):
    from audit.logger import AuditLogger

    seen = {}

    class Resp:
        prompt_eval_count, eval_count, done_reason = 980, 30, "stop"
        load_duration, prompt_eval_duration, eval_duration = 5_000_000, 400_000_000, 900_000_000
        message = None

    class Inner:
        async def chat(self, **kw):
            seen.update(kw)
            return Resp()

    class Client:
        _client = Inner()

    c = Client()
    _wrap_ollama_chat(c, False, max_tokens=100, num_ctx=1024, keep_alive="30m", agent="grader")
    audit = AuditLogger(tmp_path, run_id="t")

    async def go():
        audit.bind(student="S", task_id="T")
        await c._client.chat(model="m", messages=[])

    asyncio.run(go())
    assert seen["options"] == {"num_predict": 100, "num_ctx": 1024} and seen["keep_alive"] == "30m"
    line = (tmp_path / "audit.jsonl").read_text(encoding="utf-8").splitlines()[-1]
    assert '"prompt_ms": 400' in line and '"generate_ms": 900' in line and '"context_nearly_full": true' in line


def test_forgotten_list_bracket_is_repaired():
    import json

    from agents.common import close_brackets, parse_json_reply
    from models import GradeDraft

    broken = ('{"scores": [{"criterion_id": "c1", "points": 1, "max_points": 1, "evidence": ["a, b: \\"x\\" ]"], '
              '"reasoning": "ok: [1]", "confidence": "high"}, "summary": "s"}}')
    draft = parse_json_reply(broken, GradeDraft)
    assert draft.summary == "s" and draft.scores[0].evidence == ['a, b: "x" ]'] and draft.scores[0].reasoning == "ok: [1]"
    assert json.loads(close_brackets('{"a": [1, 2')) == {"a": [1, 2]}
    assert close_brackets('{"a": [1], "b": {"c": 2}}') == '{"a": [1], "b": {"c": 2}}'  # valid JSON is unchanged


def test_stop_file_ends_a_running_model_call_within_a_second(tmp_path):
    import time

    from audit.logger import AuditLogger
    from llm import RunStopped

    class Inner:
        async def chat(self, **kw):
            await asyncio.sleep(30)

    class Client:
        _client = Inner()

    c = Client()
    _wrap_ollama_chat(c, False, timeout_s=300)
    audit = AuditLogger(tmp_path, run_id="t")

    async def go():
        audit.bind(student="S", task_id="T")
        asyncio.get_running_loop().call_later(0.3, lambda: (tmp_path / "STOP").write_text("x"))
        await c._client.chat(model="m", messages=[])

    t0 = time.monotonic()
    try:
        asyncio.run(go())
        raise AssertionError("expected RunStopped")
    except RunStopped:
        pass
    assert time.monotonic() - t0 < 2.5
    assert "stopped by the teacher" in (tmp_path / "audit.jsonl").read_text(encoding="utf-8")


def test_grade_run_stops_cleanly_and_can_be_resumed(tmp_path, monkeypatch):
    import grading
    from llm import RunStopped

    run = tmp_path / "grade-x"
    run.mkdir()
    (run / "STOP").write_text("old")  # a Stop left from before must not end a resumed run

    async def fake(*a, **k):
        assert not (run / "STOP").exists()
        (run / "STOP").write_text("now")
        raise RunStopped("Stopped by the teacher.")

    monkeypatch.setattr(grading, "_grade_tasks", fake)
    monkeypatch.setattr(grading.rubric_store, "load_rubric", lambda *a, **k: Rubric(
        task_id="T", label="T", total_points=1, criteria=[{"id": "c1", "description": "d", "points": 1, "check_method": "m"}]))

    class Report:
        students = ["S"]

    monkeypatch.setattr(grading, "match_submissions", lambda cfg: Report())

    class Cfg:
        tasks = [type("T", (), {"id": "T"})()]
        llm = type("L", (), {"backend": "x"})()

        def task(self, t):
            return self.tasks[0]

    try:
        asyncio.run(grading.grade_run(Cfg(), grading.TeamClients(grader=None, model="m"), run, progress=lambda m: None))
        raise AssertionError("expected RunStopped")
    except RunStopped:
        pass
    assert not (run / "STOP").exists() and '"event": "run_stopped"' in (run / "audit.jsonl").read_text(encoding="utf-8")
    assert (run / "results.json").exists()


def test_bracketed_criterion_ids_are_accepted_without_a_repair():
    from grading import _parse_grade

    rubric = Rubric(task_id="T", label="T", total_points=2, criteria=[
        {"id": "c1", "description": "d", "points": 1, "check_method": "m"},
        {"id": "c2", "description": "d", "points": 1, "check_method": "m"}])
    reply = ('{"scores": [{"criterion_id": "[c1]", "points": 1, "max_points": 1, "evidence": ["a"], "reasoning": "r"},'
             ' {"criterion_id": " C2 ", "points": 0, "max_points": 1, "evidence": [], "reasoning": "r"}], "summary": "s"}')
    assert [s.criterion_id for s in _parse_grade(reply, rubric).scores] == ["c1", "c2"]


def test_only_id_spelling_rejections_are_recognised():
    from audit.checks import _only_id_spelling

    ids = "criterion c1 must have exactly one score (found 0); unknown criterion id '[c1]'; valid ids: ['c1', 'c2']"
    assert _only_id_spelling(ids)
    assert not _only_id_spelling(ids + "; c2: points awarded without evidence")
    assert not _only_id_spelling("c1: max_points must be 1, not 2")
