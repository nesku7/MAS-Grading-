"""Build all end-user outputs for a grading run.

    runs/grade-<ts>/
      report.xlsx          Excel report (code only)
      review_queue.md      what to check by hand (code only)
      audit_findings.json  deterministic audit facts (code only)
      audit_summary.md     facts (code) + Auditor commentary (LLM, optional)
      feedback/<name>.md   per-student feedback: table (code) + comment (LLM, optional)
"""
from __future__ import annotations

import re
from pathlib import Path

from autogen_core.models import ChatCompletionClient

import rubrics as rubric_store
from agents.auditor import write_audit_summary
from agents.feedback import write_feedback
from audit.checks import load_events, load_results, review_queue_markdown, run_checks
from audit.logger import AuditLogger
from config import Config
from report.excel_report import build_report
from tools.submissions import match_submissions


def _safe(name: str) -> str:
    return re.sub(r"[^\w\-. ]+", "_", name).strip() or "student"


async def build_outputs(cfg: Config, run_dir: Path, client: ChatCompletionClient | None, progress=print) -> dict[str, Path]:
    results = load_results(run_dir)
    if not results:
        raise FileNotFoundError(f"No results in {run_dir}; run `python main.py grade` first")
    events = load_events(run_dir)
    run_info = {
        "run_id": run_dir.name,
        "model": next((e.get("model") for e in events if e["event"] == "run_started"), "?"),
    }
    rubrics = {}
    for t in cfg.tasks:
        try:
            rubrics[t.id] = rubric_store.load_rubric(cfg, t.id, require_approved=False)
        except FileNotFoundError:
            pass

    findings = run_checks(cfg, run_dir)  # read the trail before appending report events to it
    audit = AuditLogger(run_dir, run_id=run_dir.name)
    audit.log("report_started", llm_used=client is not None)

    out = {
        "findings": run_dir / "audit_findings.json",
        "queue": run_dir / "review_queue.md",
        "excel": run_dir / "report.xlsx",
        "summary": run_dir / "audit_summary.md",
        "feedback": run_dir / "feedback",
    }
    out["findings"].write_text(findings.to_json(), encoding="utf-8")
    out["queue"].write_text(review_queue_markdown(cfg, findings), encoding="utf-8")
    build_report(cfg, results, rubrics, match_submissions(cfg).submissions, findings, out["excel"], run_info)
    progress(f"  report.xlsx, review_queue.md, audit_findings.json")

    summary = await write_audit_summary(cfg, findings, rubrics, run_info, audit.bind(task_id="audit_summary"), client)
    out["summary"].write_text(summary, encoding="utf-8")
    progress(f"  audit_summary.md{'' if client else ' (facts only, no LLM)'}")

    out["feedback"].mkdir(exist_ok=True)
    by_student: dict[str, list] = {}
    for r in results:
        by_student.setdefault(r.student, []).append(r)
    for st, rs in sorted(by_student.items()):
        text = await write_feedback(cfg, st, rs, rubrics, audit.bind(student=st, task_id="feedback"), client)
        (out["feedback"] / f"{_safe(cfg.display_name(st))}.md").write_text(text, encoding="utf-8")
    progress(f"  feedback/ ({len(by_student)} students{'' if client else ', no LLM comment'})")
    audit.log("report_finished", files={k: str(v) for k, v in out.items()})
    return out
