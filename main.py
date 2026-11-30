"""Autograder command line.

    python main.py match                         # which file counts for which task, flags ambiguities
    python main.py inspect workbook_overview StudentA/Colonies_Student_A.xlsx
    python main.py inspect read_cells StudentA/Cornerstone_Mod1_Student_A.xlsx Summary A1:B3
    python main.py smoke                         # tool calls + a JSON answer from the LLM, checked by code

    python main.py draft-rubrics [--task ID ...] [--force]   # RubricDesigner drafts rubrics/<ID>.yaml
    python main.py rubrics                       # status of every rubric (draft / approved / edited)
    python main.py show-rubric ID                # readable view of one rubric
    python main.py approve ID                    # you review and approve; grading needs this

    python main.py grade [--student S ...] [--task ID ...]   # Grader + Reviewer, needs approved rubrics
    python main.py grade --resume runs/grade-20261127-101500  # continue an interrupted run

    python main.py report runs/grade-20261127-101500 [--no-llm]  # Excel report, review queue, audit, feedback

    python main.py serve                         # web UI: start jobs, watch agents live, see results
    python main.py autostart install             # start the web UI (and automatic grading) at login

    python main.py calibrate runs/grade-20261127-101500 [--with-reviews]  # agreement with the manual grades
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from datetime import datetime

from config import load_config
from tools import excel_inspector, pdf_inspector, sandbox
from tools.submissions import match_submissions


def cmd_match(cfg, args) -> int:
    report = match_submissions(cfg)
    width = max(len(s) for s in report.students)
    for student in report.students:
        print(f"\n{student}")
        for s in report.for_student(student):
            mark = {"ok": " ", "ambiguous": "?", "missing": "✗", "format_mismatch": "!"}[s.status.value]
            line = f"  {mark} {s.task_id:<24} {s.file.split('/', 1)[1] if s.file else '— not submitted —'}"
            if s.alternates:
                line += f"   (+ {', '.join(a.split('/', 1)[1] for a in s.alternates)})"
            print(line)
            if s.note and s.status.value != "ok":
                print(f"      {s.note}")
        if student in report.unmatched:
            print(f"  unmatched files: {report.unmatched[student]}")
    counts = {}
    for s in report.submissions:
        counts[s.status.value] = counts.get(s.status.value, 0) + 1
    print(f"\n{len(report.students):>{width}} students, {len(report.submissions)} task slots: {counts}")
    print("Fix wrong matches in submission_overrides.yaml.")
    return 0


def cmd_inspect(cfg, args) -> int:
    fns = {f.__name__: f for f in excel_inspector.TOOLS + pdf_inspector.TOOLS}
    if args.tool not in fns:
        print(f"Unknown tool. Choose from: {', '.join(fns)}", file=sys.stderr)
        return 2
    result = fns[args.tool](*[_arg(a) for a in args.args])
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0


def _arg(a: str):
    return {"true": True, "false": False}.get(a.lower(), a)


def cmd_smoke(cfg, args) -> int:
    return asyncio.run(_smoke(cfg))


async def _smoke(cfg) -> int:
    from autogen_agentchat.agents import AssistantAgent
    from pydantic import BaseModel

    from audit.logger import AuditLogger
    from llm import build_client
    from tools.registry import excel_tools

    class SmokeAnswer(BaseModel):
        sheet_names: list[str]
        first_sheet_a1_value: str

    # Any matched .xlsx submission will do; the expected answer is computed by code, not hard-coded.
    sub = next((s for s in match_submissions(cfg).submissions if s.file and s.file_format == "xlsx"), None)
    if sub is None:
        print("No .xlsx submission found to test with.", file=sys.stderr)
        return 2
    overview = excel_inspector.workbook_overview(sub.file)
    first = overview["sheet_names"][0]
    cells = excel_inspector.read_cells(sub.file, first, "A1")["cells"]
    expected_a1 = str(cells[0]["value"]) if cells else ""

    client = build_client(cfg)
    run_dir = cfg.paths.runs / f"smoke-{datetime.now():%Y%m%d-%H%M%S}"
    audit = AuditLogger(run_dir)
    audit.run_started(config={"backend": cfg.llm.backend}, model=cfg.llm.settings()["model"])
    log = audit.bind(student=sub.student, task_id="smoke")
    # Same pattern as the Grader: free tool calls, then a JSON reply that code parses.
    # (AutoGen's output_content_type constrains *every* call on Ollama, which blocks tool calls.)
    from agents.common import parse_json_reply, schema_for_prompt

    agent = AssistantAgent(
        "smoke",
        model_client=client,
        tools=excel_tools(),
        reflect_on_tool_use=True,
        max_tool_iterations=6,
        system_message=(
            "You answer only from tool results. Always call tools first; never guess file contents.\n"
            f"Final reply: ONLY a JSON object matching this schema:\n{schema_for_prompt(SmokeAnswer)}"
        ),
    )
    task = (
        f"File: {sub.file}. List the workbook's sheet names, and give the value of cell A1 on its first sheet. "
        "Read the cell with read_cells; do not infer it from other tool output."
    )
    final, tool_calls = None, 0
    async for msg in agent.run_stream(task=task):
        log.log_agent_message(msg)
        tool_calls += type(msg).__name__ == "ToolCallRequestEvent"
        print(f"[{type(msg).__name__}] {str(getattr(msg, 'content', ''))[:300]}")
        final = msg
    await client.close()
    text = final.messages[-1].to_text() if final is not None and final.messages else ""
    try:
        answer = parse_json_reply(text, SmokeAnswer)
    except Exception as e:  # noqa: BLE001
        answer = None
        print(f"Could not parse the reply as JSON: {e}")
    ok = (
        tool_calls > 0 and answer is not None
        and answer.sheet_names == overview["sheet_names"] and answer.first_sheet_a1_value.strip() == expected_a1.strip()
    )
    log.log("smoke_result", ok=ok, tool_calls=tool_calls, answer=answer)
    print(f"\nTool calls: {tool_calls}\nAnswer: {answer}\n"
          f"Expected (computed by code): sheets {overview['sheet_names']}, {first}!A1 = {expected_a1!r}")
    print(f"Smoke test {'PASSED' if ok else 'FAILED'} — audit trail: {audit.path}")
    return 0 if ok else 1


def cmd_draft_rubrics(cfg, args) -> int:
    import pipeline

    out = asyncio.run(pipeline.draft_rubrics(cfg, args.task, args.force, say=lambda m: print(m, flush=True)))
    if out["run_dir"]:
        print(f"\nAudit trail: runs/{out['run_dir']}/audit.jsonl\nReview each draft, then: python main.py approve <task_id>")
    return 1 if out["failed"] else 0


def cmd_rubrics(cfg, args) -> int:
    import rubrics

    for tid, st in rubrics.status(cfg):
        print(f"  {tid:<24} {st}")
    return 0


def cmd_show_rubric(cfg, args) -> int:
    import rubrics

    print(rubrics.format_rubric(rubrics.load_rubric(cfg, args.task_id, require_approved=False)))
    return 0


def cmd_approve(cfg, args) -> int:
    import rubrics

    draft = rubrics.load_rubric(cfg, args.task_id, require_approved=False)
    print(rubrics.format_rubric(draft))
    if not args.yes:
        answer = input(f"\nApprove this rubric for grading {args.task_id}? [y/N] ").strip().lower()
        if answer not in ("y", "yes", "д", "да"):
            print("Not approved.")
            return 1
    r = rubrics.approve(cfg, args.task_id)
    # Permanent record of approvals, kept next to the rubrics.
    from audit.logger import AuditLogger

    AuditLogger(cfg.paths.rubrics).log(
        "rubric_approved", task_id=r.task_id, hash=r.approved_hash, criteria=len(r.criteria), total=r.total_points
    )
    print(f"Approved {r.task_id} (hash {r.approved_hash}).")
    return 0


def cmd_grade(cfg, args) -> int:
    import pipeline
    import rubrics
    from grading import RunState

    try:
        out = asyncio.run(pipeline.grade(cfg, args.student, args.task, args.resume, say=lambda m: print(m, flush=True)))
    except (FileNotFoundError, rubrics.RubricNotApproved) as e:
        print(f"Cannot grade: {e}", file=sys.stderr)
        return 2
    state = RunState(cfg.paths.runs / out["run_dir"])
    state.load()
    flagged = [r for r in state.results if r.needs_human_review]
    print(f"\n{len(state.results)} results in {state.results_path}")
    print(f"{len(flagged)} need your review:")
    for r in flagged:
        print(f"  {r.student:<10} {r.task_id:<24} {'; '.join(r.review_reasons)}")
    print(f"Full trace: {state.run_dir / 'audit.jsonl'}")
    return 0


def cmd_report(cfg, args) -> int:
    from pathlib import Path

    import pipeline

    out = asyncio.run(pipeline.report(cfg, Path(args.run_dir).resolve(), not args.no_llm))
    print(f"\nOpen: {out['files']['excel']}\nReview first: {out['files']['queue']}")
    return 0


def cmd_calibrate(cfg, args) -> int:
    from pathlib import Path

    from report.calibrate import calibrate, calibration_markdown

    run_dir = Path(args.run_dir).resolve()
    md = calibration_markdown(cfg, calibrate(cfg, run_dir, args.with_reviews), run_dir.name, args.with_reviews)
    out = run_dir / ("calibration_reviewed.md" if args.with_reviews else "calibration.md")
    out.write_text(md, encoding="utf-8")
    print(md)
    print(f"Saved: {out}")
    return 0


def cmd_serve(cfg, args) -> int:
    import uvicorn

    from webapp.server import create_app

    print(f"Autograder UI: http://127.0.0.1:{args.port}  (only reachable from this Mac)")
    uvicorn.run(create_app(cfg), host="127.0.0.1", port=args.port, log_level="warning")
    return 0


LAUNCH_LABEL = "com.autograder.ui"


def launch_agent_plist(port: int = 8765) -> bytes:
    """A macOS LaunchAgent that runs `main.py serve` at login and restarts it if it stops."""
    import plistlib

    root = Path(__file__).resolve().parent
    log = root / "runs" / "server.log"
    return plistlib.dumps({
        "Label": LAUNCH_LABEL,
        "ProgramArguments": [sys.executable, str(root / "main.py"), "serve", "--port", str(port)],
        "WorkingDirectory": str(root),
        "RunAtLoad": True,
        "KeepAlive": True,
        "ThrottleInterval": 30,
        "StandardOutPath": str(log),
        "StandardErrorPath": str(log),
    })


def cmd_autostart(cfg, args) -> int:
    """Start the UI server (and with it automatic grading) at login: install/uninstall a LaunchAgent."""
    import os
    import subprocess

    plist = Path.home() / "Library" / "LaunchAgents" / f"{LAUNCH_LABEL}.plist"
    domain = f"gui/{os.getuid()}"
    if args.action == "status":
        loaded = subprocess.run(["launchctl", "print", f"{domain}/{LAUNCH_LABEL}"], capture_output=True).returncode == 0
        print(f"LaunchAgent file: {plist} ({'present' if plist.exists() else 'not installed'})")
        print(f"Running under launchd: {'yes' if loaded else 'no'}")
        print(f"Automatic grading in config.yaml: {'on' if cfg.autorun.enabled else 'off'}")
        return 0
    if args.action == "install":
        plist.parent.mkdir(parents=True, exist_ok=True)
        (Path(__file__).resolve().parent / "runs").mkdir(exist_ok=True)
        plist.write_bytes(launch_agent_plist(args.port))
        subprocess.run(["launchctl", "bootout", f"{domain}/{LAUNCH_LABEL}"], capture_output=True)  # reload if present
        r = subprocess.run(["launchctl", "bootstrap", domain, str(plist)], capture_output=True, text=True)
        if r.returncode:
            print(f"launchctl bootstrap failed: {r.stderr.strip()}", file=sys.stderr)
            return 1
        print(f"Installed. The Autograder UI now starts at login: http://127.0.0.1:{args.port}  (log: runs/server.log)")
        print("Remove with: python main.py autostart uninstall")
        return 0
    subprocess.run(["launchctl", "bootout", f"{domain}/{LAUNCH_LABEL}"], capture_output=True)
    plist.unlink(missing_ok=True)
    print("Uninstalled: the Autograder UI no longer starts at login.")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="AutoGen multi-agent grader")
    p.add_argument("--config", default=None, help="path to config.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("match", help="match student files to tasks")
    ins = sub.add_parser("inspect", help="run one inspector tool")
    ins.add_argument("tool")
    ins.add_argument("args", nargs="*")
    sub.add_parser("smoke", help="test the LLM backend with one tool call")
    dr = sub.add_parser("draft-rubrics", help="RubricDesigner drafts rubrics from the task PDFs")
    dr.add_argument("--task", action="append", help="task id (repeatable); default: all tasks")
    dr.add_argument("--force", action="store_true", help="replace existing rubrics (drafts and approved); old versions are kept in rubrics/history")
    sub.add_parser("rubrics", help="show rubric status")
    sr = sub.add_parser("show-rubric", help="print one rubric")
    sr.add_argument("task_id")
    ap = sub.add_parser("approve", help="review and approve a rubric")
    ap.add_argument("task_id")
    ap.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    gr = sub.add_parser("grade", help="grade submissions with the Grader + Reviewer team")
    gr.add_argument("--student", action="append", help="student folder name (repeatable); default: all")
    gr.add_argument("--task", action="append", help="task id (repeatable); default: all")
    gr.add_argument("--resume", help="existing runs/grade-... folder to continue")
    sv = sub.add_parser("serve", help="start the web UI")
    sv.add_argument("--port", type=int, default=8765)
    au = sub.add_parser("autostart", help="start the web UI (and automatic grading) at login, via a macOS LaunchAgent")
    au.add_argument("action", choices=["install", "uninstall", "status"])
    au.add_argument("--port", type=int, default=8765)
    rp = sub.add_parser("report", help="Excel report, review queue, audit summary and feedback for a run")
    rp.add_argument("run_dir")
    rp.add_argument("--no-llm", action="store_true", help="skip the Auditor commentary and feedback prose")
    cb = sub.add_parser("calibrate", help="compare a run with the earlier manual grades (paths.reference_report)")
    cb.add_argument("run_dir")
    cb.add_argument("--with-reviews", action="store_true", help="use the scores after your reviews")
    args = p.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    sandbox.set_roots(cfg.paths.submissions, cfg.paths.task_pdfs)
    commands = {
        "match": cmd_match, "inspect": cmd_inspect, "smoke": cmd_smoke, "draft-rubrics": cmd_draft_rubrics,
        "rubrics": cmd_rubrics, "show-rubric": cmd_show_rubric, "approve": cmd_approve, "grade": cmd_grade,
        "report": cmd_report, "serve": cmd_serve, "calibrate": cmd_calibrate, "autostart": cmd_autostart,
    }
    return commands[args.cmd](cfg, args)


if __name__ == "__main__":
    sys.exit(main())
