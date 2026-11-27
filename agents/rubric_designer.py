"""RubricDesigner: turns a task PDF section and its point total into a draft rubric.

The task text is extracted (and OCR'd) by code and put in the prompt, so the agent needs no tools.
Code validates the reply (schema, unique ids, points adding up to the task total) and sends any
error back to the agent for another attempt. The result is always a *draft*: the teacher must
approve it (see rubrics.py) before any grading uses it.
"""
from __future__ import annotations

from datetime import datetime

from autogen_agentchat.agents import AssistantAgent
from autogen_core.models import ChatCompletionClient
from pydantic import ValidationError

from agents.common import parse_json_reply, run_logged, schema_for_prompt
from audit.logger import BoundLogger
from config import Config, TaskSpec
from models import Rubric, RubricDraft
from tools import excel_inspector
from tools.pdf_inspector import pdf_text
from tools.submissions import match_submissions

LANGUAGE_NAMES = {"bg": "Bulgarian", "en": "English"}

SYSTEM_MESSAGE = """You are RubricDesigner, an experienced teacher of Microsoft Excel (MOS exam preparation).
You turn an assignment description into a precise, checkable grading rubric for ONE student file.

Rules:
- Create exactly one criterion per "Task:" block of the requested file section, in the order they appear.
- The points of a criterion are the points in its "Task: ... (N points)" heading. The sum MUST equal the total given.
- Ignore lines like "Points scored: 12" or "/1": they are blank self-assessment fields, garbled by OCR.
- Ignore the other file's tasks if the PDF describes more than one file.
- `description`: a short label in {language}, in the style "Find & Replace: Arial → Cambria".
- `check_method` (English): how to verify it from facts a script can extract from the submitted file
  (cell values and formulas, defined names, fonts, fills, borders, alignment, number formats, column widths,
  freeze panes, zoom, sheet names, empty rows/columns, embedded PDF fonts, page count). Name concrete
  sheets/cells/expected values when the task text or the solution thumbnail gives them.
- `evidence_needed`: the specific facts to collect, e.g. "Summary!A2 value", "fonts used in all sheets".
- `partial_credit`: how the sub-step points inside the task are split (use the "(1 point)" markers), or null.
- Things only visible in the Excel UI and not stored in the file (e.g. "Open the file") are awarded when
  the file itself was submitted; say so in partial_credit.
- `notes`: assumptions or ambiguities the teacher should confirm before approving.
- `source`: which PDF pages you used.
Reply with ONLY a JSON object matching this schema, no other text:
{schema}"""


def _reference_structure(cfg: Config, task: TaskSpec) -> str:
    """Sheet and name structure of one real submission, so check methods use real sheet names."""
    report = match_submissions(cfg)
    for s in report.submissions:
        if s.task_id != task.id or not s.file or s.file_format not in ("xlsx", "xlsm", "xls"):
            continue
        try:
            o = excel_inspector.workbook_overview(s.file)
        except Exception:  # noqa: BLE001
            continue
        names = {k: v for k, v in o["defined_names"].items() if not k.startswith("_")}
        sheets = ", ".join(f"{sh['name']} ({sh['used_range']})" for sh in o["sheets"])
        return f"Sheets: {sheets}\nDefined names: {names or 'none'}"
    return "No spreadsheet submission available for reference."


def build_prompt(cfg: Config, task: TaskSpec) -> str:
    pages = pdf_text(task.task_pdf)["pages"]
    text = "\n".join(f"--- page {p['page']} ({p['source']}) ---\n{p['text']}" for p in pages)
    notes = "\n".join(f"- {n}" for n in task.grading_notes) or "- none"
    return f"""Draft the rubric for this file.

Task id: {task.id}
File section in the PDF: {task.section or task.label}
Total points (criteria must add up to exactly this): {task.points:g}
Expected submission format: {', '.join(task.expected_formats) or 'any'}

Teacher's grading policies (copy them into `notes` and respect them):
{notes}

Structure of one student's submitted workbook (a finished student file, NOT the starter; use it only
for sheet and range names):
{_reference_structure(cfg, task)}

Full text of {task.task_pdf} (scanned pages were OCR'd, expect small OCR errors):
{text}"""


def _to_rubric(draft: RubricDraft, task: TaskSpec, model_name: str) -> Rubric:
    return Rubric(
        task_id=task.id,
        label=task.label,
        total_points=task.points,
        approved=False,
        drafted_by=model_name,
        drafted_at=datetime.now(),
        source=draft.source or task.task_pdf,
        notes=list(dict.fromkeys([*task.grading_notes, *draft.notes])),
        criteria=draft.criteria,
    )


class RubricDraftError(RuntimeError):
    pass


def _points_hint(draft: RubricDraft | None, total: float) -> str:
    """Spell out the arithmetic for a draft whose points do not add up (small models re-send the same sum)."""
    if draft is None or not draft.criteria:
        return ""
    got = sum(c.points for c in draft.criteria)
    if abs(got - total) < 1e-9:
        return ""
    table = "\n".join(f"  {c.id}: {c.points:g}  ({c.description[:70]})" for c in draft.criteria)
    diff = total - got
    action = f"ADD {diff:g} point(s) to" if diff > 0 else f"REMOVE {-diff:g} point(s) from"
    return (f"Your criteria and their points:\n{table}\n  SUM = {got:g}, REQUIRED = {total:g}.\n"
            f"{action} the criteria: re-read the point values in the task headings, find the criterion whose "
            f"points you got wrong (or the Task block you missed or merged), and correct it.\n\n")


async def draft_rubric(
    cfg: Config, task: TaskSpec, log: BoundLogger, client: ChatCompletionClient, max_attempts: int = 3
) -> Rubric:
    agent = AssistantAgent(
        "rubric_designer",
        model_client=client,
        system_message=SYSTEM_MESSAGE.format(
            language=LANGUAGE_NAMES.get(cfg.language, cfg.language), schema=schema_for_prompt(RubricDraft)
        ),
    )
    message = build_prompt(cfg, task)
    model_name = cfg.llm.settings()["model"]
    for attempt in range(1, max_attempts + 1):
        reply = await run_logged(agent, message, log)
        draft = None
        try:
            draft = parse_json_reply(reply, RubricDraft)
            rubric = _to_rubric(draft, task, model_name)
        except (ValueError, ValidationError) as e:
            error = str(e)
            log.log("rubric_draft_rejected", attempt=attempt, error=error)
            message = (
                f"Your rubric was rejected by the validator:\n{error}\n\n"
                f"{_points_hint(draft, task.points)}"
                f"Fix it and reply with the complete corrected JSON only. Remember: one criterion per Task block, "
                f"points from the task headings, total exactly {task.points:g}."
            )
            continue
        log.log("rubric_drafted", attempt=attempt, rubric=rubric)
        return rubric
    raise RubricDraftError(f"{task.id}: no valid rubric after {max_attempts} attempts (see audit log)")
