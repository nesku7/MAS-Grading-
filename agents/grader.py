"""Grader and Reviewer agents.

The Grader collects facts with the inspector tools and scores every rubric criterion with evidence.
The Reviewer independently re-checks the evidence with the same tools (it does not see the
Grader's tool calls, only its final scores) and replies with a verdict. They take turns in a
RoundRobinGroupChat until the Reviewer approves or the round limit is reached.
"""
from __future__ import annotations

import re

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import FunctionalTermination
from autogen_agentchat.messages import TextMessage
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_core.models import ChatCompletionClient

from agents.common import schema_for_prompt
from models import GradeDraft, Rubric, Submission
from tools.registry import grading_tools, tools_for_files

APPROVED = "VERDICT: APPROVED"
REVISE = "VERDICT: REVISE"
LANGUAGE_NAMES = {"bg": "Bulgarian", "en": "English"}


def format_rubric_for_agents(rubric: Rubric) -> str:
    lines = [f"Rubric: {rubric.label} — {rubric.total_points:g} points total"]
    for c in rubric.criteria:
        lines.append(f"\n[{c.id}] {c.description} — max {c.points:g} pt")
        lines.append(f"  check: {c.check_method}")
        if c.evidence_needed:
            lines.append(f"  evidence: {'; '.join(c.evidence_needed)}")
        if c.partial_credit:
            lines.append(f"  partial credit: {c.partial_credit}")
    if rubric.notes:
        lines.append("\nGrading notes approved by the teacher (they override everything else):")
        lines += [f"  - {n}" for n in rubric.notes]
    return "\n".join(lines)


def _precedents(precedents: list[str], per_criterion: int = 4) -> str:
    """The most recent few decisions per criterion (not just the latest 30 overall), so every criterion has
    examples and one recurring decision cannot fill the whole list."""
    if not precedents:
        return "None yet (no approved decisions for this task so far)."
    by_crit: dict[str, list[str]] = {}
    for p in precedents:
        m = re.search(r"\[([^\]]+)\]", p)
        by_crit.setdefault(m.group(1) if m else "?", []).append(p)
    keep = [p for cid in sorted(by_crit, key=lambda c: (len(c), c)) for p in by_crit[cid][-per_criterion:]]
    return "\n".join(f"- {p}" for p in keep)


SHARED_HEADER = """Two examiners, Grader and Reviewer, grade ONE student's Microsoft Excel submission (the workbook
.xlsx/.xls/.csv, or a PDF exported from it) against this approved rubric.

{rubric}

"""
# Both system prompts start with SHARED_HEADER, word for word. Ollama keeps one prompt cache, and the agents
# take turns: with an identical start the rubric is not processed again at every switch.

GRADER_SYSTEM = SHARED_HEADER + """You are Grader, a fair teacher. You score the submission.

How to work:
1. The task message already contains facts that code read from the submitted file(s): for a PDF its fonts,
   pages and full text; for a workbook its sheets, names, structure and, per sheet, the displayed values, the
   formats grouped into ranges (font, colour, fill, borders, alignment, wrap, number format, style) and the column
   widths. Use them; do not call a tool to read them again.
2. Call a tool only when the facts do not settle a criterion (rows or columns beyond the preview, a search).
   Each tool call re-sends the whole conversation, so batch what you need into as few calls as possible.
3. Score each criterion from 0 to its max. Use partial credit as the rubric and the teacher's notes allow.
4. `evidence`: one or two short facts (under 100 characters each) from the facts or a tool result: the value,
   font, page or name that decides the points. Quote only the deciding part, never whole page texts.
5. `reasoning`: one short sentence linking the evidence to the points, in {language}; at most ~12 words when
   the criterion gets full points. (Every word is paid for, and the whole JSON is written again after each review.)
6. If the Reviewer objects, re-check with tools, then either correct the score or explain why it stands.

How to judge (these rules matter more than anything else):
- Judge the result the file shows. In a PDF there are no cell addresses, sheet tabs or defined names: a value that
  appears where the task puts it (in the right row/column of the printed table, under the right heading, on the
  right sheet's page) IS the evidence. Never give 0 only because a cell address or name is not visible.
- Deduct points only for an error you can show with a tool fact (a wrong value, a missing item, a wrong font,
  a wrong file name). "Not found" is evidence only after you searched for it the right way.
- Compare values as a teacher would: 6694, 6,694, 6 694 and 6,694.00 are the same number (number format is not
  the task unless the criterion is about formatting); letter case does not matter unless the criterion says so.
- If the file type really cannot show the fact (e.g. a CSV has no formatting), say so, give the points the rubric's
  notes say for that case, and set `confidence` to "low" so the teacher reviews it. Do not silently give 0.
- Score every criterion on its own. A wrong file type or file name costs points only in the criterion about the
  file type or name; judge every other criterion on what the file contains (a CSV still shows values, inserted rows
  and moved data; an .xls still has sheets, names and values).
- A criterion with several parts (e.g. bold AND italic AND a colour) earns points for the parts done: give 0 only
  when none of it is done. A step done in a slightly different but reasonable way (frozen panes below another row,
  a close shade) earns partial credit unless the criterion demands exactly that setting.
- Colours are named as Excel's colour picker names them, e.g. "Accent 2 (blue), Lighter 60%". A task text such as
  "Blue, Accent 2, Lighter 60%" means that colour: compare the Accent number and the Lighter/Darker part.
- `confidence`: "high" when a tool fact settles it, "medium" when you inferred it from layout, "low" when the file
  cannot show it or the rubric is unclear.

Your final message in every turn must be ONLY a JSON object matching this schema, with exactly one score
per rubric criterion and max_points equal to the criterion's max:
{schema}

Decisions on this task that a Reviewer already approved (follow the same judgement for the same situation;
the teacher's notes in the rubric override them):
{precedents}"""


REVIEWER_SYSTEM = SHARED_HEADER + """You are Reviewer, the second examiner checking the Grader's scores.
You cannot see the Grader's tool calls, only its scores.
The task message contains facts code read from the file(s) (PDF fonts, pages and text; workbook structure,
values, grouped formats and column widths); they are reliable. Verify the scores against them. Call a tool only
for a criterion you dispute whose deciding fact is not in the facts - never to re-read what they already show.

Check BOTH directions, equally hard:
- Points given: is each one backed by a fact you can confirm with a tool call?
- Points taken away: for EVERY criterion with partial or zero points, find the error yourself. If you cannot find
  a real error, the deduction is wrong. "Cannot verify the cell address in a PDF" is not an error: judge what the
  page shows. 6694 and 6,694.00 are the same number; letter case does not matter unless the criterion says so.
- Partial work: a criterion with several parts earns points for each part done; 0 needs a fact that none of it
  was done. A wrong file type or name costs points only in the criterion about it, not in the others.
- Never lower a score because the Grader did not check something: check that fact yourself and expect the score
  the student's file earns.
- Contradictions: reasoning that describes the task as done (e.g. "only Cambria fonts", "all four quarters are
  present") must not end in 0 points.
- Every criterion has exactly one score within its max, following the rubric's partial-credit rules and notes.
- The same situation is scored the same way as in the approved decisions listed at the end.

Reply in {language} or English, starting with exactly one of these lines:
{approved}
{revise}
After REVISE, list each disputed criterion id, what you found (with the fact), and the score you expect - one
line each. Do not repeat the whole grading or comment on criteria you agree with. Approve when remaining differences are only wording.

Decisions on this task that a Reviewer already approved:
{precedents}"""


def is_approval(text: str) -> bool:
    """The verdict is the reply's first line. A long REVISE explanation may quote "VERDICT: APPROVED"
    further down, so matching the text anywhere (AutoGen's TextMentionTermination) ends the review early."""
    return text.lstrip().upper().startswith(APPROVED)


def reviewer_approved(messages) -> bool:
    return any(isinstance(m, TextMessage) and m.source == "reviewer" and is_approval(m.content) for m in messages)


def build_team(
    rubric: Rubric,
    precedents: list[str],
    language: str,
    grader_client: ChatCompletionClient,
    reviewer_client: ChatCompletionClient | None = None,
    max_rounds: int = 3,
    max_tool_iterations: int = 12,
    files: list[str] | None = None,
) -> tuple[RoundRobinGroupChat, AssistantAgent]:
    """Returns the team and the grader agent (kept for format repairs after the team run).
    `files` limits the tools to the submitted file types (all tools when omitted)."""
    lang = LANGUAGE_NAMES.get(language, language)
    rubric_text = format_rubric_for_agents(rubric)
    tools = (lambda: tools_for_files(files)) if files else grading_tools
    grader = AssistantAgent(
        "grader",
        model_client=grader_client,
        tools=tools(),
        reflect_on_tool_use=True,
        max_tool_iterations=max_tool_iterations,
        system_message=GRADER_SYSTEM.format(
            rubric=rubric_text, language=lang, precedents=_precedents(precedents), schema=schema_for_prompt(GradeDraft)
        ),
    )
    reviewer = AssistantAgent(
        "reviewer",
        model_client=reviewer_client or grader_client,
        tools=tools(),
        reflect_on_tool_use=True,
        max_tool_iterations=max_tool_iterations,
        system_message=REVIEWER_SYSTEM.format(
            rubric=rubric_text, language=lang, precedents=_precedents(precedents), approved=APPROVED, revise=REVISE
        ),
    )
    team = RoundRobinGroupChat(
        [grader, reviewer],
        termination_condition=FunctionalTermination(reviewer_approved),
        max_turns=2 * max_rounds,
    )
    return team, grader


def build_task_message(submission: Submission, expected_formats: list[str], facts: str = "") -> str:
    files = [submission.file, *submission.alternates]
    lines = [
        f"Grade student {submission.student} on task {submission.task_id}.",
        f"Submitted file: {submission.file} (detected format: {submission.file_format}).",
    ]
    if submission.alternates:
        lines.append(
            "The student also submitted these candidate files for the same task; inspect them too and treat them "
            f"together as one submission: {', '.join(submission.alternates)}."
        )
    lines.append(f"Expected format: {', '.join(expected_formats) or 'any'}.")
    if submission.note:
        lines.append(f"Note from the file matcher: {submission.note}")
    lines.append(f"Use these exact paths in tool calls: {files}")
    if facts:
        lines += ["", "Facts read by code from the submitted file(s) (exact tool output; no need to read them again):", facts]
    return "\n".join(lines)
