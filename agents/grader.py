"""Grader and Reviewer agents.

The Grader collects facts with the inspector tools and scores every rubric criterion with evidence.
The Reviewer independently re-checks the evidence with the same tools (it does not see the
Grader's tool calls, only its final scores) and replies with a verdict. They take turns in a
RoundRobinGroupChat until the Reviewer approves or the round limit is reached.
"""
from __future__ import annotations

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import FunctionalTermination
from autogen_agentchat.messages import TextMessage
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_core.models import ChatCompletionClient

from agents.common import schema_for_prompt
from models import GradeDraft, Rubric, Submission
from tools.registry import grading_tools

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


def _precedents(precedents: list[str]) -> str:
    if not precedents:
        return "None yet (this is the first graded submission for this task)."
    return "\n".join(f"- {p}" for p in precedents[-30:])


GRADER_SYSTEM = """You are Grader, a strict but fair teacher grading Microsoft Excel assignments.
You grade ONE student submission against an approved rubric.

{rubric}

How to work:
1. Start with workbook_overview (spreadsheets) or pdf_overview (PDFs) on the submitted file(s).
2. For every criterion, call the tools needed to collect the evidence its check method asks for.
   Look at real cells, formats and names. Never assume something is done without a tool result showing it.
3. Score each criterion from 0 to its max. Use partial credit only as the rubric allows.
4. `evidence`: concrete facts copied from tool results (sheet, cell, value, font, width...). No evidence, no points.
5. `reasoning`: one or two sentences linking the evidence to the points, in {language}.
6. `confidence`: "low" if the file cannot show the fact (e.g. CSV has no formatting) or the rubric is unclear.
7. If the Reviewer objects, re-check with tools, then either correct the score or explain why it stands.

Decisions already made for other students on this task (stay consistent with them):
{precedents}

Your final message in every turn must be ONLY a JSON object matching this schema, with exactly one score
per rubric criterion and max_points equal to the criterion's max:
{schema}"""


REVIEWER_SYSTEM = """You are Reviewer, a second examiner checking another teacher's grading of ONE Excel submission.
You cannot see the Grader's tool calls, only its scores. Verify them yourself with the tools.

{rubric}

Check that:
- every criterion has exactly one score, within its max, following the rubric's partial-credit rules;
- every awarded point is backed by evidence that you can confirm with a tool call (spot-check at least the
  criteria with partial or zero points and any claim that looks surprising);
- the same situation is scored the same way as for other students:
{precedents}

Reply in {language} or English, starting with exactly one of these lines:
{approved}
{revise}
After REVISE, list each disputed criterion id, what you found (with the tool fact), and the score you expect.
Do not repeat the whole grading. Approve when remaining differences are only wording."""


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
) -> tuple[RoundRobinGroupChat, AssistantAgent]:
    """Returns the team and the grader agent (kept for format repairs after the team run)."""
    lang = LANGUAGE_NAMES.get(language, language)
    rubric_text = format_rubric_for_agents(rubric)
    grader = AssistantAgent(
        "grader",
        model_client=grader_client,
        tools=grading_tools(),
        reflect_on_tool_use=True,
        max_tool_iterations=max_tool_iterations,
        system_message=GRADER_SYSTEM.format(
            rubric=rubric_text, language=lang, precedents=_precedents(precedents), schema=schema_for_prompt(GradeDraft)
        ),
    )
    reviewer = AssistantAgent(
        "reviewer",
        model_client=reviewer_client or grader_client,
        tools=grading_tools(),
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


def build_task_message(submission: Submission, expected_formats: list[str]) -> str:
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
    return "\n".join(lines)
