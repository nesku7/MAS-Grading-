"""FeedbackWriter: per-student feedback in Bulgarian.

Code writes the header and the points table; the LLM only writes the prose comment, from the
structured results. So the numbers in a feedback file can never differ from the report.
With use_llm=False the comment is assembled from the graders' reasoning instead.
"""
from __future__ import annotations

from autogen_agentchat.agents import AssistantAgent
from autogen_core.models import ChatCompletionClient

from agents.common import run_logged
from audit.logger import BoundLogger
from config import Config
from models import Rubric, TaskResult

SYSTEM = """You are FeedbackWriter, a kind and precise Excel teacher writing to one student in Bulgarian.
You receive the student's graded results (points per criterion with the grader's reasoning).
Write 120-250 words of feedback in Bulgarian, addressed to the student ("ти"):
- one or two sentences on what was done well;
- for each criterion with lost points: what was missing and how to do it in Excel (menu path or shortcut);
- a short encouraging closing sentence.
Do not repeat the points table and do not state any totals or numbers of points; they are shown separately.
Do not invent problems that are not in the results. Plain Markdown, no headings."""


def _table(cfg: Config, student: str, results: list[TaskResult], rubrics: dict[str, Rubric]) -> list[str]:
    lines = ["| Задание | Точки |", "|---|---|"]
    total = got = 0.0
    for t in cfg.tasks:
        r = next((x for x in results if x.task_id == t.id), None)
        if r is None:
            lines.append(f"| {t.label} | не е оценено |")
            continue
        lines.append(f"| {t.label} | {r.points:g} / {r.max_points:g} |")
        total += r.max_points
        got += r.points
    lines.append(f"| **Общо** | **{got:g} / {total:g}** |")
    return lines


def _lost_points(results: list[TaskResult], rubrics: dict[str, Rubric]) -> list[str]:
    out = []
    for r in results:
        desc = {c.id: c.description for c in rubrics[r.task_id].criteria} if r.task_id in rubrics else {}
        for s in r.scores:
            if s.points < s.max_points:
                out.append(f"- {desc.get(s.criterion_id, s.criterion_id)} ({s.points:g}/{s.max_points:g}): {s.reasoning}")
    return out


def results_brief(cfg: Config, results: list[TaskResult], rubrics: dict[str, Rubric]) -> str:
    parts = []
    for r in results:
        rb = rubrics.get(r.task_id)
        desc = {c.id: c.description for c in rb.criteria} if rb else {}
        parts.append(f"## {cfg.task(r.task_id).label}")
        for s in r.scores:
            parts.append(f"- {desc.get(s.criterion_id, s.criterion_id)}: {s.points:g}/{s.max_points:g}. {s.reasoning}")
    return "\n".join(parts)


async def write_feedback(
    cfg: Config,
    student: str,
    results: list[TaskResult],
    rubrics: dict[str, Rubric],
    log: BoundLogger,
    client: ChatCompletionClient | None,
) -> str:
    name = cfg.display_name(student)
    head = [f"# Обратна връзка – {name}", "", *_table(cfg, student, results, rubrics), ""]
    if client is not None:
        agent = AssistantAgent("feedback_writer", model_client=client, system_message=SYSTEM)
        comment = (await run_logged(agent, f"Student: {name}\n\n{results_brief(cfg, results, rubrics)}", log)).strip()
        head += ["## Коментар", "", comment, ""]
    lost = _lost_points(results, rubrics)
    head += ["## Къде бяха загубени точки", ""] + (lost or ["Няма загубени точки. Отлична работа!"])
    text = "\n".join(head) + "\n"
    log.log("feedback_written", chars=len(text), llm_used=client is not None)
    return text
