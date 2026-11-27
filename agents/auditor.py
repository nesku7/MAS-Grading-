"""Auditor: reads the deterministic audit findings and writes a short narrative for the teacher.

The facts (counts, ungrounded evidence, failures, score distributions) are computed by
audit/checks.py and written into audit_summary.md by code first. The LLM adds an interpretation
below them, clearly labelled, and may not change any number.
"""
from __future__ import annotations

import json

from autogen_agentchat.agents import AssistantAgent
from autogen_core.models import ChatCompletionClient

from agents.common import run_logged
from audit.checks import AuditFindings
from audit.logger import BoundLogger
from config import Config
from models import Rubric

SYSTEM = """You are Auditor, responsible for the transparency and reliability of an automated grading run.
You receive machine-computed audit facts. You did not grade anything yourself.
Write a concise report for the teacher in {language} (Markdown, max ~400 words) with these sections:
1. Overall reliability: can these grades be trusted, and why (use the facts given).
2. Criteria that need attention: criteria with unusual score distributions, frequent reviewer
   disagreement or ungrounded evidence; say whether the rubric wording may be the cause.
3. What the teacher should check by hand first (most important items, by student and task).
4. Suggested rubric clarifications for the next run, if any.
Only use the facts given. Never invent numbers or students. If the facts show no problems, say so briefly."""

LANGUAGE_NAMES = {"bg": "Bulgarian", "en": "English"}


def facts_markdown(cfg: Config, findings: AuditFindings, rubrics: dict[str, Rubric], run_info: dict) -> str:
    names = cfg.student_names()
    t = findings.totals
    lines = [
        f"# Audit summary — run {run_info.get('run_id')}", "",
        f"Model: {run_info.get('model')}", "",
        "## Facts (computed by code)", "",
        f"- Results: {t['results']} ({t['llm_graded']} graded by the agents, the rest had no submission)",
        f"- Reviewer approved: {t['reviewer_approved']} of {t['llm_graded']}",
        f"- Tool calls: {t['grader_tool_calls']} by Grader, {t['reviewer_tool_calls']} by Reviewer",
        f"- Evidence items checked against tool output: {t['evidence_checked']}, not found: {t['evidence_ungrounded']}",
        f"- Failed gradings: {t['failed']}",
        f"- Results needing review: {t['needs_review']}",
        f"- Tokens: {t['prompt_tokens']} in / {t['completion_tokens']} out",
        "", "## Score distribution per criterion", "",
    ]
    for tid, crits in findings.criterion_stats.items():
        desc = {c.id: c.description for c in rubrics[tid].criteria} if tid in rubrics else {}
        lines.append(f"**{cfg.task(tid).label}**")
        for cid, s in crits.items():
            dist = ", ".join(f"{k} pt × {v}" for k, v in s["distribution"].items())
            lines.append(f"- {cid} {desc.get(cid, '')} (max {s['max']:g}): mean {s['mean']:g}; {dist}")
        lines.append("")
    serious = [i for i in findings.issues if i.severity != "info"]
    lines += ["## Issues", ""]
    lines += [f"- [{i.severity}] {names.get(i.student, i.student)} / {i.task_id}: {i.message}" for i in serious] or ["- none"]
    return "\n".join(lines) + "\n"


async def write_audit_summary(
    cfg: Config,
    findings: AuditFindings,
    rubrics: dict[str, Rubric],
    run_info: dict,
    log: BoundLogger,
    client: ChatCompletionClient | None,
) -> str:
    facts = facts_markdown(cfg, findings, rubrics, run_info)
    if client is None:
        return facts
    agent = AssistantAgent(
        "auditor", model_client=client,
        system_message=SYSTEM.format(language=LANGUAGE_NAMES.get(cfg.language, cfg.language)),
    )
    reasons = json.dumps(
        [{"student": i.student, "task": i.task_id, "severity": i.severity, "issue": i.message} for i in findings.issues],
        ensure_ascii=False,
    )
    comment = await run_logged(agent, f"{facts}\n\nAll issues as JSON:\n{reasons}", log)
    log.log("audit_summary_written", llm_used=True)
    return facts + "\n## Auditor commentary (LLM, interpretation of the facts above)\n\n" + comment.strip() + "\n"
