# Autograder (AutoGen multi-agent)

Grades the ITS 2026 Excel cornerstone tasks from `../_originals_backup` (the untouched submissions).
Python tools extract facts from the files; LLM agents only judge those facts against an approved rubric;
every step goes to `runs/<timestamp>/audit.jsonl`.

**How it works:** [docs/architecture.md](docs/architecture.md) has the agent schema (5 LLM agents and their roles,
how they communicate) and explains memory, the loop limits and token use.

## Setup
```bash
cd autograder
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env        # then paste your key from ollama.com → Settings → API keys
```

## Commands
```bash
.venv/bin/python main.py match      # which file counts for which task; ? ambiguous, ! wrong format, ✗ missing
.venv/bin/python main.py inspect workbook_overview "StudentA/Colonies_Student_A.xlsx"
.venv/bin/python main.py smoke      # checks the Ollama Cloud key, tool calling and structured output
.venv/bin/python -m pytest -q       # inspector + rubric tests (offline, no API key needed)
```

## Rubrics (agent drafts, you approve)
```bash
.venv/bin/python main.py draft-rubrics              # all tasks; or --task M2_Beehive
.venv/bin/python main.py show-rubric M2_Beehive     # readable view
.venv/bin/python main.py approve M2_Beehive         # shows it, asks y/N, records approval
.venv/bin/python main.py rubrics                    # status of all five
```
Drafts land in `rubrics/<task>.yaml` with `approved: false`. Edit the YAML freely (points must still add
up to the task total), then approve. Approval stores a content hash: editing an approved rubric voids
the approval. Approvals are logged permanently in `rubrics/audit.jsonl`; each drafting run's full agent
conversation is in `runs/rubrics-<timestamp>/audit.jsonl`. Your own grading policies go in
`config.yaml → tasks → grading_notes`; they are given to the agent and copied into the rubric.

## Grading (Grader + Reviewer)
```bash
.venv/bin/python main.py grade --student StudentA --task M1_Cornerstone2   # try one first
.venv/bin/python main.py grade                                          # everything
.venv/bin/python main.py grade --resume runs/grade-<timestamp>          # continue after an interruption
```
Per submission, a Grader collects evidence with the inspector tools and scores each criterion; a Reviewer
re-checks with its own tool calls and answers `VERDICT: APPROVED` or `VERDICT: REVISE` (max 3 rounds).
Code then validates the scores against the rubric (one score per criterion, correct max, evidence for
points). Missing submissions get 0 without calling the LLM. A result is flagged for your review when
the Reviewer did not approve, a score has low confidence, or the submission was ambiguous / wrong format.
Partial-credit decisions are passed on to later students of the same task, for consistency.
Output: `runs/grade-<ts>/results.jsonl` (one line per result, with file and rubric hashes) and `audit.jsonl`.

## Report, audit and feedback
```bash
.venv/bin/python main.py report runs/grade-<timestamp>            # with Auditor commentary + feedback prose
.venv/bin/python main.py report runs/grade-<timestamp> --no-llm   # code-only outputs
```
Writes into the run folder: `report.xlsx` (Обобщение with SUMIFS formulas, Разбивка по задачи with evidence,
Критерии и бележки, За преглед, Прозрачност), `review_queue.md`, `audit_findings.json`, `audit_summary.md`
and `feedback/<name>.md`. All numbers come from code; the LLM only writes the Auditor commentary and the
feedback prose. The audit checks that every number or quoted value cited as evidence appears in a logged
tool output, that the Grader used tools, and that a Reviewer approval was backed by its own tool calls.
Student names come from `students.yaml` (not in git, it holds real names: copy `students.example.yaml`). Tests that check real submissions read their paths from `tests/fixtures.local.yaml` (also local; see `tests/fixtures.example.yaml`) and are skipped without it.

## Web UI
```bash
.venv/bin/python main.py serve          # then open http://127.0.0.1:8765 (only reachable from this Mac)
```
- **Live**: start Draft rubrics / Grade / Build report for chosen tasks and students; watch every agent
  message, tool call (with arguments), tool result, reviewer verdict and validator rejection as it happens.
  The feed is the audit trail itself, streamed as it is written. One job at a time; Cancel keeps finished
  results, and a grading run can be continued with "Continue an earlier run".
- **Results**: student × task matrix per run, flags for items needing review, run statistics, report
  download, review queue and audit summary. Click a cell for scores, evidence, audit issues and the
  replayed agent trace.
- **Rubrics**: read rubrics and approve drafts (logged as "via web UI").
- **Submissions**: how files were matched to tasks.
The header dot shows whether the local model is installed, loaded or stuck.

## Status
- Done: config, submission matcher, Excel/PDF inspectors (incl. .xls, .csv, OCR of the scanned task PDFs),
  data models, LLM client factory, AutoGen tool registry, audit logger, RubricDesigner + approval gate,
  Grader/Reviewer loop with resume, audit checks, Auditor, Excel report, feedback, web UI.
- Next: calibrate against Финален_доклад_оценки.xlsx.

## Layout
`config.yaml` tasks, points and backend · `submission_overrides.yaml` manual file fixes ·
`tools/` deterministic inspectors · `audit/` JSONL trail · `models.py` rubric and score schemas · `llm.py` backends
