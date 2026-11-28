# Architecture: agents, roles and how they communicate

The system has **five LLM agents**. Code sits between them and makes every decision that must be exact:
it validates, counts, logs, stops conversations and writes the report. The teacher approves the rubrics
and has the last word on every flagged grade.

## Schema

```mermaid
flowchart TB
    classDef llm fill:#e8eefc,stroke:#2f5bd3,color:#1d2330
    classDef code fill:#eef1f5,stroke:#677084,color:#1d2330
    classDef human fill:#e5f5ec,stroke:#1d8a4e,color:#1d2330
    classDef store fill:#fdf1dc,stroke:#a86200,color:#1d2330

    subgraph P1["① Rubrics — once per task"]
        direction LR
        PDF[("Task PDF<br/>+ points")]:::store
        RD["RubricDesigner<br/><i>LLM</i>"]:::llm
        RV{"Validator<br/><i>code</i>"}:::code
        T1(["Teacher<br/>approves"]):::human
        RUB[("Approved rubric<br/>+ grading policies")]:::store
        PDF --> RD -->|"draft (JSON)"| RV
        RV -->|"points ≠ total →<br/>retry, ≤ 3 attempts"| RD
        RV -->|"valid draft"| T1 -->|"approve (hash)"| RUB
    end

    subgraph P2["② Grading — every student × task"]
        direction LR
        ORC["Orchestrator<br/><i>code loop</i>"]:::code
        SUB[("Student file")]:::store
        G["Grader<br/><i>LLM</i>"]:::llm
        R["Reviewer<br/><i>LLM</i>"]:::llm
        TOOLS["Inspector tools<br/><i>10 Python tools</i>"]:::code
        VAL{"Validator<br/><i>code</i>"}:::code
        RES[("results.jsonl")]:::store
        ORC -->|"submission + rubric<br/>+ precedents"| G
        SUB -.-> TOOLS
        G <-->|"tool calls ⇄ facts<br/>≤ 12 per turn"| TOOLS
        R <-->|"own checks<br/>≤ 12 per turn"| TOOLS
        G -->|"proposed scores<br/>+ evidence"| R
        R -->|"REVISE<br/>≤ 3 rounds"| G
        R -->|"APPROVED"| VAL
        VAL -->|"invalid JSON →<br/>repair, ≤ 2"| G
        VAL -->|"saved; flagged if not approved,<br/>low confidence, wrong format"| RES
    end

    subgraph P3["③ Report — once per run"]
        direction LR
        CHK["Audit checks<br/><i>code</i>"]:::code
        AUD["Auditor<br/><i>LLM</i>"]:::llm
        FW["FeedbackWriter<br/><i>LLM</i>"]:::llm
        REP["Report builder<br/><i>code</i>"]:::code
        OUT[("report.xlsx · review queue<br/>audit summary · feedback/*.md")]:::store
        CHK -->|"facts"| AUD -->|"commentary"| REP
        FW -->|"feedback text"| REP
        CHK --> REP --> OUT
    end

    T2(["Teacher<br/>reviews: approve /<br/>change points"]):::human
    LOG[("audit.jsonl<br/>every message, tool call,<br/>model call, decision")]:::store

    RUB --> ORC
    RES --> CHK
    RES --> FW
    OUT --> T2
    T2 -->|"teacher_reviews.jsonl"| REP
    P1 -.-> LOG
    P2 -.-> LOG
    P3 -.-> LOG
```

Legend: blue = LLM agent, grey = code (no model), green = the teacher, orange = data on disk.
Dotted arrows: everything is written to the audit trail by code, not reported by the agents themselves.

## Roles

| Component | Kind | Input | Output | Can change points? |
|---|---|---|---|---|
| **RubricDesigner** | LLM agent | Task PDF text (OCR), points per task, teacher's policies | Draft rubric: criteria, points, check method, evidence needed | – (drafts only; the teacher approves) |
| **Grader** | LLM agent | Submission, approved rubric, precedents | Score per criterion with evidence, reasoning, confidence | Yes, proposes them |
| **Reviewer** | LLM agent | The Grader's scores, the same file and tools | `VERDICT: APPROVED` or `VERDICT: REVISE` + objection | Indirectly: a REVISE makes the Grader change them |
| **Auditor** | LLM agent | Audit facts computed by code | Commentary in `audit_summary.md` | No |
| **FeedbackWriter** | LLM agent | A student's final scores and reasons | The "Коментар" part of the student's feedback | No |
| Orchestrator | code | Approved rubrics, matched submissions | One Grader+Reviewer conversation per submission, task by task | No |
| Inspector tools | code | Excel/PDF files (read-only, sandboxed) | Facts: cell values and formulas, fonts, widths, PDF text and fonts… | No |
| Validator | code | Rubric drafts and grading replies | Accept, or send back with the exact error | No (rejects invalid output) |
| Audit checks / report builder | code | `audit.jsonl`, `results.jsonl`, teacher reviews | Review queue, `report.xlsx` (formulas), feedback tables | No |
| **Teacher** | human | Drafts, flagged results | Approves rubrics; approves or changes grades | Yes, the final word |

## Reviewer vs Auditor

The Reviewer checks **one grade while it is being made**; the Auditor looks at **the whole run afterwards**.

- The **Reviewer** opens the student's file with the same tools as the Grader and verifies the facts on its own.
  It answers APPROVED, which sends the scores to the Validator, or REVISE, which sends them back to the Grader. That changes points.
- The **Auditor** never opens a student file and never changes a score. Its facts are computed by code from the
  audit trail:
  - the Grader made no tool calls
  - cited evidence appears in no tool output
  - the Reviewer approved without checking
  - tool errors, low confidence, unresolved disagreements, failed submissions
  - per-criterion statistics

  The model only adds a commentary, and the summary labels "Facts (computed by code)" and "Auditor commentary (LLM)" separately.

## Memory: does the system learn?

- **No learning.** The model's weights never change, and nothing is fine-tuned.
- **Within a run:** the last 30 partial-credit decisions for the same task ("precedents") are put into the prompts for
  later students, so similar work gets similar points. Tasks are graded one after another (task-major order) for this
  reason. A resumed run rebuilds the precedents from `results.jsonl`.
- **Each submission starts a fresh conversation.** No chat history carries over from one student to the next.
- **Across runs:** only what the teacher made persistent, i.e. the approved rubrics, their notes and the grading
  policies in `config.yaml`. Teacher reviews are stored in `runs/<run>/teacher_reviews.jsonl` and used in the report,
  but are not yet shown to the agents in later runs.

## How endless loops are prevented

Code ends every conversation; no agent decides when to stop:

| Loop | Limit | What happens at the limit |
|---|---|---|
| RubricDesigner ↔ Validator | 3 attempts | Task reported as failed; no rubric is saved |
| Grader ↔ Reviewer | 3 rounds (`max_turns = 6`); ends early only on a reply that **starts** with `VERDICT: APPROVED` | Last scores kept, flagged "Reviewer did not approve" for the teacher |
| Agent ↔ tools | 12 tool calls per agent turn | The agent must answer with what it has |
| Invalid scores JSON → Grader | 2 repair attempts | Submission skipped and logged; the run continues |
| One model reply | 6,144 output tokens, 300 s | Long reply is cut off and marked; a call that gets no answer stops the run with a "resume" hint |
| The run itself | Each submission graded once (task × student loop); a resumed run skips finished ones | – |

Anything unresolved is **flagged for the teacher** instead of being retried.

## Tokens

- **Measured on every model call:** prompt and output tokens, seconds, and why the reply ended (`model_call_finished` in
  `audit.jsonl`). The Live tab's step log shows each call, and the totals per submission appear in the results and
  in the report's *Прозрачност* sheet.
- **Kept down by design:**
  - tools return compact facts instead of whole files
  - a fresh conversation for each submission
  - precedents capped at 30
  - no model call for a missing file
  - every reply capped at 6,144 tokens
  - the round and tool-call limits above
- **No budget:** there is no token budget yet; a long conversation is limited only by the round and tool limits.
- **Example:** the Cornerstone_Starter run (17 submissions) took 258 model calls, 1.46 M prompt and 91 k output tokens,
  and about 46 minutes of model time with a local `qwen3.5:9b` model. Locally the cost is time, not money. Most prompt
  tokens come from re-sending the growing conversation on each call.

## Audit trail

Every step is appended to `runs/<run>/audit.jsonl` by code: each agent message, tool call and result, model call
(with tokens and duration), validator rejection, final score and teacher decision. The UI's Live tab, the step log
CSV export and the report are all built from this file, so what you see is exactly what happened.
