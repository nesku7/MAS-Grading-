"""Excel report in the layout of Финален_доклад_оценки.xlsx, written by code only (no LLM numbers).

Sheets:
  Обобщение          one row per student; task, module and total columns are SUMIFS formulas over the breakdown
  Разбивка по задачи one row per criterion, with points, note, evidence, confidence and review status
  Критерии и бележки rubric notes and hashes, run details, file-matching notes
  За преглед         the review queue
  Прозрачност        per-result audit facts: tool calls, rounds, grounding checks, tokens
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from audit.checks import AuditFindings
from config import Config
from models import Rubric, Submission, TaskResult

HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
HEADER_FONT = Font(bold=True, color="FFFFFF")
TOTAL_FILL = PatternFill("solid", fgColor="DDEBF7")
FLAG_FILL = PatternFill("solid", fgColor="FCE4D6")
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
WRAP_TOP = Alignment(wrap_text=True, vertical="top")

BREAKDOWN = "Разбивка по задачи"


def _header(ws, headers: list[str], widths: list[float]) -> None:
    ws.append(headers)
    for i, w in enumerate(widths, start=1):
        c = ws.cell(row=1, column=i)
        c.fill, c.font, c.border = HEADER_FILL, HEADER_FONT, BORDER
        c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.row_dimensions[1].height = 32


def build_report(
    cfg: Config,
    results: list[TaskResult],
    rubrics: dict[str, Rubric],
    submissions: list[Submission],
    findings: AuditFindings,
    out_path: Path,
    run_info: dict,
) -> Path:
    names = cfg.student_names()
    students = sorted({r.student for r in results} | {i.student for i in findings.issues if i.student},
                      key=lambda s: names.get(s, s))
    by_key = {(r.student, r.task_id): r for r in results}
    subs = {(s.student, s.task_id): s for s in submissions}
    flagged = {(i.student, i.task_id) for i in findings.issues if i.severity in ("high", "medium")}
    crit_desc = {(tid, c.id): c.description for tid, rb in rubrics.items() for c in rb.criteria}

    wb = Workbook()
    summary = wb.active
    summary.title = "Обобщение"
    breakdown = wb.create_sheet(BREAKDOWN)

    # ---------------- breakdown
    _header(breakdown, ["Студент", "Модул", "Файл (задание)", "Предаден файл", "Задача", "Точки", "Макс.", "Бележка",
                        "Доказателства", "Увереност", "Reviewer", "За преглед", "Преподавател"],
            [22, 7, 30, 38, 40, 7, 7, 60, 60, 10, 10, 10, 30])
    breakdown.freeze_panes = "A2"
    for st in students:
        for t in cfg.tasks:
            r = by_key.get((st, t.id))
            sub = subs.get((st, t.id))
            files = "— не е предаден —"
            if sub and sub.file:
                files = "; ".join(f.split("/", 1)[1] for f in [sub.file, *sub.alternates])
            if r is None:
                breakdown.append([names.get(st, st), t.module, t.label, files, "— не е оценено —", 0, t.points,
                                  "Няма резултат в този прогон", None, None, None, "Да"])
                for c in breakdown[breakdown.max_row]:
                    c.fill = FLAG_FILL
                continue
            first = breakdown.max_row + 1
            tr_rev = r.teacher_review
            changed = {c.criterion_id: c for c in (tr_rev.changes if tr_rev else [])}
            for s in r.scores:
                note = s.reasoning if s.points < s.max_points else None
                ch = changed.get(s.criterion_id)
                teacher = None
                if ch:
                    teacher = f"променено от преподавателя: {ch.ai_points:g} → {ch.teacher_points:g}" + (f" ({ch.note})" if ch.note else "")
                    note = ch.note or note
                elif tr_rev:
                    teacher = "одобрено от преподавателя" if tr_rev.decision == "approved" else "без промяна"
                breakdown.append([
                    names.get(st, st), t.module, t.label, files, crit_desc.get((t.id, s.criterion_id), s.criterion_id),
                    s.points, s.max_points, note, "\n".join(s.evidence), s.confidence,
                    "одобрено" if r.reviewer_approved else "НЕ", "Да" if (st, t.id) in flagged else None, teacher,
                ])
                row = breakdown[breakdown.max_row]
                for c in row:
                    c.alignment, c.border = WRAP_TOP, BORDER
                if (st, t.id) in flagged:
                    row[11].fill = FLAG_FILL
            last = breakdown.max_row
            breakdown.append([names.get(st, st), t.module, f"{t.label} – ОБЩО", None, None,
                              f"=SUM(F{first}:F{last})", f"=SUM(G{first}:G{last})"])
            for c in breakdown[breakdown.max_row]:
                c.font, c.fill, c.border = Font(bold=True), TOTAL_FILL, BORDER

    # ---------------- summary (formulas over the breakdown, like the manual report)
    headers, widths, cols = ["Студент"], [24], []
    modules: dict[int, list[str]] = defaultdict(list)
    for t in cfg.tasks:
        modules[t.module].append(t.id)
    col = 2
    module_cols: dict[int, str] = {}
    task_col: dict[str, str] = {}
    for m in sorted(modules):
        for tid in modules[m]:
            t = cfg.task(tid)
            headers.append(f"{t.short or t.label}\n(/{t.points:g})")
            widths.append(12)
            task_col[tid] = get_column_letter(col)
            cols.append(("task", tid))
            col += 1
        if len(modules[m]) > 1:
            pts = sum(cfg.task(tid).points for tid in modules[m])
            headers.append(f"Модул {m}\n(/{pts:g})")
            widths.append(11)
            module_cols[m] = get_column_letter(col)
            cols.append(("module", m))
            col += 1
    headers += [f"ОБЩО\n(/{cfg.total_points:g})", "%", "За преглед"]
    widths += [11, 8, 11]
    _header(summary, headers, widths)
    summary.freeze_panes = "B2"

    total_col = get_column_letter(len(headers) - 2)
    pct_col = get_column_letter(len(headers) - 1)
    for i, st in enumerate(students, start=2):
        row: list = [names.get(st, st)]
        for kind, ref in cols:
            if kind == "task":
                label = cfg.task(ref).label
                row.append(f"=SUMIFS('{BREAKDOWN}'!$F:$F,'{BREAKDOWN}'!$A:$A,$A{i},'{BREAKDOWN}'!$C:$C,\"{label}\")")
            else:
                row.append("=" + "+".join(f"{task_col[tid]}{i}" for tid in modules[ref]))
        parts = [module_cols[m] if m in module_cols else task_col[modules[m][0]] for m in sorted(modules)]
        row.append("=" + "+".join(f"{p}{i}" for p in parts))
        row.append(f"={total_col}{i}/{cfg.total_points:g}")
        n_flag = sum((st, t.id) in flagged for t in cfg.tasks)
        row.append(n_flag or None)
        summary.append(row)
        summary[f"{pct_col}{i}"].number_format = "0%"
        for c in summary[i]:
            c.border = BORDER
        if n_flag:
            summary.cell(row=i, column=len(headers)).fill = FLAG_FILL
    avg_row = len(students) + 2
    summary.append(["Средно"] + [f"=AVERAGE({get_column_letter(c)}2:{get_column_letter(c)}{avg_row - 1})"
                                 for c in range(2, len(headers))])
    for c in summary[avg_row]:
        c.font, c.fill, c.border = Font(bold=True), TOTAL_FILL, BORDER
        if c.column > 1:
            c.number_format = "0.0"
    summary[f"{pct_col}{avg_row}"].number_format = "0%"

    # ---------------- criteria & notes
    notes = wb.create_sheet("Критерии и бележки")
    notes.column_dimensions["A"].width = 140
    lines = ["Критерии и решения при оценяването", ""]
    lines.append(f"Прогон: {run_info.get('run_id')} · модел: {run_info.get('model')} · отчет: {datetime.now():%Y-%m-%d %H:%M}")
    lines.append(f"Максимум точки: " + ", ".join(f"{t.short or t.label} = {t.points:g}" for t in cfg.tasks)
                 + f". Общо {cfg.total_points:g}.")
    lines.append("Оценките са дадени от агент Grader и проверени от агент Reviewer по одобрени от преподавателя рубрики;"
                 " всяка точка има доказателство от автоматичен анализ на файла (лист Разбивка, колона I).")
    lines.append("")
    for t in cfg.tasks:
        rb = rubrics.get(t.id)
        if rb is None:
            continue
        stale = {r.rubric_hash for r in results if r.task_id == t.id} - {rb.approved_hash}
        lines.append(f"{t.label}: рубрика {rb.approved_hash}, одобрена {rb.approved_at:%Y-%m-%d}"
                     + (f"  ⚠ част от резултатите са с друга версия: {', '.join(sorted(map(str, stale)))}" if stale else ""))
        lines += [f"   • {n}" for n in rb.notes]
    matcher = [s for s in submissions if s.status.value != "ok" and s.student in students]
    if matcher:
        lines += ["", "Бележки за предадените файлове:"]
        lines += [f"   • {names.get(s.student, s.student)} – {cfg.task(s.task_id).label}: {s.status.value}. {s.note or ''}"
                  for s in matcher]
    for line in lines:
        notes.append([line])
        notes.cell(row=notes.max_row, column=1).alignment = Alignment(wrap_text=True)
    notes["A1"].font = Font(bold=True, size=14)

    # ---------------- review queue
    queue = wb.create_sheet("За преглед")
    _header(queue, ["Студент", "Задача", "Сериозност", "Причина"], [24, 30, 12, 110])
    order = {"high": 0, "medium": 1, "info": 2}
    for i in sorted(findings.issues, key=lambda i: (order[i.severity], names.get(i.student, i.student or ""), i.task_id or "")):
        queue.append([names.get(i.student, i.student), cfg.task(i.task_id).label if i.task_id else None,
                      {"high": "висока", "medium": "средна", "info": "инфо"}[i.severity], i.message])
        for c in queue[queue.max_row]:
            c.alignment, c.border = WRAP_TOP, BORDER
        if i.severity == "high":
            queue.cell(row=queue.max_row, column=3).fill = FLAG_FILL
    queue.freeze_panes = "A2"

    # ---------------- transparency
    tr = wb.create_sheet("Прозрачност")
    _header(tr, ["Студент", "Задача", "Точки", "Макс.", "Tool calls Grader", "Tool calls Reviewer", "Грешки в tools",
                 "Кръгове", "Reviewer", "Проверени доказателства", "Непотвърдени", "Tokens (in/out)", "SHA-256 на файла",
                 "Преподавател"],
            [22, 28, 7, 7, 10, 10, 9, 8, 10, 12, 11, 16, 20, 34])
    sha = {(r.student, r.task_id): ", ".join(h[:12] for h in r.files_sha256.values()) for r in results}
    teacher_col = {}
    for r in results:
        if r.teacher_review:
            tv = r.teacher_review
            teacher_col[(r.student, r.task_id)] = (
                f"{tv.reviewed_at:%Y-%m-%d %H:%M} " + ("одобрено" if tv.decision == "approved" else
                "променено (AI " + f"{tv.ai_points:g} → {r.points:g}): " + ", ".join(f"{c.criterion_id} {c.ai_points:g}→{c.teacher_points:g}" for c in tv.changes))
                + (f"; {tv.comment}" if tv.comment else ""))
    for a in sorted(findings.results, key=lambda a: (names.get(a.student, a.student), a.task_id)):
        tr.append([names.get(a.student, a.student), cfg.task(a.task_id).label, a.points, a.max_points,
                   a.grader_tool_calls, a.reviewer_tool_calls, a.tool_errors, a.review_rounds,
                   "одобрено" if a.reviewer_approved else ("—" if not a.llm_used else "НЕ"),
                   a.evidence_checked, len(a.evidence_ungrounded) or None,
                   f"{a.prompt_tokens}/{a.completion_tokens}", sha.get((a.student, a.task_id)),
                   teacher_col.get((a.student, a.task_id))])
        for c in tr[tr.max_row]:
            c.border = BORDER
        if a.evidence_ungrounded or (a.llm_used and a.grader_tool_calls == 0):
            tr.cell(row=tr.max_row, column=11).fill = FLAG_FILL
    t = findings.totals
    tr.append([])
    tr.append([f"Общо: {t['results']} резултата, {t['grader_tool_calls']} + {t['reviewer_tool_calls']} tool calls, "
               f"{t['evidence_checked']} проверени доказателства, {t['evidence_ungrounded']} непотвърдени, "
               f"{t['prompt_tokens']}/{t['completion_tokens']} tokens."])
    tr.freeze_panes = "A2"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)
    return out_path
