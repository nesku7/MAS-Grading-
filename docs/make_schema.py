"""Draw docs/architecture.svg: the agent schema on one A4 portrait page (210 x 297 mm).

Run:  python docs/make_schema.py
The layout is fixed by hand (coordinates below) so the page prints exactly on A4.
PDF:  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --no-pdf-header-footer \
          --print-to-pdf=docs/architecture.pdf "file://$PWD/docs/print_a4.html"
"""
from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

W, H = 794, 1123  # A4 at 96 dpi
KINDS = {  # fill, stroke
    "llm": ("#e8eefc", "#2f5bd3"),
    "code": ("#eef1f5", "#677084"),
    "human": ("#e5f5ec", "#1d8a4e"),
    "store": ("#fdf1dc", "#a86200"),
}
INK, MUTED, WARN = "#1d2330", "#5b6475", "#a86200"
out: list[str] = []
back: list[str] = []  # drawn first: page and phase backgrounds, so connectors stay visible


def text(x, y, s, size=10, weight="normal", fill=INK, anchor="middle", italic=False, rotate=None):
    rot = f' transform="rotate({rotate} {x} {y})"' if rotate is not None else ""
    style = ' font-style="italic"' if italic else ""
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
               f'text-anchor="{anchor}"{style}{rot}>{escape(s)}</text>')


def node(cx, cy, title, sub, kind, w=118, h=50, shape="rect"):
    fill, stroke = KINDS[kind]
    if shape == "diamond":
        hw, hh = w / 2, h / 2
        out.append(f'<polygon points="{cx},{cy - hh} {cx + hw},{cy} {cx},{cy + hh} {cx - hw},{cy}" '
                   f'fill="{fill}" stroke="{stroke}" stroke-width="1.6"/>')
    else:
        rx = {"rect": 8, "pill": h / 2, "store": 14}[shape]
        out.append(f'<rect x="{cx - w / 2}" y="{cy - h / 2}" width="{w}" height="{h}" rx="{rx}" '
                   f'fill="{fill}" stroke="{stroke}" stroke-width="1.6"/>')
    text(cx, cy - 3 if sub else cy + 4, title, 12, "bold")
    if sub:
        text(cx, cy + 12, sub, 9, fill=MUTED)


def _head(tip, frm, color, size=8.0):
    """Arrowhead as a plain triangle (SVG markers are dropped by some PDF converters and printers)."""
    import math

    dx, dy = tip[0] - frm[0], tip[1] - frm[1]
    n = math.hypot(dx, dy) or 1
    ux, uy = dx / n, dy / n
    bx, by = tip[0] - ux * size, tip[1] - uy * size
    px, py = -uy * size * 0.45, ux * size * 0.45
    out.append(f'<polygon points="{tip[0]:.1f},{tip[1]:.1f} {bx + px:.1f},{by + py:.1f} {bx - px:.1f},{by - py:.1f}" fill="{color}"/>')


def arrow(points, color="#4b5563", ctrl=None, dashed=False, both=False, width=1.5):
    """Polyline through `points` (or a quadratic curve via `ctrl`), with a head at the end (and start if `both`)."""
    dash = ' stroke-dasharray="5 4"' if dashed else ""
    if ctrl:
        (x0, y0), (x1, y1) = points
        d = f"M{x0},{y0} Q{ctrl[0]},{ctrl[1]} {x1},{y1}"
        end_from, start_from = ctrl, ctrl
    else:
        d = "M" + " L".join(f"{x},{y}" for x, y in points)
        end_from, start_from = points[-2], points[1]
    out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}"{dash}/>')
    _head(points[-1], end_from, color)
    if both:
        _head(points[0], start_from, color)


def band(y0, y1, label):
    back.append(f'<rect x="32" y="{y0}" width="730" height="{y1 - y0}" rx="12" fill="#fafbfc" stroke="#d0d5dd"/>')
    text(46, y0 + 17, label, 12, "bold", anchor="start")


# ---------------------------------------------------------------- header
back.append(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')
text(32, 48, "Autograder — agents, roles and communication", 20, "bold", anchor="start")
text(762, 48, "agents run on Claude Opus 5.5 (AI Hub) · model set in config.yaml", 9, fill=MUTED, anchor="end")
text(32, 68, "5 LLM agents judge; code reads the files, validates, stops every loop and writes the report; "
             "the teacher has the last word.", 10.5, fill=MUTED, anchor="start")
lx = 32
for kind, label in [("llm", "LLM agent"), ("code", "code (no model)"), ("human", "teacher"), ("store", "data on disk")]:
    fill, stroke = KINDS[kind]
    out.append(f'<rect x="{lx}" y="80" width="16" height="11" rx="3" fill="{fill}" stroke="{stroke}"/>')
    text(lx + 22, 89, label, 10, anchor="start")
    lx += 22 + len(label) * 5.6 + 22
out.append(f'<line x1="{lx}" y1="86" x2="{lx + 26}" y2="86" stroke="{WARN}" stroke-width="1.6"/>')
text(lx + 32, 89, "goes back for another try", 10, anchor="start")

# ---------------------------------------------------------------- ① rubrics
band(104, 258, "① Rubrics — once per task")
cy = 195
node(103, cy, "Task PDF", "+ points per task", "store", shape="store")
node(250, cy, "RubricDesigner", "LLM · drafts criteria", "llm")
node(397, cy, "Validator", "points = total?", "code", w=118, h=66, shape="diamond")
node(544, cy, "Teacher", "edits · approves", "human", shape="pill")
arrow([(544, 220), (397, 228)], color="#1d8a4e", ctrl=(470, 250))
text(470, 252, "edit → draft again (old version kept)", 9, fill="#1d8a4e")
node(691, cy, "Approved rubric", "+ grading policies", "store", shape="store")
for x0, x1, lab in [(162, 191, "text"), (309, 338, "draft"), (456, 485, "valid"), (603, 632, "✓")]:
    arrow([(x0, cy), (x1, cy)])
    text((x0 + x1) / 2, cy - 6, lab, 9, fill=MUTED)
arrow([(397, 162), (254, 168)], color=WARN, ctrl=(323, 118))
text(323, 136, "points ≠ total → retry (≤ 3 attempts)", 9.5, fill=WARN)

# band 1 -> band 2 (along the left margin): the approved rubric feeds every grading conversation
cy2 = 420
arrow([(691, 220), (691, 272), (18, 272), (18, cy2), (44, cy2)])
text(395, 268, "approved rubric (locked by its hash) → used in every grading conversation", 9.5, fill=MUTED)

# ---------------------------------------------------------------- ② grading
band(286, 640, "② Grading — every student × task, one task at a time")
cy = 420
node(99, cy, "Orchestrator", "code · student × task", "code", w=110)
node(99, 338, "Start", "teacher · or auto-watcher", "code", w=130, h=42, shape="pill")
arrow([(99, 359), (99, 395)])
text(104, 380, "new / changed files", 8.5, fill=MUTED, anchor="start")
node(295, cy, "Grader", "LLM · scores + evidence", "llm")
node(507, cy, "Reviewer", "LLM · re-checks", "llm")
node(680, cy, "Validator", "complete & valid?", "code", w=112, h=66, shape="diamond")
node(401, 566, "Inspector tools", "read-only · run first by code", "code", w=140)
node(220, 566, "Student file", "xlsx · xls · csv · pdf", "store", shape="store")
text(401, 606, "facts up front (values, formats, widths); agents ask for more (≤ 12 calls/turn)", 9.5, fill=MUTED)

arrow([(154, cy), (236, cy)])
text(195, cy - 22, "file facts (code),", 9, fill=MUTED)
text(195, cy - 11, "rubric, precedents", 9, fill=MUTED)
arrow([(354, cy), (448, cy)])
text(400, cy - 18, "proposed scores", 9, fill=MUTED)
text(400, cy - 7, "+ evidence", 9, fill=MUTED)
arrow([(522, 395), (300, 395)], color=WARN, ctrl=(410, 330))
text(410, 352, "REVISE + objection (≤ 3 rounds)", 9.5, fill=WARN)
arrow([(566, cy), (624, cy)])
text(594, cy - 6, "APPROVED", 9, "bold", fill="#1d8a4e")
arrow([(680, 387), (680, 316), (255, 316), (255, 395)], color=WARN)
text(468, 311, "scores JSON invalid → Grader repairs it (≤ 2)", 9.5, fill=WARN)
arrow([(300, 447), (372, 541)], both=True)
text(318, 500, "tool calls ⇄ facts", 9, fill=MUTED, anchor="end")
arrow([(502, 447), (430, 541)], both=True)
text(486, 500, "own checks ⇄ facts", 9, fill=MUTED, anchor="start")
arrow([(279, 566), (337, 566)], dashed=True)
text(307, 559, "reads", 9, fill=MUTED)

# band 2 -> band 3
arrow([(680, 453), (680, 652), (18, 652), (18, 760), (44, 760)])
text(395, 648, "saved to results.jsonl — flagged if not approved, low confidence or wrong format", 9.5, fill=MUTED)

# ---------------------------------------------------------------- ③ report
band(664, 935, "③ Report — once per run")
node(99, 760, "Results", "results.jsonl", "store", w=110, shape="store")
node(273, 725, "Audit checks", "code · facts, issues", "code")
node(451, 725, "Auditor", "LLM · commentary", "llm")
node(451, 815, "FeedbackWriter", "LLM · student comment", "llm")
node(629, 725, "Report builder", "code · formulas", "code")
node(629, 815, "Outputs", "report.xlsx · queue · feedback", "store", w=132, shape="store")
node(629, 895, "Teacher review", "approve / change points", "human", w=132, shape="pill")

arrow([(154, 750), (214, 731)])
arrow([(154, 772), (392, 812)])
arrow([(332, 725), (392, 725)])
text(361, 719, "facts", 9, fill=MUTED)
arrow([(273, 700), (273, 688), (629, 688), (629, 700)])
text(451, 684, "issues · statistics · review queue", 9, fill=MUTED)
arrow([(510, 725), (570, 725)])
text(539, 719, "text", 9, fill=MUTED)
arrow([(510, 808), (588, 751)])
text(538, 776, "text", 9, fill=MUTED)
arrow([(629, 750), (629, 790)])
arrow([(629, 840), (629, 870)])
arrow([(695, 895), (742, 895), (742, 725), (688, 725)], color="#1d8a4e")
text(754, 812, "teacher_reviews.jsonl", 9, fill="#1d8a4e", rotate=-90)

# ---------------------------------------------------------------- audit trail + stopping rules
out.append(f'<rect x="32" y="950" width="730" height="40" rx="10" fill="{KINDS["store"][0]}" stroke="{KINDS["store"][1]}"/>')
text(397, 968, "audit.jsonl — every phase appends every agent message, tool call, model call (tokens, seconds) and decision", 10.5, "bold")
text(397, 982, "written by code, not reported by the agents; the Live tab, the step log and the report are built from it", 9.5, fill=MUTED)

out.append(f'<rect x="32" y="1002" width="730" height="104" rx="10" fill="{KINDS["code"][0]}" stroke="{KINDS["code"][1]}"/>')
text(46, 1021, "Stopping rules — enforced by code, never by an agent", 12, "bold", anchor="start")
rules = [
    "RubricDesigner ≤ 3 attempts  ·  Grader ↔ Reviewer ≤ 3 rounds (stops only on a reply that starts with “VERDICT: APPROVED”)",
    "≤ 12 tool calls per turn (identical repeats refused, replies ≤ 12k chars)  ·  ≤ 2 repairs of invalid scores  ·  each reply ≤ 300 s",
    "Graded once per run; API refusals (budget, quota, wrong model) stop the run. Anything unresolved is flagged for the teacher.",
    "■ Stop run (UI) ends a run within ~1 s via a STOP file checked during model calls; automatic grading then pauses.",
    "Memory: no learning between runs; within a run ≤ 4 reviewer-approved decisions per criterion are shown as precedents.",
]
for i, r in enumerate(rules):
    text(46, 1038 + i * 14, r, 9.8, anchor="start")

text(762, 1118, "Autograder · docs/architecture.svg · A4", 8.5, fill=MUTED, anchor="end")

svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="210mm" height="297mm" viewBox="0 0 {W} {H}" '
       f'font-family="sans-serif">\n' + "\n".join(back + out) + "\n</svg>\n")
target = Path(__file__).with_name("architecture.svg")
target.write_text(svg, encoding="utf-8")
print(target)
