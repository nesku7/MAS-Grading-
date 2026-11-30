"""Accuracy fixes after the first real run: trustworthy precedents, number matching, prompts, calibration."""
from agents.grader import GRADER_SYSTEM, REVIEWER_SYSTEM, _precedents
from grading import precedent_lines
from models import CriterionScore, TaskResult
from tools.pdf_inspector import _number_pattern


def _result(approved=True, **scores):
    return TaskResult(
        student="S1", task_id="T", file="S1/x.pdf", model="m", reviewer_approved=approved,
        scores=[CriterionScore(criterion_id=c, points=p, max_points=m, evidence=["e"], reasoning=r, confidence=conf)
                for c, (p, m, r, conf) in scores.items()],
    )


def test_precedents_only_trustworthy_decisions():
    r = _result(
        c1=(0, 1, "Не мога да потвърдя дали Qtr1 е в клетка B1.", "medium"),  # unverifiable -> dropped
        c2=(1, 1, "Qtr1–Qtr4 are in the header row.", "high"),               # full credit -> kept
        c3=(0, 1, "The total is 154,863, so E7 is not 6694.", "high"),        # real error -> kept
        c4=(1, 2, "Unsure", "low"),                                           # low confidence -> dropped
    )
    lines = precedent_lines(r)
    assert [line.split("]")[0] for line in lines] == ["S1 [c2", "S1 [c3"]
    assert "(full)" in lines[0] and "(zero)" in lines[1]
    assert precedent_lines(_result(approved=False, c1=(1, 1, "ok", "high"))) == []


def test_precedents_are_balanced_per_criterion():
    lines = [f"S{i} [c1] 0/1 (zero): x" for i in range(20)] + ["S0 [c2] 1/1 (full): y"]
    shown = _precedents(lines, per_criterion=4).splitlines()
    assert len(shown) == 5 and sum("[c1]" in s for s in shown) == 4 and any("[c2]" in s for s in shown)


def test_numbers_match_however_printed():
    p = _number_pattern("6694")
    assert all(p.search(f" {v} ") for v in ["6694", "6,694", "6 694", "6,694.00", "6 694,00"])
    assert not any(p.search(f" {v} ") for v in ["16694", "66940", "6694.5", "154,863"])
    assert _number_pattern("Qtr1") is None


def test_prompts_judge_pdfs_and_check_deductions():
    assert "Never give 0 only because a cell address" in GRADER_SYSTEM
    assert "Points taken away" in REVIEWER_SYSTEM and "Contradictions" in REVIEWER_SYSTEM


def test_calibration_compares_task_totals(tmp_path, monkeypatch):
    import report.calibrate as cal
    from config import load_config

    cfg = load_config()
    run = tmp_path / "grade-x"
    run.mkdir()
    rows = [_result(c1=(1, 1, "ok", "high")), _result(c1=(0, 1, "no", "high"))]
    rows[1].student = "S2"
    (run / "results.jsonl").write_text("".join(r.model_dump_json() + "\n" for r in rows), encoding="utf-8")
    for r in rows:
        r.task_id = cfg.tasks[0].id
    (run / "results.jsonl").write_text("".join(r.model_dump_json() + "\n" for r in rows), encoding="utf-8")
    monkeypatch.setattr(cal, "manual_points", lambda _cfg: {("S1", cfg.tasks[0].id): 1, ("S2", cfg.tasks[0].id): 1})
    (t,) = cal.calibrate(cfg, run)
    assert (t.n, t.exact, t.mae, t.ai_total, t.manual_total) == (2, 1, 0.5, 1, 2)
    assert "| S2 | 0 | 1 | -1 |" in cal.calibration_markdown(cfg, [t], "grade-x", False)
