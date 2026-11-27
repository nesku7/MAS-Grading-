import sys
from pathlib import Path

import yaml

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import load_config  # noqa: E402
from tools import sandbox  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    c = load_config()
    if not c.paths.submissions.exists():
        pytest.skip("submissions folder not available")
    sandbox.set_roots(c.paths.submissions, c.paths.task_pdfs)
    return c


@pytest.fixture
def tmp_cfg(cfg, tmp_path):
    """Config whose rubrics and runs live in a temp folder."""
    c = cfg.model_copy(deep=True)
    c.paths.rubrics = tmp_path / "rubrics"
    c.paths.runs = tmp_path / "runs"
    return c


FIXTURES = Path(__file__).with_name("fixtures.local.yaml")


class Fixtures:
    """Student-specific paths and names for the tests that check real submissions.

    They live in tests/fixtures.local.yaml, which is not committed (it names real students); see
    tests/fixtures.example.yaml for the keys. Without it, those tests are skipped.
    """

    def __init__(self, data: dict):
        self._d = data

    def student(self, role: str) -> str:
        return self._d["students"][role]["folder"]

    def name(self, role: str) -> str:
        return self._d["students"][role]["name"]

    def file(self, key: str) -> str:
        return self._d["files"][key]


@pytest.fixture(scope="session")
def fx(cfg):
    if not FIXTURES.exists():
        pytest.skip("tests/fixtures.local.yaml not available (real-submission tests)")
    return Fixtures(yaml.safe_load(FIXTURES.read_text(encoding="utf-8")))
