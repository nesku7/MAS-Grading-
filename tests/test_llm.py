"""LLM plumbing: thinking is switched off for Ollama, and prompts show an example, not a schema."""
import asyncio
import json

from agents.common import schema_for_prompt
from llm import _wrap_ollama_chat
from models import GradeDraft, RubricDraft


def test_force_think_injects_flag_once():
    seen = {}

    class Inner:
        async def chat(self, **kw):
            seen.update(kw)
            return "ok"

    class Client:
        _client = Inner()

    c = Client()
    _wrap_ollama_chat(c, False, max_tokens=100)
    assert asyncio.run(c._client.chat(model="m", messages=[])) == "ok"
    assert seen["think"] is False and seen["options"]["num_predict"] == 100
    asyncio.run(c._client.chat(model="m", messages=[], think=True))  # explicit value wins
    assert seen["think"] is True


def test_schema_prompt_is_an_example_object():
    for model in (GradeDraft, RubricDraft):
        text = schema_for_prompt(model)
        example = json.loads(text[: text.rindex("}") + 1])
        assert "properties" not in example and "$defs" not in example
    assert "high | medium | low" in schema_for_prompt(GradeDraft)


def test_model_timeout_is_raised_and_logged(tmp_path):
    from audit.logger import AuditLogger
    from llm import ModelTimeout

    class Inner:
        async def chat(self, **kw):
            await asyncio.sleep(5)

    class Client:
        _client = Inner()

    c = Client()
    _wrap_ollama_chat(c, False, timeout_s=0.05)
    audit = AuditLogger(tmp_path, run_id="t")

    async def go():
        audit.bind(student="S", task_id="T")
        await c._client.chat(model="m", messages=[])

    try:
        asyncio.run(go())
        raise AssertionError("expected a timeout")
    except ModelTimeout:
        pass
    events = [json.loads(line)["event"] for line in (tmp_path / "audit.jsonl").read_text().splitlines()]
    assert "model_call_started" in events and "model_call_failed" in events
