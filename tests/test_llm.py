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


def test_gemini_client_has_stop_timeout_and_call_logging(cfg, monkeypatch):
    import asyncio
    from types import SimpleNamespace

    import llm

    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    c = cfg.model_copy(deep=True)
    c.llm.backend = "gemini"
    client = llm.build_client(c, agent="grader")
    completions = client._client.chat.completions
    assert completions.create.__name__ == "create" and completions.create.__qualname__.startswith("_wrap_openai_create")

    async def slow(*_a, **_k):
        await asyncio.sleep(5)

    import pytest

    fake = SimpleNamespace(create=slow)
    llm._wrap_openai_create(SimpleNamespace(_client=SimpleNamespace(chat=SimpleNamespace(completions=fake))),
                            timeout_s=1, agent="grader")
    with pytest.raises(llm.ModelTimeout):
        asyncio.run(fake.create(model="m", messages=[]))


def test_gemini_without_key_says_where_to_put_it(cfg, monkeypatch):
    import pytest

    import llm

    monkeypatch.setattr(llm, "load_dotenv", lambda *_a, **_k: None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    c = cfg.model_copy(deep=True)
    c.llm.backend = "gemini"
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        llm.build_client(c)


def test_gemini_thought_signatures_are_sent_back(cfg, monkeypatch):
    import asyncio
    from types import SimpleNamespace

    import llm

    sent = []

    async def fake(**kw):
        sent.append(kw)
        tc = SimpleNamespace(id="call-1", model_extra={"extra_content": {"google": {"thought_signature": "SIG"}}},
                             function=SimpleNamespace(name="read_cell"))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=[tc]), finish_reason="tool_calls")])

    comp = SimpleNamespace(create=fake)
    llm._wrap_openai_create(SimpleNamespace(_client=SimpleNamespace(chat=SimpleNamespace(completions=comp))), 30, "g")
    asyncio.run(comp.create(model="m", messages=[{"role": "user", "content": "x"}]))
    history = [{"role": "assistant", "tool_calls": [{"id": "call-1", "type": "function", "function": {}}]}]
    asyncio.run(comp.create(model="m", messages=history))
    assert sent[1]["messages"][0]["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "SIG"


def test_openai_client_skips_temperature_and_gemini_fields(cfg, monkeypatch):
    import llm

    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    c = cfg.model_copy(deep=True)
    c.llm.backend = "openai"
    c.llm.backends["openai"]["api"] = "chat"  # the Chat Completions path (the default is the Responses API)
    client = llm.build_client(c, agent="grader")
    assert "temperature" not in client._create_args
    assert client._client.chat.completions.create.__qualname__.startswith("_wrap_openai_create")


def test_responses_client_passes_reasoning_back_with_its_tool_calls():
    from autogen_core import FunctionCall
    from autogen_core.models import (AssistantMessage, FunctionExecutionResult, FunctionExecutionResultMessage,
                                     SystemMessage, UserMessage)

    from llm import DEFAULT_MODEL_INFO
    from openai_responses import OpenAIResponsesClient

    c = OpenAIResponsesClient("m", "test-key-not-real", DEFAULT_MODEL_INFO)
    c._reasoning["call-1"] = [{"type": "reasoning", "id": "rs_1", "encrypted_content": "ENC"}]
    instructions, items = c._input([
        SystemMessage(content="rubric"), UserMessage(content="grade", source="user"),
        AssistantMessage(content=[FunctionCall(id="call-1", name="read_cells", arguments="{}")], source="grader"),
        FunctionExecutionResultMessage(content=[FunctionExecutionResult(call_id="call-1", content="{}", name="read_cells")]),
    ])
    assert instructions == "rubric"
    assert [i.get("type", i.get("role")) for i in items] == ["user", "reasoning", "function_call", "function_call_output"]


def test_aihub_gateway_uses_its_own_url_and_key(cfg, monkeypatch):
    import llm

    monkeypatch.setenv("AIHUB_API_KEY", "test-key-not-real")
    c = cfg.model_copy(deep=True)
    c.llm.backend = "aihub"
    c.llm.backends["aihub"] = {"base_url": "https://gateway.example/v1", "key_env": "AIHUB_API_KEY",
                               "model": "claude-x", "api": "chat"}
    client = llm.build_client(c, agent="grader")
    assert str(client._client.base_url).startswith("https://gateway.example/v1")


def test_prompt_cache_marks_system_prompt_and_newest_message():
    from llm import _mark_cache

    msgs = [{"role": "system", "content": "rubric"}, {"role": "user", "content": "facts"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]}, {"role": "tool", "content": "{}"}]
    _mark_cache(msgs)
    assert msgs[0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert msgs[3]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert msgs[1]["content"] == "facts"  # only two breakpoints: the system prompt and the newest message
