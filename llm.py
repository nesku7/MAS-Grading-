"""Build the AutoGen model client for the configured backend.

Ollama Cloud: AutoGen's Ollama client only forwards `host` to the ollama library, but that library
reads OLLAMA_API_KEY from the environment and sends it as a Bearer token. So loading .env and
pointing `host` at https://ollama.com is all that is needed.
"""
from __future__ import annotations

import os
from typing import Any

from autogen_core.models import ChatCompletionClient, ModelInfo
from dotenv import load_dotenv

from config import ROOT, Config

# Capabilities we rely on; models not in AutoGen's built-in list need this declared.
DEFAULT_MODEL_INFO: ModelInfo = {
    "vision": False,
    "function_calling": True,
    "json_output": True,
    "structured_output": True,
    "family": "unknown",
}


class ModelTimeout(RuntimeError):
    pass


def _wrap_ollama_chat(client: Any, think: Any, max_tokens: int | None = None, timeout_s: float | None = None,
                      agent: str | None = None) -> None:
    """Wrap the ollama AsyncClient.chat that AutoGen calls, to make every model call safe and visible.

    - `think`: thinking models (qwen3.5, gpt-oss, ...) reason by default into a separate `thinking`
      field that AutoGen drops, so a final answer can arrive empty. Off by default.
    - `max_tokens` (Ollama num_predict): small models at temperature 0 can fall into a repetition
      loop and generate until the context is full, which looks like a hang. The cap ends such a reply.
    - `timeout_s`: a backstop so one stuck call cannot block the whole run.
    - Each call is written to the audit trail (model_call_started / model_call_finished) with its
      duration, token counts and why it stopped, so the UI can show what is pending and for how long.
    """
    import asyncio
    import time

    from audit.logger import current

    inner = client._client  # ollama.AsyncClient
    original = inner.chat

    async def chat(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("think", think)
        if max_tokens:
            options = dict(kwargs.get("options") or {})
            options.setdefault("num_predict", max_tokens)
            kwargs["options"] = options
        log = current()
        if log:
            log.log("model_call_started", agent=agent, model=kwargs.get("model"), messages=len(kwargs.get("messages") or []),
                    tools=len(kwargs.get("tools") or []), max_tokens=max_tokens, timeout_s=timeout_s)
        t0 = time.monotonic()
        try:
            resp = await asyncio.wait_for(original(*args, **kwargs), timeout_s) if timeout_s else await original(*args, **kwargs)
        except asyncio.TimeoutError:
            if log:
                log.log("model_call_failed", agent=agent, seconds=round(time.monotonic() - t0, 1), error=f"no reply within {timeout_s:g} s")
            raise ModelTimeout(f"The model did not answer within {timeout_s:g} s (stopped waiting).") from None
        except Exception as e:
            if log:
                log.log("model_call_failed", agent=agent, seconds=round(time.monotonic() - t0, 1), error=f"{type(e).__name__}: {e}")
            raise
        if log:
            done = getattr(resp, "done_reason", None)
            msg = getattr(resp, "message", None)
            log.log("model_call_finished", agent=agent, seconds=round(time.monotonic() - t0, 1),
                    prompt_tokens=getattr(resp, "prompt_eval_count", None), output_tokens=getattr(resp, "eval_count", None),
                    done_reason=done, truncated=done == "length",
                    tool_calls=[c.function.name for c in (getattr(msg, "tool_calls", None) or [])])
        return resp

    inner.chat = chat


def build_client(cfg: Config, response_format: Any = None, agent: str | None = None) -> ChatCompletionClient:
    """`agent` labels this client's model calls in the audit trail (one client per agent)."""
    load_dotenv(ROOT / ".env")
    backend = cfg.llm.backend
    s = cfg.llm.settings()

    if backend in ("ollama-cloud", "ollama-local"):
        from autogen_ext.models.ollama import OllamaChatCompletionClient

        if backend == "ollama-cloud" and not os.getenv("OLLAMA_API_KEY"):
            raise RuntimeError("OLLAMA_API_KEY is not set. Create a key at ollama.com and put it in autograder/.env")
        extra = {"response_format": response_format} if response_format is not None else {}  # None is rejected
        client = OllamaChatCompletionClient(
            model=s["model"],
            host=s["host"],
            model_info=DEFAULT_MODEL_INFO,
            options={"temperature": s["temperature"]},
            **extra,
        )
        _wrap_ollama_chat(client, s.get("think", False), s.get("max_tokens", 6144), s.get("request_timeout_s", 300), agent)
        return client

    if backend == "anthropic":
        try:
            from autogen_ext.models.anthropic import AnthropicChatCompletionClient
        except ImportError as e:
            raise RuntimeError("Install the extra: pip install 'autogen-ext[anthropic]'") from e
        return AnthropicChatCompletionClient(
            model=s["model"], api_key=os.environ["ANTHROPIC_API_KEY"], temperature=s["temperature"],
            model_info={**DEFAULT_MODEL_INFO, "family": "claude"},
        )

    if backend == "gemini":
        from autogen_ext.models.openai import OpenAIChatCompletionClient

        return OpenAIChatCompletionClient(
            model=s["model"], base_url=s["base_url"], api_key=os.environ["GEMINI_API_KEY"],
            temperature=s["temperature"], model_info=DEFAULT_MODEL_INFO,
        )

    raise ValueError(f"Unknown llm.backend {backend!r}")
