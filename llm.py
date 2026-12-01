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


class RunStopped(RuntimeError):
    """The teacher pressed Stop (a STOP file in the run folder). Finished results are kept; the run can be resumed."""


STOP_FILE = "STOP"


def stop_requested(run_dir) -> bool:
    return (run_dir / STOP_FILE).exists()


def _ms(ns: Any) -> int | None:
    return round(ns / 1e6) if isinstance(ns, (int, float)) else None


def _wrap_ollama_chat(client: Any, think: Any, max_tokens: int | None = None, timeout_s: float | None = None,
                      agent: str | None = None, num_ctx: int | None = None, keep_alive: Any = None) -> None:
    """Wrap the ollama AsyncClient.chat that AutoGen calls, to make every model call safe and visible.

    - `think`: thinking models (qwen3.5, gpt-oss, ...) reason by default into a separate `thinking`
      field that AutoGen drops, so a final answer can arrive empty. Off by default.
    - `max_tokens` (Ollama num_predict): small models at temperature 0 can fall into a repetition
      loop and generate until the context is full, which looks like a hang. The cap ends such a reply.
    - `timeout_s`: a backstop so one stuck call cannot block the whole run.
    - `num_ctx`: a fixed context window. Ollama otherwise picks one from free memory and silently drops the
      start of a longer prompt (the rubric!). A call whose prompt nearly fills it is flagged `context_nearly_full`.
    - `keep_alive`: keep the model loaded between calls and runs (Ollama unloads it after 5 idle minutes).
    - Timings (load, prompt processing, generation in ms) are logged, so speed can be compared between runs.
    - Each call is written to the audit trail (model_call_started / model_call_finished) with its
      duration, token counts and why it stopped, so the UI can show what is pending and for how long.
    """
    import time

    from audit.logger import current

    inner = client._client  # ollama.AsyncClient
    original = inner.chat

    async def chat(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("think", think)
        if keep_alive is not None:
            kwargs.setdefault("keep_alive", keep_alive)
        options = dict(kwargs.get("options") or {})
        if max_tokens:
            options.setdefault("num_predict", max_tokens)
        if num_ctx:
            options.setdefault("num_ctx", num_ctx)
        kwargs["options"] = options
        log = current()
        if log:
            log.log("model_call_started", agent=agent, model=kwargs.get("model"), messages=len(kwargs.get("messages") or []),
                    tools=len(kwargs.get("tools") or []), max_tokens=max_tokens, timeout_s=timeout_s)
        t0 = time.monotonic()
        resp = await _guarded(original(*args, **kwargs), log, agent, timeout_s)
        if log:
            done = getattr(resp, "done_reason", None)
            msg = getattr(resp, "message", None)
            prompt_tokens, output_tokens = getattr(resp, "prompt_eval_count", None), getattr(resp, "eval_count", None)
            full = bool(num_ctx and prompt_tokens and (prompt_tokens + (output_tokens or 0)) >= 0.95 * num_ctx)
            log.log("model_call_finished", agent=agent, seconds=round(time.monotonic() - t0, 1),
                    prompt_tokens=prompt_tokens, output_tokens=output_tokens,
                    load_ms=_ms(getattr(resp, "load_duration", None)),
                    prompt_ms=_ms(getattr(resp, "prompt_eval_duration", None)),
                    generate_ms=_ms(getattr(resp, "eval_duration", None)),
                    done_reason=done, truncated=done == "length", context_nearly_full=full,
                    tool_calls=[c.function.name for c in (getattr(msg, "tool_calls", None) or [])])
        return resp

    inner.chat = chat


async def _guarded(coro: Any, log: Any, agent: str | None, timeout_s: float | None) -> Any:
    """Await one model request, checking every second for a Stop from the teacher (STOP file) and the timeout."""
    import asyncio
    import time

    t0 = time.monotonic()
    run_dir = log.parent.run_dir if log else None
    if run_dir and stop_requested(run_dir):
        coro.close()
        raise RunStopped("Stopped by the teacher.")
    call = asyncio.ensure_future(coro)
    try:
        # Wait in 1 s steps, so a Stop from the UI (or the timeout) ends even a long call within a second.
        while not call.done():
            await asyncio.wait({call}, timeout=1)
            if call.done():
                break
            if run_dir and stop_requested(run_dir):
                call.cancel()
                if log:
                    log.log("model_call_failed", agent=agent, seconds=round(time.monotonic() - t0, 1), error="stopped by the teacher")
                raise RunStopped("Stopped by the teacher.")
            if timeout_s and time.monotonic() - t0 > timeout_s:
                call.cancel()
                if log:
                    log.log("model_call_failed", agent=agent, seconds=round(time.monotonic() - t0, 1), error=f"no reply within {timeout_s:g} s")
                raise ModelTimeout(f"The model did not answer within {timeout_s:g} s (stopped waiting).")
        return call.result()
    except asyncio.CancelledError:
        call.cancel()  # the job itself was cancelled (Stop on a UI job): end the model request too
        raise
    except (RunStopped, ModelTimeout):
        raise
    except Exception as e:
        if log:
            log.log("model_call_failed", agent=agent, seconds=round(time.monotonic() - t0, 1), error=f"{type(e).__name__}: {e}")
        raise


def _mark_cache(messages: list) -> None:
    """Anthropic prompt caching through an OpenAI-compatible gateway (LiteLLM): mark the system prompt and the newest
    message with cache_control. Every call re-sends the whole conversation; with the marks, the part that was already
    sent is read from cache (about a tenth of the input price) instead of being billed in full again."""
    def mark(m: dict) -> bool:
        c = m.get("content")
        if isinstance(c, str) and c:
            m["content"] = [{"type": "text", "text": c, "cache_control": {"type": "ephemeral"}}]
            return True
        if isinstance(c, list) and c and isinstance(c[-1], dict):
            c[-1] = {**c[-1], "cache_control": {"type": "ephemeral"}}
            return True
        return False

    for m in messages or []:
        if isinstance(m, dict) and m.get("role") == "system":
            mark(m)
            break
    for m in reversed(messages or []):
        if isinstance(m, dict) and m.get("role") in ("user", "tool") and mark(m):
            break


def _wrap_openai_create(client: Any, timeout_s: float | None, agent: str | None, gemini: bool = True,
                        prompt_cache: bool = False) -> None:
    """The same Stop / timeout / audit logging as for Ollama, for OpenAI and OpenAI-compatible APIs (Gemini)."""
    import time

    from audit.logger import current

    completions = client._client.chat.completions  # openai.AsyncOpenAI
    original = completions.create
    # Gemini 3 attaches a "thought signature" to each tool call and rejects the next request (HTTP 400) unless the
    # signature comes back with that call in the history. AutoGen drops unknown fields, so keep them here by call id.
    signatures: dict[str, Any] = {}

    def _restore_signatures(messages: list) -> None:
        for m in messages or []:
            if isinstance(m, dict) and m.get("role") == "assistant":
                for tc in m.get("tool_calls") or []:
                    if isinstance(tc, dict) and "extra_content" not in tc:
                        tc["extra_content"] = signatures.get(tc.get("id")) or {
                            "google": {"thought_signature": "skip_thought_signature_validator"}}  # documented fallback

    async def create(*args: Any, **kwargs: Any) -> Any:
        if gemini:  # OpenAI itself rejects the extra field
            _restore_signatures(kwargs.get("messages"))
        if prompt_cache:
            _mark_cache(kwargs.get("messages"))
        log = current()
        if log:
            log.log("model_call_started", agent=agent, model=kwargs.get("model"), messages=len(kwargs.get("messages") or []),
                    tools=len(kwargs.get("tools") or []), timeout_s=timeout_s)
        t0 = time.monotonic()
        resp = await _guarded(original(*args, **kwargs), log, agent, timeout_s)
        for choice in getattr(resp, "choices", None) or []:
            for tc in getattr(getattr(choice, "message", None), "tool_calls", None) or []:
                extra = (getattr(tc, "model_extra", None) or {}).get("extra_content")
                if extra and tc.id:
                    signatures[tc.id] = extra
        if log and not kwargs.get("stream"):
            usage = getattr(resp, "usage", None)
            choice = (getattr(resp, "choices", None) or [None])[0]
            msg = getattr(choice, "message", None)
            done = getattr(choice, "finish_reason", None)
            details = getattr(usage, "prompt_tokens_details", None)
            extra_usage = getattr(usage, "model_extra", None) or {}
            log.log("model_call_finished", agent=agent, seconds=round(time.monotonic() - t0, 1),
                    prompt_tokens=getattr(usage, "prompt_tokens", None),
                    output_tokens=getattr(usage, "completion_tokens", None),
                    cached_tokens=getattr(details, "cached_tokens", None),
                    cache_write_tokens=extra_usage.get("cache_creation_input_tokens"),
                    done_reason=done, truncated=done == "length",
                    tool_calls=[c.function.name for c in (getattr(msg, "tool_calls", None) or [])])
        return resp

    completions.create = create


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
        _wrap_ollama_chat(client, s.get("think", False), s.get("max_tokens", 6144), s.get("request_timeout_s", 300), agent,
                          num_ctx=s.get("num_ctx"), keep_alive=s.get("keep_alive"))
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

        if not os.getenv("GEMINI_API_KEY"):
            raise RuntimeError("GEMINI_API_KEY is not set. Create a key at aistudio.google.com and put it in autograder/.env")
        extra = {"max_tokens": s["max_tokens"]} if s.get("max_tokens") else {}
        client = OpenAIChatCompletionClient(
            model=s["model"], base_url=s["base_url"], api_key=os.environ["GEMINI_API_KEY"],
            temperature=s["temperature"], model_info={**DEFAULT_MODEL_INFO, "family": "gemini"},
            max_retries=s.get("max_retries", 6),  # HTTP 429 (rate limit) and 5xx are retried with back-off
            **extra,
        )
        _wrap_openai_create(client, s.get("request_timeout_s", 300), agent)
        return client

    if backend in ("openai", "aihub"):
        # "openai": api.openai.com. "aihub": an OpenAI-compatible gateway (base_url + its own key) that serves
        # models of several providers (e.g. the company AI Hub).
        from autogen_ext.models.openai import OpenAIChatCompletionClient

        key_env = s.get("key_env", "OPENAI_API_KEY")
        if not os.getenv(key_env):
            raise RuntimeError(f"{key_env} is not set. Put the API key in autograder/.env")
        key, base_url = os.environ[key_env], s.get("base_url")
        if s.get("api", "responses") == "responses":  # newer OpenAI reasoning models take tools only on /v1/responses
            from openai_responses import OpenAIResponsesClient

            return OpenAIResponsesClient(
                model=s["model"], api_key=key, model_info={**DEFAULT_MODEL_INFO, "family": "unknown"},
                reasoning_effort=s.get("reasoning_effort"), max_retries=s.get("max_retries", 6),
                timeout_s=s.get("request_timeout_s", 300), agent=agent, max_output_tokens=s.get("max_output_tokens"),
                base_url=base_url,
            )
        extra: dict[str, Any] = {}
        if s.get("temperature") is not None:  # reasoning models (gpt-5 family) accept only their default
            extra["temperature"] = s["temperature"]
        if s.get("reasoning_effort"):
            extra["reasoning_effort"] = s["reasoning_effort"]
        if s.get("max_tokens"):
            extra["max_tokens"] = s["max_tokens"]
        if base_url:
            extra["base_url"] = base_url
        client = OpenAIChatCompletionClient(
            model=s["model"], api_key=key,
            model_info={**DEFAULT_MODEL_INFO, "family": "unknown"},
            max_retries=s.get("max_retries", 6),
            **extra,
        )
        _wrap_openai_create(client, s.get("request_timeout_s", 300), agent, gemini=False,
                            prompt_cache=bool(s.get("prompt_cache")))
        return client

    raise ValueError(f"Unknown llm.backend {backend!r}")
