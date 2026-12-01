"""An AutoGen model client for OpenAI's Responses API.

Newer OpenAI reasoning models (e.g. gpt-6.2-sol) accept function tools only on /v1/responses, but AutoGen 0.7.5's
OpenAIChatCompletionClient speaks /v1/chat/completions. This adapter translates AutoGen messages and tools to
Responses input items and back. It is stateless (store=False: nothing is kept on OpenAI's side). The model's
encrypted reasoning items are passed back with the tool calls they led to, as the API requires.
Every request goes through llm._guarded, so Stop, the timeout and the audit logging work as for the other backends.
"""
from __future__ import annotations

import json
import time
from typing import Any, AsyncGenerator, Literal, Mapping, Optional, Sequence

from autogen_core import CancellationToken, FunctionCall
from autogen_core.models import (
    AssistantMessage, ChatCompletionClient, CreateResult, FunctionExecutionResultMessage, LLMMessage, ModelInfo,
    RequestUsage, SystemMessage, UserMessage,
)
from autogen_core.tools import Tool, ToolSchema


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(c for c in content if isinstance(c, str))  # images are not used here


def _tool_schema(t: Tool | ToolSchema) -> dict:
    s = t.schema if isinstance(t, Tool) else t
    return {"type": "function", "name": s["name"], "description": s.get("description", ""),
            "parameters": s.get("parameters", {"type": "object", "properties": {}}), "strict": False}


class OpenAIResponsesClient(ChatCompletionClient):
    def __init__(self, model: str, api_key: str, model_info: ModelInfo, reasoning_effort: str | None = None,
                 max_retries: int = 6, timeout_s: float | None = 300, agent: str | None = None,
                 max_output_tokens: int | None = None, base_url: str | None = None) -> None:
        from openai import AsyncOpenAI

        self._client = AsyncOpenAI(api_key=api_key, max_retries=max_retries, base_url=base_url)
        self._model = model
        self._info = model_info
        self._effort = reasoning_effort
        self._timeout = timeout_s
        self._agent = agent
        self._max_out = max_output_tokens
        self._reasoning: dict[str, list[dict]] = {}  # tool call id -> reasoning items that produced it
        self._total = RequestUsage(prompt_tokens=0, completion_tokens=0)
        self._last = RequestUsage(prompt_tokens=0, completion_tokens=0)

    # ------------------------------------------------------------ translation
    def _input(self, messages: Sequence[LLMMessage]) -> tuple[str, list[dict]]:
        instructions, items = [], []
        for m in messages:
            if isinstance(m, SystemMessage):
                instructions.append(m.content)
            elif isinstance(m, UserMessage):
                items.append({"role": "user", "content": _text(m.content)})
            elif isinstance(m, AssistantMessage):
                if isinstance(m.content, str):
                    items.append({"role": "assistant", "content": m.content})
                    continue
                added: set[int] = set()
                for fc in m.content:
                    for r in self._reasoning.get(fc.id, []):
                        if id(r) not in added:
                            added.add(id(r))
                            items.append(r)
                    items.append({"type": "function_call", "call_id": fc.id, "name": fc.name, "arguments": fc.arguments})
            elif isinstance(m, FunctionExecutionResultMessage):
                for r in m.content:
                    items.append({"type": "function_call_output", "call_id": r.call_id, "output": r.content})
        return "\n\n".join(instructions), items

    # ------------------------------------------------------------ API
    async def create(
        self,
        messages: Sequence[LLMMessage],
        *,
        tools: Sequence[Tool | ToolSchema] = [],
        tool_choice: Tool | Literal["auto", "required", "none"] = "auto",
        json_output: Optional[bool | type] = None,
        extra_create_args: Mapping[str, Any] = {},
        cancellation_token: Optional[CancellationToken] = None,
    ) -> CreateResult:
        from audit.logger import current
        from llm import _guarded

        instructions, items = self._input(messages)
        args: dict[str, Any] = {"model": self._model, "input": items, "store": False,
                                "include": ["reasoning.encrypted_content"]}
        if instructions:
            args["instructions"] = instructions
        if tools:
            args["tools"] = [_tool_schema(t) for t in tools]
            if isinstance(tool_choice, str):
                args["tool_choice"] = tool_choice
            else:
                args["tool_choice"] = {"type": "function", "name": tool_choice.schema["name"]}
        if self._effort:
            args["reasoning"] = {"effort": self._effort}
        if self._max_out:
            args["max_output_tokens"] = self._max_out
        if json_output is True:
            args["text"] = {"format": {"type": "json_object"}}
        args.update(extra_create_args)

        log = current()
        if log:
            log.log("model_call_started", agent=self._agent, model=self._model, messages=len(items),
                    tools=len(tools), timeout_s=self._timeout)
        t0 = time.monotonic()
        resp = await _guarded(self._client.responses.create(**args), log, self._agent, self._timeout)

        reasoning, calls, texts = [], [], []
        for item in resp.output or []:
            kind = getattr(item, "type", None)
            if kind == "reasoning":
                reasoning.append(item.model_dump(exclude_none=True))
            elif kind == "function_call":
                calls.append(FunctionCall(id=item.call_id, name=item.name, arguments=item.arguments or "{}"))
            elif kind == "message":
                texts.extend(getattr(c, "text", "") for c in item.content or [] if getattr(c, "type", "") == "output_text")
        for fc in calls:
            self._reasoning[fc.id] = reasoning

        u = resp.usage
        usage = RequestUsage(prompt_tokens=getattr(u, "input_tokens", 0) or 0, completion_tokens=getattr(u, "output_tokens", 0) or 0)
        self._last = usage
        self._total = RequestUsage(prompt_tokens=self._total.prompt_tokens + usage.prompt_tokens,
                                   completion_tokens=self._total.completion_tokens + usage.completion_tokens)
        incomplete = getattr(getattr(resp, "incomplete_details", None), "reason", None)
        finish = "function_calls" if calls else ("length" if incomplete == "max_output_tokens" else "stop")
        if log:
            log.log("model_call_finished", agent=self._agent, seconds=round(time.monotonic() - t0, 1),
                    prompt_tokens=usage.prompt_tokens, output_tokens=usage.completion_tokens,
                    reasoning_tokens=getattr(getattr(u, "output_tokens_details", None), "reasoning_tokens", None),
                    cached_tokens=getattr(getattr(u, "input_tokens_details", None), "cached_tokens", None),
                    done_reason=finish, truncated=finish == "length", tool_calls=[c.name for c in calls])
        content: str | list[FunctionCall] = calls if calls else "".join(texts)
        return CreateResult(finish_reason=finish, content=content, usage=usage, cached=False,
                            thought="".join(texts) if calls and texts else None)

    async def create_stream(self, messages: Sequence[LLMMessage], **kwargs: Any) -> AsyncGenerator[str | CreateResult, None]:
        yield await self.create(messages, **kwargs)

    async def close(self) -> None:
        await self._client.close()

    def actual_usage(self) -> RequestUsage:
        return self._last

    def total_usage(self) -> RequestUsage:
        return self._total

    def count_tokens(self, messages: Sequence[LLMMessage], *, tools: Sequence[Tool | ToolSchema] = []) -> int:
        chars = sum(len(json.dumps(getattr(m, "content", ""), default=str)) for m in messages)
        return chars // 4  # estimate; only used for context trimming, which this project does not configure

    def remaining_tokens(self, messages: Sequence[LLMMessage], *, tools: Sequence[Tool | ToolSchema] = []) -> int:
        return max(0, 400_000 - self.count_tokens(messages, tools=tools))

    @property
    def capabilities(self) -> ModelInfo:  # type: ignore[override]
        return self._info

    @property
    def model_info(self) -> ModelInfo:
        return self._info
