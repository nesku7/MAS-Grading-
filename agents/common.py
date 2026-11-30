"""Helpers shared by the agents: running a turn with full logging, and parsing JSON replies."""
from __future__ import annotations

import json
import re
from typing import TypeVar

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.base import TaskResult as AgentRunResult
from pydantic import BaseModel

from audit.logger import BoundLogger

T = TypeVar("T", bound=BaseModel)

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


async def run_logged(agent: AssistantAgent, task: str, log: BoundLogger) -> str:
    """Run one agent turn; every streamed message (incl. tool calls/results) goes to the audit log.

    Returns the text of the agent's final message.
    """
    log.log("agent_task", agent=agent.name, content=task)
    final_text = ""
    async for item in agent.run_stream(task=task):
        if isinstance(item, AgentRunResult):
            if item.messages:
                last = item.messages[-1]
                final_text = last.content if isinstance(last.content, str) else str(last.content)
            continue
        log.log_agent_message(item)
    return final_text


def close_brackets(text: str) -> str:
    """Repair the bracket structure of model JSON without touching any value.

    Small models often forget to close a list: `[{...}, {...}, "summary": ...` (the `]` is missing), and they
    repeat the same mistake when asked to fix it. Outside strings this inserts a missing `]` before a key that
    appears inside a list, closes lists/objects that end too early or never, and drops stray closers.
    """
    out: list[str] = []
    stack: list[str] = []
    in_str = esc = False
    last_str_start = -1
    for ch in text:
        if in_str:
            out.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str, last_str_start = True, len(out)
        elif ch in "{[":
            stack.append(ch)
        elif ch == "}":
            while stack and stack[-1] == "[":
                out.append("]")
                stack.pop()
            if not stack:
                continue  # stray closer
            stack.pop()
        elif ch == "]":
            while stack and stack[-1] == "{":
                out.append("}")
                stack.pop()
            if not stack:
                continue
            stack.pop()
        elif ch == ":" and stack and stack[-1] == "[" and last_str_start >= 0:
            # a key inside a list: the list should have ended before the comma that precedes this key
            i = last_str_start - 1
            while i >= 0 and out[i].isspace():
                i -= 1
            if i >= 0 and out[i] == ",":
                out.insert(i, "]")
                stack.pop()
        out.append(ch)
    out.extend("}" if b == "{" else "]" for b in reversed(stack))
    return "".join(out)


def parse_json_reply(text: str, model: type[T]) -> T:
    """Parse a model reply into `model`. Accepts bare JSON or a ```json fenced block; repairs brackets the model
    forgot (see close_brackets) before giving up."""
    m = _FENCE.search(text)
    candidate = m.group(1) if m else text
    start, end = candidate.find("{"), candidate.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("No JSON object found in the reply.")
    raw = candidate[start : end + 1]
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = json.loads(close_brackets(raw))  # still invalid -> the caller asks the model to fix it
    return model.model_validate(data)


def _example(node: dict, defs: dict):
    """An example value for a JSON-schema node: placeholders that show shape, not a schema."""
    if "$ref" in node:
        return _example(defs[node["$ref"].split("/")[-1]], defs)
    if "anyOf" in node:
        return _example(next((n for n in node["anyOf"] if n.get("type") != "null"), node["anyOf"][0]), defs)
    if "enum" in node:
        return " | ".join(map(str, node["enum"]))
    t = node.get("type")
    if t == "object":
        return {k: _example(v, defs) for k, v in node.get("properties", {}).items()}
    if t == "array":
        items = dict(node.get("items", {}))
        if "description" in node and "description" not in items:
            items["description"] = node["description"]
        return [_example(items, defs)]
    if t in ("number", "integer"):
        return 0
    if t == "boolean":
        return False
    return f"<{node.get('description') or node.get('title', 'text')}>"


def schema_for_prompt(model: type[BaseModel]) -> str:
    """Show the reply format as an example object.

    Small local models given a raw JSON Schema tend to echo it back ({"properties": ...}).
    An example with placeholders is copied as an instance instead. Code still validates the
    reply against the real Pydantic model, so constraints are enforced there.
    """
    schema = model.model_json_schema()
    example = json.dumps(_example(schema, schema.get("$defs", {})), ensure_ascii=False, indent=1)
    return (f"{example}\n(Replace every <placeholder> and 0 with real values; lists may have any number "
            f"of items; for 'a | b' fields pick one value. Return the object itself, not a schema.)")
