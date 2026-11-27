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


def parse_json_reply(text: str, model: type[T]) -> T:
    """Parse a model reply into `model`. Accepts bare JSON or a ```json fenced block."""
    m = _FENCE.search(text)
    candidate = m.group(1) if m else text
    start, end = candidate.find("{"), candidate.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("No JSON object found in the reply.")
    return model.model_validate(json.loads(candidate[start : end + 1]))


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
