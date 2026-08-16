"""Offline stand-in for a real LLM backend.

Used automatically by llm_config.py when no OpenAI/Azure credentials are
configured, so the full two-agent pipeline (tool-calling, agent-as-tool
handoff, synthesis) can be run and demoed end-to-end without API access.

It is deliberately "dumb": it does not do any retrieval or reasoning itself
-- it only decides *when* to call the one tool each agent has, and, once a
tool result comes back, performs simple deterministic text formatting to
stand in for what an LLM would write. All real retrieval logic lives in
retriever_tool.py and runs identically regardless of which model is used.
"""

from __future__ import annotations

import json
import re
import uuid

from agents.models.interface import Model, ModelProvider, ModelResponse
from agents.usage import Usage
from openai.types.responses import (
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
)


def _extract_latest_user_text(input_items: list[dict]) -> str:
    for item in reversed(input_items):
        if isinstance(item, dict) and item.get("role") == "user":
            content = item.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return " ".join(
                    part.get("text", "") for part in content if isinstance(part, dict)
                ).strip()
    return ""


def _first_param_name(tool) -> str:
    props = (getattr(tool, "params_json_schema", None) or {}).get("properties", {})
    return next(iter(props), "input")


def _find_call_name(input_items: list[dict], call_id: str) -> str | None:
    for item in input_items:
        if isinstance(item, dict) and item.get("type") == "function_call" and item.get("call_id") == call_id:
            return item.get("name")
    return None


def _relay_raw_snippets(tool_output: str) -> str:
    """Data Retriever's behavior: pass the raw snippets through unmodified."""
    return tool_output


def _synthesize_report(query: str, snippets_text: str) -> str:
    """Report Generator's behavior: merge snippets into one clean, deduped answer."""
    if snippets_text.strip().startswith("No relevant information"):
        return (
            f'I could not find information about "{query}" in this tenant\'s knowledge base. '
            "Please rephrase the question or check with the relevant team directly."
        )

    blocks = re.split(r"\n\n(?=\[Snippet)", snippets_text.strip())
    seen_sentences: set[str] = set()
    sections: list[tuple[str, str]] = []

    for block in blocks:
        match = re.match(r"\[Snippet \d+ \| Source section: (.+?)\]\n(.*)", block, re.DOTALL)
        if not match:
            continue
        heading, body = match.group(1).strip(), match.group(2).strip()

        kept_sentences = []
        for sentence in re.split(r"(?<=[.!?])\s+", body):
            key = sentence.strip().lower()[:60]
            if key and key not in seen_sentences:
                seen_sentences.add(key)
                kept_sentences.append(sentence.strip())

        if kept_sentences:
            sections.append((heading, " ".join(kept_sentences)))

    title = query.strip().rstrip("?")
    lines = [f"## {title}", ""]
    for heading, body in sections:
        lines.append(f"**{heading}**")
        lines.append(body)
        lines.append("")
    lines.append("_Source: tenant knowledge base_")
    return "\n".join(lines).strip()


class MockModel(Model):
    """Stateless mock: decides its action purely from the conversation so far."""

    async def get_response(
        self,
        system_instructions,
        input,
        model_settings,
        tools,
        output_schema,
        handoffs,
        tracing,
        *,
        previous_response_id,
        conversation_id,
        prompt,
    ) -> ModelResponse:
        items = input if isinstance(input, list) else [{"role": "user", "content": input}]
        last_is_tool_output = bool(items) and items[-1].get("type") == "function_call_output"

        if not last_is_tool_output and tools:
            query_text = _extract_latest_user_text(items)
            tool = tools[0]
            call = ResponseFunctionToolCall(
                type="function_call",
                call_id=f"call_{uuid.uuid4().hex[:8]}",
                name=tool.name,
                arguments=json.dumps({_first_param_name(tool): query_text}),
                id=f"fc_{uuid.uuid4().hex[:8]}",
            )
            return ModelResponse(output=[call], usage=Usage(), response_id=f"mock-{uuid.uuid4().hex[:8]}")

        if last_is_tool_output:
            last = items[-1]
            tool_output = str(last.get("output", ""))
            call_name = _find_call_name(items, last.get("call_id"))
            query_text = _extract_latest_user_text(items)

            if call_name == "search_knowledge_base":
                text = _relay_raw_snippets(tool_output)
            else:
                text = _synthesize_report(query_text, tool_output)
        else:
            text = _extract_latest_user_text(items)

        message = ResponseOutputMessage(
            id=f"msg_{uuid.uuid4().hex[:8]}",
            role="assistant",
            status="completed",
            type="message",
            content=[ResponseOutputText(type="output_text", text=text, annotations=[])],
        )
        return ModelResponse(output=[message], usage=Usage(), response_id=f"mock-{uuid.uuid4().hex[:8]}")

    def stream_response(self, *args, **kwargs):
        raise NotImplementedError("Streaming is not supported by the offline mock model.")


class MockModelProvider(ModelProvider):
    def get_model(self, model_name: str | None = None) -> Model:
        return MockModel()
