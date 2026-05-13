"""Translate between Anthropic Messages API and Ollama's /api/chat format.

Claude Code talks Anthropic-style. Ollama speaks its own chat format. This
module converts in both directions, including streaming SSE.
"""
from __future__ import annotations

import json
import time
import uuid
from typing import Any, AsyncIterator


# -----------------------------------------------------------------------------
# Request: Anthropic -> Ollama
# -----------------------------------------------------------------------------


def _flatten_content(content: Any) -> tuple[str, list[str]]:
    """Convert Anthropic content (str or block list) to (text, [image_b64,...])."""
    if isinstance(content, str):
        return content, []
    if not isinstance(content, list):
        return "", []

    text_parts: list[str] = []
    images: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "text":
            t = block.get("text", "")
            if isinstance(t, str):
                text_parts.append(t)
        elif btype == "image":
            source = block.get("source", {})
            if isinstance(source, dict) and source.get("type") == "base64":
                data = source.get("data")
                if isinstance(data, str):
                    images.append(data)
        elif btype == "tool_use":
            # Represent tool_use blocks as text so non-tool models still see context
            text_parts.append(
                f"[tool_use name={block.get('name')} input={json.dumps(block.get('input', {}))}]"
            )
        elif btype == "tool_result":
            content_inner = block.get("content", "")
            if isinstance(content_inner, list):
                content_inner, _ = _flatten_content(content_inner)
            text_parts.append(f"[tool_result: {content_inner}]")
    return "\n".join(text_parts), images


def anthropic_to_ollama(payload: dict, target_model: str) -> dict:
    """Convert an Anthropic /v1/messages payload to Ollama /api/chat payload."""
    messages: list[dict] = []

    # System prompt -> system message
    system = payload.get("system")
    if isinstance(system, list):
        system_text, _ = _flatten_content(system)
    else:
        system_text = system if isinstance(system, str) else ""
    if system_text:
        messages.append({"role": "system", "content": system_text})

    # Conversation messages
    for msg in payload.get("messages", []):
        role = msg.get("role", "user")
        text, images = _flatten_content(msg.get("content"))
        ollama_msg: dict[str, Any] = {"role": role, "content": text}
        if images:
            ollama_msg["images"] = images
        messages.append(ollama_msg)

    ollama_payload: dict[str, Any] = {
        "model": target_model,
        "messages": messages,
        "stream": payload.get("stream", False),
    }

    # Pass through tools if the model supports it. Ollama uses OpenAI-style tool defs.
    tools = payload.get("tools")
    if tools:
        ollama_payload["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": t.get("name"),
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema", {}),
                },
            }
            for t in tools
            if isinstance(t, dict)
        ]

    # Sampling params
    options: dict[str, Any] = {}
    if "temperature" in payload:
        options["temperature"] = payload["temperature"]
    if "top_p" in payload:
        options["top_p"] = payload["top_p"]
    if "max_tokens" in payload:
        options["num_predict"] = payload["max_tokens"]
    if "stop_sequences" in payload:
        options["stop"] = payload["stop_sequences"]
    if options:
        ollama_payload["options"] = options

    return ollama_payload


# -----------------------------------------------------------------------------
# Response: Ollama -> Anthropic (non-streaming)
# -----------------------------------------------------------------------------


def _anthropic_msg_id() -> str:
    return f"msg_{uuid.uuid4().hex[:24]}"


def ollama_to_anthropic(ollama_response: dict, model: str) -> dict:
    """Convert a non-streaming Ollama response to Anthropic Messages format."""
    msg = ollama_response.get("message", {})
    text = msg.get("content", "") or ""
    tool_calls = msg.get("tool_calls") or []

    content_blocks: list[dict] = []
    if text:
        content_blocks.append({"type": "text", "text": text})
    for tc in tool_calls:
        fn = tc.get("function", {}) if isinstance(tc, dict) else {}
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {"_raw": args}
        content_blocks.append(
            {
                "type": "tool_use",
                "id": f"toolu_{uuid.uuid4().hex[:24]}",
                "name": fn.get("name"),
                "input": args,
            }
        )

    stop_reason = "tool_use" if tool_calls else "end_turn"
    if ollama_response.get("done_reason") == "length":
        stop_reason = "max_tokens"

    return {
        "id": _anthropic_msg_id(),
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content_blocks or [{"type": "text", "text": ""}],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": ollama_response.get("prompt_eval_count", 0),
            "output_tokens": ollama_response.get("eval_count", 0),
        },
    }


# -----------------------------------------------------------------------------
# Response: Ollama -> Anthropic (streaming SSE)
# -----------------------------------------------------------------------------


def _sse(event: str, data: dict) -> bytes:
    """Format a Server-Sent Event."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode("utf-8")


async def stream_ollama_to_anthropic(
    ollama_lines: AsyncIterator[bytes],
    model: str,
) -> AsyncIterator[bytes]:
    """Convert Ollama's NDJSON stream into Anthropic SSE events."""
    message_id = _anthropic_msg_id()

    # message_start
    yield _sse(
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": message_id,
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 0, "output_tokens": 0},
            },
        },
    )

    text_block_open = False
    output_tokens = 0
    input_tokens = 0
    stop_reason = "end_turn"

    async for raw_line in ollama_lines:
        line = raw_line.strip()
        if not line:
            continue
        try:
            chunk = json.loads(line)
        except json.JSONDecodeError:
            continue

        delta_text = (chunk.get("message") or {}).get("content", "")
        if delta_text:
            if not text_block_open:
                yield _sse(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {"type": "text", "text": ""},
                    },
                )
                text_block_open = True
            yield _sse(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": delta_text},
                },
            )

        if chunk.get("done"):
            input_tokens = chunk.get("prompt_eval_count", 0)
            output_tokens = chunk.get("eval_count", 0)
            if chunk.get("done_reason") == "length":
                stop_reason = "max_tokens"
            tool_calls = (chunk.get("message") or {}).get("tool_calls") or []
            if tool_calls:
                stop_reason = "tool_use"
            break

    if text_block_open:
        yield _sse(
            "content_block_stop",
            {"type": "content_block_stop", "index": 0},
        )

    yield _sse(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"output_tokens": output_tokens, "input_tokens": input_tokens},
        },
    )
    yield _sse("message_stop", {"type": "message_stop"})


# Marker so callers know this module loaded
_LOADED_AT = time.time()
