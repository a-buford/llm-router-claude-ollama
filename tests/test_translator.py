"""Translator tests: Anthropic <-> Ollama shape."""
from __future__ import annotations

from router.translator import anthropic_to_ollama, ollama_to_anthropic


def test_basic_text_request():
    payload = {
        "model": "claude-sonnet-4",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 100,
        "temperature": 0.7,
    }
    out = anthropic_to_ollama(payload, target_model="qwen3.5")
    assert out["model"] == "qwen3.5"
    assert out["messages"] == [{"role": "user", "content": "Hello"}]
    assert out["options"]["num_predict"] == 100
    assert out["options"]["temperature"] == 0.7


def test_system_prompt_passthrough():
    payload = {
        "system": "Be concise.",
        "messages": [{"role": "user", "content": "Hi"}],
    }
    out = anthropic_to_ollama(payload, "qwen3.5")
    assert out["messages"][0] == {"role": "system", "content": "Be concise."}
    assert out["messages"][1]["role"] == "user"


def test_image_block_translated():
    payload = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What's here?"},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": "iVBOR",
                        },
                    },
                ],
            }
        ]
    }
    out = anthropic_to_ollama(payload, "llava:13b")
    msg = out["messages"][0]
    assert msg["role"] == "user"
    assert "What's here?" in msg["content"]
    assert msg["images"] == ["iVBOR"]


def test_tools_translated_to_openai_shape():
    payload = {
        "messages": [{"role": "user", "content": "do x"}],
        "tools": [
            {
                "name": "bash",
                "description": "run a shell command",
                "input_schema": {"type": "object", "properties": {"cmd": {"type": "string"}}},
            }
        ],
    }
    out = anthropic_to_ollama(payload, "glm-4.7-flash")
    assert out["tools"][0]["type"] == "function"
    assert out["tools"][0]["function"]["name"] == "bash"
    assert out["tools"][0]["function"]["parameters"]["properties"]["cmd"]["type"] == "string"


def test_response_translation_text():
    ollama_resp = {
        "model": "qwen3.5",
        "message": {"role": "assistant", "content": "Hello!"},
        "done": True,
        "prompt_eval_count": 5,
        "eval_count": 2,
    }
    out = ollama_to_anthropic(ollama_resp, "qwen3.5")
    assert out["type"] == "message"
    assert out["role"] == "assistant"
    assert out["content"][0] == {"type": "text", "text": "Hello!"}
    assert out["usage"]["input_tokens"] == 5
    assert out["usage"]["output_tokens"] == 2
    assert out["stop_reason"] == "end_turn"


def test_response_translation_tool_calls():
    ollama_resp = {
        "model": "glm-4.7-flash",
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"function": {"name": "bash", "arguments": {"cmd": "ls"}}}
            ],
        },
        "done": True,
    }
    out = ollama_to_anthropic(ollama_resp, "glm-4.7-flash")
    assert out["stop_reason"] == "tool_use"
    tool_block = next(b for b in out["content"] if b["type"] == "tool_use")
    assert tool_block["name"] == "bash"
    assert tool_block["input"] == {"cmd": "ls"}
    assert tool_block["id"].startswith("toolu_")


def test_response_max_tokens_stop_reason():
    ollama_resp = {
        "message": {"content": "truncated..."},
        "done": True,
        "done_reason": "length",
    }
    out = ollama_to_anthropic(ollama_resp, "qwen3.5")
    assert out["stop_reason"] == "max_tokens"
