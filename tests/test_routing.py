"""Heuristic routing tests."""
from __future__ import annotations

from router.routing import heuristic_route


def test_vision_image_block(cfg):
    payload = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What's in this?"},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": "abc123",
                        },
                    },
                ],
            }
        ]
    }
    d = heuristic_route(payload, cfg)
    assert d.category == "vision"
    assert d.model == "llava:13b"
    assert d.confidence == 1.0


def test_vision_text_intent(cfg):
    payload = {
        "messages": [{"role": "user", "content": "Describe this screenshot for me"}]
    }
    d = heuristic_route(payload, cfg)
    assert d.category == "vision"


def test_agentic_tools_defined(cfg):
    payload = {
        "messages": [{"role": "user", "content": "Help me with my project"}],
        "tools": [
            {"name": "bash", "description": "run shell", "input_schema": {}},
            {"name": "edit_file", "description": "edit", "input_schema": {}},
        ],
    }
    d = heuristic_route(payload, cfg)
    assert d.category == "agentic"
    assert d.model == "glm-4.7-flash"


def test_coding_with_code_block(cfg):
    payload = {
        "messages": [
            {
                "role": "user",
                "content": "Fix this:\n```python\ndef foo():\n    return None\n```",
            }
        ]
    }
    d = heuristic_route(payload, cfg)
    assert d.category == "coding"
    assert d.model == "qwen3.5-coder:latest"


def test_coding_with_file_path(cfg):
    payload = {
        "messages": [
            {"role": "user", "content": "Take a look at src/app.py and tell me why it crashes"}
        ]
    }
    d = heuristic_route(payload, cfg)
    assert d.category == "coding"


def test_coding_intent_keyword(cfg):
    payload = {
        "messages": [
            {"role": "user", "content": "I keep getting a null pointer exception in production"}
        ]
    }
    d = heuristic_route(payload, cfg)
    assert d.category == "coding"


def test_general_default(cfg):
    payload = {"messages": [{"role": "user", "content": "What's the capital of France?"}]}
    d = heuristic_route(payload, cfg)
    assert d.category == "general"
    assert d.model == "qwen3.5:latest"
    # Default has low confidence so classifier can step in if enabled
    assert d.confidence <= 0.6


def test_long_context_picks_general(cfg):
    # Build a long context with no obvious coding/vision/tool signals
    long_text = "Lorem ipsum dolor sit amet. " * 1000
    payload = {"messages": [{"role": "user", "content": long_text}]}
    d = heuristic_route(payload, cfg)
    assert d.category == "general"
    assert d.confidence >= 0.7


def test_priority_vision_over_coding(cfg):
    """Image content should beat coding signals."""
    payload = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Look at this stack trace screenshot"},
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/png", "data": "x"},
                    },
                ],
            }
        ]
    }
    d = heuristic_route(payload, cfg)
    assert d.category == "vision"


def test_priority_tools_over_coding(cfg):
    """Tool definitions should beat coding signals (agentic wins)."""
    payload = {
        "messages": [
            {"role": "user", "content": "Refactor my code in /src/main.py"}
        ],
        "tools": [{"name": "bash", "description": "x", "input_schema": {}}],
    }
    d = heuristic_route(payload, cfg)
    assert d.category == "agentic"


def test_system_prompt_text_is_considered(cfg):
    """Signals in the system prompt should influence routing too."""
    payload = {
        "system": "You help users debug Python tracebacks and refactor functions.",
        "messages": [{"role": "user", "content": "Hi"}],
    }
    d = heuristic_route(payload, cfg)
    assert d.category == "coding"
