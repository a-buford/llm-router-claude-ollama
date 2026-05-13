"""Config loader tests."""
from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from router.config import load_config


def write_yaml(tmp_path: Path, content: str) -> Path:
    p = tmp_path / "config.yaml"
    p.write_text(textwrap.dedent(content))
    return p


def test_load_valid_config(tmp_path):
    p = write_yaml(
        tmp_path,
        """
        ollama_base_url: http://localhost:11434
        routes:
          vision: { model: llava:13b }
          coding: { model: qwen3.5-coder }
          agentic: { model: glm-4.7-flash }
          general: { model: qwen3.5 }
          fallback: { model: qwen3.5 }
        """,
    )
    cfg = load_config(p)
    assert cfg.routes["vision"].model == "llava:13b"
    assert cfg.routes["agentic"].model == "glm-4.7-flash"
    assert cfg.listen_port == 11435  # default


def test_missing_required_route_raises(tmp_path):
    p = write_yaml(
        tmp_path,
        """
        routes:
          vision: { model: llava:13b }
          coding: { model: qwen3.5-coder }
          general: { model: qwen3.5 }
          fallback: { model: qwen3.5 }
        """,
    )
    with pytest.raises(ValueError, match="agentic"):
        load_config(p)


def test_route_for_returns_fallback_for_unknown(tmp_path):
    p = write_yaml(
        tmp_path,
        """
        routes:
          vision: { model: llava:13b }
          coding: { model: qwen3.5-coder }
          agentic: { model: glm-4.7-flash }
          general: { model: qwen3.5 }
          fallback: { model: qwen-fallback }
        """,
    )
    cfg = load_config(p)
    assert cfg.route_for("nonsense").model == "qwen-fallback"
