"""Shared pytest fixtures."""
from __future__ import annotations

import pytest

from router.config import ClassifierConfig, HeuristicsConfig, RouteConfig, RouterConfig


@pytest.fixture
def cfg() -> RouterConfig:
    return RouterConfig(
        ollama_base_url="http://localhost:11434",
        routes={
            "vision": RouteConfig(model="llava:13b", supports_vision=True),
            "coding": RouteConfig(model="qwen3.5-coder:latest"),
            "agentic": RouteConfig(model="glm-4.7-flash", requires_tools=True),
            "general": RouteConfig(model="qwen3.5:latest"),
            "fallback": RouteConfig(model="qwen3.5:latest"),
        },
        classifier=ClassifierConfig(enabled=False),
        heuristics=HeuristicsConfig(),
    )
