"""Configuration loader for the LLM router."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class RouteConfig(BaseModel):
    """Per-category model assignment."""

    model: str
    description: str = ""
    requires_tools: bool = False
    supports_vision: bool = False


class ClassifierConfig(BaseModel):
    """Optional LLM classifier fallback for ambiguous requests."""

    enabled: bool = True
    model: str = "qwen3.5:0.5b"
    timeout_seconds: float = 3.0
    # Only invoke classifier when heuristic confidence is below this threshold
    confidence_threshold: float = 0.6


class HeuristicsConfig(BaseModel):
    """Tunable thresholds for the rule-based router."""

    # Token count above which we treat the request as "complex" and prefer
    # the reasoning model over the general model.
    long_context_tokens: int = 4000
    # Number of code blocks / file path mentions above which we route to coder.
    coding_signal_threshold: int = 1
    # Number of tool definitions above which we treat as agentic.
    tools_threshold: int = 1


class RouterConfig(BaseModel):
    """Top-level router configuration."""

    ollama_base_url: str = "http://localhost:11434"
    listen_host: str = "127.0.0.1"
    listen_port: int = 11435
    request_timeout_seconds: float = 600.0

    # Routes by category. Keys MUST include: vision, coding, agentic, general, fallback.
    routes: dict[str, RouteConfig]

    # Allow clients to override routing via X-Route-Category or X-Route-Model headers.
    allow_header_override: bool = True

    classifier: ClassifierConfig = Field(default_factory=ClassifierConfig)
    heuristics: HeuristicsConfig = Field(default_factory=HeuristicsConfig)

    # Logging
    log_level: str = "INFO"
    log_routing_decisions: bool = True

    def route_for(self, category: str) -> RouteConfig:
        """Look up route, falling back to 'fallback' route if missing."""
        if category in self.routes:
            return self.routes[category]
        return self.routes["fallback"]


_DEFAULT_CONFIG_PATHS = [
    Path("./config.yaml"),
    Path("./router-config.yaml"),
    Path.home() / ".config" / "llm-router" / "config.yaml",
    Path("/etc/llm-router/config.yaml"),
]


def load_config(path: str | os.PathLike | None = None) -> RouterConfig:
    """Load router configuration from YAML.

    Resolution order:
        1. Explicit path argument
        2. LLM_ROUTER_CONFIG env var
        3. ./config.yaml, ./router-config.yaml
        4. ~/.config/llm-router/config.yaml
        5. /etc/llm-router/config.yaml
    """
    candidates: list[Path] = []
    if path:
        candidates.append(Path(path))
    env_path = os.environ.get("LLM_ROUTER_CONFIG")
    if env_path:
        candidates.append(Path(env_path))
    candidates.extend(_DEFAULT_CONFIG_PATHS)

    for candidate in candidates:
        if candidate.is_file():
            with candidate.open("r", encoding="utf-8") as f:
                raw: dict[str, Any] = yaml.safe_load(f) or {}
            cfg = RouterConfig.model_validate(raw)
            _validate_routes(cfg)
            return cfg

    raise FileNotFoundError(
        "No config file found. Looked in: "
        + ", ".join(str(c) for c in candidates)
    )


def _validate_routes(cfg: RouterConfig) -> None:
    """Ensure required route categories exist."""
    required = {"vision", "coding", "agentic", "general", "fallback"}
    missing = required - cfg.routes.keys()
    if missing:
        raise ValueError(
            f"Config is missing required route categories: {sorted(missing)}. "
            f"Got: {sorted(cfg.routes.keys())}"
        )
