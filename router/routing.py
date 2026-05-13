"""Routing logic — heuristics first, classifier fallback."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

import httpx

from .config import RouterConfig

logger = logging.getLogger(__name__)


@dataclass
class RoutingDecision:
    """Result of a routing decision, including reasoning for observability."""

    category: str
    model: str
    confidence: float
    reason: str
    used_classifier: bool = False


# -----------------------------------------------------------------------------
# Signal extraction
# -----------------------------------------------------------------------------

# Regex for fenced code blocks
_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```")
# Regex for file path mentions (.py, .ts, /src/, etc.)
_FILE_PATH_RE = re.compile(
    r"(?:(?:\b|/)[\w.-]+\.(?:py|js|ts|tsx|jsx|go|rs|java|c|cpp|h|hpp|"
    r"sh|yml|yaml|toml|json|md|rb|php|cs|swift|kt|scala|sql)\b)"
    r"|(?:\b(?:/[\w.-]+){2,})"
)
# Regex for clear coding intent
_CODING_INTENT_RE = re.compile(
    r"\b(refactor|debug|stack trace|traceback|compile|implement|function|class|"
    r"variable|bug|exception|null pointer|segfault|merge conflict|git diff|"
    r"unit test|pytest|npm|cargo|pip install)\b",
    re.IGNORECASE,
)
# Regex for vision-y intent in text
_VISION_INTENT_RE = re.compile(
    r"\b(this image|the image|this screenshot|the screenshot|"
    r"this picture|the picture|what'?s in this|describe (?:this|the) (?:image|picture|photo))\b",
    re.IGNORECASE,
)


def _extract_text(content: Any) -> str:
    """Flatten Anthropic-style content (string or list of blocks) into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                btype = block.get("type")
                if btype == "text" and isinstance(block.get("text"), str):
                    parts.append(block["text"])
                # We don't extract image bytes; presence is detected separately.
        return "\n".join(parts)
    return ""


def _has_image_blocks(messages: list[dict]) -> bool:
    """Return True if any message content contains an image block."""
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "image":
                    return True
    return False


def _count_tools(payload: dict) -> int:
    tools = payload.get("tools")
    if isinstance(tools, list):
        return len(tools)
    return 0


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token. Good enough for routing."""
    return len(text) // 4


# -----------------------------------------------------------------------------
# Heuristic router
# -----------------------------------------------------------------------------


def heuristic_route(payload: dict, cfg: RouterConfig) -> RoutingDecision:
    """Apply heuristic rules. Returns a RoutingDecision with a confidence score.

    Priority order (highest signal wins):
        1. Image blocks in messages    -> vision
        2. Tools defined in request    -> agentic
        3. Coding signals in text      -> coding
        4. Long context / complex      -> general (reasoning)
        5. Default                     -> general
    """
    messages = payload.get("messages", [])
    text = "\n".join(_extract_text(m.get("content")) for m in messages)
    system = payload.get("system", "")
    if isinstance(system, list):
        system = _extract_text(system)
    full_text = f"{system}\n{text}"

    # --- 1. Vision: explicit image content ---
    if _has_image_blocks(messages):
        return RoutingDecision(
            category="vision",
            model=cfg.route_for("vision").model,
            confidence=1.0,
            reason="message contains image content block",
        )

    # --- 1b. Vision intent in text (e.g. user typed about an image but no block) ---
    if _VISION_INTENT_RE.search(full_text):
        return RoutingDecision(
            category="vision",
            model=cfg.route_for("vision").model,
            confidence=0.7,
            reason="text references images/screenshots",
        )

    # --- 2. Agentic: tools defined in the request ---
    tool_count = _count_tools(payload)
    if tool_count >= cfg.heuristics.tools_threshold:
        return RoutingDecision(
            category="agentic",
            model=cfg.route_for("agentic").model,
            confidence=1.0,
            reason=f"request defines {tool_count} tool(s)",
        )

    # --- 3. Coding: code blocks, file paths, or coding intent ---
    code_blocks = len(_CODE_BLOCK_RE.findall(full_text))
    file_paths = len(_FILE_PATH_RE.findall(full_text))
    coding_intent = bool(_CODING_INTENT_RE.search(full_text))
    coding_signal = code_blocks + file_paths + (1 if coding_intent else 0)

    if coding_signal >= cfg.heuristics.coding_signal_threshold:
        # Higher confidence with multiple independent signals
        confidence = min(1.0, 0.55 + 0.15 * coding_signal)
        return RoutingDecision(
            category="coding",
            model=cfg.route_for("coding").model,
            confidence=confidence,
            reason=(
                f"coding signals: {code_blocks} code block(s), "
                f"{file_paths} path mention(s), intent={coding_intent}"
            ),
        )

    # --- 4. Long-context / complex requests benefit from reasoning model ---
    token_estimate = _estimate_tokens(full_text)
    if token_estimate > cfg.heuristics.long_context_tokens:
        return RoutingDecision(
            category="general",
            model=cfg.route_for("general").model,
            confidence=0.8,
            reason=f"long context (~{token_estimate} tokens)",
        )

    # --- 5. Default: general, but flag as uncertain so classifier can step in ---
    return RoutingDecision(
        category="general",
        model=cfg.route_for("general").model,
        confidence=0.5,
        reason="no strong signals; default to general",
    )


# -----------------------------------------------------------------------------
# Classifier fallback
# -----------------------------------------------------------------------------

_CLASSIFIER_SYSTEM_PROMPT = """You are a request classifier. Read the user's request and classify it into EXACTLY ONE of these categories:

- vision: anything about images, screenshots, photos, visual content
- coding: writing, debugging, refactoring, or reviewing code; questions about programming languages, libraries, error messages, build tools
- agentic: multi-step tasks that need tool use (file edits, shell commands, web search, API calls)
- general: everything else — Q&A, explanations, brainstorming, writing, casual conversation

Reply with ONLY the single category word. No punctuation, no explanation.
"""


async def classify_with_llm(
    payload: dict,
    cfg: RouterConfig,
    http_client: httpx.AsyncClient,
) -> RoutingDecision | None:
    """Use a tiny LLM to classify ambiguous requests. Returns None on failure."""
    if not cfg.classifier.enabled:
        return None

    messages = payload.get("messages", [])
    user_text = "\n".join(
        _extract_text(m.get("content"))
        for m in messages
        if m.get("role") == "user"
    )
    # Trim to keep classification cheap
    snippet = user_text[:2000]

    ollama_payload = {
        "model": cfg.classifier.model,
        "messages": [
            {"role": "system", "content": _CLASSIFIER_SYSTEM_PROMPT},
            {"role": "user", "content": snippet},
        ],
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 8},
    }

    try:
        resp = await http_client.post(
            f"{cfg.ollama_base_url}/api/chat",
            json=ollama_payload,
            timeout=cfg.classifier.timeout_seconds,
        )
        resp.raise_for_status()
        data = resp.json()
        raw = (data.get("message") or {}).get("content", "").strip().lower()
        # Strip punctuation, take first word
        word = re.split(r"[^a-z]+", raw)[0] if raw else ""

        if word in {"vision", "coding", "agentic", "general"}:
            return RoutingDecision(
                category=word,
                model=cfg.route_for(word).model,
                confidence=0.85,
                reason=f"classifier ({cfg.classifier.model}) selected '{word}'",
                used_classifier=True,
            )
        logger.warning("Classifier returned unrecognized category: %r", raw)
        return None
    except (httpx.HTTPError, ValueError) as e:
        logger.warning("Classifier call failed: %s", e)
        return None


# -----------------------------------------------------------------------------
# Top-level dispatcher
# -----------------------------------------------------------------------------


async def route_request(
    payload: dict,
    cfg: RouterConfig,
    http_client: httpx.AsyncClient,
    header_override_category: str | None = None,
    header_override_model: str | None = None,
) -> RoutingDecision:
    """Choose the best model for this request.

    Order of precedence:
        1. X-Route-Model header (if allowed)
        2. X-Route-Category header (if allowed)
        3. Heuristic decision (if confidence >= threshold)
        4. Classifier fallback (if enabled)
        5. Heuristic decision (low confidence, last resort)
    """
    # --- Explicit overrides ---
    if cfg.allow_header_override and header_override_model:
        return RoutingDecision(
            category="override",
            model=header_override_model,
            confidence=1.0,
            reason="X-Route-Model header override",
        )
    if cfg.allow_header_override and header_override_category:
        route = cfg.route_for(header_override_category)
        return RoutingDecision(
            category=header_override_category,
            model=route.model,
            confidence=1.0,
            reason="X-Route-Category header override",
        )

    # --- Heuristic ---
    decision = heuristic_route(payload, cfg)

    # --- Classifier fallback for low-confidence calls ---
    if (
        cfg.classifier.enabled
        and decision.confidence < cfg.classifier.confidence_threshold
    ):
        classified = await classify_with_llm(payload, cfg, http_client)
        if classified is not None:
            return classified

    return decision
