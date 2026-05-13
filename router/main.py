"""FastAPI app: Anthropic-compatible proxy in front of Ollama."""
from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from typing import AsyncIterator

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from . import __version__
from .config import RouterConfig, load_config
from .routing import RoutingDecision, route_request
from .translator import (
    anthropic_to_ollama,
    ollama_to_anthropic,
    stream_ollama_to_anthropic,
)

logger = logging.getLogger("llm_router")


# -----------------------------------------------------------------------------
# App state
# -----------------------------------------------------------------------------


class AppState:
    config: RouterConfig
    http_client: httpx.AsyncClient


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg_path = os.environ.get("LLM_ROUTER_CONFIG")
    state.config = load_config(cfg_path)

    logging.basicConfig(
        level=state.config.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logger.info("LLM Router v%s starting", __version__)
    logger.info("Ollama backend: %s", state.config.ollama_base_url)
    logger.info("Routes:")
    for cat, route in state.config.routes.items():
        logger.info("  %-10s -> %s", cat, route.model)

    state.http_client = httpx.AsyncClient(
        timeout=httpx.Timeout(state.config.request_timeout_seconds),
    )
    try:
        yield
    finally:
        await state.http_client.aclose()


app = FastAPI(
    title="LLM Router",
    description="Anthropic-compatible proxy that dispatches to Ollama models",
    version=__version__,
    lifespan=lifespan,
)


# -----------------------------------------------------------------------------
# Health & introspection
# -----------------------------------------------------------------------------


@app.get("/health")
async def health() -> dict:
    """Liveness probe + backend reachability check."""
    cfg = state.config
    try:
        r = await state.http_client.get(
            f"{cfg.ollama_base_url}/api/tags", timeout=3.0
        )
        ollama_ok = r.status_code == 200
    except httpx.HTTPError:
        ollama_ok = False
    return {
        "status": "ok",
        "version": __version__,
        "ollama_reachable": ollama_ok,
        "ollama_base_url": cfg.ollama_base_url,
    }


@app.get("/routes")
async def list_routes() -> dict:
    """Show current routing table."""
    cfg = state.config
    return {
        "routes": {k: v.model_dump() for k, v in cfg.routes.items()},
        "classifier": cfg.classifier.model_dump(),
        "heuristics": cfg.heuristics.model_dump(),
        "allow_header_override": cfg.allow_header_override,
    }


@app.post("/explain")
async def explain_route(request: Request) -> dict:
    """Dry-run: classify a request without forwarding it. Useful for debugging."""
    body = await request.json()
    decision = await route_request(
        body,
        state.config,
        state.http_client,
        header_override_category=request.headers.get("x-route-category"),
        header_override_model=request.headers.get("x-route-model"),
    )
    return {
        "category": decision.category,
        "model": decision.model,
        "confidence": decision.confidence,
        "reason": decision.reason,
        "used_classifier": decision.used_classifier,
    }


# -----------------------------------------------------------------------------
# Main proxy endpoint — Anthropic Messages API
# -----------------------------------------------------------------------------


@app.post("/v1/messages")
async def messages(
    request: Request,
    x_route_category: str | None = Header(default=None),
    x_route_model: str | None = Header(default=None),
):
    """Anthropic-compatible chat endpoint. Routes and proxies to Ollama."""
    try:
        payload = await request.json()
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    cfg = state.config

    # --- Decide which model to use ---
    decision: RoutingDecision = await route_request(
        payload,
        cfg,
        state.http_client,
        header_override_category=x_route_category,
        header_override_model=x_route_model,
    )

    if cfg.log_routing_decisions:
        logger.info(
            "route -> %s (model=%s, confidence=%.2f, classifier=%s): %s",
            decision.category,
            decision.model,
            decision.confidence,
            decision.used_classifier,
            decision.reason,
        )

    # --- Translate request ---
    ollama_payload = anthropic_to_ollama(payload, decision.model)
    stream = bool(payload.get("stream", False))

    # --- Forward to Ollama ---
    if stream:
        return StreamingResponse(
            _stream_proxy(ollama_payload, decision),
            media_type="text/event-stream",
            headers={
                "X-Routed-Model": decision.model,
                "X-Routed-Category": decision.category,
                "Cache-Control": "no-cache",
            },
        )
    return await _proxy_nonstreaming(ollama_payload, decision)


async def _proxy_nonstreaming(
    ollama_payload: dict, decision: RoutingDecision
) -> JSONResponse:
    cfg = state.config
    try:
        resp = await state.http_client.post(
            f"{cfg.ollama_base_url}/api/chat",
            json=ollama_payload,
        )
    except httpx.HTTPError as e:
        logger.error("Ollama request failed: %s", e)
        raise HTTPException(status_code=502, detail=f"Ollama unreachable: {e}")

    if resp.status_code != 200:
        # Forward Ollama's error so the client sees something useful.
        try:
            err_body = resp.json()
        except json.JSONDecodeError:
            err_body = {"error": resp.text}
        return JSONResponse(
            status_code=resp.status_code,
            content={
                "type": "error",
                "error": {
                    "type": "upstream_error",
                    "message": f"Ollama returned {resp.status_code} "
                    f"for model {decision.model}",
                    "upstream": err_body,
                    "routed_model": decision.model,
                    "routed_category": decision.category,
                },
            },
        )

    data = resp.json()
    anthropic_response = ollama_to_anthropic(data, decision.model)
    return JSONResponse(
        content=anthropic_response,
        headers={
            "X-Routed-Model": decision.model,
            "X-Routed-Category": decision.category,
        },
    )


async def _stream_proxy(
    ollama_payload: dict, decision: RoutingDecision
) -> AsyncIterator[bytes]:
    cfg = state.config
    try:
        async with state.http_client.stream(
            "POST",
            f"{cfg.ollama_base_url}/api/chat",
            json=ollama_payload,
        ) as upstream:
            if upstream.status_code != 200:
                err_text = await upstream.aread()
                logger.error(
                    "Ollama stream error %s: %s",
                    upstream.status_code,
                    err_text[:500],
                )
                # Surface as a single Anthropic-style error event
                err_event = json.dumps(
                    {
                        "type": "error",
                        "error": {
                            "type": "upstream_error",
                            "message": err_text.decode("utf-8", errors="replace"),
                            "routed_model": decision.model,
                        },
                    }
                )
                yield f"event: error\ndata: {err_event}\n\n".encode("utf-8")
                return

            async def line_iter() -> AsyncIterator[bytes]:
                async for raw in upstream.aiter_lines():
                    if raw:
                        yield raw.encode("utf-8")

            async for sse_chunk in stream_ollama_to_anthropic(
                line_iter(), decision.model
            ):
                yield sse_chunk
    except httpx.HTTPError as e:
        logger.error("Stream proxy error: %s", e)
        err_event = json.dumps(
            {"type": "error", "error": {"type": "proxy_error", "message": str(e)}}
        )
        yield f"event: error\ndata: {err_event}\n\n".encode("utf-8")


# -----------------------------------------------------------------------------
# Entrypoint
# -----------------------------------------------------------------------------


def run() -> None:
    """Console-script entrypoint: `llm-router`."""
    import uvicorn

    cfg_path = os.environ.get("LLM_ROUTER_CONFIG")
    cfg = load_config(cfg_path)
    uvicorn.run(
        "router.main:app",
        host=cfg.listen_host,
        port=cfg.listen_port,
        log_level=cfg.log_level.lower(),
    )


if __name__ == "__main__":
    run()
