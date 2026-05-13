# LLM Router for Claude Code + Ollama

A lightweight, **Anthropic-compatible** proxy that sits between [Claude Code](https://docs.anthropic.com/en/docs/claude-code) and a local [Ollama](https://ollama.com) backend, automatically dispatching each request to the right model based on what's being asked.

- 🖼️ **Vision** requests → `llava:13b`
- 💻 **Coding** requests → `qwen3.5-coder`
- 🛠️ **Agentic / tool-heavy** requests → `glm-4.7-flash`
- 💬 **General** requests → `qwen3.5`

Built because Anthropic [locked Claude Desktop to Anthropic-only models](https://docs.ollama.com/integrations/claude-desktop) — but Claude Code still happily talks to any Anthropic-compatible endpoint. This router *is* that endpoint, plus a brain.

---

## Why this exists

Ollama briefly shipped a `ollama launch claude-desktop` integration that routed Claude Desktop's inference through local models. It was removed in **Ollama 0.23.2** because Anthropic locked Claude Desktop down. Ollama's recommended replacement is using **Claude Code** with an Ollama backend via the `ANTHROPIC_BASE_URL` environment variable.

That works great — but it pins you to **one** model per Claude Code session. Want vision? Stop, relaunch with llava. Want coding? Stop, relaunch with qwen-coder. And if you accidentally point Claude Code at a non-tool-capable model like llava, you get `Error: registry.ollama.ai/library/llava:13b does not support tools`.

This router solves both problems:

1. **One endpoint, many models.** Claude Code points at the router. The router inspects each request and picks the right Ollama model on the fly.
2. **Never route tool requests to a non-tool model.** Agentic Claude Code requests (which always include tool definitions) are routed to a tool-capable model automatically.

---

## How routing works

Each incoming request runs through a layered decision pipeline:

```
┌─────────────────────────────────────────────────────────────────┐
│  1. Header override?   X-Route-Model or X-Route-Category        │
│     (optional, on by default; useful for debugging)             │
└────────────┬────────────────────────────────────────────────────┘
             │ no override
┌────────────▼────────────────────────────────────────────────────┐
│  2. Heuristics                                                  │
│     • Image content block         -> vision                     │
│     • Tools defined in request    -> agentic                    │
│     • Code blocks / file paths /  -> coding                     │
│       coding-intent keywords                                    │
│     • >4k tokens                  -> general (reasoning)        │
│     • Default                     -> general (low confidence)   │
└────────────┬────────────────────────────────────────────────────┘
             │ confidence < threshold?
┌────────────▼────────────────────────────────────────────────────┐
│  3. Classifier fallback (optional)                              │
│     Asks a tiny LLM (qwen3.5:0.5b by default) to pick           │
│     vision / coding / agentic / general for ambiguous calls.    │
└─────────────────────────────────────────────────────────────────┘
```

Priority order is deliberate: **vision** beats everything (an image makes the request unambiguous), then **agentic** (tool definitions are explicit intent), then **coding**, then a fallback to the general reasoning model.

---

## Quick start

### 1. Prerequisites

- Ollama 0.23+ running locally (WSL or native Linux)
- The models you've assigned in `config.yaml` already pulled:
  ```bash
  ollama pull llava:13b
  ollama pull qwen3.5-coder
  ollama pull glm-4.7-flash
  ollama pull qwen3.5
  ollama pull qwen3.5:0.5b   # tiny classifier
  ```
  Don't have one yet? Edit `config.yaml` and swap in any models you do have.
- Python 3.10+

### 2. Install

```bash
git clone https://github.com/a-buford/llm-router-claude-ollama.git
cd llm-router-claude-ollama
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

### 3. Run

```bash
llm-router
# or: python -m router.main
```

The router listens on `http://127.0.0.1:11435` by default. Verify it's alive:

```bash
curl http://localhost:11435/health
curl http://localhost:11435/routes
```

### 4. Point Claude Code at it

```bash
source ./examples/claude-code-env.sh
claude --model anything   # the router decides the real model
```

Or set the vars manually:
```bash
export ANTHROPIC_AUTH_TOKEN=ollama
export ANTHROPIC_API_KEY=""
export ANTHROPIC_BASE_URL=http://localhost:11435
```

---

## Running as a systemd service (recommended for WSL)

Keeps the router running in the background whenever WSL is up:

```bash
./systemd/install.sh
```

This will:
1. Create a virtualenv at `./.venv` if it doesn't exist
2. Install the package
3. Render `systemd/llm-router.service` with your paths
4. `systemctl enable --now` it

Verify:
```bash
systemctl status llm-router.service
journalctl -u llm-router.service -f
```

To uninstall:
```bash
./systemd/uninstall.sh
```

**Requires systemd in WSL.** Check with `systemctl is-system-running` — if it returns `offline`, add this to `/etc/wsl.conf`:
```ini
[boot]
systemd=true
```
Then from PowerShell: `wsl --shutdown` and reopen WSL.

---

## Configuration

All settings live in `config.yaml`. The resolver checks (in order):

1. The `--config` argument or `LLM_ROUTER_CONFIG` env var
2. `./config.yaml` in the working directory
3. `~/.config/llm-router/config.yaml`
4. `/etc/llm-router/config.yaml`

### Routing table

```yaml
routes:
  vision:
    model: llava:13b
  coding:
    model: qwen3.5-coder:latest
  agentic:
    model: glm-4.7-flash
  general:
    model: qwen3.5:latest
  fallback:
    model: qwen3.5:latest
```

All five categories (`vision`, `coding`, `agentic`, `general`, `fallback`) are **required**.

### Tunable heuristics

```yaml
heuristics:
  long_context_tokens: 4000      # > this -> prefer general reasoning model
  coding_signal_threshold: 1     # >= this many coding signals -> coding route
  tools_threshold: 1             # >= this many tool defs -> agentic route
```

### Classifier fallback

```yaml
classifier:
  enabled: true
  model: qwen3.5:0.5b
  timeout_seconds: 3.0
  confidence_threshold: 0.6      # only invoke when heuristics are uncertain
```

Set `enabled: false` for pure heuristics (lowest latency).

---

## API

### `POST /v1/messages`

Anthropic Messages API. Drop-in compatible with Claude SDKs and Claude Code. Supports both streaming (SSE) and non-streaming responses.

**Optional headers:**
- `X-Route-Category: vision|coding|agentic|general` — force a category
- `X-Route-Model: <ollama-model-name>` — force a specific Ollama model

**Response headers:**
- `X-Routed-Category: <category>` — what the router decided
- `X-Routed-Model: <model>` — which Ollama model handled the request

### `GET /health`

Liveness + Ollama reachability check.

### `GET /routes`

Returns the current routing table, heuristics, and classifier settings. Useful for debugging which models are configured.

### `POST /explain`

Dry-run: classify a request **without** forwarding it. Same body as `/v1/messages`. Returns:

```json
{
  "category": "coding",
  "model": "qwen3.5-coder:latest",
  "confidence": 0.85,
  "reason": "coding signals: 1 code block(s), 0 path mention(s), intent=True",
  "used_classifier": false
}
```

Great for testing routing rules before sending real traffic. See `examples/test-requests.sh` for a full smoke test.

---

## Project layout

```
llm-router/
├── router/
│   ├── main.py         # FastAPI app + endpoints
│   ├── config.py       # YAML config loader (pydantic)
│   ├── routing.py      # Heuristics + classifier
│   └── translator.py   # Anthropic <-> Ollama format conversion
├── tests/              # 21 unit tests
├── systemd/
│   ├── llm-router.service
│   ├── install.sh
│   └── uninstall.sh
├── examples/
│   ├── claude-code-env.sh
│   └── test-requests.sh
├── config.yaml
├── pyproject.toml
└── README.md
```

---

## Development

```bash
pip install -e ".[dev]"
pytest                  # run tests (21 tests, ~0.1s)
ruff check router/      # lint
```

---

## Troubleshooting

**`Error: registry.ollama.ai/library/llava:13b does not support tools`**
You hit a tool-use request that got routed to a non-tool model. Either:
- Pull a tool-capable model and set it as your `agentic` route (`glm-4.7-flash`, `qwen3.5`, `nemotron-3-super`, `gemma4:31b` all work)
- Or set the `X-Route-Category: general` header to force a non-agentic path

**`ollama_reachable: false` on `/health`**
The router can't reach Ollama. Check:
- `ollama serve` is running
- `OLLAMA_HOST=0.0.0.0:11434` if the router is on Windows and Ollama is in WSL
- Firewall / WSL networking mode

**Claude Code says "API Error: 400"**
Check the router logs (`journalctl -u llm-router -f` or stdout). The router includes the Ollama upstream error verbatim in its response body, so you can usually see exactly why.

**WSL: systemd unit won't start**
Run `systemctl is-system-running`. If it's `offline`, you need to enable systemd in `/etc/wsl.conf` (see the install section above).

---

## License

MIT. See [LICENSE](LICENSE).
