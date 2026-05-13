#!/usr/bin/env bash
# Source this file before running `claude` to route Claude Code through the router.
#
# Usage:
#   source ./examples/claude-code-env.sh
#   claude --model anything   # the router picks the real model
export ANTHROPIC_AUTH_TOKEN=ollama
export ANTHROPIC_API_KEY=""
export ANTHROPIC_BASE_URL=http://localhost:11435
echo "Claude Code env set: ANTHROPIC_BASE_URL=$ANTHROPIC_BASE_URL"
