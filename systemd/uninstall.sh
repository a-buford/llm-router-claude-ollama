#!/usr/bin/env bash
# Remove the LLM Router systemd service.
set -euo pipefail
SERVICE_NAME="llm-router.service"

echo "==> Stopping and disabling $SERVICE_NAME..."
sudo systemctl disable --now "$SERVICE_NAME" 2>/dev/null || true
sudo rm -f "/etc/systemd/system/$SERVICE_NAME"
sudo systemctl daemon-reload
echo "==> Removed. The repo and venv are untouched."
