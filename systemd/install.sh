#!/usr/bin/env bash
# Install LLM Router as a systemd service in WSL (or any Linux with systemd).
#
# Usage:
#   ./systemd/install.sh
#
# Requires systemd. Verify with: systemctl is-system-running
# If WSL says "offline", enable systemd by adding to /etc/wsl.conf:
#   [boot]
#   systemd=true
# Then run from PowerShell: wsl --shutdown
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERVICE_NAME="llm-router.service"
UNIT_SRC="$REPO_DIR/systemd/$SERVICE_NAME"
UNIT_DST="/etc/systemd/system/$SERVICE_NAME"
CONFIG_PATH="$REPO_DIR/config.yaml"
RUN_USER="${SUDO_USER:-$USER}"

echo "==> LLM Router systemd installer"
echo "    repo:    $REPO_DIR"
echo "    user:    $RUN_USER"
echo "    config:  $CONFIG_PATH"

# 1. Verify systemd
if ! command -v systemctl >/dev/null 2>&1; then
    echo "ERROR: systemctl not found. systemd is required." >&2
    exit 1
fi

# 2. Create venv if missing
if [ ! -d "$REPO_DIR/.venv" ]; then
    echo "==> Creating Python venv..."
    python3 -m venv "$REPO_DIR/.venv"
fi

echo "==> Installing dependencies..."
"$REPO_DIR/.venv/bin/pip" install --upgrade pip >/dev/null
"$REPO_DIR/.venv/bin/pip" install -e "$REPO_DIR" >/dev/null

# 3. Render unit file with real paths
TMP_UNIT="$(mktemp)"
sed \
    -e "s|__USER__|$RUN_USER|g" \
    -e "s|__INSTALL_DIR__|$REPO_DIR|g" \
    -e "s|__CONFIG_PATH__|$CONFIG_PATH|g" \
    "$UNIT_SRC" > "$TMP_UNIT"

echo "==> Installing unit to $UNIT_DST (requires sudo)..."
sudo install -m 0644 "$TMP_UNIT" "$UNIT_DST"
rm -f "$TMP_UNIT"

echo "==> Reloading systemd, enabling and starting..."
sudo systemctl daemon-reload
sudo systemctl enable --now "$SERVICE_NAME"

echo ""
echo "==> Done. Useful commands:"
echo "    systemctl status $SERVICE_NAME"
echo "    journalctl -u $SERVICE_NAME -f"
echo "    sudo systemctl restart $SERVICE_NAME"
echo ""
echo "Test it:"
echo "    curl http://localhost:11435/health"
