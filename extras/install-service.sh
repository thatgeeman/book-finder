#!/usr/bin/env bash
# Install book-finder as a background service: starts at login, restarts on
# crash — so the app no longer dies when a terminal window closes.
#
# Usage: ./extras/install-service.sh [install-dir]   (default: this repo)
#   macOS:  per-user launchd agent -> ~/Library/LaunchAgents/
#   Linux:  systemd --user unit    -> ~/.config/systemd/user/
#
# Run ./run.sh manually once first so the venv and config.yaml exist.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
INSTALL_DIR="${1:-$REPO_DIR}"
LOG_DIR="$INSTALL_DIR/logs"
OS="$(uname -s)"

case "$OS" in
  Darwin)
    PLIST_DST="$HOME/Library/LaunchAgents/com.book-finder.app.plist"
    mkdir -p "$LOG_DIR" "$(dirname "$PLIST_DST")"
    # template the install dir at install time — nothing is hardcoded in the repo
    sed "s|INSTALL_DIR|$INSTALL_DIR|g" "$REPO_DIR/extras/com.book-finder.app.plist" > "$PLIST_DST"
    launchctl unload "$PLIST_DST" 2>/dev/null || true  # ignore "not loaded"
    launchctl load "$PLIST_DST"
    echo "Installed launchd agent: $PLIST_DST"
    echo "Logs: $LOG_DIR/server.log"
    echo "Stop/uninstall: launchctl unload $PLIST_DST && rm $PLIST_DST"
    ;;
  Linux)
    UNIT_DIR="$HOME/.config/systemd/user"
    mkdir -p "$UNIT_DIR" "$LOG_DIR"
    sed "s|INSTALL_DIR|$INSTALL_DIR|g" "$REPO_DIR/extras/book-finder.service" > "$UNIT_DIR/book-finder.service"
    systemctl --user daemon-reload
    systemctl --user enable --now book-finder.service
    # start at boot even without a login session (may prompt for polkit once)
    loginctl enable-linger "$USER" 2>/dev/null || true
    echo "Installed systemd user unit: $UNIT_DIR/book-finder.service"
    echo "Logs: journalctl --user -u book-finder -f"
    echo "Stop/uninstall: systemctl --user disable --now book-finder && rm $UNIT_DIR/book-finder.service"
    ;;
  *)
    echo "Unsupported platform: $OS (macOS and Linux only)" >&2
    exit 1
    ;;
esac