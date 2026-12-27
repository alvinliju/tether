#!/usr/bin/env bash
set -euo pipefail

export DISPLAY="${DISPLAY:-:99}"
SCREEN_RESOLUTION="${SCREEN_RESOLUTION:-1920x1080x24}"
NOVNC_PORT="${NOVNC_PORT:-6080}"
VNC_PORT="${VNC_PORT:-5900}"
CDP_PORT="${CDP_PORT:-9222}"
CDP_ADDRESS="${CDP_ADDRESS:-0.0.0.0}"
CHROMIUM_DATA_DIR="${CHROMIUM_DATA_DIR:-/home/agent/.config/chromium}"
WORKSPACE_DIR="${WORKSPACE_DIR:-/home/agent/workspace}"

mkdir -p "$CHROMIUM_DATA_DIR" "$WORKSPACE_DIR" /home/agent/.config

# Seed default MCP config into persistent home if not present
if [ ! -f /home/agent/.config/mcp-config.json ] && [ -f /etc/tether-sandbox/mcp-config.json ]; then
  cp /etc/tether-sandbox/mcp-config.json /home/agent/.config/mcp-config.json
fi

# Clean up stale locks left behind by ungraceful container stops
rm -f /tmp/.X99-lock \
  "${CHROMIUM_DATA_DIR}/SingletonLock" \
  "${CHROMIUM_DATA_DIR}/SingletonCookie" \
  "${CHROMIUM_DATA_DIR}/SingletonSocket"

PIDS=()

cleanup() {
  echo "[sandbox] Shutting down services..."
  for pid in "${PIDS[@]}"; do
    if kill -0 "$pid" 2>/dev/null; then
      kill -TERM "$pid" 2>/dev/null || true
    fi
  done
  wait || true
}
trap cleanup SIGTERM SIGINT

# 1. Start virtual X display
Xvfb "$DISPLAY" -screen 0 "$SCREEN_RESOLUTION" -ac +extension GLX +render -noreset &
PIDS+=($!)

for _ in $(seq 1 30); do
  if [ -S "/tmp/.X11-unix/X${DISPLAY#:}" ]; then
    break
  fi
  sleep 0.2
done

# 2. Start lightweight window manager
fluxbox &
PIDS+=($!)

# 3. Start x11vnc bound to localhost only (exposed via websockify/noVNC)
x11vnc \
  -display "$DISPLAY" \
  -rfbport "$VNC_PORT" \
  -listen 127.0.0.1 \
  -forever \
  -shared \
  -nopw \
  -xkb &
PIDS+=($!)

# 4. Start noVNC via websockify
websockify --web /usr/share/novnc "$NOVNC_PORT" "127.0.0.1:${VNC_PORT}" &
PIDS+=($!)

# 5. Start persistent Chromium with CDP enabled
CHROMIUM_BIN="$(command -v chromium || command -v chromium-browser || command -v google-chrome || true)"
if [ -z "$CHROMIUM_BIN" ]; then
  echo "[sandbox] ERROR: chromium binary not found in PATH" >&2
  exit 1
fi

"$CHROMIUM_BIN" \
  --remote-debugging-port="$CDP_PORT" \
  --remote-debugging-address="$CDP_ADDRESS" \
  --user-data-dir="$CHROMIUM_DATA_DIR" \
  --no-sandbox \
  --no-first-run \
  --no-default-browser-check \
  --disable-dev-shm-usage \
  --disable-gpu \
  --start-maximized \
  --window-size=1920,1080 \
  about:blank &
PIDS+=($!)

# 6. Optionally start Tether agent if binary is available and TETHER_SERVER is configured
if command -v tether >/dev/null 2>&1 && [ -n "${TETHER_SERVER:-}" ]; then
  echo "[sandbox] Starting tether agent -> ${TETHER_SERVER}"
  tether agent --server "$TETHER_SERVER" --tag sandbox --tag browser &
  PIDS+=($!)
fi

echo "[sandbox] Ready: noVNC on :${NOVNC_PORT}, CDP on ${CDP_ADDRESS}:${CDP_PORT}"

# Keep container alive until any core process exits or a termination signal arrives
wait -n
cleanup
