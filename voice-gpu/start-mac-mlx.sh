#!/usr/bin/env bash
set -euo pipefail

# 1-command Apple Silicon Voice Worker (Moonshine v2 Small / mlx-whisper STT + Chotu-TTS / kokoro-onnx / mlx-audio TTS)
# Exposes :8000 over Tailscale and registers this Mac with Tether as a `voice-gpu` node.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TETHER_SERVER="${TETHER_SERVER:-http://core-hel1:7420}"
VOICE_PORT="${VOICE_PORT:-8000}"

echo "[tether-mlx] Starting Apple Silicon Voice Worker on 0.0.0.0:${VOICE_PORT}..."
echo "[tether-mlx] First run downloads Moonshine v2 Small + Chotu-TTS / kokoro-onnx models."

TETHER_BIN="${TETHER_BIN:-$(command -v tether || echo "$SCRIPT_DIR/../target/debug/tether")}"
if [[ -x "$TETHER_BIN" ]]; then
  echo "[tether-mlx] Registering MacBook with Tether ($TETHER_SERVER) as tag=voice-gpu..."
  "$TETHER_BIN" agent --server "$TETHER_SERVER" --tag voice-gpu --tag mac-mlx &
  AGENT_PID=$!
  trap 'kill "$AGENT_PID" 2>/dev/null || true' EXIT
else
  echo "[tether-mlx] Note: tether binary not found; running MLX voice server standalone."
fi

exec uv run \
  --python 3.12 \
  --with fastapi \
  --with "uvicorn[standard]" \
  --with python-multipart \
  --with httpx \
  --with numpy \
  --with moonshine-voice \
  --with chotu-tts \
  --with onnxruntime \
  --with kokoro-onnx \
  --with soundfile \
  --with mlx-whisper \
  --with mlx-audio \
  --with "misaki[en]" \
  --with phonemizer \
  uvicorn --app-dir "$SCRIPT_DIR" mlx_server:app --host 0.0.0.0 --port "$VOICE_PORT"
