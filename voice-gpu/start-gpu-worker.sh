#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMPOSE_FILE="${SCRIPT_DIR}/docker-compose.yml"

SPEACHES_URL="${SPEACHES_URL:-http://127.0.0.1:8000}"
TETHER_SERVER="${TETHER_SERVER:-http://core-hel1:7420}"
START_TETHER_AGENT="${START_TETHER_AGENT:-1}"
HEALTH_TIMEOUT_SECS="${HEALTH_TIMEOUT_SECS:-120}"

MODELS=(
  "nvidia/parakeet-tdt-0.6b-v3"
  "speaches-ai/Kokoro-82M-v1.0-ONNX"
)

for arg in "$@"; do
  case "$arg" in
    --no-agent)
      START_TETHER_AGENT=0
      ;;
    -h|--help)
      cat <<'EOF'
Usage: ./start-gpu-worker.sh [--no-agent]

Starts the Speaches CUDA voice worker (Parakeet-TDT 0.6B v3 STT + Kokoro-82M TTS),
pre-downloads both models, and optionally registers this GPU node with Tether.

Environment variables:
  TETHER_SERVER       Tether control-plane URL (default: http://core-hel1:7420)
  TETHER_TOKEN        Optional bearer token for tether agent
  SPEACHES_URL        Local Speaches URL for health/preload (default: http://127.0.0.1:8000)
  START_TETHER_AGENT  Set to 0 to skip starting tether agent (default: 1)
  HEALTH_TIMEOUT_SECS Seconds to wait for Speaches /health (default: 120)
EOF
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg" >&2
      exit 1
      ;;
  esac
done

echo "==> Checking prerequisites..."

if ! command -v docker >/dev/null 2>&1; then
  echo "Error: docker is not installed or not in PATH." >&2
  exit 1
fi

if ! docker compose version >/dev/null 2>&1; then
  echo "Error: 'docker compose' plugin is required." >&2
  exit 1
fi

if ! command -v curl >/dev/null 2>&1; then
  echo "Error: curl is required." >&2
  exit 1
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 || true)"
  if [[ -n "$GPU_NAME" ]]; then
    echo "    GPU detected: ${GPU_NAME}"
  fi
else
  echo "Warning: nvidia-smi not found; ensure NVIDIA Container Toolkit is configured." >&2
fi

TAILSCALE_IP=""
if command -v tailscale >/dev/null 2>&1; then
  if tailscale status >/dev/null 2>&1; then
    TAILSCALE_IP="$(tailscale ip -4 2>/dev/null | head -n 1 || true)"
    echo "    Tailscale connected (${TAILSCALE_IP:-unknown IP})"
  else
    echo "Warning: tailscale is installed but not connected. Run 'sudo tailscale up' first." >&2
  fi
else
  echo "Warning: tailscale is not installed. Remote failover over Tailnet will not work until Tailscale is active." >&2
fi

echo "==> Starting Speaches CUDA container..."
docker compose -f "$COMPOSE_FILE" up -d

echo "==> Waiting for Speaches health at ${SPEACHES_URL}/health..."
elapsed=0
until curl -fsS "${SPEACHES_URL}/health" >/dev/null 2>&1; do
  if (( elapsed >= HEALTH_TIMEOUT_SECS )); then
    echo "Error: Speaches did not become healthy within ${HEALTH_TIMEOUT_SECS}s." >&2
    echo "Inspect logs with: docker compose -f \"${COMPOSE_FILE}\" logs -f" >&2
    exit 1
  fi
  sleep 2
  elapsed=$((elapsed + 2))
done
echo "    Speaches is healthy."

echo "==> Pre-downloading voice models (zero cold-start on first turn)..."
for model in "${MODELS[@]}"; do
  echo "    Downloading ${model}..."
  curl -fsS -X POST "${SPEACHES_URL}/v1/models/${model}" >/dev/null
  echo "    Ready: ${model}"
done

if [[ -n "$TAILSCALE_IP" ]]; then
  echo "==> Speaches voice API listening at http://${TAILSCALE_IP}:8000"
else
  echo "==> Speaches voice API listening at ${SPEACHES_URL}"
fi

if [[ "$START_TETHER_AGENT" == "1" ]] && command -v tether >/dev/null 2>&1; then
  echo "==> Starting tether agent (server: ${TETHER_SERVER}, tags: voice-gpu, gpu)..."
  AGENT_ARGS=(
    agent
    --server "$TETHER_SERVER"
    --tag voice-gpu
    --tag gpu
  )
  if [[ -n "${TETHER_TOKEN:-}" ]]; then
    AGENT_ARGS+=(--token "$TETHER_TOKEN")
  fi
  exec tether "${AGENT_ARGS[@]}"
elif [[ "$START_TETHER_AGENT" == "1" ]]; then
  echo "==> 'tether' binary not found in PATH; skipping auto-registration."
  echo "    Speaches is running in the background. Install 'tether' and run:"
  echo "    tether agent --server ${TETHER_SERVER} --tag voice-gpu --tag gpu"
fi
