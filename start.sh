#!/usr/bin/env bash
set -euo pipefail

mkdir -p output
export HOST_UID="$(id -u)"
export HOST_GID="$(id -g)"

if ! command -v docker >/dev/null 2>&1; then
  echo "Docker is not installed. Install Docker Desktop (or Docker Engine) first."
  exit 1
fi

USE_HOST_OLLAMA=0
for arg in "$@"; do
  if [ "$arg" = "--host-ollama" ]; then
    USE_HOST_OLLAMA=1
  fi
done

COMPOSE_ARGS=(-f compose.yaml)
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  echo "NVIDIA GPU detected — enabling compose.gpu.yaml overlay (auto qwen3-vl:8b-instruct / 30b / 32b-instruct)."
  COMPOSE_ARGS+=(-f compose.gpu.yaml)
else
  echo "CPU-only mode — using compose.yaml (auto qwen3-vl:4b-instruct)."
fi

if [ "$USE_HOST_OLLAMA" = "1" ] || (command -v curl >/dev/null 2>&1 && curl -sf --max-time 2 http://127.0.0.1:11434/api/tags >/dev/null 2>&1); then
  echo "Using host Ollama at ${OLLAMA_HOST:-http://127.0.0.1:11434} (skipping bundled ollama image)."
  COMPOSE_ARGS+=(-f compose.host-ollama.yaml)
fi

echo "Starting exam-ocr UI at http://localhost:7860 ..."
if command -v xdg-open >/dev/null 2>&1; then
  (sleep 4 && xdg-open "http://localhost:7860" >/dev/null 2>&1) &
elif command -v open >/dev/null 2>&1; then
  (sleep 4 && open "http://localhost:7860" >/dev/null 2>&1) &
fi

exec docker compose "${COMPOSE_ARGS[@]}" up --build
