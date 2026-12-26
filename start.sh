#!/usr/bin/env bash
set -euo pipefail

mkdir -p output

if ! command -v docker >/dev/null 2>&1; then
  echo "Docker is not installed. Install Docker Desktop (or Docker Engine) first."
  exit 1
fi

COMPOSE_ARGS=(-f compose.yaml)
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  echo "NVIDIA GPU detected — enabling compose.gpu.yaml overlay (auto qwen2.5vl:7b if >=6 GB VRAM)."
  COMPOSE_ARGS+=(-f compose.gpu.yaml)
else
  echo "CPU-only mode — using compose.yaml (auto qwen2.5vl:3b)."
fi

echo "Starting exam-ocr UI at http://localhost:7860 ..."
if command -v xdg-open >/dev/null 2>&1; then
  (sleep 4 && xdg-open "http://localhost:7860" >/dev/null 2>&1) &
elif command -v open >/dev/null 2>&1; then
  (sleep 4 && open "http://localhost:7860" >/dev/null 2>&1) &
fi

exec docker compose "${COMPOSE_ARGS[@]}" up --build
