@echo off
setlocal

if not exist output mkdir output

where docker >nul 2>nul
if errorlevel 1 (
    echo Docker is not installed. Please install Docker Desktop first:
    echo https://www.docker.com/products/docker-desktop/
    pause
    exit /b 1
)

where nvidia-smi >nul 2>nul
if errorlevel 1 (
    echo CPU-only mode - using compose.yaml ^(auto qwen2.5vl:3b^).
    start "" "http://localhost:7860"
    docker compose -f compose.yaml up --build
) else (
    echo NVIDIA GPU detected - enabling compose.gpu.yaml overlay ^(auto qwen2.5vl:7b if ^>=6 GB VRAM^).
    start "" "http://localhost:7860"
    docker compose -f compose.yaml -f compose.gpu.yaml up --build
)
