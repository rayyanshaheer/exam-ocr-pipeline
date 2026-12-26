# exam-ocr-pipeline

100% offline, \$0 image-cleaning, multi-engine OCR, local **Ollama `qwen2.5vl`** transcription, and exact print-ready **LaTeX PDF** reconstruction pipeline for exam past papers.

- **Zero-input GitHub Auto-Queue UI** (`http://localhost:7860`) — no `./input` folder or manual file picking; automatically fetches pending un-OCR'd papers from `fast-nuces-peshawar-past-papers-scans`, skips done & open-PR papers, runs locally, and opens a PR **only when processing finishes**.
- **Auto-detects CPU / RAM / NVIDIA GPU** and gives simple **Eco / Balanced / Full Power** presets + resource sliders.
- **Default mode: `Full VLM`** — automatically pulls **`qwen2.5vl:3b`** (CPU / <6 GB VRAM) or **`qwen2.5vl:7b`** (≥6 GB VRAM).
- **TeX Live bundled by default (`WITH_TEX=1`)** for native print-ready PDF reconstruction (pass `--build-arg WITH_TEX=0` for a leaner image).
- **Secretless GitHub OAuth Device Flow PR submission** (no client secret, no `gh` CLI) + offline **Download PR-Ready ZIP** fallback.

## One-Click Quickstart (Docker)
```bash
# Linux / macOS
./start.sh

# Windows
start.bat
```
Or manually:
```bash
# CPU-only laptop
docker compose -f compose.yaml up --build

# NVIDIA GPU PC
docker compose -f compose.yaml -f compose.gpu.yaml up --build

# CPU-only / slow-network PC with local Ollama already running
./start.sh --host-ollama
# or: docker compose -f compose.yaml -f compose.host-ollama.yaml up --build
```
Open `http://localhost:7860`, click **Refresh Queue**, then **Process Next Paper** (or **Process All Pending**).

> **Windows WSL2 Tip:** Named Docker volumes (`models_cache`, `ollama_data`) stay inside WSL2's fast Linux filesystem automatically. If your PC has 32 GB RAM and WSL2 caps at 16 GB, set `memory=24GB` in `%UserProfile%\.wslconfig`.

## Local Python CLI (Optional)
```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  --index-strategy unsafe-best-match \
  -e ".[ui,dev]"

exam-ocr doctor
exam-ocr queue
exam-ocr worker --preset balanced --dry-run
exam-ocr worker --preset balanced --max-papers 1
exam-ocr ui
```

## License
MIT
