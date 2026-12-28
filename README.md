# exam-ocr-pipeline

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rayyanshaheer/exam-ocr-pipeline/blob/main/notebooks/colab_worker.ipynb)

100% offline, \$0 image-cleaning, multi-engine OCR, local **Ollama `qwen3-vl` / `qwen2.5vl`** transcription, and print-ready **XeLaTeX PDF** reconstruction pipeline for exam past papers.

- **Zero-input GitHub Auto-Queue UI** (`http://localhost:7860`) — no `./input` folder or manual file picking; fetches pending un-OCR'd papers directly from `fast-nuces-peshawar-past-papers-scans`, compares against the archive repo's live **`index` branch** `data/catalog.json`, skips done & open-PR papers, and opens a PR **only when processing finishes**.
- **Two-tier VLM model selection:**
  - **Cloud GPU (Colab / Kaggle, `colab_worker.ipynb`):** auto-selects **`qwen3-vl` Instruct** — **`qwen3-vl:32b-instruct`** (`≥38 GB` VRAM, e.g., A100/G4), **`qwen3-vl:30b-a3b-instruct`** (`≥22 GB`, e.g., L4), or **`qwen3-vl:8b-instruct`** (T4 / smaller GPUs). Always use **`-instruct`** tags (bare `qwen3-vl:32b` aliases the thinking variant and stalls).
  - **Local Docker / PC (`hardware.py`):** auto-selects **`qwen2.5vl:3b`** (CPU / `<5.25 GB` usable VRAM) or **`qwen2.5vl:7b`** (`≥5.25 GB` usable VRAM, e.g., RTX 3060 / 4070 / 5050). Override anytime with `--model qwen3-vl:...` (e.g., `qwen3-vl:8b-instruct`).
- **Option 4 Zoomed-Crop Smart Dual Mode:** crops embedded diagrams (`assets/fig_pXX_YY.png`), inspects each crop zoomed-in with consistent `num_ctx`, auto-deletes false prose/blank crops (`NOT_A_FIGURE` gate), and emits AI-readable **`mermaid`** / coordinate specs inside `<details><summary>Diagram data (AI-readable)</summary>…</details>` in `paper.md` (automatically stripped before Pandoc/XeLaTeX so `paper.pdf` stays print-clean).
- **Print-ready XeLaTeX PDF pipeline (`WITH_TEX=1`):** Pandoc-native `\maxwidth=0.88\linewidth` / `\maxheight=0.42\textheight` image clamping (prevents border overflow), full Unicode subscript/superscript/math mapping, `[SHADED]` table cell marking, automatic CamScanner/Roll-No/watermark scrubbing, and optional Pass-2 VLM self-verification (`--verify`). Pass `--build-arg WITH_TEX=0` for a leaner image without TeX Live.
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

### Windows 11 + NVIDIA GPU (RTX 30 / 40 / 50 Series)
1. Install **Docker Desktop** (WSL2 backend) and the latest **NVIDIA Game Ready / Studio driver** (recommended especially for RTX 50-series Blackwell GPUs).
2. Plug in your laptop and switch to **Performance** thermal mode (saves hours vs. Quiet/battery 35 W caps).
3. Double-click **`start.bat`** — it auto-detects `nvidia-smi` and launches `compose.gpu.yaml` (GPU is passed to both `ollama` and `exam-ocr`).
4. Open `http://localhost:7860`, keep **`Full VLM`** mode selected (lightest on 16 GB RAM), click **Refresh Queue**, pick **Balanced** or **Full Power** (`qwen2.5vl:7b` auto-selects on 8 GB VRAM), then click **Process Next Paper** or **Process All Pending**.
5. **Optional (use native Ollama for Windows instead of the bundled 3.5 GB Docker image):** install Ollama for Windows, enable network exposure (or set `OLLAMA_HOST=0.0.0.0:11434`), then run:
   ```powershell
   docker compose -f compose.yaml -f compose.win-ollama.yaml up --build
   ```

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
exam-ocr worker --mode vlm --model qwen3-vl:8b-instruct --verify --batch-pr --auto-pr
exam-ocr ui
```

## Google Colab / Kaggle (Recommended for Full-Archive Accuracy)
Click **Open in Colab** above to run **`qwen3-vl` Instruct** on **Free T4 (`15 GB`)**, **Pro L4 (`24 GB`) / A100 (`40/80 GB`) / G4 (`96 GB`)**, or **Kaggle (`30 hrs/wk` free T4)**:
- Auto-selects `qwen3-vl:32b-instruct` (`≥38 GB`), `qwen3-vl:30b-a3b-instruct` (`≥22 GB`), or `qwen3-vl:8b-instruct` (`<22 GB`) with `OLLAMA_KEEP_ALIVE=15m` and `max_dim=2048` on GPUs ≥20 GB.
- Installs lightweight VLM dependencies in ~10 seconds (skips 2.5 GB PaddleOCR/Torch).
- Opens **1 PR per course** (`ocr/<course_slug>/batch`) with incremental pushes every `5` papers so disconnects never lose work.
- Runs Pass-2 self-verification (`--verify`), Option 4 zoomed-crop Mermaid diagram extraction, PII/watermark scrubbing, and headless Pandoc/XeLaTeX PDF compilation.
- Supports Colab/Kaggle Secret `GITHUB_TOKEN` or built-in **GitHub OAuth Device Flow** (tokens expire after 8 hours), plus `AUTO_DISCONNECT=True` to save Pro compute units.
- *Archive status:* **655 / 671** papers in `fast-nuces-peshawar-past-papers` were transcribed with **`qwen3-vl:32b-instruct`** on Colab Pro A100 (`~29–30s/page`).

## Post-Publish Scan Renaming (Works for CPU, Local GPU & Colab)
After merging OCR PRs into `fast-nuces-peshawar-past-papers`, rename vault scan folders and filenames to Option A canonical naming (`courses/<course>/<canonical_slug>/<canonical_slug>_page_01.jpg`) with zero re-compression:
```bash
exam-ocr sync-scans \
  --archive-dir ../fast-nuces-peshawar-past-papers \
  --scans-dir ../fast-nuces-peshawar-past-papers-scans \
  --dry-run
```
Review the dry-run output for any duplicate `source_scan_slug` collisions before removing `--dry-run`; `manifest.json` (`sha256 → path`) and `meta.yaml` (`raw_scans_url`) are updated alongside the renames.

## License
MIT
