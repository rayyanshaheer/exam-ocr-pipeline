FROM python:3.11-slim

ARG WITH_TEX=1

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface \
    PADDLE_HOME=/cache/paddle \
    PIX2TEXT_HOME=/cache/pix2text \
    OLLAMA_HOST=http://ollama:11434 \
    EXAM_OCR_WORK_DIR=/app/output/workdir

# Core OS deps: Tesseract, Poppler, Pandoc, OpenCV runtime libs
RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        tesseract-ocr-eng \
        poppler-utils \
        pandoc \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
        curl \
        ca-certificates \
    && if [ "$WITH_TEX" = "1" ]; then \
        apt-get install -y --no-install-recommends \
            texlive-xetex \
            texlive-latex-extra \
            texlive-fonts-recommended \
            fonts-liberation \
            lmodern; \
       fi \
    && rm -rf /var/lib/apt/lists/*

# Install uv for fast, deterministic Python 3.11 installs
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY configs ./configs

RUN uv pip install --system \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        --index-strategy unsafe-best-match \
        ".[ui]"

RUN mkdir -p /app/output/workdir /cache/home /cache/huggingface /cache/paddle /cache/pix2text \
    && chmod -R 1777 /app/output /cache

EXPOSE 7860
CMD ["exam-ocr", "ui", "--host", "0.0.0.0", "--port", "7860"]
