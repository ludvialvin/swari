# syntax=docker/dockerfile:1
#
# Swari container.
#
# Build:  docker build -t swari .
# Run:    docker run -p 8000:8000 -v swari-models:/app/models -v swari-clones:/app/clones swari
#
# The image pre-downloads one English + one Indonesian voice, and installs
# espeak-ng so the phonemizer works even without the ONNX models.

FROM python:3.11-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    TTS_MODELS_DIR=/app/models \
    TTS_OUTPUT_DIR=/app/outputs \
    TTS_CLONES_DIR=/app/clones

WORKDIR /app

# espeak-ng: phonemization for the ONNX engine and the system fallback voice.
# ffmpeg: MP3 output and decoding of uploaded samples.
RUN apt-get update \
    && apt-get install -y --no-install-recommends espeak-ng ffmpeg curl \
    && rm -rf /var/lib/apt/lists/*

# Dependency layer first so source edits do not invalidate it.
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY static ./static
COPY scripts ./scripts

# Models are optional: skip when BUILD_MODELS=0.
ARG BUILD_MODELS=1
RUN if [ "$BUILD_MODELS" = "1" ]; then python scripts/download_models.py || true; fi

RUN mkdir -p /app/models /app/outputs /app/clones \
    && useradd --create-home --shell /bin/bash swari \
    && chown -R swari:swari /app
USER swari

EXPOSE 8000
VOLUME ["/app/models", "/app/outputs", "/app/clones"]

# curl is already installed; the image ships a healthcheck for orchestrators.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/api/health >/dev/null || exit 1

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
