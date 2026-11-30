# Sütterlin Reader – Container-Image (Coolify / Docker)
# Enthält: FastAPI-Backend, Frontend, llama.cpp (für Kurrent Transcriber 1B),
# Kraken-HTR, CPU-only torch. Modelle werden beim ersten Start nachgeladen.

FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    SUTTERLIN_MODELS_DIR=/data/models \
    JOBS_DIR=/data/jobs \
    PORT=8000

RUN apt-get update && apt-get install -y --no-install-recommends \
        curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY backend/requirements.txt /app/backend/requirements.txt
# CPU-only torch (deutlich kleiner als CUDA-Build); die übrigen Deps kommen
# aus requirements.txt (torch ist dort nicht enthalten).
RUN pip install --no-cache-dir "torch==2.14.0" "torchvision==0.29.2" \
        --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r /app/backend/requirements.txt

COPY backend/ /app/backend/
COPY frontend/ /app/frontend/
COPY docker-entrypoint.sh /app/docker-entrypoint.sh
RUN chmod +x /app/docker-entrypoint.sh

# llama.cpp-Binaries (Arch je nach Build-Maschine)
ARG LLAMA_TAG=b12859
ARG TARGETARCH
RUN set -eux; \
    case "$TARGETARCH" in \
        amd64) A=ubuntu-x64 ;; \
        arm64) A=ubuntu-arm64 ;; \
        *) echo "Nicht unterstützte Architektur: $TARGETARCH"; exit 1 ;; \
    esac; \
    curl -fsSL --retry 3 -o /tmp/llama.tar.gz \
        "https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_TAG}/llama-${LLAMA_TAG}-bin-${A}.tar.gz"; \
    mkdir -p /opt/llama; \
    tar xzf /tmp/llama.tar.gz -C /opt/llama --strip-components=1; \
    rm /tmp/llama.tar.gz

ENV LLAMA_DIR=/opt/llama \
    LLAMA_SERVER_BIN=/opt/llama/llama-server \
    LD_LIBRARY_PATH=/opt/llama

EXPOSE 8000

ENTRYPOINT ["/app/docker-entrypoint.sh"]
