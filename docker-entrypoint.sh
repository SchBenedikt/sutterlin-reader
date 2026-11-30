#!/usr/bin/env bash
# Sütterlin Reader – Container-Start:
#  1. lädt fehlende Modelle nach /data/models (persistent Volume)
#  2. startet das FastAPI-Backend auf 0.0.0.0:$PORT
set -euo pipefail

MODELS="${SUTTERLIN_MODELS_DIR:-/data/models}"
mkdir -p "$MODELS" /data/jobs 2>/dev/null || true

echo "[entrypoint] Modelle-Verzeichnis: $MODELS"

# --- Kraken-Modell (16 MB) ---
KRAKEN_DIR="$MODELS/kraken-german-xix-v1"
if [ ! -f "$KRAKEN_DIR/kraken-german-xix-v1.mlmodel" ]; then
  echo "[entrypoint] Lade Kraken-Modell …"
  mkdir -p "$KRAKEN_DIR"
  curl -fL --retry 3 -o "$KRAKEN_DIR/kraken-german-xix-v1.mlmodel" \
    "https://huggingface.co/dh-unibe/kraken-german-xix-v1/resolve/main/kraken-german-xix-v1.mlmodel"
fi

# --- Kurrent Transcriber GGUF (~1,5 GB) ---
GGUF_DIR="$MODELS/kurrent-transcriber-gguf"
if [ ! -f "$GGUF_DIR/text-q8_0.gguf" ] || [ ! -f "$GGUF_DIR/mmproj-bf16.gguf" ]; then
  echo "[entrypoint] Lade Kurrent-Transcriber-GGUF (~1,5 GB, kann dauern) …"
  mkdir -p "$GGUF_DIR"
  if command -v hf >/dev/null 2>&1; then HF=hf; else HF=huggingface-cli; fi
  "$HF" download 13fragments/kurrent-transcriber-1b-GGUF \
    --include "text-q8_0.gguf" "mmproj-bf16.gguf" \
    --local-dir "$GGUF_DIR"
fi

# --- llama-server-Binaries (falls nicht per Image vorhanden) ---
if [ ! -x "${LLAMA_SERVER_BIN:-/opt/llama/llama-server}" ]; then
  echo "[entrypoint] FEHLER: llama-server nicht gefunden (${LLAMA_SERVER_BIN:-/opt/llama/llama-server})"
  exit 1
fi

# --- Ollama erreichbar? (Übersetzung) — nur Warnung, App läuft auch ohne ---
if [ -n "${OLLAMA_URL:-}" ]; then
  host="${OLLAMA_URL#http://}"; host="${host%%/*}"
  for i in $(seq 1 30); do
    if curl -fsS --max-time 2 "http://${host}:11434/api/tags" >/dev/null 2>&1; then
      echo "[entrypoint] Ollama erreichbar: $OLLAMA_URL"
      break
    fi
    sleep 2
  done
fi

echo "[entrypoint] Starte Backend auf 0.0.0.0:${PORT:-8000}"
exec python /app/backend/app.py
