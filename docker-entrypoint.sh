#!/usr/bin/env bash
# Sütterlin Reader – Container-Start:
#  1. startet die Modell-Downloads im HINTERGRUND (App ist sofort erreichbar)
#  2. startet das FastAPI-Backend auf 0.0.0.0:$PORT
set -uo pipefail

MODELS="${SUTTERLIN_MODELS_DIR:-/data/models}"
mkdir -p "$MODELS" /data/jobs 2>/dev/null || true

# --- Modell-Downloads im Hintergrund ---
download_models() {
  echo "[models] Startet Modell-Downloads nach $MODELS"

  KRAKEN_DIR="$MODELS/kraken-german-xix-v1"
  if [ ! -f "$KRAKEN_DIR/kraken-german-xix-v1.mlmodel" ]; then
    echo "[models] Lade Kraken-Modell (~16 MB) …"
    mkdir -p "$KRAKEN_DIR"
    curl -fL --retry 5 -o "$KRAKEN_DIR/kraken-german-xix-v1.mlmodel" \
      "https://huggingface.co/dh-unibe/kraken-german-xix-v1/resolve/main/kraken-german-xix-v1.mlmodel" \
      && echo "[models] Kraken-Modell fertig." || echo "[models] Kraken-Download fehlgeschlagen."
  fi

  GGUF_DIR="$MODELS/kurrent-transcriber-gguf"
  if [ ! -f "$GGUF_DIR/text-q8_0.gguf" ] || [ ! -f "$GGUF_DIR/mmproj-bf16.gguf" ]; then
    echo "[models] Lade Kurrent-Transcriber-GGUF (~1,5 GB, kann 10+ Min dauern) …"
    mkdir -p "$GGUF_DIR"
    if command -v hf >/dev/null 2>&1; then HF=hf; else HF=huggingface-cli; fi
    "$HF" download 13fragments/kurrent-transcriber-1b-GGUF \
      --include "text-q8_0.gguf" "mmproj-bf16.gguf" \
      --local-dir "$GGUF_DIR" \
      && echo "[models] GGUF fertig." || echo "[models] GGUF-Download fehlgeschlagen."
  fi

  echo "[models] Alle Downloads abgeschlossen."
}

download_models &
MODELS_PID=$!

echo "[entrypoint] Starte Backend auf 0.0.0.0:${PORT:-8000} (Modelle laden parallel)"
exec python /app/backend/app.py
