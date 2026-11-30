#!/usr/bin/env bash
# Startet Backend (FastAPI) und ggf. llama-server für den Sütterlin-Modus.
set -e
cd "$(dirname "$0")"

# llama-server für Kurrent Transcriber (wird bei Bedarf vom Backend gestartet)
# Backend
cd backend
exec .venv/bin/python app.py
