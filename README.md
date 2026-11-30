# Sütterlin Reader

Lokale Web-App: Foto einer Kurrent/Sütterlin-Handschrift hochladen, alle Wörter
werden auf dem Bild markiert; ein Klick zeigt Transkription, moderne deutsche
Schreibweise und englische Übersetzung (ähnlich familylore.ai, komplett offline).

## Architektur

- **OCR-Engine „kraken"** (Standard, schnell): `dh-unibe/kraken-german-xix-v1`
  (MIT/Gewichte CC BY 4.0) – Ganzseiten-HTR für deutsches Kurrent des 19. Jh.
  Liefert Zeilen-Polygone; Wortboxen werden per Projektionsanalyse innerhalb
  der Zeilen erzeugt.
- **OCR-Engine „sutterlin"** (accurater, langsamer): `13fragments/kurrent-transcriber-1b`
  als GGUF über `llama-server` (llama.cpp, CPU). Liest ganze Seiten Kurrent UND
  Sütterlin (CC BY-SA 4.0). Text kommt zeilenweise; Geometrie kommt aus der
  Kraken-Segmentierung, Textzeilen werden den Zeilenpolygonen zugeordnet.
- **Übersetzung**: lokales Ollama-Modell `gemma3:4b` – normalisiert historische
  Schreibweise (ſ→s u.ä.) und übersetzt wortgenau; Cache in
  `models/translations_cache.json`.

## Pipeline

`POST /api/scan` startet einen **Job** (`job_id`) und kehrt sofort zurück;
`GET /api/jobs/{id}` liefert Live-Fortschritt (Stufen-Log, Engine-Meldungen,
bei der VLM die echte Token-Ausgabe). Modi:

- `auto` (Standard): Kraken zuerst; unter `MIN_WORDS` (Standard 8) Wörtern
  automatisch Nachprüfung mit dem Sütterlin-Modell – das bessere Ergebnis
  gewinnt (Fallback-Kette).
- `verify`: beide Modelle laufen immer, das Ergebnis mit mehr Wörtern wird
  verwendet und im Log verglichen.
- `sutterlin` / `kraken`: jeweils nur ein Modell.

Die Upload-Vorschau erscheint sofort im Browser; das übertragene Bild ist
unter `/api/jobs/{id}/image` abrufbar.

## Start

```bash
./start.sh   # → http://127.0.0.1:8000  (Docker: siehe DEPLOY.md / docker-compose.yml)
```

Voraussetzungen einmalig:

```bash
cd backend && uv venv .venv --python 3.12
uv pip install fastapi "uvicorn[standard]" python-multipart huggingface_hub \
    pillow numpy opencv-python-headless kraken
# Modelle (siehe models/README oder hf download):
#   dh-unibe/kraken-german-xix-v1 → models/kraken-german-xix-v1/
#   13fragments/kurrent-transcriber-1b-GGUF → models/kurrent-transcriber-gguf/
#   llama.cpp-Binary (ubuntu-arm64) → models/llama/
#   ollama pull gemma3:4b
```

## Hinweis

Die Erkennung historischer Handschrift ist ein Draft: Namen, Daten und
schwierige Stellen bitte immer am Original prüfen. Die App zeigt das Modell
„wie geschrieben" an und trennt es von der Interpretation.
