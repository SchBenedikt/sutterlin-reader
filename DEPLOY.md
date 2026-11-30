# Deployment mit Coolify (Docker)

## Schnellstart

1. Repo (inkl. `Dockerfile` + `docker-compose.yml`) in Coolify als
   **„Docker Compose"**-Ressource anlegen und deployen.
2. Coolify baut das Image und startet drei Services:
   - `app` – die Web-App auf Port 8000
   - `ollama` – lokales Übersetzungs-LLM
   - `ollama-pull` – Einmal-Job, lädt `gemma3:4b` (~3,3 GB)
3. Beim **ersten** Start lädt der App-Container zusätzlich:
   - Kraken-Modell (~16 MB)
   - Kurrent-Transcriber-GGUF (~1,5 GB)
   in das persistente Volume `models_data`. Danach ist alles lokal.

## URLs

- App: `http://<coolify-host>:8000` (in Coolify unter „Domains" konfigurierbar)

## Wichtige Hinweise

- **Port:** Die App lauscht auf Port **8000**. In Coolify unter
  „Domains & Ports" für den `app`-Service den Port **8000** eintragen
  (nicht 80!). Coolifys Proxy leitet dann `https://deine-domain` dorthin.
- **Erreichbarkeit beim ersten Start:** Der Container startet sofort und
  lädt die ~6 GB an Modellen **im Hintergrund** nach. Die Domain ist also
  direkt erreichbar; bis die Downloads fertig sind, zeigt die App einen
  „wird geladen"-Hinweis und Scans schlagen mit klarer Fehlermeldung fehl.
  Erste Ladezeit: je nach Anbindung 10–60 Minuten. Logs: `[models] …`.
- **Ressourcen:** Die Erkennung läuft auf CPU. Planen Sie für den App-Container
  mindestens **4 CPU-Kerne und 8 GB RAM** ein; die Sütterlin-Engine (1B-VLM)
  braucht auf CPU einige Minuten pro Seite. GPU wird nicht benötigt.
- **Plattenplatz:** ~6–7 GB für Modelle + Ollama-Modell + Image.
- **Volumes** (`models_data`, `jobs_data`, `ollama_data`) bleiben bei
  Re-Deploys erhalten – Modelle werden nicht erneut geladen.
- **Übersetzung ohne Ollama:** Die App läuft auch ohne Ollama (dann ohne
  Übersetzung, `translations_error` im Ergebnis). Für die volle Funktion den
  `ollama`-Service drinlassen.
- **Umgebungsvariablen** (in Coolify unter „Environment Variables"):
  - `MIN_WORDS` (Standard `8`): unter dieser Wortzahl greift der
    Fallback auf das zweite Modell.
  - `TRANSLATE_MODEL`: Standard `gemma3:4b`.
  - `LLAMA_TAG`: llama.cpp-Release-Tag (Standard `b12859`).

## Architektur der Erkennung (Fallback-Kette)

- `auto` (Standard): Kraken-HTR (schnell). Sind weniger als `MIN_WORDS`
  Wörter erkannt worden, läuft automatisch der Kurrent-Transcriber-1B
  (Sütterlin/Kurrent-VLM) nach und das bessere Ergebnis gewinnt.
- `verify`: beide Modelle laufen immer; das Ergebnis mit mehr Wörtern
  wird verwendet und im Log verglichen.
- `sutterlin` / `kraken`: nur das jeweilige Modell.

Während des Laufs zeigt die Oberfläche das hochgeladene Bild, einen
Live-Log der Pipeline-Stufen und — bei der VLM — die echte
Token-Ausgabe des Modells.
