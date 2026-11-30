# Modelle (alle lokal, nichts verlässt den Rechner)

| Modell | Zweck | Quelle | Lizenz |
|---|---|---|---|
| `kraken-german-xix-v1.mlmodel` (16 MB) | Schnelle Ganzseiten-HTR, deutsches Kurrent 19. Jh. | [dh-unibe/kraken-german-xix-v1](https://huggingface.co/dh-unibe/kraken-german-xix-v1) | MIT / Gewichte CC BY 4.0 |
| `kurrent-transcriber-gguf/` (text-q8_0.gguf + mmproj-bf16.gguf, ~1,5 GB) | Sütterlin+Kurrent, ganze Seite, präziser aber langsam auf CPU | [13fragments/kurrent-transcriber-1b-GGUF](https://huggingface.co/13fragments/kurrent-transcriber-1b-GGUF) | CC BY-SA 4.0 |
| `llama/` | llama.cpp-Binary (llama-server), Build b12859 ubuntu-arm64 | [github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/releases) | MIT |
| `gemma3:4b` (Ollama, ~3,3 GB) | Übersetzung + moderne Normalisierung | `ollama pull gemma3:4b` | Gemma License |

## Neu herunterladen

```bash
# Kraken-Modell
hf download dh-unibe/kraken-german-xix-v1 --local-dir models/kraken-german-xix-v1

# Sütterlin-Modell (GGUF)
hf download 13fragments/kurrent-transcriber-1b-GGUF --local-dir models/kurrent-transcriber-gguf

# llama.cpp
curl -LO https://github.com/ggml-org/llama.cpp/releases/download/b12859/llama-b12859-bin-ubuntu-arm64.tar.gz
tar xzf llama-b12859-bin-ubuntu-arm64.tar.gz && mv llama-b12859 llama

# Übersetzungs-LLM
ollama pull gemma3:4b
```

## Modell-Marktanalyse (Stand 2026-11-30)

Verglichen wurden die aktuellen lokalen Optionen für Kurrent/Sütterlin-HTR:

| Modell | Art | Kurrent-Pages-Benchmark (median CER) | Lizenz | Einordnung |
|---|---|---|---|---|
| **Kurrent Transcriber 1B** (hier gewählt) | lokale VLM, GGUF via llama.cpp | 0,071 (selbstberichtigt, mit Release-Gate „nicht schlechter als German Genius") | CC BY-SA 4.0 | **beste lokale Option** |
| LightOnOCR-3-1B-Historic-German-Handwriting (b-straub) | lokale VLM, GGUF via llama.cpp | 0,075 / 0,090 (Rang 1/2, unabhängig bewertet) | CC BY-SA 4.0 | gleichwertig; Alternative falls Plattenplatz (~1,5 GB) |
| Transkribus German Genius | kommerziell (API/Abo) | 0,131 | proprietär | nicht lokal, nur Referenz |
| TrOCR-Kurrent (dh-unibe) | Zeilen-HTR | — | MIT/Gewichte | nur Zeilen, kein Ganzseiten-Layout |
| Kraken german-xix (hier als Segmentierer/Engine) | Zeilen-HTR | 0,292 | MIT / CC BY 4.0 | schnell, deutlich ungenauer |
| Qwen3-VL, Gemma, olmOCR zero-shot | generische VLMs | 0,26–0,58 | div. | deutlich schlechter |

Fazit: Kurrent Transcriber 1B ist der aktuell beste vollständig lokale
Ganzseiten-Transkribierer für Kurrent+Sütterlin; LightOnOCR-HGH ist die
ebenbürtige Alternative (unabhängig etwas besser bewertet, aber nicht als
Standard hier eingebunden — nur 1,5 GB freier Plattenplatz auf diesem Rechner).

Quellen: [13fragments/kurrent-transcriber-1b](https://huggingface.co/13fragments/kurrent-transcriber-1b),
[Kurrent Pages Benchmark](https://13fragments.com/blog/kurrent-pages-benchmark/),
[b-straub/LightOnOCR-3-1B-Historic-German-Handwriting](https://huggingface.co/b-straub/LightOnOCR-3-1B-Historic-German-Handwriting),
[dh-unibe/trocr-kurrent](https://huggingface.co/dh-unibe/trocr-kurrent)
```
