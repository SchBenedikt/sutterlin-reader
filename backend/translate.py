"""Local translation/normalisation via Ollama (fully offline after model pull)."""
from __future__ import annotations

import json
import os
import re
import unicodedata
import urllib.request
from pathlib import Path

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
MODEL = os.environ.get("TRANSLATE_MODEL", "gemma3:4b")
CACHE_PATH = Path(__file__).resolve().parent.parent / "models" / "translations_cache.json"


def _norm(word: str) -> str:
    w = unicodedata.normalize("NFC", word.strip().lower())
    w = w.replace("ſ", "s").replace("ẞ", "ss")
    w = w.replace("¬", "-").replace("⸗", "-")
    w = re.sub(r"[^\wäöüßéèàâêîôûœ-]", "", w, flags=re.UNICODE)
    return w


def _load_cache() -> dict:
    if CACHE_PATH.exists():
        try:
            return json.loads(CACHE_PATH.read_text())
        except Exception:
            return {}
    return {}


def _save_cache(cache: dict) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=1))


def _ollama_chat(system: str, user: str) -> str:
    body = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "options": {"temperature": 0.1, "num_predict": 4000},
    }
    req = urllib.request.Request(
        f"{OLLAMA_URL}/api/chat",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read())["message"]["content"]


_SYSTEM = (
    "Du bist ein Experte für deutsche historische Handschriften (Kurrent/Sütterlin, 18.-20. Jh.). "
    "Du bekommst eine Liste von Wörtern aus einer Handschrift-Transkription. "
    "Antworte mit EINER JSON-ZEILE PRO EINGABEWORT, Format: "
    '{"word":"<Eingabewort>","modern":"<moderne deutsche Schreibweise>","english":"<englische Übersetzung>","note":"<optional: Name, alte Währung, Unsicherheit o.ä.>"}. '
    "Keine anderen Zeilen, kein Text davor oder danach. "
    "Genau eine Zeile pro Eingabewort, gleiche Reihenfolge. "
    "Ersetze das lange s (ſ) durch s, normiere historishe Groß-/Kleinschreibung sinngemäß."
)

_OBJ_RE = re.compile(r"\{[^{}]*\}", re.S)


def _extract_objects(raw: str) -> list[dict]:
    out = []
    for m in _OBJ_RE.finditer(raw):
        try:
            o = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(o, dict) and ("word" in o or "modern" in o or "english" in o):
            out.append(o)
    return out


def translate_words(words: list[str], lines: list[str] | None = None,
                    progress=None) -> dict[str, dict]:
    """Translate unique words. Returns {normalized_word: {word, modern, english, note}}.

    progress(chunk_idx, total_chunks, first_word, last_word) is called per chunk.
    """
    cache = _load_cache()
    uniq: dict[str, str] = {}
    for w in words:
        n = _norm(w)
        if n and n not in uniq and n not in cache:
            uniq[n] = w
    if not uniq:
        return {k: cache[k] for k in (_norm(w) for w in words) if k in cache}

    items = list(uniq.items())
    result_new: dict[str, dict] = {}
    ctx = "\n".join(f"- {l}" for l in (lines or [])[:60])
    CHUNK = 30
    chunks = [items[i:i + CHUNK] for i in range(0, len(items), CHUNK)]
    for ci, chunk in enumerate(chunks):
        if progress:
            progress(ci + 1, len(chunks), chunk[0][1], chunk[-1][1])
        payload = {
            "words": [orig for _, orig in chunk],
            "context_lines": ctx[:6000],
        }
        user = (
            "INPUT (JSON):\n"
            + json.dumps(payload, ensure_ascii=False)
            + f"\n\nOUTPUT: genau {len(chunk)} JSON-Zeilen, gleiche Reihenfolge:"
        )
        raw = _ollama_chat(_SYSTEM, user)
        objs = _extract_objects(raw)
        # match objects to chunk keys: by word text, else positional
        used = set()
        for idx, obj in enumerate(objs):
            ow = str(obj.get("word", ""))
            key = None
            for k, orig in chunk:
                if k in used:
                    continue
                if _norm(ow) == k or _norm(orig) == _norm(ow):
                    key = k
                    break
            if key is None and idx < len(chunk):
                key = chunk[idx][0]
            if key is None or key in used:
                continue
            used.add(key)
            result_new[key] = {
                "word": ow or dict(chunk)[key],
                "modern": str(obj.get("modern", ow)),
                "english": str(obj.get("english", "")),
                "note": str(obj.get("note", "")),
            }
            cache[key] = result_new[key]
        _save_cache(cache)  # inkrementell sichern
    _save_cache(cache)
    out = {}
    for w in words:
        k = _norm(w)
        if k in result_new:
            out[k] = result_new[k]
        elif k in cache:
            out[k] = cache[k]
    return out


def ollama_available() -> bool:
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=3) as r:
            tags = json.loads(r.read())
        names = [m.get("name", "") for m in tags.get("models", [])]
        return any(MODEL.split(":")[0] in n for n in names)
    except Exception:
        return False
