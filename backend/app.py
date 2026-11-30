"""Sütterlin/Kurrent Reader – local OCR + translation backend.

Async job pipeline: POST /api/scan returns a job id immediately; the client
polls GET /api/jobs/{id} for live progress (stage log + live VLM tokens) and
the final result. Engines can fall back to each other when recognition is
poor, and "verify" mode runs both engines and keeps the better result.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request
import uuid
from collections import deque
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

try:  # HEIC/HEIF (iPhone-Fotos) lesbar machen
    from pillow_heif import register_heif_opener
    register_heif_opener()
except Exception:
    pass

import translate as tr
import wordseg

ROOT = Path(__file__).resolve().parent.parent
MODELS = Path(os.environ.get("SUTTERLIN_MODELS_DIR", ROOT / "models"))
KRAKEN_MODEL = Path(os.environ.get(
    "KRAKEN_MODEL", MODELS / "kraken-german-xix-v1" / "kraken-german-xix-v1.mlmodel"))
LLAMA_DIR = Path(os.environ.get("LLAMA_DIR", MODELS / "llama"))
KURRENT_DIR = Path(os.environ.get("KURRENT_DIR", MODELS / "kurrent-transcriber-gguf"))
VENV_BIN = Path(__file__).resolve().parent / ".venv" / "bin"
KRAKEN_BIN = Path(os.environ.get("KRAKEN_BIN", VENV_BIN / "kraken"))
if not KRAKEN_BIN.exists():
    import shutil as _sh
    found = _sh.which("kraken")
    if found:
        KRAKEN_BIN = Path(found)
LLAMA_SERVER = Path(os.environ.get("LLAMA_SERVER_BIN", LLAMA_DIR / "llama-server"))
LLAMA_PORT = int(os.environ.get("LLAMA_PORT", "18099"))
JOBS_DIR = Path(os.environ.get("JOBS_DIR", ROOT / "jobs_data"))
JOBS_DIR.mkdir(parents=True, exist_ok=True)

# minimum word count below which the primary engine result is considered weak
MIN_WORDS = int(os.environ.get("MIN_WORDS", "8"))
MAX_JOBS_KEPT = 50

app = FastAPI(title="Sütterlin Reader")

_llama_proc: subprocess.Popen | None = None
_llama_lock = threading.Lock()


# ---------------------------------------------------------------- jobs / log

class Job:
    def __init__(self, job_id: str, filename: str):
        self.id = job_id
        self.filename = filename
        self.status = "running"          # running | done | error
        self.stage = "initializing"
        self.log: deque = deque(maxlen=400)
        self.live = ""                   # current live VLM output tail
        self.result: dict | None = None
        self.error: str | None = None
        self.created = time.time()
        self.engines_used: list[str] = []

    def logmsg(self, msg: str) -> None:
        self.log.append({"t": time.time(), "msg": msg})


JOBS: dict[str, Job] = {}
JOBS_LOCK = threading.Lock()


def _register_job(job: Job) -> None:
    with JOBS_LOCK:
        JOBS[job.id] = job
        if len(JOBS) > MAX_JOBS_KEPT:
            oldest = sorted(JOBS.values(), key=lambda j: j.created)[0]
            JOBS.pop(oldest.id, None)
            shutil.rmtree(JOBS_DIR / oldest.id, ignore_errors=True)


def _job_or_404(job_id: str) -> Job:
    with JOBS_LOCK:
        j = JOBS.get(job_id)
    if j is None:
        raise HTTPException(404, "Job nicht gefunden.")
    return j


# ---------------------------------------------------------------- engines

def _run(cmd: list[str], timeout: int = 900) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def engine_status() -> dict:
    llama_up = False
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{LLAMA_PORT}/health", timeout=2)
        llama_up = True
    except Exception:
        pass
    return {
        "kraken_model": KRAKEN_MODEL.exists(),
        "kraken_bin": KRAKEN_BIN.exists(),
        "kurrent_gguf": (KURRENT_DIR / "text-q8_0.gguf").exists()
                        and (KURRENT_DIR / "mmproj-bf16.gguf").exists(),
        "llama_server": str(LLAMA_SERVER),
        "llama_running": llama_up,
        "ollama": tr.ollama_available(),
        "translate_model": tr.MODEL,
        "min_words": MIN_WORDS,
    }


def ensure_llama_server(job: Job | None = None) -> None:
    global _llama_proc
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{LLAMA_PORT}/health", timeout=2)
        return
    except Exception:
        pass
    text_gguf = KURRENT_DIR / "text-q8_0.gguf"
    mmproj = KURRENT_DIR / "mmproj-bf16.gguf"
    if not (text_gguf.exists() and mmproj.exists() and LLAMA_SERVER.exists()):
        raise RuntimeError("Sütterlin-Modell nicht bereit (GGUF oder llama-server fehlt).")
    if job:
        job.logmsg("Starte llama-server mit Kurrent Transcriber 1B …")
    with _llama_lock:
        # re-check: another thread may have started it meanwhile
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{LLAMA_PORT}/health", timeout=2)
            return
        except Exception:
            pass
        env = dict(os.environ, LD_LIBRARY_PATH=str(LLAMA_DIR))
        _llama_proc = subprocess.Popen(
            [str(LLAMA_SERVER), "-m", str(text_gguf), "--mmproj", str(mmproj),
             "--host", "127.0.0.1", "--port", str(LLAMA_PORT),
             "-c", "8192", "-np", "1", "-ngl", "0", "--cache-ram", "0",
             "--ctx-checkpoints", "0", "--no-webui", "--jinja"],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        for i in range(180):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{LLAMA_PORT}/health", timeout=2)
                return
            except Exception:
                time.sleep(1)
        raise RuntimeError("llama-server startete nicht rechtzeitig.")


def kraken_ocr(img_path: Path, workdir: Path, job: Job | None = None) -> tuple[list[dict], Image.Image]:
    """Run kraken; return lines [{id, polygon, text}] and image."""
    if job:
        job.stage = "Kraken OCR"
        job.logmsg("Kraken: Ganzseiten-HTR läuft (Segmentierung + Erkennung) …")
    xml_path = workdir / "out.xml"
    cmd = [str(KRAKEN_BIN), "-i", str(img_path), str(xml_path), "-a",
           "segment", "-bl", "ocr", "-m", str(KRAKEN_MODEL)]
    p = _run(cmd, timeout=1200)
    if p.returncode != 0:
        raise RuntimeError(f"Kraken fehlgeschlagen: {p.stderr[-800:]}")
    lines = _parse_kraken_xml(xml_path)
    n_words = sum(len(l.get("words") or wordseg.tokens_of(l["text"])) for l in lines)
    if job:
        job.logmsg(f"Kraken fertig: {len(lines)} Zeilen, {n_words} Wörter erkannt.")
    img = Image.open(img_path)
    return lines, img


def _parse_kraken_xml(path: Path) -> list[dict]:
    import xml.etree.ElementTree as ET
    tree = ET.parse(path)
    root = tree.getroot()
    ns = ""
    if root.tag.startswith("{"):
        ns = root.tag.split("}")[0] + "}"
    lines = []
    for i, tl in enumerate(root.iter(f"{ns}TextLine")):
        shape = tl.find(f"{ns}Shape/{ns}Polygon")
        poly = None
        if shape is not None and shape.get("POINTS"):
            raw = shape.get("POINTS").replace(",", " ").split()
            pts = [(float(raw[i]), float(raw[i + 1])) for i in range(0, len(raw) - 1, 2)]
            poly = pts
        if poly is None:
            hpos = tl.get("HPOS"); vpos = tl.get("VPOS")
            w = tl.get("WIDTH"); h = tl.get("HEIGHT")
            if hpos and vpos and w and h:
                x, y, ww, hh = map(float, (hpos, vpos, w, h))
                poly = [(x, y), (x + ww, y), (x + ww, y + hh), (x, y + hh)]
        if poly is None:
            continue
        text_parts = []
        for child in tl.iter():
            tag = child.tag.split("}")[-1]
            if tag == "String":
                text_parts.append(child.get("CONTENT") or "")
            elif tag == "SP":
                text_parts.append(" ")
        text = "".join(text_parts).strip()
        words = []
        for s in tl.iter(f"{ns}String"):
            content = (s.get("CONTENT") or "").strip()
            try:
                x = float(s.get("HPOS")); y = float(s.get("VPOS"))
                w = float(s.get("WIDTH")); h = float(s.get("HEIGHT"))
            except (TypeError, ValueError):
                continue
            if content:
                words.append({"text": content, "box": [x, y, x + w, y + h]})
        if text:
            lines.append({"id": f"l{i}", "polygon": poly, "text": text,
                          "words": words if len(words) > 1 else []})
    lines.sort(key=lambda l: min(p[1] for p in l["polygon"]))
    return lines


def fallback_lines(img: Image.Image) -> list[dict]:
    """Simple horizontal-projection line detection (single column pages)."""
    import cv2
    import numpy as np
    g = np.asarray(img.convert("L"))
    h, w = g.shape
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    rowsum = bw.sum(axis=1)
    thr = max(2, int(0.02 * w * 255))
    mask = rowsum > thr // 10
    lines = []
    i = 0
    while i < h:
        if mask[i]:
            j = i
            while j < h and mask[j]:
                j += 1
            y0, y1 = i, j
            band = bw[y0:y1]
            cols = np.where(band.sum(axis=0) > 0)[0]
            if len(cols):
                x0, x1 = int(cols.min()), int(cols.max())
                lines.append({"id": f"l{len(lines)}",
                              "polygon": [(x0, y0), (x1, y0), (x1, y1), (x0, y1)],
                              "text": ""})
            i = j
        else:
            i += 1
    return lines


def sutterlin_transcribe(img_path: Path, job: Job | None = None) -> list[str]:
    """Whole-page transcription via llama-server (Kurrent Transcriber 1B).

    Streams tokens so the UI can show the model's live output; progress is
    reported per completed line.
    """
    ensure_llama_server(job)
    import base64
    b64 = base64.b64encode(img_path.read_bytes()).decode()
    mime = "image/png" if img_path.suffix.lower() == "png" else "image/jpeg"
    body = {
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                {"type": "text", "text": "Transcribe this page of historical German handwriting (Kurrent/Sütterlin) line by line, exactly as written."},
            ],
        }],
        "temperature": 0,
        "max_tokens": 4096,
        "repeat_penalty": 1.1,
        "repeat_last_n": 20,
        "stream": True,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{LLAMA_PORT}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    if job:
        job.stage = "Sütterlin VLM"
        job.logmsg("Kurrent Transcriber 1B liest die Seite (zeilenweise, live) …")
    text_parts: list[str] = []
    lines_done = 0
    last_log = 0.0
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError:
                continue
            delta = chunk["choices"][0].get("delta", {})
            content = delta.get("content") or ""
            if not content:
                continue
            text_parts.append(content)
            if job:
                # show the tail of what the model is currently writing
                tail = "".join(text_parts)[-220:]
                job.live = tail
                n = tail.count("\n")
                now = time.time()
                if n > lines_done and now - last_log > 1.5:
                    lines_done = n
                    last_log = now
                    job.logmsg(f"VLM: {n} Zeilen geschrieben …")
    if job:
        job.live = ""
        job.logmsg("VLM-Transkription abgeschlossen.")
    text = "".join(text_parts)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines


def _word_count(lines: list[dict]) -> int:
    n = 0
    for l in lines:
        n += len(l.get("words") or wordseg.tokens_of(l.get("text", "")))
    return n


def _run_kraken(img_path: Path, td: Path, job: Job) -> tuple[list[dict], Image.Image]:
    try:
        return kraken_ocr(img_path, td, job)
    except Exception as e:
        job.logmsg(f"Kraken-Engine fehlgeschlagen: {e}")
        return [], Image.open(img_path)


def _run_sutterlin(img_path: Path, td: Path, geo: list[dict], img: Image.Image,
                   job: Job) -> list[dict]:
    if not geo:
        # get line geometry from kraken (its text is ignored; the VLM supplies it)
        try:
            geo, _ = kraken_ocr(img_path, td, job)
            for g in geo:
                g.pop("words", None)
            job.logmsg("Kraken liefert die Zeilengeometrie; Text kommt vom Sütterlin-Modell.")
        except Exception as e:
            job.logmsg(f"Kraken-Geometrie nicht verfügbar ({e}) – Projection-Fallback.")
            geo = []
    if not geo:
        geo = fallback_lines(img)
        job.logmsg("Keine Zeilengeometrie gefunden – Zeilen per Projektionsanalyse geschätzt.")
    texts = sutterlin_transcribe(img_path, job)
    return _align_text_to_geometry(texts, geo, img)


def _align_text_to_geometry(texts: list[str], geo: list[dict], img: Image.Image) -> list[dict]:
    """Match transcriber text lines to detected line polygons by vertical position."""
    if not texts:
        return geo
    if not geo:
        h = img.size[1]
        n = len(texts)
        return [{"id": f"l{i}", "text": t,
                 "polygon": [(0, int(i * h / n)), (img.size[0], int(i * h / n)),
                             (img.size[0], int((i + 1) * h / n)), (0, int((i + 1) * h / n))]}
                for i, t in enumerate(texts)]
    geo_sorted = sorted(geo, key=lambda l: min(p[1] for p in l["polygon"]))
    for g in geo_sorted:
        g.pop("words", None)
    if len(texts) == len(geo_sorted):
        for t, g in zip(texts, geo_sorted):
            g["text"] = t
        return geo_sorted
    n_t, n_g = len(texts), len(geo_sorted)
    used: set[int] = set()
    for j, g in enumerate(geo_sorted):
        frac = (j + 0.5) / n_g
        best = min((i for i in range(n_t) if i not in used),
                   key=lambda i: abs((i + 0.5) / n_t - frac), default=None)
        if best is None:
            break
        used.add(best)
        g["text"] = texts[best]
    for g in geo_sorted:
        g.setdefault("text", "")
    return geo_sorted


def build_words(lines: list[dict], img: Image.Image, translate_flag: bool,
                target: str, job: Job | None = None) -> dict:
    all_tokens = []
    for l in lines:
        if l.get("words"):
            l["tokens"] = [w["text"] for w in l["words"]]
        else:
            l["tokens"] = wordseg.tokens_of(l["text"])
        all_tokens.extend(l["tokens"])

    translations = {}
    if translate_flag and all_tokens:
        try:
            if job:
                job.stage = "Übersetzung"
                job.logmsg(f"Übersetze {len(set(all_tokens))} eindeutige Wörter lokal (Ollama)…")
            line_texts = [l["text"] for l in lines if l["text"]]

            def _tprog(ci, total, first, last):
                job.logmsg(f"Übersetzung {ci}/{total} (z. B. „{first}“ … „{last}“)")

            translations = tr.translate_words(all_tokens, lines=line_texts,
                                               progress=_tprog if job else None)
        except Exception as e:
            translations = {"_error": str(e)}
            if job:
                job.logmsg(f"Übersetzung unvollständig: {e}")

    words_out = []
    wid = 0
    for l in lines:
        if l.get("words"):
            pairs = [(w["text"], w["box"]) for w in l["words"]]
        else:
            toks = l.get("tokens", [])
            if not toks:
                continue
            boxes = wordseg.align_tokens_to_boxes(img, l["polygon"], toks)
            pairs = list(zip(toks, boxes))
        for tok, box in pairs:
            key = tr._norm(tok)
            t = translations.get(key, {}) if isinstance(translations, dict) else {}
            words_out.append({
                "id": f"w{wid}", "line": l["id"], "text": tok,
                "box": box, "modern": t.get("modern", ""), "english": t.get("english", ""),
                "note": t.get("note", ""),
            })
            wid += 1
    return {
        "words": words_out,
        "lines": [{"id": l["id"], "text": l["text"], "polygon": l["polygon"]} for l in lines],
        "translations_error": translations.get("_error") if isinstance(translations, dict) else None,
    }


# ---------------------------------------------------------------- pipeline

def _pipeline(job: Job, img_bytes: bytes, filename: str, engine: str,
              translate_flag: bool, target: str) -> None:
    try:
        job.stage = "Vorbereitung"
        job.logmsg("Bild wird vorbereitet (EXIF, Normalisierung) …")
        suffix = Path(filename or "scan.jpg").suffix or ".jpg"
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            img_path = td / f"scan{suffix}"
            img_path.write_bytes(img_bytes)
            try:
                img = Image.open(img_path)
                img.verify()
            except Exception:
                raise RuntimeError("Keine gültige Bilddatei.")
            from PIL import ImageOps
            img = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
            norm_path = td / "normalized.jpg"
            img.save(norm_path, "JPEG", quality=95)
            img_path = norm_path
            W, H = img.size
            job.logmsg(f"Bild: {W}×{H}px, {len(img_bytes)//1024} KB.")

            lines: list[dict] = []
            used_engine = engine
            geo_for_sutterlin: list[dict] = []

            def try_kraken() -> tuple[list[dict], Image.Image, int]:
                lns, im = _run_kraken(img_path, td, job)
                return lns, im, _word_count(lns)

            def try_sutterlin(geo=None) -> tuple[list[dict], int]:
                nonlocal geo_for_sutterlin
                if geo is None:
                    geo_for_sutterlin = geo_for_sutterlin or fallback_lines(img)
                lns = _run_sutterlin(img_path, td, geo or geo_for_sutterlin, img, job)
                return lns, _word_count(lns)

            kraken_result = None
            sutt_result = None

            want_kraken = engine in ("auto", "kraken", "verify")

            if want_kraken and KRAKEN_MODEL.exists():
                try:
                    lns, im2, wc = try_kraken()
                    img = im2
                    kraken_result = (lns, wc)
                    job.logmsg(f"Kraken-Ergebnis: {wc} Wörter.")
                except Exception as e:
                    job.logmsg(f"Kraken übersprungen: {e}")

            need_sutterlin = (
                engine == "sutterlin"
                or engine == "verify"
                or (engine == "auto" and (
                    kraken_result is None or kraken_result[1] < MIN_WORDS))
            )
            if need_sutterlin:
                try:
                    lns, wc = try_sutterlin(geo=kraken_result[0] if kraken_result else None)
                    sutt_result = (lns, wc)
                    job.logmsg(f"Sütterlin-Ergebnis: {wc} Wörter.")
                except Exception as e:
                    job.logmsg(f"Sütterlin-Engine fehlgeschlagen: {e}")
                    if engine == "sutterlin":
                        raise

            # decide which result to use
            if engine == "verify" and kraken_result and sutt_result:
                kl, kc = kraken_result
                sl, sc = sutt_result
                if sc > kc:
                    lines, used_engine = sl, "sutterlin"
                    job.logmsg(f"Zweitprüfung: Sütterlin ({sc} Wörter) schlägt Kraken ({kc}) – wird verwendet.")
                else:
                    lines, used_engine = kl, "kraken"
                    job.logmsg(f"Zweitprüfung: Kraken ({kc} Wörter) schlägt Sütterlin ({sc}) – wird verwendet.")
            elif sutt_result and (kraken_result is None or sutt_result[1] > kraken_result[1]):
                lines, used_engine = sutt_result[0], "sutterlin"
                if engine == "auto":
                    job.logmsg("Auto-Fallback: Kraken-Ergebnis zu schwach, Sütterlin-Modell übernimmt.")
            elif kraken_result:
                lines, used_engine = kraken_result[0], "kraken"
            elif sutt_result:
                lines, used_engine = sutt_result[0], "sutterlin"
            else:
                lines = fallback_lines(img)
                used_engine = "fallback"
                job.logmsg("Beide Engine-Modelle ohne Ergebnis – zeige nur Zeilengeometrie.")

            if not lines:
                lines = fallback_lines(img)
                used_engine = "fallback"

            job.engines_used = sorted({used_engine} | (
                {"kraken"} if kraken_result else set()) |
                ({"sutterlin"} if sutt_result else set()))
            job.logmsg(f"Gewählte Engine: {used_engine} ({_word_count(lines)} Wörter).")

            result = build_words(lines, img, translate_flag, target, job)
            result.update({
                "engine": used_engine,
                "engines_used": job.engines_used,
                "image": {"w": W, "h": H},
                "filename": filename,
            })
            job.result = result
            job.stage = "Fertig"
            job.status = "done"
            job.logmsg(f"Fertig: {len(result['words'])} Wörter markiert.")
    except Exception as e:
        job.status = "error"
        job.error = str(e)
        job.stage = "Fehler"
        job.logmsg(f"FEHLER: {e}")


def _scan_worker(job: Job, img_bytes: bytes, filename: str, engine: str,
                 translate_flag: bool, target: str) -> None:
    _pipeline(job, img_bytes, filename, engine, translate_flag, target)


# ---------------------------------------------------------------- API

@app.get("/api/health")
def health():
    return engine_status()


@app.post("/api/scan")
def scan(file: UploadFile = File(...), engine: str = Form("auto"),
         translate: bool = Form(True), target: str = Form("both")):
    data = file.file.read()
    if len(data) > 40 * 1024 * 1024:
        raise HTTPException(413, "Bild zu groß (max. 40 MB).")
    filename = file.filename or "scan.jpg"
    job_id = uuid.uuid4().hex[:12]
    job = Job(job_id, filename)
    _register_job(job)
    # persist uploaded image so the client can verify the upload
    jdir = JOBS_DIR / job_id
    jdir.mkdir(parents=True, exist_ok=True)
    suffix = Path(filename).suffix or ".jpg"
    (jdir / f"upload{suffix}").write_bytes(data)
    job.logmsg(f"Upload erhalten: {filename} ({len(data)//1024} KB).")
    threading.Thread(
        target=_scan_worker,
        args=(job, data, filename, engine, translate, target),
        daemon=True,
    ).start()
    return JSONResponse({"job_id": job_id})


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    j = _job_or_404(job_id)
    return {
        "id": j.id,
        "status": j.status,
        "stage": j.stage,
        "log": list(j.log),
        "live": j.live,
        "engines_used": j.engines_used,
        "error": j.error,
        "result": j.result,
        "image": f"/api/jobs/{j.id}/image",
        "filename": j.filename,
    }


@app.get("/api/jobs/{job_id}/image")
def job_image(job_id: str):
    j = _job_or_404(job_id)
    jdir = JOBS_DIR / job_id
    for f in jdir.iterdir():
        if f.name.startswith("upload"):
            return FileResponse(f)
    raise HTTPException(404, "Bild nicht gefunden.")


# ---------------------------------------------------------------- frontend

FRONTEND = ROOT / "frontend"
app.mount("/static", StaticFiles(directory=FRONTEND), name="static")


@app.get("/")
def index():
    return FileResponse(FRONTEND / "index.html")


@app.get("/app.js")
def appjs():
    return FileResponse(FRONTEND / "app.js", media_type="application/javascript")


@app.get("/style.css")
def stylecss():
    return FileResponse(FRONTEND / "style.css", media_type="text/css")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
