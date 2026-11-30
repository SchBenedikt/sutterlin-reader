"""Word-level segmentation inside a line region using vertical projection."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def _bbox(poly):
    pts = np.asarray(poly, dtype=np.float32)
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    return int(x0), int(y0), int(np.ceil(x1)), int(np.ceil(y1))


def _word_runs(crop_bin: np.ndarray, min_gap: int) -> list[tuple[int, int]]:
    """Return (x_start, x_end) runs of ink columns in a binary crop."""
    colsum = crop_bin.sum(axis=0)
    ink = colsum > 0
    runs = []
    i = 0
    n = len(ink)
    gap = 0
    start = None
    for i, v in enumerate(ink):
        if v:
            if start is None:
                start = i
            gap = 0
        else:
            if start is not None:
                gap += 1
                if gap >= min_gap:
                    runs.append((start, i - gap + 1))
                    start = None
                    gap = 0
    if start is not None:
        runs.append((start, n))
    return runs


def word_boxes_in_line(img: Image.Image, poly, min_gap_frac: float = 0.18) -> list[tuple[int, int, int, int]]:
    """Detect word bounding boxes (x0,y0,x1,y1 in image coords) inside a line polygon."""
    x0, y0, x1, y1 = _bbox(poly)
    if x1 - x0 < 8 or y1 - y0 < 6:
        return []
    crop = np.asarray(img.crop((x0, y0, x1, y1)).convert("L"))
    if crop.size == 0:
        return []
    # upscale small lines for stabler projection
    h, w = crop.shape
    scale = 1.0
    if h < 40:
        scale = min(4.0, 120 / max(h, 1))
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    cw = crop.shape[1]
    # denoise + threshold
    crop = cv2.GaussianBlur(crop, (3, 3), 0)
    _, bw = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # remove isolated noise columns
    min_gap = max(2, int(cw * min_gap_frac * 0.06))
    runs = _word_runs(bw, min_gap=max(2, int(cw * 0.004)))
    # boxes currently per ink-run (crop coords, upscaled); merge runs whose gap < min_gap
    merged = []
    for (a, b) in runs:
        if merged and a - merged[-1][1] < min_gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    # drop slivers, convert back to image coords
    min_w = max(3, int(w * 0.008))
    out = []
    for (a, b) in merged:
        xa = x0 + a / scale
        xb = x0 + b / scale
        if xb - xa >= min_w:
            out.append((int(xa), y0, int(np.ceil(xb)), y1))
    return out


def align_tokens_to_boxes(img: Image.Image, poly, tokens: list[str]) -> list[tuple[int, int, int, int] | None]:
    """Return one box per token (or None). Merges/splits detected word boxes to match token count."""
    if not tokens:
        return []
    boxes = word_boxes_in_line(img, poly)
    if not boxes:
        # fallback: split line bbox evenly
        x0, y0, x1, y1 = _bbox(poly)
        w = (x1 - x0) / len(tokens)
        return [(int(x0 + i * w), y0, int(x0 + (i + 1) * w), y1) for i in range(len(tokens))]
    if len(boxes) == len(tokens):
        return boxes
    if len(boxes) < len(tokens):
        # split widest boxes evenly until counts match
        boxes = [list(b) for b in boxes]
        while len(boxes) < len(tokens):
            # pick widest box
            idx = max(range(len(boxes)), key=lambda i: boxes[i][2] - boxes[i][0])
            a, b = boxes[idx][0], boxes[idx][2]
            mid = (a + b) // 2
            boxes[idx:idx + 1] = [(a, boxes[idx][1], mid, boxes[idx][3]), (mid, boxes[idx][1], b, boxes[idx][3])]
        return [tuple(b) for b in boxes]
    # more boxes than tokens: merge smallest-gap neighbours
    boxes = [list(b) for b in boxes]
    while len(boxes) > len(tokens):
        gaps = [boxes[i + 1][0] - boxes[i][2] for i in range(len(boxes) - 1)]
        i = min(range(len(gaps)), key=lambda j: gaps[j])
        boxes[i:i + 2] = [(boxes[i][0], boxes[i][1], boxes[i + 1][2], boxes[i + 1][3])]
    return [tuple(b) for b in boxes]


def tokens_of(text: str) -> list[str]:
    """Split recognised line text into word tokens, keeping offsets for display."""
    import re
    return [m.group(0) for m in re.finditer(r"\S+", text)]
