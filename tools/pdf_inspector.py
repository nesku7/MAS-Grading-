"""Deterministic facts about PDF files: student exports and the (scanned) task descriptions.

Pages without a text layer are OCR'd locally with macOS Vision (via ocrmac); results are cached
on disk by file hash so each scanned page is read only once.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import pymupdf

from tools.sandbox import resolve
from tools.submissions import sha256

CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache" / "ocr"
MAX_CHARS = 12000


def _open(file: str) -> pymupdf.Document:
    return pymupdf.open(resolve(file))


def _pages(spec: str | None, count: int) -> list[int]:
    """'1-3,5' -> [0,1,2,4] (0-based); None or 'all' -> all pages (models often ask for 'all')."""
    if not spec or str(spec).strip().lower() in ("all", "*"):
        return list(range(count))
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a) - 1, min(int(b), count)))
        elif part:
            out.append(int(part) - 1)
    return [p for p in out if 0 <= p < count]


def _base_font(name: str) -> str:
    return re.sub(r"^[A-Z]{6}\+", "", name)  # strip subset prefix like 'ABCDEF+'


def pdf_overview(file: str) -> dict[str, Any]:
    """Page count, page sizes, embedded fonts, whether pages have a text layer, and annotations."""
    doc = _open(file)
    fonts: dict[str, set[int]] = {}
    pages = []
    for i, page in enumerate(doc):
        for f in page.get_fonts(full=True):
            fonts.setdefault(_base_font(f[3]), set()).add(i + 1)
        text = page.get_text()
        pages.append({
            "page": i + 1,
            "size_pt": [round(page.rect.width), round(page.rect.height)],
            "orientation": "landscape" if page.rect.width > page.rect.height else "portrait",
            "text_chars": len(text.strip()),
            "annotations": [a.type[1] for a in page.annots()],
        })
    return {
        "file": file,
        "page_count": doc.page_count,
        "metadata": {k: v for k, v in (doc.metadata or {}).items() if v},
        "embedded_fonts": {name: sorted(pg) for name, pg in sorted(fonts.items())},
        "pages": pages,
        "scanned": all(p["text_chars"] == 0 for p in pages),
    }


def pdf_text(file: str, pages: str | None = None, ocr: bool = True) -> dict[str, Any]:
    """Text of the given pages ('1-3,5'; all if omitted). Pages without a text layer are OCR'd when ocr=True."""
    path = resolve(file)
    doc = pymupdf.open(path)
    out, total, truncated, used_ocr = [], 0, False, False
    for i in _pages(pages, doc.page_count):
        text = doc[i].get_text().strip()
        source = "text"
        if not text and ocr:
            text, source = _ocr_page(str(path), i), "ocr"
            used_ocr = True
        if total + len(text) > MAX_CHARS:
            text = text[: max(0, MAX_CHARS - total)]
            truncated = True
        total += len(text)
        out.append({"page": i + 1, "source": source, "text": text})
        if truncated:
            break
    return {"file": file, "pages": out, "ocr_used": used_ocr, "truncated": truncated}


def pdf_find_text(file: str, text: str, match_case: bool = False) -> dict[str, Any]:
    """Count occurrences of a text per page (text layer only)."""
    doc = _open(file)
    needle = text if match_case else text.lower()
    per_page = {}
    for i, page in enumerate(doc):
        hay = page.get_text()
        n = (hay if match_case else hay.lower()).count(needle)
        if n:
            per_page[i + 1] = n
    return {"file": file, "text": text, "occurrences": sum(per_page.values()), "by_page": per_page}


@lru_cache(maxsize=256)
def _ocr_page(path: str, index: int) -> str:
    key = f"{sha256(Path(path))}_{index}.json"
    cache = CACHE_DIR / key
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))["text"]
    from ocrmac import ocrmac  # macOS only
    from PIL import Image

    pix = pymupdf.open(path)[index].get_pixmap(dpi=200)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    lines = ocrmac.OCR(img, recognition_level="accurate", language_preference=["en-US"]).recognize()
    # Vision boxes are (x, y, w, h) with origin bottom-left: sort top-to-bottom, then left-to-right.
    lines.sort(key=lambda t: (-round(t[2][1] + t[2][3], 2), t[2][0]))
    text = "\n".join(t[0] for t in lines)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"file": Path(path).name, "page": index + 1, "text": text}, ensure_ascii=False), encoding="utf-8")
    return text


TOOLS = [pdf_overview, pdf_text, pdf_find_text]
