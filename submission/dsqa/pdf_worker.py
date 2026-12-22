"""PDF text extraction worker (run as a separate process by corpus.py).

Usage: python pdf_worker.py <list_file> <out_jsonl> [--tables]

Reads one PDF path per line from list_file and appends one JSON record per
PDF to out_jsonl, flushing after each, so a crash on one malformed PDF loses
at most that file. Uses PyMuPDF (fast, no models needed); falls back to pypdf.
With --tables it instead extracts tables cell by cell (PyMuPDF table finder)
on pages that mention one, each kept with its caption, so row/column
structure survives.
"""
import json
import re
import sys
import time

MAX_PAGES = 400
TABLE_SECONDS_PER_DOC = 8.0   # cap on table detection time for one PDF
TABLE_MARK = re.compile(r"\b(?:Table|TABLE|Tab\.)\s*[0-9IVX]+")
MAX_TABLES_PER_PAGE = 6


def _cell(value):
    return " ".join(str(value or "").split())


def _tables(page, blocks):
    """Tables on a page as (caption, rows) using PyMuPDF's table finder; the
    caption is the nearest text block starting with 'Table N' above or below."""
    out = []
    try:
        found = page.find_tables()
    except Exception:
        return out
    caps = [(b[1], b[3], " ".join(b[4].split())) for b in blocks
            if len(b) >= 7 and b[6] == 0 and TABLE_MARK.match(" ".join(b[4].split()))]
    for tab in list(getattr(found, "tables", []))[:MAX_TABLES_PER_PAGE]:
        try:
            rows = [[_cell(c) for c in r] for r in tab.extract()]
        except Exception:
            continue
        rows = [r for r in rows if any(r)]
        if len(rows) < 2 or max(len(r) for r in rows) < 2:
            continue
        filled = sum(1 for r in rows for c in r if c)
        if filled < 4:
            continue
        x0, y0, x1, y1 = tab.bbox
        caption = ""
        best = 1e9
        for cy0, cy1, text in caps:
            dist = min(abs(y0 - cy1), abs(cy0 - y1))
            if dist < best and dist < 120:
                best, caption = dist, text[:400]
        out.append([caption, rows])
    return out


def _font_title(page):
    """Whole lines set in (near) the largest horizontal font on the upper part
    of the first page; whole lines, so small-caps and mixed-size titles keep
    every character."""
    try:
        d = page.get_text("dict")
    except Exception:
        return ""
    height = float(page.rect.height or 800.0)
    lines = []  # (y0, max_size, text)
    for block in d.get("blocks", []):
        for line in block.get("lines", []):
            direction = line.get("dir", (1, 0))
            if abs(direction[0] - 1.0) > 0.05:
                continue  # rotated text, e.g. the arXiv side stamp
            spans = line.get("spans", [])
            text = "".join(s.get("text") or "" for s in spans).strip()
            if sum(ch.isalpha() for ch in text) < 2 or text.lower().startswith("arxiv:"):
                continue
            y0 = float(line.get("bbox", (0, 0, 0, 0))[1])
            if y0 > height * 0.6:
                continue
            size = max(float(s.get("size", 0.0)) for s in spans if (s.get("text") or "").strip())
            lines.append((y0, size, text))
    if not lines:
        return ""
    top = max(size for _, size, _ in lines)
    chosen = sorted((y0, size, text) for y0, size, text in lines if size >= 0.85 * top)
    first = min(range(len(chosen)), key=lambda i: (-chosen[i][1], chosen[i][0]))
    keep = [chosen[first]]
    for item in chosen[first + 1:]:  # extend downwards while lines stay contiguous
        if item[0] - keep[-1][0] > 2.6 * top:
            break
        keep.append(item)
    for item in reversed(chosen[:first]):  # and upwards
        if keep[0][0] - item[0] > 2.6 * top:
            break
        keep.insert(0, item)
    return " ".join(" ".join(t for _, _, t in keep).split())[:300]


def extract_pymupdf(path):
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz  # older PyMuPDF releases
    try:
        fitz.TOOLS.mupdf_display_errors(False)
        fitz.TOOLS.mupdf_display_warnings(False)
    except Exception:
        pass
    doc = fitz.open(path)
    meta = doc.metadata or {}
    pages = []
    font_title = ""
    for pno, page in enumerate(doc):
        if pno >= MAX_PAGES:
            break
        blocks = page.get_text("blocks")
        pages.append([b[4] for b in blocks if len(b) >= 7 and b[6] == 0 and b[4].strip()])
        if pno == 0:
            font_title = _font_title(page)
    doc.close()
    return {"meta_title": meta.get("title") or "", "font_title": font_title, "pages": pages}


def _open_pymupdf(path):
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz  # older PyMuPDF releases
    try:
        fitz.TOOLS.mupdf_display_errors(False)
        fitz.TOOLS.mupdf_display_warnings(False)
    except Exception:
        pass
    return fitz.open(path)


def extract_tables(path):
    """Tables of one PDF, only on pages that announce one, within a per-document
    time cap. Run in separate processes that corpus.py stops at a deadline, since
    the table finder can take minutes on a single page with dense graphics."""
    tables = []
    try:
        doc = _open_pymupdf(path)
    except Exception:
        return {"path": path, "tables": tables}
    deadline = time.time() + TABLE_SECONDS_PER_DOC
    try:
        for pno, page in enumerate(doc):
            if pno >= MAX_PAGES or time.time() > deadline:
                break
            blocks = page.get_text("blocks")
            text = " ".join(b[4] for b in blocks if len(b) >= 7 and b[6] == 0)
            if TABLE_MARK.search(text):
                for caption, rows in _tables(page, blocks):
                    tables.append([pno, caption, rows])
    except Exception:
        pass
    try:
        doc.close()
    except Exception:
        pass
    return {"path": path, "tables": tables}


def extract_pypdf(path):
    from pypdf import PdfReader

    reader = PdfReader(path)
    meta_title = ""
    try:
        meta_title = (reader.metadata or {}).get("/Title") or ""
    except Exception:
        pass
    pages = []
    for pno, page in enumerate(reader.pages):
        if pno >= MAX_PAGES:
            break
        text = page.extract_text() or ""
        pages.append([p for p in text.split("\n\n") if p.strip()] or ([text] if text.strip() else []))
    return {"meta_title": str(meta_title), "font_title": "", "pages": pages}


def extract(path):
    errors = []
    for fn in (extract_pymupdf, extract_pypdf):
        try:
            rec = fn(path)
            if any(rec["pages"]):
                rec.update(path=path, ok=True)
                return rec
            errors.append(f"{fn.__name__}: no text")
        except Exception as e:  # noqa: BLE001
            errors.append(f"{fn.__name__}: {type(e).__name__}: {e}"[:300])
    return {"path": path, "ok": False, "error": " | ".join(errors)}


def main():
    list_file, out_file = sys.argv[1], sys.argv[2]
    fn = extract_tables if "--tables" in sys.argv[3:] else extract
    with open(list_file, encoding="utf-8") as f:
        paths = [line.rstrip("\n") for line in f if line.strip()]
    with open(out_file, "a", encoding="utf-8") as out:
        for path in paths:
            out.write(json.dumps(fn(path), ensure_ascii=True) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
