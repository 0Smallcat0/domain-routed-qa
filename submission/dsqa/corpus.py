"""PDFs -> documents -> paragraph and table units -> overlapping passages."""
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

from .config import (PARSE_DEADLINE_SECONDS, PASSAGE_CHARS, TABLE_UNIT_CHARS, TABLE_WORKERS,
                     UNIT_MAX_CHARS, UNIT_MIN_CHARS)
from .governor import T0, log
from .text import clean

WORKER = Path(__file__).resolve().parent / "pdf_worker.py"


def _spawn_workers(pdfs, n_workers, extra=()):
    tmpdir = tempfile.mkdtemp(prefix="dsqa_")
    shards = [pdfs[i::n_workers] for i in range(n_workers)]
    procs = []
    for k, shard in enumerate(shards):
        if not shard:
            continue
        lst = Path(tmpdir) / f"in{k}.txt"
        out = Path(tmpdir) / f"out{k}.jsonl"
        lst.write_text("\n".join(str(p) for p in shard), encoding="utf-8")
        proc = subprocess.Popen(
            [sys.executable, str(WORKER), str(lst), str(out), *extra],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=os.environ.copy(),
        )
        procs.append((proc, out))
    return procs


def _collect_workers(procs, deadline):
    """Wait for the workers until `deadline`, stop the stragglers, and read every
    record written so far (records are flushed one PDF at a time)."""
    results = {}
    for proc, out in procs:
        try:
            proc.wait(timeout=max(0.05, deadline - time.time()))
        except subprocess.TimeoutExpired:
            proc.kill()
        if out.exists():
            for line in out.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    rec = json.loads(line)
                    results[rec["path"]] = rec
                except Exception:  # noqa: BLE001
                    pass
    return results


def _run_workers(pdfs, n_workers, timeout):
    return _collect_workers(_spawn_workers(pdfs, n_workers), time.time() + timeout)


def list_pdfs(corpus_dir):
    root = Path(corpus_dir)
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf")


def start_tables(pdfs):
    """Table extraction runs in its own processes, in the background, while the
    text is parsed and the LLM loads; whatever is done by the deadline is used."""
    if not pdfs:
        return None
    try:
        by_size = sorted(pdfs, key=lambda p: p.stat().st_size)  # spread big files across shards
        n = max(1, min(TABLE_WORKERS, (os.cpu_count() or 4) // 2, len(pdfs)))
        return _spawn_workers(by_size, n, ("--tables",))
    except Exception as e:  # noqa: BLE001
        log("table workers failed to start:", repr(e))
        return None


def finish_tables(procs, deadline):
    if not procs:
        return {}
    try:
        res = _collect_workers(procs, deadline)
        return {path: rec.get("tables") or [] for path, rec in res.items()}
    except Exception as e:  # noqa: BLE001
        log("table collection failed:", repr(e))
        return {}


def parse_corpus(corpus_dir, pdfs=None):
    pdfs = list_pdfs(corpus_dir) if pdfs is None else pdfs
    log(f"found {len(pdfs)} PDFs")
    if not pdfs:
        return []
    deadline = T0 + PARSE_DEADLINE_SECONDS  # one budget for the first pass and all retries; a PDF that hangs can use it up
    results = {}
    try:
        n_workers = max(1, min(24, (os.cpu_count() or 4) - 2, len(pdfs)))
        results = _run_workers(pdfs, n_workers, timeout=max(1.0, deadline - time.time()))
        missing = [p for p in pdfs if str(p) not in results]
        if missing and results:  # retry stragglers one per process (isolates crashing files)
            log(f"retrying {len(missing)} PDFs individually")
            for i in range(0, len(missing), 16):
                left = deadline - time.time()
                if left < 5.0:
                    log(f"parse deadline: {len(missing) - i} PDFs skipped")
                    break
                batch = missing[i:i + 16]
                results.update(_run_workers(batch, len(batch), timeout=min(120.0, left)))
    except Exception as e:  # noqa: BLE001
        log("worker pool failed:", repr(e))
    if not results:  # workers unusable in this environment: parse in-process
        log("parsing in-process")
        from . import pdf_worker

        for p in pdfs:
            if time.time() > deadline:
                log("parse deadline: in-process parsing stopped")
                break
            try:
                results[str(p)] = pdf_worker.extract(str(p))
            except Exception:  # noqa: BLE001
                pass
    recs = [results[str(p)] for p in pdfs if results.get(str(p), {}).get("ok")]
    log(f"parsed {len(recs)}/{len(pdfs)} PDFs")
    return recs


def _pick_title(rec, units):
    meta = clean(rec.get("meta_title", ""))
    font = clean(rec.get("font_title", ""))
    bad = re.compile(r"(microsoft word|untitled|\.dvi|\.tex|\.pdf|^title$|^article$)", re.I)
    if meta and bad.search(meta):
        meta = ""
    if len(font.split()) >= 4 and len(font.split()) <= 45:
        return font[:300]
    if len(meta.split()) >= 3:
        return meta[:300]
    cands = [t for t in (font, meta) if t]
    if cands:
        return max(cands, key=len)[:300]
    return (units[0][1][:200] if units else Path(rec.get("path", "")).stem)


def _table_units(pno, caption, rows):
    """A table as one or more units: caption, then one line per row with cells
    separated by ' | '; long tables are split by rows, repeating the header."""
    lines = [" | ".join(unicodedata.normalize("NFKC", c) for c in r) for r in rows]
    lines = [ln[:TABLE_UNIT_CHARS] for ln in lines if ln.strip(" |")]
    if len(lines) < 2:
        return []
    head = f"[Table, p. {pno + 1}] " + (clean(caption) or "(table)")
    out, cur = [], [lines[0]]
    size = len(head) + len(lines[0])
    for ln in lines[1:]:
        if len(cur) > 1 and size + len(ln) + 1 > TABLE_UNIT_CHARS:
            out.append((pno, head + "\n" + "\n".join(cur)))
            cur, size = [lines[0]], len(head) + len(lines[0])
        cur.append(ln)
        size += len(ln) + 1
    out.append((pno, head + "\n" + "\n".join(cur)))
    return out


def _build_units(rec):
    units = []  # (page, text)
    pending, pending_page = "", 0
    tables = defaultdict(list)
    for t in rec.get("tables") or []:
        try:
            tables[int(t[0])].append((t[1] or "", t[2]))
        except Exception:  # noqa: BLE001
            pass
    for pno, blocks in enumerate(rec.get("pages", [])):
        if tables.get(pno - 1):  # tables of the previous page follow its text
            if pending:
                units.append((pending_page, pending))
                pending = ""
            for caption, rows in tables[pno - 1]:
                units += _table_units(pno - 1, caption, rows)
        for raw in blocks:
            text = clean(raw)
            if len(text) < 3:
                continue
            pieces = [text]
            if len(text) > UNIT_MAX_CHARS:
                sents = re.split(r"(?<=[.!?;])\s+(?=[A-Z0-9(\[$])", text)
                pieces, cur = [], ""
                for s in sents:
                    if cur and len(cur) + len(s) + 1 > UNIT_MAX_CHARS:
                        pieces.append(cur)
                        cur = s
                    else:
                        cur = f"{cur} {s}" if cur else s
                if cur:
                    pieces.append(cur)
                pieces = [q for p in pieces for q in
                          ([p[i:i + UNIT_MAX_CHARS] for i in range(0, len(p), UNIT_MAX_CHARS)]
                           if len(p) > 2 * UNIT_MAX_CHARS else [p])]
            for piece in pieces:
                if pending:
                    piece = pending + " " + piece
                    page = pending_page
                else:
                    page = pno
                if len(piece) < UNIT_MIN_CHARS:
                    pending, pending_page = piece, page
                    continue
                pending = ""
                units.append((page, piece))
    if pending:
        units.append((pending_page, pending))
    last = len(rec.get("pages", [])) - 1
    for caption, rows in tables.get(last, []):
        units += _table_units(last, caption, rows)
    return units


def build_corpus(recs, tables=None):
    docs, passages = [], []  # passages: (doc, u0, u1)
    for rec in recs:
        if tables and rec.get("path") in tables:
            rec = dict(rec, tables=tables[rec["path"]])
        units = _build_units(rec)
        if not units:
            continue
        d = len(docs)
        title = _pick_title(rec, units)
        head, n = [], 0
        for _, t in units:
            if n > 2500:
                break
            head.append(t)
            n += len(t)
        docs.append({
            "name": Path(rec["path"]).name, "title": title, "head": title + "\n" + " ".join(head),
            "units": units,
        })
        i = 0
        while i < len(units):
            j, size = i, 0
            while j < len(units) and (size < PASSAGE_CHARS or j == i):
                size += len(units[j][1]) + 1
                j += 1
            passages.append((d, i, j))
            if j >= len(units):
                break
            i = max(i + 1, j - 1)
    return docs, passages


def passage_text(docs, d, u0, u1):
    return " ".join(t for _, t in docs[d]["units"][u0:u1])
