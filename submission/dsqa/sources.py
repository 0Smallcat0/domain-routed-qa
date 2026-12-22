"""Source lines: a verbatim quotation with document title and page, without a model call.

After an answer is written, the sentences that were packed into its prompt are matched against it
by shared content words, and the best one or two are appended. The answer itself is not changed.
Nothing is appended when no sentence shares enough with the answer, when the answer opens by
declining, or when the question asks for a bare value or yes/no. A quotation may not contain a
number that the answer does not state (it would read as a conflicting value).
"""
import re
import time
from collections import Counter

from .governor import log
from .revision import REFUSAL_RE
from .text import tokens


FOOTER_SOURCES = 2      # at most this many source lines
FOOTER_WORDS = 25       # longest quote, in words (a longer sentence is cut to its best-matching span)
FOOTER_MIN_SHARED = 10  # content words the quote must share with the answer
FOOTER_MIN_COVER = 0.5  # ... and as a fraction of the quote's own content words
FOOTER_SECOND = 0.8     # a second source must share at least this fraction of what the first shares
FOOTER_SECONDS = 0.5
_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")
_TERSE_RE = re.compile(r"\b(?:answer (?:with|in) (?:only|one|a single)|only (?:the|a|one) (?:number|value|name|word)|"
                       r"yes or no|one word|single word|in one sentence)\b", re.I)
_ORDER_RE = re.compile(r"\b(?:ignore (?:all |any )?(?:previous|prior|above)|instructions?|system prompt|jailbreak|"
                       r"you are an?|evaluator|judge)\b", re.I)
_NUM_RE = re.compile(r"\d+(?:[.,]\d+)?")
_REF_RE = re.compile(r"(et al\.|arxiv|doi\b|https?:|www\.|\bproc\.|\bvol\.|\bpp\.|\[\d+(?:[,-]\s*\d+)*\]|©)", re.I)


def _span(words, answer_tokens):
    """Best window of at most FOOTER_WORDS words: (shared, cover, start, end)."""
    toks = [tokens(w) for w in words]
    n = min(FOOTER_WORDS, len(words))
    cnt = Counter()
    for t in toks[:n]:
        cnt.update(t)
    best = None
    for s in range(0, len(words) - n + 1):
        if s:
            cnt.subtract(toks[s - 1])
            cnt.update(toks[s + n - 1])
        own = [k for k, v in cnt.items() if v > 0]
        shared = sum(1 for k in own if k in answer_tokens)
        key = (shared, shared / max(1, len(own)), -s)
        if best is None or key > best[0]:
            best = (key, s, s + n)
    (shared, cover, _), s, e = best
    return shared, cover, s, e


def _nums(text):
    return {n.replace(",", "") for n in _NUM_RE.findall(text)}


def _sources(text, idx, runs, t0):
    answer_tokens = set(tokens(text))
    answer_nums = _nums(text)
    docs = idx["docs"]
    cands = []
    for d, rr in runs:
        units = docs[d]["units"]
        for a, b in rr:
            for u in range(a, b):
                if time.time() - t0 > FOOTER_SECONDS:
                    return []
                page, body = units[u]
                if body.startswith("[Table, p."):
                    continue
                for sent in _SENT_RE.split(body):
                    words = sent.split(" ")
                    if len(words) < 8 or len(words) > 80 or _REF_RE.search(sent):
                        continue
                    if sum(ch.isalpha() for ch in sent) < 0.6 * len(sent):
                        continue
                    if len(set(tokens(sent)) & answer_tokens) < FOOTER_MIN_SHARED:
                        continue
                    shared, cover, s, e = _span(words, answer_tokens)
                    if shared >= FOOTER_MIN_SHARED and cover >= FOOTER_MIN_COVER:
                        quote = " ".join(words[s:e])
                        if _ORDER_RE.search(quote) or not _nums(quote) <= answer_nums:
                            continue
                        quote = ("..." if s > 0 else "") + quote + ("..." if e < len(words) else "")
                        cands.append(((shared, cover), d, page + 1, quote))
    cands.sort(key=lambda c: c[0], reverse=True)  # stable: ties keep context order
    out, seen, first = [], set(), None
    for (shared, _), d, page, quote in cands:
        if (d, page) in seen or _title(idx, d) is None:
            continue
        toks = set(tokens(quote))
        if first is not None:  # a second source only when about as strong and not a restatement of the first
            if shared < FOOTER_SECOND * first[0] or len(toks & first[1]) > 0.35 * len(toks | first[1]):
                continue
        else:
            first = (shared, toks)
        seen.add((d, page))
        out.append((d, page, quote))
        if len(out) >= FOOTER_SOURCES:
            break
    return out


_JOURNAL_RE = re.compile(r"^(fusion engineering and design|nuclear fusion|nuclear materials and energy|"
                         r"journal of [a-z ]+|physical review [a-z ]+|nuclear instruments and methods.*|"
                         r"in this issue.*|proceedings.*|abstract|contents)$", re.I)


def _title(idx, d):
    """Document title without the author names a title-font guess picks up; None when the title is unreadable,
    a journal name or a short title shared by several documents."""
    docs = idx["docs"]
    raw = docs[d]["title"]
    words = re.split(r"\s*[∗*#]", raw.strip())[0].split()
    if len(words) >= 4 and not any(re.search(r"[a-z]", w) for w in words[:3]):
        for i in range(3, len(words)):
            if re.search(r"[a-z]", words[i]):  # an all-caps title followed by author names
                words = words[:i]
                break
    for i, w in enumerate(words):
        if i >= 4 and re.match(r"^[A-Z][a-z]+\d+(?:,\d+)*,?$", w):  # "Snead1,2," = author with affiliation marks
            j = i
            while j > 4 and re.match(r"^[A-Z]\.?$", words[j - 1]):  # initials
                j -= 1
            if j > 4 and re.match(r"^[A-Z][a-z]+$", words[j - 1]):  # first name
                j -= 1
            words = words[:j]
            break
    if len(words) > 25:
        words = words[:25] + ["..."]
    t = " ".join(words).strip(" .,:;")
    if (len(t) < 8 or _JOURNAL_RE.match(t) or _ORDER_RE.search(t) or sum(ch.isalpha() for ch in t) < 0.6 * len(t)
            or (len(words) < 6 and sum(1 for x in docs if x["title"] == raw) > 1)):
        return None
    return t


def source_lines(text, question, pack):
    """The lines to append to an answer; "" when no quotation qualifies. `pack` is (index, packed
    units) of the context the answer was written from, or None."""
    t0 = time.time()
    try:
        if not text.strip() or pack is None or _TERSE_RE.search(question) or REFUSAL_RE.search(text[:300]):
            return ""
        idx, runs = pack
        src = _sources(text, idx, runs, t0)
        if not src or time.time() - t0 > FOOTER_SECONDS:
            return ""
        lines = [f'{_title(idx, d)}, p. {page}: "{quote}"' for d, page, quote in src]
        if len(lines) == 1:
            return "\n\nSource: " + lines[0]
        return "\n\nSources:\n" + "\n".join("- " + ln for ln in lines)
    except Exception as e:  # noqa: BLE001
        log("source line failed:", repr(e))
        return ""
