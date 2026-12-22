"""Text normalisation and tokenisation shared by the indexes, the router and the source lines."""
import re
import unicodedata

STOPWORDS = set(
    """a an the and or of to in on for with by at from as is are was were be been being this that
    these those it its into than then there their they them which who whom whose what when where
    why how does do did done can could would should will shall may might must not no nor so such
    also both each other any all some more most many much very via about over under between
    within without during after before above below up down out if else while per vs etc i e g
    we our you your he she his her us paper study work authors author according context
    question answer explain describe described given based using used use""".split()
)


def clean(text):
    text = unicodedata.normalize("NFKC", text or "")
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)  # de-hyphenate line breaks
    text = text.replace("­", "")
    return " ".join(text.split())


try:
    from nltk.stem import PorterStemmer

    _stemmer = PorterStemmer()

    def stem(word):
        return _stemmer.stem(word)
except Exception:  # noqa: BLE001

    def stem(word):
        if len(word) > 4 and word.endswith("ies"):
            return word[:-3] + "y"
        if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
            return word[:-1]
        return word


_stem_cache = {}
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")


def tokens(text):
    out = []
    for raw in _TOKEN_RE.findall(unicodedata.normalize("NFKC", text or "").lower()):
        parts = re.split(r"[-_]", raw)
        pieces = parts if len(parts) == 1 else parts + ["".join(parts)]
        for piece in pieces:
            # split letter/digit boundaries too ("be7" -> be7, be, 7)
            sub = re.findall(r"[a-z]+|\d+", piece)
            cands = [piece] + (sub if len(sub) > 1 else [])
            for w in cands:
                if not w or w in STOPWORDS or (len(w) == 1 and not w.isdigit()):
                    continue
                s = _stem_cache.get(w)
                if s is None:
                    s = stem(w) if w.isalpha() else w
                    _stem_cache[w] = s
                out.append(s)
    return out


def is_reference_like(text):
    years = len(re.findall(r"\b(?:19|20)\d{2}[a-z]?\b", text))
    marks = len(re.findall(r"\bet al\b|\bdoi\b|\bpp\.|\bvol\.|\bProc\.|\bIn:|arXiv", text))
    return years >= 6 and marks >= 3
