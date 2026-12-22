"""Two-level retrieval: which document, then which passage.

Passage score = reciprocal-rank fusion of BM25 and dense ranks, for the question and for a
hypothetical answer (HyDE), plus half the score of the passage's document.
"""
import math
import re

import numpy as np

from .governor import log
from .index import DenseEncoder
from .text import tokens


def _ranks(scores):
    order = np.argsort(-scores, kind="stable")
    r = np.empty(len(scores), dtype=np.float32)
    r[order] = np.arange(1, len(scores) + 1, dtype=np.float32)
    return r


GENERIC_NAMES = {
    "dones", "ifmif", "ifmif dones", "ifmif eveda", "eveda", "lipac", "ifmif dones facility",
    "ai", "llm", "llms", "ml", "nlp", "cnn", "cnns", "rnn", "gpu", "gpus", "api", "sota", "iid",
    "pdf", "faq", "ieee", "fig", "eq", "mev", "kev", "gev", "mw", "kw", "mev u", "ma", "rf",
}


def _named_spans(question):
    quoted = []
    for pat in (r"\"([^\"]{8,300})\"", r"“([^”]{8,300})”",
                r"(?:^|[\s(:])'([^']{8,300})'(?=[\s.,;:?)]|$)", r"‘([^’]{8,300})’",
                r"\(([^()]{12,300})\)"):  # parenthesised titles: "ZeroDiff (solidified ...)"
        quoted += [s for s in re.findall(pat, question) if len(s.split()) >= 3]
    names = set()
    for w in re.findall(r"[A-Za-z][A-Za-z0-9]*(?:[-_][A-Za-z0-9]+)*", question):
        caps = sum(ch.isupper() for ch in w)
        mixed = any(ch.isdigit() for ch in w) and any(ch.isalpha() for ch in w)
        if len(w) >= 3 and (caps >= 2 or (caps >= 1 and not w[0].isupper()) or (mixed and caps >= 1)):
            names.add(w)
        elif len(w) >= 4 and w[0].isupper() and any(ch.isupper() for ch in w[1:]):
            names.add(w)
    names = {n for n in names if re.sub(r"[^a-z0-9]+", " ", n.lower()).strip() not in GENERIC_NAMES}
    return quoted, names


def _doc_route(idx, question, q_tokens, q_emb):
    docs = idx["docs"]
    nd = len(docs)
    score = 1.0 / (20.0 + _ranks(idx["d_bm25"].scores(q_tokens)))
    if q_emb is not None and "d_emb" in idx:
        score = score + 1.0 / (20.0 + _ranks(idx["d_emb"] @ q_emb))
    bonus = np.zeros(nd, dtype=np.float32)
    quoted, names = _named_spans(question)
    for span in quoted:
        st = set(tokens(span))
        if len(st) < 2:
            continue
        overlaps = np.array([max(len(st & idx["title_tokens"][d]) / len(st),
                                 0.8 * len(st & idx["front_tokens"][d]) / len(st)) for d in range(nd)])
        best = float(overlaps.max()) if nd else 0.0
        for d in np.nonzero(overlaps >= 0.6)[0]:
            # the closest title gets the full bonus; near-misses (e.g. a follow-up
            # paper whose title shares most words) only half
            bonus[d] += 3.0 * overlaps[d] * (1.0 if overlaps[d] >= best - 1e-6 else 0.5)
    for name in names:
        key = " " + re.sub(r"[^a-z0-9]+", " ", name.lower()).strip() + " "
        if len(key.strip()) < 3:
            continue
        in_body = np.array([key in b for b in idx["body_lower"]])
        df = int(in_body.sum())
        if df == 0 or df > max(3, 0.3 * nd):
            continue  # unknown or generic name
        w = math.log(1.0 + nd / df)
        for d in np.nonzero(in_body)[0]:
            if key in idx["title_lower"][d]:
                bonus[d] += 1.0 * w
            elif key in idx["head_lower"][d]:
                bonus[d] += 0.45 * w
            else:
                bonus[d] += 0.12 * w * min(3, idx["body_lower"][d].count(key))
    return score + 0.04 * bonus, bonus


def retrieve(idx, question, pool, hyde=None, hyde_weight=0.0):
    """Rank passages for a question: (order, fused score per passage, routed document, name bonus)."""
    passages = idx["passages"]
    q_tokens = tokens(question)
    q_emb = h_emb = None
    if "enc" in idx:
        try:
            texts = [DenseEncoder.QUERY_PREFIX + question] + ([hyde] if hyde else [])
            embs = idx["enc"].encode(texts)
            q_emb = embs[0]
            h_emb = embs[1] if hyde else None
        except Exception as e:  # noqa: BLE001
            log("query embed failed:", repr(e))
    p_score = 1.0 / (20.0 + _ranks(idx["p_bm25"].scores(q_tokens)))
    if q_emb is not None and "p_emb" in idx:
        p_score = p_score + 1.0 / (20.0 + _ranks(idx["p_emb"] @ q_emb))
    if hyde:  # hypothetical-answer query (HyDE): matches the documents' own wording
        h_score = 1.0 / (20.0 + _ranks(idx["p_bm25"].scores(q_tokens + tokens(hyde))))
        if h_emb is not None and "p_emb" in idx:
            h_score = h_score + 1.0 / (20.0 + _ranks(idx["p_emb"] @ h_emb))
        p_score = p_score + hyde_weight * h_score
    d_score, bonus = _doc_route(idx, question, q_tokens, q_emb)
    p_doc = np.array([d for d, _, _ in passages])
    combined = p_score + 0.5 * d_score[p_doc]
    combined = np.where(idx["ref_like"], combined * 0.6, combined)
    order = list(np.argsort(-combined, kind="stable")[:pool])
    top_doc = int(np.argmax(d_score))
    if bonus[top_doc] > 0:  # a named paper: make sure its best passages compete
        own = sorted(idx["p_by_doc"][top_doc], key=lambda i: -p_score[i])[:8]
        order += [i for i in own if i not in order]
    return order, combined, top_doc, float(bonus[top_doc])
