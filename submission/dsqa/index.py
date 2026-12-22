"""Sparse and dense indexes over passages and documents."""
import re
import time
from collections import Counter, defaultdict

import numpy as np
import torch

from .config import EMBED_DEADLINE_SECONDS, EMBED_DIR
from .corpus import build_corpus, passage_text
from .governor import T0, log
from .text import is_reference_like, tokens


class SparseBM25:
    def __init__(self, token_lists, k1=1.2, b=0.75):
        from scipy.sparse import csc_matrix

        self.vocab = {}
        rows, cols, vals = [], [], []
        lengths = np.zeros(len(token_lists), dtype=np.float32)
        for i, toks in enumerate(token_lists):
            lengths[i] = len(toks)
            for t, f in Counter(toks).items():
                j = self.vocab.setdefault(t, len(self.vocab))
                rows.append(i)
                cols.append(j)
                vals.append(f)
        n, v = len(token_lists), max(1, len(self.vocab))
        rows, cols = np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)
        tf = np.asarray(vals, dtype=np.float32)
        avg = float(lengths.mean()) if n else 1.0
        df = np.bincount(cols, minlength=v).astype(np.float32)
        idf = np.log(1.0 + (n - df + 0.5) / (df + 0.5))
        w = tf * (k1 + 1.0) / (tf + k1 * (1.0 - b + b * lengths[rows] / max(avg, 1e-6))) * idf[cols]
        self.matrix = csc_matrix((w, (rows, cols)), shape=(n, v))
        self.n = n

    def scores(self, query_tokens):
        cols = sorted({self.vocab[t] for t in query_tokens if t in self.vocab})
        if not cols or not self.n:
            return np.zeros(self.n, dtype=np.float32)
        return np.asarray(self.matrix[:, cols].sum(axis=1)).ravel().astype(np.float32)


# ── dense encoder (bundled) ────────────────────────────────────────────────
class DenseEncoder:
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, path):
        from transformers import AutoModel, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(str(path))
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(str(path), dtype=dtype).to(self.device).eval()

    @torch.no_grad()
    def encode(self, texts, batch_size=128, max_length=512, deadline=None):
        out = []
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for s in range(0, len(order), batch_size):
            if deadline is not None and time.time() > deadline:
                raise TimeoutError("dense encoding passed its deadline")
            idx = order[s:s + batch_size]
            batch = self.tok([texts[i] for i in idx], padding=True, truncation=True,
                             max_length=max_length, return_tensors="pt").to(self.device)
            h = self.model(**batch).last_hidden_state[:, 0]
            h = torch.nn.functional.normalize(h.float(), dim=-1)
            out.append((idx, h.cpu().numpy()))
        dim = out[0][1].shape[1] if out else 1
        emb = np.zeros((len(texts), dim), dtype=np.float32)
        for idx, h in out:
            emb[idx] = h
        return emb


# ── index ──────────────────────────────────────────────────────────────────
def build_index(recs, tables=None):
    docs, passages = build_corpus(recs, tables)
    n_tab = sum(1 for doc in docs for _, t in doc["units"] if t.startswith("[Table, p."))
    log(f"{len(docs)} docs, {len(passages)} passages, {n_tab} table units")
    ptexts = [passage_text(docs, d, u0, u1) for d, u0, u1 in passages]
    idx = {"docs": docs, "passages": passages, "ptexts": ptexts}
    if not passages:
        return idx
    idx["ref_like"] = np.array([is_reference_like(t) for t in ptexts])
    idx["p_bm25"] = SparseBM25([tokens(docs[d]["title"]) + tokens(t)
                                for (d, _, _), t in zip(passages, ptexts)])
    idx["d_bm25"] = SparseBM25([tokens(doc["head"]) for doc in docs])
    idx["title_tokens"] = [set(tokens(doc["title"])) for doc in docs]
    idx["front_tokens"] = [set(tokens(doc["head"][:700])) for doc in docs]
    idx["title_lower"] = [" " + re.sub(r"[^a-z0-9]+", " ", doc["title"].lower()) + " " for doc in docs]
    idx["head_lower"] = [" " + re.sub(r"[^a-z0-9]+", " ", doc["head"].lower()) + " " for doc in docs]
    idx["body_lower"] = [" " + re.sub(r"[^a-z0-9]+", " ", " ".join(t for _, t in doc["units"]).lower()) + " "
                         for doc in docs]
    idx["p_by_doc"] = defaultdict(list)
    for pi, (d, _, _) in enumerate(passages):
        idx["p_by_doc"][d].append(pi)
    try:
        if EMBED_DIR.exists():
            enc = DenseEncoder(EMBED_DIR)
            idx["enc"] = enc
            deadline = T0 + EMBED_DEADLINE_SECONDS
            idx["p_emb"] = enc.encode([docs[d]["title"] + "\n" + t for (d, _, _), t in zip(passages, ptexts)],
                                      deadline=deadline)
            idx["d_emb"] = enc.encode([doc["head"][:2000] for doc in docs], deadline=deadline)
            log("dense index ready", idx["p_emb"].shape)
    except Exception as e:  # noqa: BLE001
        log("dense index failed:", repr(e))
        idx.pop("enc", None)
        idx.pop("p_emb", None)
        idx.pop("d_emb", None)
    return idx
