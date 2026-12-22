"""Fill a fixed token budget with the best passages, weakest document first."""
from collections import defaultdict

from .config import EXPAND_TOP
from .corpus import passage_text


def _unit_tokens(idx, tok, d, u):
    cache = idx.setdefault("unit_tok", {})
    n = cache.get((d, u))
    if n is None:
        n = len(tok.encode(idx["docs"][d]["units"][u][1], add_special_tokens=False)) + 1
        cache[(d, u)] = n
    return n


def pack_context(idx, tok, ranked, budget):
    """Pack the best passages (the strongest expanded with their neighbours) into
    `budget` tokens. Passages overlap, so only units not already included are
    charged. Documents are ordered weakest first, so the strongest evidence
    sits right before the question (most layers of the model attend locally).

    Returns the context and what went into it, [(doc, [(first unit, end unit), ...]), ...]
    in the same order; sources.py quotes from that."""
    docs, passages = idx["docs"], idx["passages"]
    have = defaultdict(set)    # doc -> unit indices already included
    best = {}                  # doc -> best rank among its passages
    used = 0
    for rank, pi in enumerate(ranked):
        d, u0, u1 = passages[pi]
        n_units = len(docs[d]["units"])
        options = [(max(0, u0 - 1), min(n_units, u1 + 1)), (u0, u1)] if rank < EXPAND_TOP else [(u0, u1)]
        for a, b in options:
            new = [u for u in range(a, b) if u not in have[d]]
            if not new:
                break
            cost = sum(_unit_tokens(idx, tok, d, u) for u in new) + (25 if d not in best else 6)
            if used + cost <= budget:
                have[d].update(new)
                best.setdefault(d, rank)
                used += cost
                break
    blocks = []
    for d, units in have.items():
        if not units or d not in best:  # looked at but nothing fitted
            continue
        runs, start, prev = [], None, None
        for u in sorted(units):
            if start is None:
                start = prev = u
            elif u == prev + 1:
                prev = u
            else:
                runs.append((start, prev + 1))
                start = prev = u
        if start is not None:
            runs.append((start, prev + 1))
        parts = [f"(p. {docs[d]['units'][a][0] + 1}) " + passage_text(docs, d, a, b) for a, b in runs]
        blocks.append((best[d], f"### Document: {docs[d]['title']}\n" + "\n[...]\n".join(parts), (d, runs)))
    blocks.sort(key=lambda x: -x[0])
    return "\n\n".join(text for _, text, _ in blocks), [pack for _, _, pack in blocks]


def user_prompt(question, context):
    # the question both before and after the excerpts: the model reads the
    # excerpts knowing what to look for, and the question sits closest to the answer
    return f"Question: {question}\n\nReference excerpts:\n\n{context}\n\n---\nQuestion: {question}"
