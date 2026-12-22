"""From a question to an answer: route, retrieve, grade, pack, generate, check, cite."""
import re
import time

import torch

from .config import (ALPHA_CUT, CONTEXT_TOKENS, FACILITY, GRADE_MIN_SECONDS, KEEP_MIN,
                     MAX_NEW_TOKENS, PAPERS, RETRIEVE_POOL, TABLE_PHASE_SECONDS)
from .corpus import finish_tables, list_pdfs, parse_corpus, start_tables
from .governor import STATE, T0, OutOfTime, current_mode, log, time_left
from .index import build_index
from .model import eos_ids, generate, grade_passages, load_llm, write_hyde
from .packing import pack_context, user_prompt
from .prompts import ZERO_SHOT_SYSTEM
from .retrieval import retrieve
from .revision import refine
from .router import is_facility_question, is_facility_worded
from .sources import source_lines
from .text import tokens

_cache = {}   # one model, one index and one clock for both paths


def load_run(model_id, corpus_dir):
    """Parse the corpus, load the model and build the index: once per run."""
    key = (model_id, corpus_dir)
    if key not in _cache:
        t_start = time.time()
        recs, table_procs = [], None
        try:
            pdfs = list_pdfs(corpus_dir)
            table_procs = start_tables(pdfs)
            recs = parse_corpus(corpus_dir, pdfs)
        except Exception as e:  # noqa: BLE001
            log("corpus parsing failed:", repr(e))
        try:
            tokenizer, model = load_llm(model_id)  # tables keep extracting meanwhile
        except Exception:
            finish_tables(table_procs, time.time())  # stop the table workers, then fail as before
            raise
        tables = finish_tables(table_procs, t_start + TABLE_PHASE_SECONDS)
        log(f"tables from {sum(1 for v in tables.values() if v)} PDFs")
        try:
            idx = build_index(recs, tables)
        except Exception as e:  # noqa: BLE001
            log("index build failed:", repr(e))
            try:
                idx = build_index(recs)
            except Exception as e2:  # noqa: BLE001
                log("index build without tables failed:", repr(e2))
                idx = {"docs": [], "passages": []}
        yes = tokenizer.encode("Yes", add_special_tokens=False)
        no = tokenizer.encode("No", add_special_tokens=False)
        _cache[key] = {
            "idx": idx, "tok": tokenizer, "model": model, "eos": eos_ids(tokenizer, model),
            "yes_no": (yes[0], no[0]) if yes and no else None,
        }
        STATE["t_ready"] = time.time() - T0
        log(f"ready after {STATE['t_ready']:.1f}s")
    return _cache[key]


def extractive_answer(idx, question, ranked=None, n_sentences=3, max_chars=900):
    """Answer without the model, for questions reached at the hard stop: the
    sentences of the best retrieved passages that share the most terms with
    the question, in document order."""
    if not idx.get("passages"):
        return ""
    try:
        if ranked is None:
            ranked = retrieve(idx, question, pool=8)[0]
        q = set(tokens(question))
        cands = []
        for r, pi in enumerate(ranked[:4]):
            for j, sent in enumerate(re.split(r"(?<=[.!?])\s+", idx["ptexts"][pi])):
                sent = sent.strip()
                if len(sent) >= 25:
                    cands.append((len(q & set(tokens(sent))) / (1.0 + 0.15 * r), r, j, sent[:400]))
        best, seen = [], set()
        for c in sorted(cands, key=lambda c: -c[0]):  # overlapping passages repeat sentences
            if c[3] not in seen and len(best) < n_sentences:
                seen.add(c[3])
                best.append(c)
        best.sort(key=lambda c: (c[1], c[2]))
        return " ".join(c[3] for c in best)[:max_chars]
    except Exception as e:  # noqa: BLE001
        log("extractive answer failed:", repr(e))
        return ""


def answer_on_path(question, res, path):
    """Answer one question with the settings of `path` (config.FACILITY or config.PAPERS)."""
    idx = res["idx"]
    mode = current_mode()
    if mode == "stop":
        return extractive_answer(idx, question)
    if not idx.get("passages"):
        return generate(res, ZERO_SHOT_SYSTEM, question, MAX_NEW_TOKENS[mode])

    hyde = write_hyde(res, question) if mode == "normal" else ""
    order, combined, top_doc, bonus = retrieve(idx, question, pool=RETRIEVE_POOL, hyde=hyde,
                                               hyde_weight=path.hyde_weight)
    dones = is_facility_worded(question, idx, top_doc)
    pool = path.rerank_pool["dones" if (dones and mode == "normal") else mode]
    ranked = list(order)
    if pool and res["yes_no"] and time_left() > GRADE_MIN_SECONDS:
        try:
            cands = order[:pool]
            if bonus > 0:  # keep the routed paper's own passages in the graded pool
                own = [i for i in order if idx["passages"][i][0] == top_doc][:8]
                cands = cands + [i for i in own if i not in cands]
            texts = [(idx["docs"][idx["passages"][i][0]]["title"], idx["ptexts"][i]) for i in cands]
            probs = grade_passages(res, question, texts)
            cmax = float(max(combined[i] for i in cands)) or 1.0
            final = {}
            for i, p in zip(cands, probs):
                routed = 0.15 if (bonus > 0 and idx["passages"][i][0] == top_doc) else 0.0
                final[i] = float(p) + routed + 0.1 * float(combined[i]) / cmax
            graded = sorted(cands, key=lambda i: -final[i])
            prob = dict(zip(cands, (float(p) for p in probs)))
            keep = [i for i in graded if prob[i] >= ALPHA_CUT]
            # The grader reorders; it only filters when it found plenty. A strict
            # grader must not shrink the context, so the rest then fill the budget.
            ranked = keep if len(keep) >= KEEP_MIN else keep + [i for i in graded if prob[i] < ALPHA_CUT]
            log("graded", len(cands), "kept", len(keep), "top p=%.2f" % float(probs.max()))
        except Exception as e:  # noqa: BLE001
            log("grading failed:", repr(e))
            torch.cuda.empty_cache()
    budget = CONTEXT_TOKENS["dones" if (dones and mode == "normal") else mode]
    context, packed = pack_context(idx, res["tok"], ranked, budget)
    res["pack"] = (idx, packed)
    user = user_prompt(question, context)
    try:
        text = generate(res, path.system_prompt, user, MAX_NEW_TOKENS[mode])
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        context, packed = pack_context(idx, res["tok"], ranked, CONTEXT_TOKENS["panic"])
        res["pack"] = (idx, packed)
        user = user_prompt(question, context)
        text = generate(res, path.system_prompt, user, MAX_NEW_TOKENS["hurry"])
    if mode == "normal" and text.strip():
        msgs = [{"role": "system", "content": path.system_prompt}, {"role": "user", "content": user}]
        text = refine(res, msgs, text, MAX_NEW_TOKENS[mode], path.calc_by_rounding)
    # a generation cut off at the hard stop keeps what it wrote; nothing at all -> extractive
    return text if text.strip() else extractive_answer(idx, question, ranked)


def _answer_with_fallbacks(question, corpus_dir, model_id, path):
    t = time.time()
    try:
        text = answer_on_path(question, load_run(model_id, corpus_dir), path)
    except Exception as e:  # noqa: BLE001
        log("answer failed:", repr(e))
        text = ""
        try:
            torch.cuda.empty_cache()
            if not isinstance(e, OutOfTime) and time_left() > GRADE_MIN_SECONDS:
                res = load_run(model_id, corpus_dir)
                text = generate(res, ZERO_SHOT_SYSTEM, question, MAX_NEW_TOKENS["hurry"])
        except Exception as e2:  # noqa: BLE001
            log("zero-shot fallback failed:", repr(e2))
        if not text:
            res = _cache.get((model_id, corpus_dir))
            text = extractive_answer(res["idx"], question) if res else ""
    STATE["n_done"] += 1
    log(f"q{STATE['n_done']} {time.time() - t:.1f}s mode={current_mode()} len={len(text)}")
    return text if isinstance(text, str) else str(text)


def answer(question: str, corpus_dir: str, model_id: str) -> str:
    path, res = FACILITY, None
    try:
        res = load_run(model_id, corpus_dir)
        res["pack"] = None
        path = FACILITY if is_facility_question(question, res) else PAPERS
    except Exception as e:  # noqa: BLE001
        log("router failed:", repr(e))
    log("path:", path.name)
    text = _answer_with_fallbacks(question, corpus_dir, model_id, path)
    res = _cache.get((model_id, corpus_dir)) or {}
    return text + source_lines(text, question, res.get("pack"))
