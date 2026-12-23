"""The language model: loading, graded relevance P(Yes), and greedy generation."""
import re
from collections import Counter

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import (GEN_MAX_SECONDS, HYDE_TOKENS, MIN_MODEL_SECONDS, RERANK_BATCH,
                     RERANK_PASSAGE_CHARS)
from .governor import OutOfTime, log, time_left
from .prompts import HYDE_SYSTEM, RERANK_SYSTEM


def load_llm(model_id):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    return tokenizer, model


def eos_ids(tokenizer, model):
    ids = []
    for cand in (getattr(model.generation_config, "eos_token_id", None), tokenizer.eos_token_id):
        if isinstance(cand, int):
            ids.append(cand)
        elif isinstance(cand, (list, tuple)):
            ids += [c for c in cand if isinstance(c, int)]
    for tok in ("<|im_end|>", "<|endoftext|>"):
        try:
            tid = tokenizer.convert_tokens_to_ids(tok)
            if isinstance(tid, int) and tid >= 0 and tid != tokenizer.unk_token_id:
                ids.append(tid)
        except Exception:  # noqa: BLE001
            pass
    return sorted(set(ids)) or None


@torch.no_grad()
def grade_passages(res, question, cand_texts):
    """P(Yes) that each passage helps answer the question (batched forward)."""
    tok, model = res["tok"], res["model"]
    yes_id, no_id = res["yes_no"]
    pad = tok.pad_token_id if tok.pad_token_id is not None else (res["eos"] or [0])[0]
    seqs = []
    for title, text in cand_texts:
        msgs = [
            {"role": "system", "content": RERANK_SYSTEM},
            {"role": "user", "content": (
                f"Question: {question}\n\nPassage (from the document \"{title[:200]}\"):\n"
                f"{text[:RERANK_PASSAGE_CHARS]}\n\nDoes this passage contain information that "
                "helps answer the question? Answer Yes or No.")},
        ]
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        seqs.append(tok(prompt, add_special_tokens=False)["input_ids"])
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    probs = np.zeros(len(seqs), dtype=np.float32)
    base = getattr(model, "model", None)
    head = model.get_output_embeddings()
    w = head.weight[[yes_id, no_id]]
    for s in range(0, len(order), RERANK_BATCH):
        idx = order[s:s + RERANK_BATCH]
        L = max(len(seqs[i]) for i in idx)
        ids = torch.full((len(idx), L), pad, dtype=torch.long)
        mask = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):
            ids[r, :len(seqs[i])] = torch.tensor(seqs[i])
            mask[r, :len(seqs[i])] = 1
        ids, mask = ids.to(model.device), mask.to(model.device)
        last = mask.sum(1) - 1
        rows = torch.arange(len(idx), device=model.device)
        if base is not None:
            h = base(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
            logits = h[rows, last] @ w.T
        else:
            logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits[rows, last][:, [yes_id, no_id]]
        p = torch.softmax(logits.float(), dim=-1)[:, 0].cpu().numpy()
        for r, i in enumerate(idx):
            probs[i] = p[r]
    return probs


def generate_raw(res, system, user, max_new_tokens):
    return chat(res, [{"role": "system", "content": system}, {"role": "user", "content": user}],
                 max_new_tokens)


def chat(res, msgs, max_new_tokens):
    """Greedy decoding of the next assistant turn, cut off at the hard stop
    (max_time counts prefill too). Every generated text comes from here; grading reads the logits itself."""
    left = time_left()
    if left <= MIN_MODEL_SECONDS:
        raise OutOfTime()
    tok, model = res["tok"], res["model"]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    inputs = tok(prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id, eos_token_id=res["eos"], use_cache=True,
                             max_time=min(GEN_MAX_SECONDS, left - 5.0))
    n_in = inputs["input_ids"].shape[-1]
    return tok.decode(out[0][n_in:], skip_special_tokens=True)


def generate(res, system, user, max_new_tokens):
    return postprocess(generate_raw(res, system, user, max_new_tokens))


def write_hyde(res, question):
    user = (f"Question: {question}\n\nWrite 2-4 sentences, as they would appear in the source "
            "document, that answer this question. Use precise technical terms, component and "
            "method names, and typical quantities with units. No preamble.")
    try:
        return postprocess(generate_raw(res, HYDE_SYSTEM, user, HYDE_TOKENS))
    except Exception as e:  # noqa: BLE001
        log("hyde failed:", repr(e))
        torch.cuda.empty_cache()
        return ""


def postprocess(text):
    text = re.split(r"<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>", text or "")[0].strip()
    lines, seen = [], Counter()
    for line in text.split("\n"):
        key = line.strip()
        if key and len(key) > 20:
            seen[key] += 1
            if seen[key] > 2:  # cut degenerate repetition loops
                break
        lines.append(line)
    return "\n".join(lines).strip()
