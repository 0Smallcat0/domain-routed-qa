"""Tool-checked revision: rewrite a draft only when a check finds a defect in it."""
import re

import torch

from .calculator import calc_errors
from .config import CALC_TOKENS
from .governor import log, on_schedule
from .model import chat, postprocess
from .prompts import CALC_SYSTEM, CALC_USER, RETRY_REFUSAL, REVISE_CALC


# a draft whose opening declines to answer ("the excerpts do not contain ...", "cannot be determined")
REFUSAL_RE = re.compile(
    r"\b(?:excerpts?|provided (?:documents?|context|text|information|sources?|passages?)|"
    r"(?:the|these|given) (?:documents?|context|passages?))\b[^.]{0,80}?"
    r"\b(?:do(?:es)? not|don't|doesn't|did not|fail to|never)\b[^.]{0,40}?"
    r"\b(?:contain|mention|provide|include|specify|discuss|address|state|describe|give|cover)"
    r"|\b(?:cannot|can't|can not|unable to|impossible to|not possible to)\s+(?:be\s+)?"
    r"(?:determined?|conclud(?:e|ed)|answer(?:ed)?|confirm(?:ed)?|infer(?:red)?)\b"
    r"|\b(?:insufficient|not enough)\s+information\b"
    r"|\bnot (?:(?:explicitly|directly|specifically|clearly|exactly) )?"
    r"(?:mentioned|provided|specified|stated|discussed|given) in the "
    r"(?:excerpts?|documents?|context|provided)",
    re.I,
)
# a draft that states a computed value ("= 0.0131", "\approx 98", "≈ 615,883.5")
CALC_HINT_RE = re.compile(r"(?:=|≈|\\approx)\s*\$?\s*[-+−]?\d")


def refine(res, msgs, draft, max_new_tokens, by_rounding):
    """Tool-checked revision of a draft answer (only while on schedule):
    1) a draft that opens by declining to answer is asked once more for a
       committed answer; 2) the stated results of the draft's calculations are
       re-computed by a calculator and, if one is wrong, the answer is rewritten
       with the calculator's values. Any failure keeps the text as it was."""
    text = draft
    try:
        if on_schedule() and REFUSAL_RE.search(text[:400]):
            retry = postprocess(chat(res, msgs + [{"role": "assistant", "content": text},
                                                    {"role": "user", "content": RETRY_REFUSAL}],
                                       max_new_tokens))
            log("refusal retry:", len(text), "->", len(retry))
            if len(retry) >= 40:
                text = retry
        if on_schedule() and CALC_HINT_RE.search(text):
            listing = chat(res, [{"role": "system", "content": CALC_SYSTEM},
                                  {"role": "user", "content": CALC_USER.format(draft=text)}], CALC_TOKENS)
            errors = calc_errors(listing, text, by_rounding)
            log("calculator check:", len(errors), "errors")
            if errors and on_schedule():
                fix = postprocess(chat(res, msgs + [
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": REVISE_CALC.format(lines="\n".join(errors[:4]))}],
                    max_new_tokens))
                if len(fix) >= 0.3 * len(text):
                    text = fix
    except Exception as e:  # noqa: BLE001  (out of time, OOM, ...): keep what we have
        log("refine stopped:", repr(e))
        if isinstance(e, torch.cuda.OutOfMemoryError):
            torch.cuda.empty_cache()
    return text
