"""Time governor: one clock for the whole run.

The work per question shrinks when the run falls behind its schedule (normal -> hurry -> panic),
and a hard stop below the wall-clock limit bounds the run, so that late questions still get an extractive answer.
"""
import os
import time

from .config import (EXPECTED_QUESTIONS, HARD_STOP_SECONDS, MIN_MODEL_SECONDS,
                     PER_QUESTION_SECONDS, REFINE_MIN_SECONDS)

T0 = time.time()
DEBUG = os.environ.get("DSQA_DEBUG") == "1"
STATE = {"n_done": 0, "t_ready": None}


def log(*args):
    if DEBUG:
        print("[dsqa %.1fs]" % (time.time() - T0), *args, flush=True)


class OutOfTime(Exception):
    """The hard stop is too close to call the model."""


def hard_stop():
    """Wall-clock second (from start) after which the model is not called."""
    private = STATE["n_done"] >= EXPECTED_QUESTIONS  # more questions than the public run has
    return HARD_STOP_SECONDS["private" if private else "public"]


def time_left():
    return hard_stop() - (time.time() - T0)


def current_mode():
    left = time_left()
    if left <= MIN_MODEL_SECONDS:
        return "stop"
    t_ready = STATE["t_ready"] or (time.time() - T0)
    # schedule: the questions share the time between "ready" and the hard stop
    per_q = min(PER_QUESTION_SECONDS, max(1.0, (hard_stop() - 60.0 - t_ready) / EXPECTED_QUESTIONS))
    allowed = t_ready + per_q * (STATE["n_done"] + 1)
    elapsed = time.time() - T0
    if elapsed > allowed + 240.0 or left < 120.0:
        return "panic"
    if elapsed > allowed:
        return "hurry"
    return "normal"


def on_schedule():
    return current_mode() == "normal" and time_left() > REFINE_MIN_SECONDS
