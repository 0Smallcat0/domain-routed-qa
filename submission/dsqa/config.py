"""The budgets and thresholds of the system, and the two answer paths.

Some constants sit beside the code that uses them (retrieval.py, pipeline.py, sources.py, pdf_worker.py).

The facility path and the paper path run the same code (pipeline.answer_on_path); what differs
between them is written down in one place, the two PathConfig objects at the end of this file.
"""
from dataclasses import dataclass
from pathlib import Path

from . import prompts

SUBMISSION_DIR = Path(__file__).resolve().parent.parent
EMBED_DIR = SUBMISSION_DIR / "embed_model"   # BAAI/bge-base-en-v1.5, fetched by build.sh

# ── budgets ────────────────────────────────────────────────────────────────
UNIT_MAX_CHARS = 700        # paragraph units longer than this are split between sentences
UNIT_MIN_CHARS = 160        # shorter units are merged with the next one
PASSAGE_CHARS = 1000        # target passage size for retrieval
RERANK_PASSAGE_CHARS = 1300  # passage text shown to the LLM grader
TABLE_UNIT_CHARS = 1200      # tables are split by rows into units of about this size
TABLE_WORKERS = 12           # background processes for table extraction
TABLE_PHASE_SECONDS = 200.0  # tables not extracted this long after start are skipped
RERANK_BATCH = 8
CONTEXT_TOKENS = {"normal": 9000, "dones": 12000, "hurry": 4500, "panic": 1800}
MAX_NEW_TOKENS = {"normal": 800, "hurry": 360, "panic": 160}

RETRIEVE_POOL = 64
EXPAND_TOP = 6               # strongest passages shown with their neighbours
HYDE_TOKENS = 110            # length of the hypothetical passage used as a second query

PER_QUESTION_SECONDS = 60.0  # schedule used by the time governor
EXPECTED_QUESTIONS = 50      # public leaderboard = 50% of a 100-question set
# Hard stop in wall-clock seconds from start, 300 s below the limits (public 1 h,
# private 2 h). The model is not called in the last MIN_MODEL_SECONDS before it; generation is cut off shortly before it.
# More than EXPECTED_QUESTIONS questions means the private run.
HARD_STOP_SECONDS = {"public": 3300.0, "private": 6900.0}
MIN_MODEL_SECONDS = 10.0     # below this much time left, the model is not called
GRADE_MIN_SECONDS = 60.0     # below this much time left, passages are not graded
GEN_MAX_SECONDS = 240.0      # cap on a single generate() call
PARSE_DEADLINE_SECONDS = 900.0   # text parsing, retries included, ends this long after start
EMBED_DEADLINE_SECONDS = 1500.0  # the dense index is skipped if not built by then
REFINE_MIN_SECONDS = 180.0   # the checks after the draft run only with this much time left
CALC_TOKENS = 220            # length of the calculation list written for the calculator check
CALC_TOLERANCE = 0.01        # relative error above which a stated result counts as wrong


# relevance gating
ALPHA_CUT = 0.10             # passages with P(Yes) below this leave the context ...
KEEP_MIN = 10                # ... but only when at least this many passages are above it

# domain router; both thresholds were set by hand (router_search/ checks them)
DOC_DENSITY = 1.0     # vocabulary hits per 1000 characters above which a document is a physics document
VOTE_PASSAGES = 8     # best retrieved passages that vote
VOTE_MIN = 4          # votes from physics documents that make a facility question


@dataclass(frozen=True)
class PathConfig:
    """What differs between the two answer paths."""

    name: str
    system_prompt: str
    hyde_weight: float        # weight of the hypothetical-answer query in rank fusion
    rerank_pool: dict         # passages graded by the language model, per time mode
    calc_by_rounding: bool    # True: a stated result must match to its own stated digits;
                              # False: it must match within CALC_TOLERANCE


FACILITY = PathConfig(
    name="facility",
    system_prompt=prompts.system_prompt(paper_path=False),
    hyde_weight=0.7,
    rerank_pool={"normal": 40, "dones": 56, "hurry": 12, "panic": 0},
    calc_by_rounding=False,
)

PAPERS = PathConfig(
    name="papers",
    system_prompt=prompts.system_prompt(paper_path=True),
    hyde_weight=0.4,
    rerank_pool={"normal": 56, "dones": 56, "hurry": 12, "panic": 0},
    calc_by_rounding=True,
)
