"""Domain router: which answer path does a question take?

Soft evidence, no training: every document gets a physics-vocabulary density from its full text.
A question is a facility question when its wording says so, when its routed document is a
physics document, or when enough of its best passages come from physics documents. Only when no
cue fires does the language model name the field, in one word.
"""
import re

from .config import DOC_DENSITY, RETRIEVE_POOL, VOTE_MIN, VOTE_PASSAGES
from .governor import current_mode, log
from .model import generate_raw
from .prompts import ROUTE_SYSTEM
from .retrieval import retrieve


DONES_STRONG = re.compile(r"\b(dones|ifmif|lipac|eveda)\b", re.I)
DONES_WEAK = re.compile(
    r"\b(deuteron|lithium|li\s?loop|tritium|be-?7|7be|beryllium|hftm|test cell|linac|rfq|"
    r"neutron|irradiation|fispact|mcnp|radioprotection|dose rate|cold trap|hot trap|"
    r"heat exchanger|beam (?:dump|loss|diagnostic|footprint|current)|accelerator|cryomodule|"
    r"quench tank|target system|remote handling)\b",
    re.I,
)

QUESTION_VOCAB = re.compile(
    r"\b(accelerator|deuteron|lithium|neutron\w*|irradiat\w*|rfq|cryomodul\w*|linac|dpa|tritium|"
    r"fusion|blanket|hebt|lebt|mebt|srf|beam (?:diagnostic\w*|current|loss\w*|dump|energy|power|duct|"
    r"line|position|profile))\b", re.I)
DOC_VOCAB = re.compile(
    r"\b(accelerator\w*|deuteron\w*|lithium|neutron\w*|irradiat\w*|rfq|cryomodul\w*|linac\w*|dpa|"
    r"tritium|tokamak\w*|hebt|lebt|mebt|dones|ifmif|lipac|eveda|plasma\w*|radioactiv\w*|shielding|"
    r"reactor\w*|isotope\w*|superconduct\w*|coolant|mev|gev|kev|beamline\w*|"
    r"beam (?:diagnostic\w*|current|loss\w*|dump|energy|power|duct|line|position|profile|pipe|"
    r"transport|dynamics|halo))\b")


def is_facility_worded(question, idx, top_doc):
    if DONES_STRONG.search(question):
        return True
    hits = len(DONES_WEAK.findall(question))
    if top_doc is not None and idx.get("docs"):
        head = idx["docs"][top_doc]["head"][:1500]
        if DONES_STRONG.search(head):
            hits += 1
    return hits >= 2


def _physics_docs(idx):
    if "physics" not in idx:
        flags = []
        for body in idx.get("body_lower") or []:
            flags.append(1000.0 * len(DOC_VOCAB.findall(body)) / max(1, len(body)) >= DOC_DENSITY)
        idx["physics"] = flags
        log("router: physics documents", sum(flags), "of", len(flags))
    return idx["physics"]


def is_facility_question(question, res):
    """True -> facility path, False -> paper path."""
    idx = res["idx"]
    if not idx.get("passages"):
        return True
    if DONES_STRONG.search(question) or QUESTION_VOCAB.search(question):
        return True
    order, _, top_doc, _ = retrieve(idx, question, pool=RETRIEVE_POOL, hyde=None)
    if is_facility_worded(question, idx, top_doc):
        return True
    docs = idx.get("docs") or []
    physics = _physics_docs(idx)
    if top_doc is not None and (physics[top_doc] or DONES_STRONG.search(docs[top_doc]["head"][:1500])):
        return True
    best = [idx["passages"][i][0] for i in list(order)[:VOTE_PASSAGES]]
    votes = sum(1 for d in best if physics[d])
    heads = sum(1 for d in best[:5] if DONES_STRONG.search(docs[d]["head"][:1500]))
    if votes >= VOTE_MIN or heads >= 2:
        return True
    # last check: the base model names the field of the question in one word
    try:
        if current_mode() == "normal":
            word = generate_raw(res, ROUTE_SYSTEM, "Question: " + question, 4)
            return "PHYS" in word.upper()
    except Exception as e:  # noqa: BLE001
        log("router model check failed:", repr(e))
    return False
