"""Router features for your own corpus and labelled questions (CPU is enough).

    python router_search/features.py <corpus_dir> <questions.json> <out.json>

questions.json: [{"id": 1, "question": "...", "domain": "DONES"}, ...] as in the starter kit's
sample_qa.json; any other domain counts as a paper question. Uses the dense index too when
submission/embed_model exists (see submission/build.sh).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "submission"))

from dsqa.config import RETRIEVE_POOL, VOTE_PASSAGES  # noqa: E402
from dsqa.corpus import parse_corpus  # noqa: E402
from dsqa.index import build_index  # noqa: E402
from dsqa.retrieval import retrieve  # noqa: E402
from dsqa.router import DOC_VOCAB, DONES_STRONG, QUESTION_VOCAB, is_facility_worded  # noqa: E402


def features(corpus_dir, questions):
    idx = build_index(parse_corpus(corpus_dir))
    docs = idx["docs"]
    density = [1000 * len(DOC_VOCAB.findall(s)) / max(1, len(s)) for s in idx["body_lower"]]
    named = [bool(DONES_STRONG.search(d["head"][:1500])) for d in docs]
    out = []
    for x in questions:
        q = x["question"]
        order, _, top, _ = retrieve(idx, q, pool=RETRIEVE_POOL)
        best = [idx["passages"][i][0] for i in order[:VOTE_PASSAGES]]
        out.append({
            "id": x["id"], "label": x["domain"] == "DONES",
            "strong": bool(DONES_STRONG.search(q) or QUESTION_VOCAB.search(q) or is_facility_worded(q, idx, top)),
            "top_density": density[top], "top_strong": named[top],
            "densities": [density[d] for d in best], "heads": sum(named[d] for d in best[:5]),
        })
    return out


if __name__ == "__main__":
    corpus, questions, target = sys.argv[1:4]
    rows = features(corpus, json.loads(Path(questions).read_text(encoding="utf-8")))
    Path(target).write_text(json.dumps(rows, indent=1), encoding="utf-8")
