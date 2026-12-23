"""Runs the whole pipeline on three invented PDFs with a stand-in model.

    python tests/test_smoke.py        (or, after pip install pytest: python -m pytest tests)

No GPU, no model weights, no internet and no competition data. Takes a few seconds.
"""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for folder in ("submission", "tests", "router_search"):
    sys.path.insert(0, str(ROOT / folder))

import fakes  # noqa: E402
import main  # noqa: E402
import search  # noqa: E402
from dsqa import index, pipeline, router  # noqa: E402
from dsqa.calculator import calc_errors, safe_eval  # noqa: E402

_run = {}


def run():
    """One run over all questions, shared by the tests below."""
    if not _run:
        tok = fakes.FakeTokenizer()
        model = fakes.FakeModel(tok)
        pipeline.load_llm = lambda model_id: (tok, model)
        index.EMBED_DIR = ROOT / "no-dense-index"   # BM25 only, also when embed_model/ was built
        with tempfile.TemporaryDirectory() as folder:
            fakes.write_corpus(Path(folder))
            _run["answers"] = {q: main.answer(q, folder, "stand-in") for q in fakes.QUESTIONS}
            _run["res"] = pipeline.load_run("stand-in", folder)
        _run["model"] = model
    return _run


def test_every_question_gets_a_text():
    assert all(isinstance(a, str) and a.strip() for a in run()["answers"].values())


def test_router_sends_each_question_to_its_path():
    res = run()["res"]
    paths = [router.is_facility_question(q, res) for q in fakes.QUESTIONS]
    assert paths == [True, False, False, True]


def test_the_two_paths_use_their_own_prompt():
    drafts = [p for p in run()["model"].prompts if "Reference excerpts:" in p and "<assistant>\nThe" not in p]
    paper = [p for p in drafts if "Distinguish the requested quantity" in p]
    assert paper and all("SparrowNet" in p for p in paper) and len(paper) < len(drafts)


def test_wrong_arithmetic_is_corrected():
    answer = run()["answers"][fakes.Q_VOLUME]
    assert "480" in answer and "4,800" not in answer


def test_a_draft_that_declines_is_asked_again():
    answer = run()["answers"][fakes.Q_REFUSED]
    assert "200 degrees" in answer and "do not contain" not in answer


def test_source_line_quotes_the_document():
    text, _, source = run()["answers"][fakes.Q_REFUSED].partition("\n\nSource: ")
    title = fakes.DOCS["hall.pdf"][0]
    assert text and source.startswith(title + ", p. 1: ")
    quote = source.split('"')[1].strip(".")
    assert quote in " ".join(fakes.DOCS["hall.pdf"][1])


def test_strongest_document_sits_next_to_the_question():
    prompt = next(p for p in run()["model"].prompts if "Reference excerpts:" in p and fakes.Q_PAPER in p)
    assert prompt.rindex("### Document: ") == prompt.index("### Document: " + fakes.DOCS["sparrow.pdf"][0])


def test_calculator():
    assert safe_eval("137 * 111 * 40.5") == 615883.5
    for bad in ("__import__('os')", "a + 1", "42"):
        try:
            safe_eval(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    assert calc_errors("CALC: 2 * 4095 = 7984", "it is 7984", by_rounding=True)
    assert not calc_errors("CALC: 1 / 3 = 0.33", "it is 0.33", by_rounding=True)
    assert not calc_errors("CALC: 3 / 4 = 75 %", "it is 75 %", by_rounding=False)   # percent, not an error


def test_router_thresholds_reproduce_the_paper():
    import json
    features = json.loads((ROOT / "router_search" / "features.json").read_text(encoding="utf-8"))
    assert not any(search.is_facility(f, *search.MANUAL) for f in features if not f["label"])
    assert all(search.routed_correctly(features, (d, v)) == 25 for d in search.DENSITIES for v in search.VOTES)


if __name__ == "__main__":
    tests = [(n, f) for n, f in list(globals().items()) if n.startswith("test_")]
    failed = 0
    for name, test in tests:
        try:
            test()
            print("ok    ", name)
        except Exception as e:  # noqa: BLE001
            failed += 1
            print("FAILED", name, repr(e))
    print(f"{len(tests) - failed} of {len(tests)} passed")
    sys.exit(bool(failed))
