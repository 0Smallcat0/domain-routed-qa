"""The router's rules on the sample questions, at every setting of the two thresholds.

    python router_search/search.py            uses features.json (runs in about a second)

features.json holds, for each of the 25 sample questions of the organisers' starter kit, only what
the router looks at: the physics-vocabulary density of the routed document and of the documents of
the eight best passages, and whether each yes/no cue fired. No question or document text is in it.
features.py makes such a file from your own corpus and questions.

A question on which no rule fires is counted here as a paper question. A run asks the language
model instead; this script does not. All 112 settings give the same result on the sample, so it
cannot choose between them: the submission uses (1.0, 4), set by hand.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DENSITIES = [d / 10 for d in range(5, 21)]   # 0.5, 0.6, ... 2.0
VOTES = list(range(2, 9))                    # 2 ... 8
MANUAL = (1.0, 4)                            # the setting used by the submission


def is_facility(f, density, votes):
    """The router's rule on saved features; undecided questions go to the paper path."""
    return bool(f["strong"] or f["top_strong"] or f["top_density"] >= density
                or sum(v >= density for v in f["densities"]) >= votes or f["heads"] >= 2)


def routed_correctly(features, gene):
    return sum(is_facility(f, *gene) == f["label"] for f in features)


def main():
    features = json.loads((HERE / "features.json").read_text(encoding="utf-8"))
    n = len(features)
    facility = [f for f in features if f["label"]]
    paper = [f for f in features if not f["label"]]
    print(f"setting {MANUAL}: {routed_correctly(features, MANUAL)}/{n}; rules fire on "
          f"{sum(is_facility(f, *MANUAL) for f in facility)}/{len(facility)} facility and "
          f"{sum(is_facility(f, *MANUAL) for f in paper)}/{len(paper)} paper questions")
    grid = {(d, v): routed_correctly(features, (d, v)) for d in DENSITIES for v in VOTES}
    print(f"all {len(grid)} settings: {min(grid.values())} to {max(grid.values())} of {n}")
    for name, label in (("facility", True), ("paper", False)):
        dens = [f["top_density"] for f in features if f["label"] == label]
        print(f"density of the routed document, {len(dens)} {name} questions: {min(dens):.2f} to {max(dens):.2f}")


if __name__ == "__main__":
    main()
