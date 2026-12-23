"""A check of the two router thresholds: every setting of the grid, and a genetic search over it.

All 112 settings route the 25 sample questions correctly, so the thresholds need no search. The
submission uses (1.0, 4), set by hand.

    python router_search/search.py            uses features.json (runs in about a second)

features.json holds, for each of the 25 sample questions of the organisers' starter kit, only what
the router looks at: the physics-vocabulary density of the routed document and of the documents of
the eight best passages, and whether each yes/no cue fired. No question or document text is in it.
features.py makes such a file from your own corpus and questions.

A chromosome is (theta_d, theta_v). Fitness is compared in this order: questions routed to the
right path, closeness of theta_d to 1.0, closeness of theta_v to the middle of its range.
"""
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 35786
POPULATION, ELITES, GENERATIONS = 48, 12, 30
DENSITIES = [d / 10 for d in range(5, 21)]   # 0.5, 0.6, ... 2.0
VOTES = list(range(2, 9))                    # 2 ... 8
MANUAL = (1.0, 4)                            # the setting used by the submission


def is_facility(f, density, votes):
    """The router's rule on saved features; undecided questions go to the paper path."""
    return bool(f["strong"] or f["top_strong"] or f["top_density"] >= density
                or sum(v >= density for v in f["densities"]) >= votes or f["heads"] >= 2)


def routed_correctly(features, gene):
    return sum(is_facility(f, *gene) == f["label"] for f in features)


def genetic_search(features, seed=SEED):
    def fitness(g):
        return routed_correctly(features, g), -abs(g[0] - 1.0), -abs(g[1] - 5)

    rng = random.Random(seed)
    population = [(rng.randint(5, 20) / 10, rng.randint(2, 8)) for _ in range(POPULATION)] + [MANUAL]
    history = []
    for _ in range(GENERATIONS):
        population.sort(key=fitness, reverse=True)
        history.append(population[0])
        elite = population[:ELITES]
        population = elite[:]
        while len(population) < POPULATION:
            a, b = rng.choice(elite), rng.choice(elite)
            density = (a[0] if rng.random() < .5 else b[0]) + rng.choice([-.1, 0, .1])
            votes = (a[1] if rng.random() < .5 else b[1]) + rng.choice([-1, 0, 1])
            population.append((round(max(0.5, min(2.0, density)), 1), max(2, min(8, votes))))
    return max(population, key=fitness), history


def main():
    features = json.loads((HERE / "features.json").read_text(encoding="utf-8"))
    n = len(features)
    best, history = genetic_search(features)
    print(f"manual setting {MANUAL}: {routed_correctly(features, MANUAL)}/{n}")
    print(f"genetic search {best}: {routed_correctly(features, best)}/{n}, "
          f"found in generation {history.index(best)}")
    grid = {(d, v): routed_correctly(features, (d, v)) for d in DENSITIES for v in VOTES}
    print(f"all {len(grid)} settings: {min(grid.values())} to {max(grid.values())} of {n}")
    for name, label in (("facility", True), ("paper", False)):
        dens = [f["top_density"] for f in features if f["label"] == label]
        print(f"density of the routed document, {len(dens)} {name} questions: {min(dens):.2f} to {max(dens):.2f}")


if __name__ == "__main__":
    main()
