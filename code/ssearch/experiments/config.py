"""Experiment configuration: fixed seeds, instance specs, solver matrix.

Everything that determines *what* is run lives here so the study is reproducible
from one command and a fixed seed list.  Bounds tested: w in {1.5, 2, 3}.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

# Fixed, published seed list (used for every domain so runs are reproducible).
SEEDS: List[int] = [
    1, 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67,
    71, 73, 79, 83, 89,
]  # 25 seeds

# Suboptimality bounds (the assignment requires these three).
WEIGHTS: List[float] = [1.5, 2.0, 3.0]

# Per-run resource guards; a run that hits a cap is recorded as DNF and
# excluded from means (reported as n<k in the tables).  30 s / 3 M covers
# every cell in results.csv; only the hardest pancake N=11 instance (seed 89)
# needs more than 8 s / 2 M (its A*eps runs reach ~2.26 M generated).
RUN_TIME_LIMIT_S = 30.0
RUN_MAX_GENERATED = 3_000_000
# Optimal C* computation caps.  N<=11 needs at most 38 s / 4 M; pancake N=12
# needs up to ~180 s / 12 M (an A* frontier of ~12 M nodes is several GiB of
# Python objects, so a 16 GB machine).  Instances whose C* exceeds the caps
# are skipped and the affected table reports n < 25.
OPT_TIME_LIMIT_S = 180.0
OPT_MAX_GENERATED = 12_000_000


@dataclass
class DomainSpec:
    key: str                       # short id used in the CSV
    domain: str                    # 'pancake' | 'tiles' | 'grid'
    params: dict                   # instance generator parameters
    optimal: str                   # 'astar' | 'idastar'
    label: str                     # human-readable, for tables


DOMAINS: List[DomainSpec] = [
    DomainSpec("pancake10", "pancake", {"n": 10}, "astar",
               "Weighted Pancake (N=10)"),
    DomainSpec("pancake11", "pancake", {"n": 11}, "astar",
               "Weighted Pancake (N=11)"),
    DomainSpec("pancake12", "pancake", {"n": 12}, "astar",
               "Weighted Pancake (N=12)"),
    DomainSpec("tiles30", "tiles", {"walk_len": 30}, "idastar",
               "15-Puzzle (unit)"),
    DomainSpec("grid25", "grid",
               {"rows": 25, "cols": 25, "max_weight": 9, "obstacle_prob": 0.20},
               "astar", "Weighted Grid (25x25)"),
]


def solver_configs() -> List[Tuple[str, dict]]:
    """Return (solver_id, kwargs) for every suboptimal configuration.

    solver_id encodes everything needed to dispatch in run.py.
    """
    cfgs: List[Tuple[str, dict]] = []
    cfgs.append(("gbfs", {}))                                   # unbounded
    for w in WEIGHTS:
        cfgs.append(("wastar", {"w": w}))
    for w in WEIGHTS:
        eps = w - 1.0
        cfgs.append(("astar_eps_d", {"eps": eps, "order": "d", "w": w}))
        cfgs.append(("astar_eps_h", {"eps": eps, "order": "h", "w": w}))
        cfgs.append(("ees", {"eps": eps, "w": w}))
    return cfgs
