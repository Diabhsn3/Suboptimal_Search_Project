"""Problem interface, search result record, and resource limits.

A `Problem` exposes a single *admissible* heuristic ``h`` (cost-to-go) and a
*distance-to-go* estimate ``d`` (an estimate of the number of remaining
*edges*/steps).  On a unit-cost domain ``d`` and ``h`` measure the same thing
(remaining moves) and coincide; on a non-unit-cost domain they diverge, which
is the entire point of the study.

All solvers in this package are written against this interface only, so the
same solver code runs on every domain.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Hashable, Iterable, Optional, Tuple


class Problem:
    """Abstract search problem.

    Subclasses must implement the methods below.  ``successors`` yields
    ``(action, state, step_cost)`` triples with ``step_cost > 0``.
    """

    name: str = "problem"

    # --- structure -------------------------------------------------------
    def initial_state(self) -> Any:
        raise NotImplementedError

    def is_goal(self, state: Any) -> bool:
        raise NotImplementedError

    def successors(self, state: Any) -> Iterable[Tuple[Any, Any, float]]:
        """Yield (action, successor_state, step_cost)."""
        raise NotImplementedError

    def key(self, state: Any) -> Hashable:
        """A hashable canonical key for duplicate detection."""
        raise NotImplementedError

    # --- estimators ------------------------------------------------------
    def h(self, state: Any) -> float:
        """Admissible cost-to-go estimate (never overestimates true cost)."""
        raise NotImplementedError

    def d(self, state: Any) -> float:
        """Distance-to-go estimate: an estimate of the number of remaining
        steps (edges).  Need not be admissible w.r.t. cost."""
        raise NotImplementedError


class LimitExceeded(Exception):
    """Raised internally when a per-run resource limit is hit."""

    def __init__(self, which: str):
        super().__init__(which)
        self.which = which


@dataclass
class Limits:
    """Per-run guards so a single configuration cannot exhaust the machine.

    The contained run environment used for this project has a hard RAM ceiling
    (~3.8 GiB).  ``max_generated`` is the primary memory proxy: each stored node
    is a few hundred bytes, so a few million nodes approaches the ceiling.
    """

    max_expansions: Optional[int] = None
    max_generated: Optional[int] = 3_000_000
    time_limit_s: Optional[float] = 30.0

    def check(self, expanded: int, generated: int, elapsed: float) -> None:
        if self.max_expansions is not None and expanded > self.max_expansions:
            raise LimitExceeded("max_expansions")
        if self.max_generated is not None and generated > self.max_generated:
            raise LimitExceeded("max_generated")
        if self.time_limit_s is not None and elapsed > self.time_limit_s:
            raise LimitExceeded("time_limit")


@dataclass
class SearchResult:
    """Outcome of one search run.  Counters are raw; aggregation happens later."""

    solver: str
    domain: str = ""
    solved: bool = False
    cost: float = float("nan")
    generated: int = 0
    expanded: int = 0
    runtime_s: float = 0.0
    length: int = 0            # number of edges on the returned path
    peak_open: int = 0
    reopened: int = 0
    status: str = "ok"         # "ok" | "dnf:<reason>" | "no-solution"
    extra: dict = field(default_factory=dict)

    def as_row(self) -> dict:
        row = {
            "solver": self.solver,
            "domain": self.domain,
            "solved": int(self.solved),
            "cost": self.cost,
            "generated": self.generated,
            "expanded": self.expanded,
            "runtime_s": self.runtime_s,
            "length": self.length,
            "peak_open": self.peak_open,
            "reopened": self.reopened,
            "status": self.status,
        }
        row.update({f"x_{k}": v for k, v in self.extra.items()})
        return row
