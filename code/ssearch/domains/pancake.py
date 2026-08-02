"""Weighted Pancake domain (non-unit cost).

State: a permutation of disc sizes 1..N, listed top-to-bottom; a virtual plate
of size N+1 sits permanently below the stack.  The goal is the sorted stack
(1, 2, ..., N).

Action: ``flip(k)`` reverses the top k pancakes, 2 <= k <= N.

Cost model (non-unit, our design choice): a flip of the top k pancakes costs the
size of the **largest disc moved**, i.e. ``max(state[0..k-1])``.  Different flips
therefore cost different amounts (between 2 and N), so this is a genuine
non-unit-cost domain.

Heuristics:
* ``d`` (distance-to-go, # flips): the **GAP count** (Helmert 2010) -- the number
  of adjacent positions, including the plate, whose disc sizes are not
  consecutive.  Each flip changes exactly one such adjacency, so the GAP count
  lower-bounds the number of flips.
* ``h`` (cost-to-go): the **weighted GAP** -- each gap contributes the size of the
  smaller of its two adjacent discs.  Admissible for the cost model above
  (the flip that removes a gap moves a disc at least as large as the gap's
  smaller disc).  Admissibility is additionally verified empirically/by full
  enumeration in the test suite.

On this domain d (a count) is NOT a monotone function of h (size-weighted), so
ordering a focal list by d versus by h yields different orderings -- the effect
under study.
"""
from __future__ import annotations

import random
from typing import Iterable, Tuple

from ..problem import Problem


class WeightedPancake(Problem):
    name = "pancake"

    def __init__(self, start: Tuple[int, ...]):
        self.n = len(start)
        self._start = tuple(start)
        self._goal = tuple(range(1, self.n + 1))
        self._plate = self.n + 1

    # --- structure -------------------------------------------------------
    def initial_state(self):
        return self._start

    def is_goal(self, s) -> bool:
        return s == self._goal

    def successors(self, s) -> Iterable[Tuple[int, tuple, float]]:
        for k in range(2, self.n + 1):
            cost = max(s[:k])              # size of the largest disc moved
            nxt = s[:k][::-1] + s[k:]
            yield (k, nxt, float(cost))

    def key(self, s):
        return s

    # --- estimators ------------------------------------------------------
    def _gaps(self, s):
        ext = s + (self._plate,)
        for i in range(self.n):
            yield ext[i], ext[i + 1]

    def h(self, s) -> float:
        total = 0
        for a, b in self._gaps(s):
            if abs(a - b) != 1:
                total += min(a, b)
        return float(total)

    def d(self, s) -> float:
        cnt = 0
        for a, b in self._gaps(s):
            if abs(a - b) != 1:
                cnt += 1
        return float(cnt)

    # --- instances -------------------------------------------------------
    @staticmethod
    def random_instance(n: int, seed: int) -> "WeightedPancake":
        rng = random.Random(seed)
        perm = list(range(1, n + 1))
        rng.shuffle(perm)
        while tuple(perm) == tuple(range(1, n + 1)):
            rng.shuffle(perm)
        return WeightedPancake(tuple(perm))
