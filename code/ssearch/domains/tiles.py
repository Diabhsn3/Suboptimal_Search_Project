"""15-Puzzle domain (unit cost) -- the control.

State: a tuple of 16 entries (row-major on a 4x4 board); 0 is the blank.  The
goal places the blank at index 0 followed by tiles 1..15 in order.

Action: slide a tile into the blank (cost 1).

Heuristics: ``h`` = Manhattan distance (admissible, consistent cost-to-go), and
``d`` = the same Manhattan distance interpreted as a number of moves.  Because
the domain is unit-cost, cost-to-go and distance-to-go are the *same quantity*:
``h(s) == d(s)`` for every state.  Consequently ordering a focal list by d and
by h must produce identical search behaviour -- the predicted null result.
"""
from __future__ import annotations

import random
from typing import Iterable, Tuple

from ..problem import Problem

_SIDE = 4
_N = _SIDE * _SIDE
_GOAL = tuple(range(_N))           # (0,1,2,...,15): blank at index 0
# precompute goal (row,col) for each tile value v -> index v
_GOAL_RC = {v: (v // _SIDE, v % _SIDE) for v in range(_N)}


class FifteenPuzzle(Problem):
    name = "tiles"

    def __init__(self, start: Tuple[int, ...]):
        assert len(start) == _N
        self._start = tuple(start)

    def initial_state(self):
        return self._start

    def is_goal(self, s) -> bool:
        return s == _GOAL

    def successors(self, s) -> Iterable[Tuple[str, tuple, float]]:
        b = s.index(0)
        r, c = b // _SIDE, b % _SIDE
        moves = []
        if r > 0:
            moves.append((-_SIDE, "U"))
        if r < _SIDE - 1:
            moves.append((_SIDE, "D"))
        if c > 0:
            moves.append((-1, "L"))
        if c < _SIDE - 1:
            moves.append((1, "R"))
        for delta, name in moves:
            nb = b + delta
            lst = list(s)
            lst[b], lst[nb] = lst[nb], lst[b]
            yield (name, tuple(lst), 1.0)

    def key(self, s):
        return s

    def _manhattan(self, s) -> int:
        total = 0
        for idx, v in enumerate(s):
            if v == 0:
                continue
            r, c = idx // _SIDE, idx % _SIDE
            gr, gc = _GOAL_RC[v]
            total += abs(r - gr) + abs(c - gc)
        return total

    def h(self, s) -> float:
        return float(self._manhattan(s))

    def d(self, s) -> float:
        # unit cost => distance-to-go (#moves) equals cost-to-go == Manhattan
        return float(self._manhattan(s))

    @staticmethod
    def random_instance(seed: int, walk_len: int = 40) -> "FifteenPuzzle":
        """Generate a solvable instance by a random walk from the goal.

        A random walk guarantees solvability.  ``walk_len`` controls difficulty;
        the runner keeps only instances whose optimal cost is cheap to compute.
        """
        rng = random.Random(seed)
        s = list(_GOAL)
        b = 0
        last = -1
        for _ in range(walk_len):
            r, c = b // _SIDE, b % _SIDE
            nbrs = []
            if r > 0:
                nbrs.append(b - _SIDE)
            if r < _SIDE - 1:
                nbrs.append(b + _SIDE)
            if c > 0:
                nbrs.append(b - 1)
            if c < _SIDE - 1:
                nbrs.append(b + 1)
            nbrs = [x for x in nbrs if x != last]  # avoid immediate backtrack
            nb = rng.choice(nbrs)
            last = b
            s[b], s[nb] = s[nb], s[b]
            b = nb
        return FifteenPuzzle(tuple(s))
