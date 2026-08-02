"""Weighted-terrain Grid domain (non-unit cost) -- a second divergence domain.

A 4-connected grid.  Each passable cell has a terrain weight; entering a cell
costs that weight.  Some cells are impassable obstacles.

Heuristics:
* ``d`` (distance-to-go): Manhattan distance in **steps** (ignores terrain).
* ``h`` (cost-to-go): the exact shortest-path cost to the goal on the
  **obstacle-free** terrain (a one-time backward Dijkstra, ignoring walls).
  Removing obstacles can only lower cost, so this never overestimates the true
  cost -> admissible; being a shortest-path metric on a supergraph, it is also
  consistent.

Crucially ``h`` is NOT proportional to Manhattan distance (it follows the
terrain), so ordering a focal list by d versus by h gives different orderings,
unlike a naive Manhattan*const heuristic which would collapse to the unit-cost
behaviour.
"""
from __future__ import annotations

import heapq
import random
from typing import Iterable, List, Optional, Tuple

from ..problem import Problem

OBSTACLE = 0  # weight 0 marks an impassable cell


class WeightedGrid(Problem):
    name = "grid"

    def __init__(self, weights: List[List[int]], start: Tuple[int, int],
                 goal: Tuple[int, int]):
        self.W = weights
        self.rows = len(weights)
        self.cols = len(weights[0])
        self.start = start
        self.goal = goal
        assert weights[start[0]][start[1]] != OBSTACLE
        assert weights[goal[0]][goal[1]] != OBSTACLE
        self._hgrid = self._terrain_dijkstra_from_goal()

    def initial_state(self):
        return self.start

    def is_goal(self, s) -> bool:
        return s == self.goal

    def _neighbors(self, r, c):
        if r > 0:
            yield r - 1, c
        if r < self.rows - 1:
            yield r + 1, c
        if c > 0:
            yield r, c - 1
        if c < self.cols - 1:
            yield r, c + 1

    def successors(self, s) -> Iterable[Tuple[str, tuple, float]]:
        r, c = s
        for nr, nc in self._neighbors(r, c):
            w = self.W[nr][nc]
            if w == OBSTACLE:
                continue
            yield (f"{nr},{nc}", (nr, nc), float(w))

    def key(self, s):
        return s

    def d(self, s) -> float:
        return float(abs(s[0] - self.goal[0]) + abs(s[1] - self.goal[1]))

    def h(self, s) -> float:
        return float(self._hgrid[s[0]][s[1]])

    def _terrain_dijkstra_from_goal(self):
        """Exact cost-to-go ignoring obstacles (cost = entering-cell weight).

        We relax obstacles to their... no: obstacles are simply ignored as walls
        but we still cannot *enter* an obstacle cell, so for the relaxed
        (admissible) bound we treat every cell as passable with its weight, and
        obstacle cells get a nominal weight of 1 (the minimum), which keeps the
        estimate an underestimate of the true (obstacle-respecting) cost.
        """
        INF = float("inf")
        dist = [[INF] * self.cols for _ in range(self.rows)]
        gr, gc = self.goal
        dist[gr][gc] = 0.0
        pq = [(0.0, gr, gc)]
        while pq:
            dcur, r, c = heapq.heappop(pq)
            if dcur > dist[r][c]:
                continue
            for nr, nc in self._neighbors(r, c):
                # cost to move from neighbor INTO current cell is weight(current);
                # for backward search, entering (r,c) from (nr,nc) costs W[r][c].
                w_here = self.W[r][c]
                w_here = 1 if w_here == OBSTACLE else w_here
                nd = dcur + w_here
                if nd < dist[nr][nc]:
                    dist[nr][nc] = nd
                    heapq.heappush(pq, (nd, nr, nc))
        return dist

    # --- instances -------------------------------------------------------
    @staticmethod
    def random_instance(seed: int, rows: int = 12, cols: int = 12,
                        max_weight: int = 9, obstacle_prob: float = 0.20
                        ) -> Optional["WeightedGrid"]:
        """Random solvable instance; returns None if start/goal disconnected."""
        rng = random.Random(seed)
        W = [[rng.randint(1, max_weight) for _ in range(cols)] for _ in range(rows)]
        for r in range(rows):
            for c in range(cols):
                if rng.random() < obstacle_prob:
                    W[r][c] = OBSTACLE
        start = (0, 0)
        goal = (rows - 1, cols - 1)
        W[start[0]][start[1]] = rng.randint(1, max_weight)
        W[goal[0]][goal[1]] = rng.randint(1, max_weight)
        prob = WeightedGrid(W, start, goal)
        if not prob._connected():
            return None
        return prob

    def _connected(self) -> bool:
        """True if goal reachable from start on the real (obstacle-respecting) map."""
        from collections import deque
        seen = {self.start}
        q = deque([self.start])
        while q:
            r, c = q.popleft()
            if (r, c) == self.goal:
                return True
            for nr, nc in self._neighbors(r, c):
                if self.W[nr][nc] != OBSTACLE and (nr, nc) not in seen:
                    seen.add((nr, nc))
                    q.append((nr, nc))
        return False
