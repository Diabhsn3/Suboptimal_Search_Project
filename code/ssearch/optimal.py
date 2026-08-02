"""Optimal solvers used to obtain C* (the optimal solution cost).

We need C* to report *actual* suboptimality (cost / C*).  We provide both:

* ``astar_optimal``  : best-first A* with f = g + h (admissible h).  Memory-heavy
  but fast; used for Pancake and Grid.
* ``idastar_optimal``: iterative-deepening A*.  Linear memory; used for the
  15-Puzzle where A*'s CLOSED list can be large.

Both assume an admissible heuristic; with a *consistent* heuristic A* never needs
to reopen.  We keep a reopen guard for safety with merely-admissible heuristics.
"""
from __future__ import annotations

import heapq
import itertools
import time
from typing import Optional

from .problem import Limits, LimitExceeded, Problem, SearchResult


def astar_optimal(problem: Problem, limits: Optional[Limits] = None) -> SearchResult:
    limits = limits or Limits()
    t0 = time.perf_counter()
    res = SearchResult(solver="A*opt", domain=problem.name)

    s0 = problem.initial_state()
    k0 = problem.key(s0)
    counter = itertools.count()
    g = {k0: 0.0}
    h0 = problem.h(s0)
    # heap entry: (f, h, seq, key, g_at_push)
    open_heap = [(h0, h0, next(counter), k0, 0.0)]
    state_of = {k0: s0}
    closed = set()
    generated = 1
    expanded = 0
    peak_open = 1
    reopened = 0

    while open_heap:
        f, _h, _seq, k, g_push = heapq.heappop(open_heap)
        if g_push > g[k] + 1e-12:
            continue  # stale: a better path to k was found after this push
        if k in closed:
            continue
        s = state_of[k]
        gk = g[k]
        if problem.is_goal(s):
            res.solved = True
            res.cost = gk
            break
        closed.add(k)
        expanded += 1
        try:
            limits.check(expanded, generated, time.perf_counter() - t0)
        except LimitExceeded as e:
            res.status = f"dnf:{e.which}"
            break
        for _a, s2, c in problem.successors(s):
            k2 = problem.key(s2)
            ng = gk + c
            if k2 in closed and ng >= g.get(k2, float("inf")) - 1e-12:
                continue
            if k2 not in g or ng < g[k2] - 1e-12:
                if k2 in closed:
                    closed.discard(k2)
                    reopened += 1
                g[k2] = ng
                state_of[k2] = s2
                generated += 1
                h2 = problem.h(s2)
                heapq.heappush(open_heap, (ng + h2, h2, next(counter), k2, ng))
        if len(open_heap) > peak_open:
            peak_open = len(open_heap)

    res.generated = generated
    res.expanded = expanded
    res.runtime_s = time.perf_counter() - t0
    res.peak_open = peak_open
    res.reopened = reopened
    if not res.solved and res.status == "ok":
        res.status = "no-solution"
    return res


def idastar_optimal(problem: Problem, limits: Optional[Limits] = None) -> SearchResult:
    """Iterative-deepening A*.  Linear memory; ideal for the 15-puzzle.

    Returns C* in ``cost``.  ``generated``/``expanded`` are summed across all
    iterations.  Duplicate detection is limited to the current DFS path
    (parent pruning), the standard IDA* behaviour.
    """
    limits = limits or Limits()
    t0 = time.perf_counter()
    res = SearchResult(solver="IDA*opt", domain=problem.name)

    s0 = problem.initial_state()
    bound = problem.h(s0)
    counters = {"gen": 1, "exp": 0}
    FOUND = object()
    goal_cost = [float("inf")]

    def dfs(state, g, bound, last_key):
        f = g + problem.h(state)
        if f > bound + 1e-9:
            return f
        if problem.is_goal(state):
            goal_cost[0] = g
            return FOUND
        counters["exp"] += 1
        if counters["exp"] % 4096 == 0:
            limits.check(counters["exp"], counters["gen"], time.perf_counter() - t0)
        nxt = float("inf")
        my_key = problem.key(state)
        for _a, s2, c in problem.successors(state):
            if problem.key(s2) == last_key:  # don't step straight back
                continue
            counters["gen"] += 1
            t = dfs(s2, g + c, bound, my_key)
            if t is FOUND:
                return FOUND
            if t < nxt:
                nxt = t
        return nxt

    solved = False
    try:
        while True:
            t = dfs(s0, 0.0, bound, None)
            if t is FOUND:
                solved = True
                res.cost = goal_cost[0]
                break
            if t == float("inf"):
                break
            bound = t
    except LimitExceeded as e:
        res.status = f"dnf:{e.which}"

    res.solved = solved
    res.generated = counters["gen"]
    res.expanded = counters["exp"]
    res.runtime_s = time.perf_counter() - t0
    if not solved and res.status == "ok":
        res.status = "no-solution"
    return res
