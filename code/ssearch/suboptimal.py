"""Suboptimal solvers compared in this study.

Single-function structure (one priority queue):
    * ``gbfs``           : Greedy Best-First Search, f = h.  Unbounded.
    * ``weighted_astar`` : Weighted A*, f = g + w*h.  Bounded: cost <= w*C*.

Focal-list structure (admissible f-list + a focal list under a secondary key):
    * ``astar_epsilon``  : A*_eps (Pearl & Kim 1982).  FOCAL = {n : f(n) <=
      (1+eps) f_min}; expand the FOCAL node minimising a secondary key
      (``order='d'`` -> distance-to-go, ``order='h'`` -> cost-to-go).
      Bounded: cost <= (1+eps) C*.
    * ``ees``            : Explicit Estimation Search (Thayer & Ruml 2011),
      using online h-hat / d-hat estimates.  Bounded: cost <= (1+eps) C*.

All solvers use a *late* (expansion-time) goal test so the suboptimality-bound
arguments in the report apply directly.  Duplicate detection uses a CLOSED set
with reopening when a strictly cheaper path is found (matters only for merely
admissible, non-consistent heuristics; our heuristics are consistent).
"""
from __future__ import annotations

import heapq
import itertools
import time
from typing import Optional

from .estimates import OnlineErrorModel
from .problem import Limits, LimitExceeded, Problem, SearchResult


def _length(parent, k_goal) -> int:
    n = 0
    k = k_goal
    while parent.get(k) is not None:
        k = parent[k]
        n += 1
    return n


# --------------------------------------------------------------------------
# Single-function solvers
# --------------------------------------------------------------------------
def gbfs(problem: Problem, limits: Optional[Limits] = None) -> SearchResult:
    """Greedy Best-First Search: f = h.  Unbounded suboptimal."""
    limits = limits or Limits()
    t0 = time.perf_counter()
    res = SearchResult(solver="GBFS", domain=problem.name)

    s0 = problem.initial_state()
    k0 = problem.key(s0)
    cnt = itertools.count()
    g = {k0: 0.0}
    parent = {k0: None}
    state_of = {k0: s0}
    open_heap = [(problem.h(s0), next(cnt), k0, 0.0)]
    closed = set()
    generated, expanded, peak_open, reopened = 1, 0, 1, 0

    while open_heap:
        _hk, _seq, k, g_push = heapq.heappop(open_heap)
        if g_push > g[k] + 1e-12 or k in closed:
            continue
        s = state_of[k]
        if problem.is_goal(s):
            res.solved, res.cost, res.length = True, g[k], _length(parent, k)
            break
        closed.add(k)
        expanded += 1
        try:
            limits.check(expanded, generated, time.perf_counter() - t0)
        except LimitExceeded as e:
            res.status = f"dnf:{e.which}"
            break
        gk = g[k]
        for _a, s2, c in problem.successors(s):
            k2 = problem.key(s2)
            ng = gk + c
            if k2 not in g or ng < g[k2] - 1e-12:
                if k2 in closed:
                    closed.discard(k2); reopened += 1
                g[k2] = ng; parent[k2] = k; state_of[k2] = s2
                generated += 1
                heapq.heappush(open_heap, (problem.h(s2), next(cnt), k2, ng))
        peak_open = max(peak_open, len(open_heap))

    res.generated, res.expanded = generated, expanded
    res.runtime_s = time.perf_counter() - t0
    res.peak_open, res.reopened = peak_open, reopened
    if not res.solved and res.status == "ok":
        res.status = "no-solution"
    return res


def weighted_astar(problem: Problem, w: float, limits: Optional[Limits] = None) -> SearchResult:
    """Weighted A*: f = g + w*h.  Returns a solution with cost <= w*C*."""
    assert w >= 1.0
    limits = limits or Limits()
    t0 = time.perf_counter()
    res = SearchResult(solver=f"WA*(w={w:g})", domain=problem.name)

    s0 = problem.initial_state()
    k0 = problem.key(s0)
    cnt = itertools.count()
    g = {k0: 0.0}
    parent = {k0: None}
    state_of = {k0: s0}
    h0 = problem.h(s0)
    # tie-break: lower f_w, then higher g (deeper), then FIFO
    open_heap = [(w * h0, -0.0, next(cnt), k0, 0.0)]
    closed = set()
    generated, expanded, peak_open, reopened = 1, 0, 1, 0

    while open_heap:
        fw, _ng, _seq, k, g_push = heapq.heappop(open_heap)
        if g_push > g[k] + 1e-12 or k in closed:
            continue
        s = state_of[k]
        if problem.is_goal(s):
            res.solved, res.cost, res.length = True, g[k], _length(parent, k)
            break
        closed.add(k)
        expanded += 1
        try:
            limits.check(expanded, generated, time.perf_counter() - t0)
        except LimitExceeded as e:
            res.status = f"dnf:{e.which}"
            break
        gk = g[k]
        for _a, s2, c in problem.successors(s):
            k2 = problem.key(s2)
            ng = gk + c
            if k2 not in g or ng < g[k2] - 1e-12:
                if k2 in closed:
                    closed.discard(k2); reopened += 1
                g[k2] = ng; parent[k2] = k; state_of[k2] = s2
                generated += 1
                fw2 = ng + w * problem.h(s2)
                heapq.heappush(open_heap, (fw2, -ng, next(cnt), k2, ng))
        peak_open = max(peak_open, len(open_heap))

    res.generated, res.expanded = generated, expanded
    res.runtime_s = time.perf_counter() - t0
    res.peak_open, res.reopened = peak_open, reopened
    if not res.solved and res.status == "ok":
        res.status = "no-solution"
    return res


# --------------------------------------------------------------------------
# Focal-list solvers
# --------------------------------------------------------------------------
def astar_epsilon(problem: Problem, eps: float, order: str = "d",
                  limits: Optional[Limits] = None) -> SearchResult:
    """A*_eps with FOCAL ordered by a secondary key.

    ``order='d'`` orders FOCAL by distance-to-go d; ``order='h'`` by cost-to-go
    h.  Bound: cost <= (1+eps) C*.  Assumes a consistent h so that f_min is
    monotone non-decreasing (we exploit this to maintain FOCAL incrementally).
    """
    assert order in ("d", "h")
    limits = limits or Limits()
    t0 = time.perf_counter()
    res = SearchResult(solver=f"A*eps-{order}(w={1+eps:g})", domain=problem.name)
    sec = problem.d if order == "d" else problem.h

    s0 = problem.initial_state()
    k0 = problem.key(s0)
    cnt = itertools.count()
    g = {k0: 0.0}
    parent = {k0: None}
    state_of = {k0: s0}
    h0 = problem.h(s0)
    open_f = [(h0, next(cnt), k0, 0.0)]          # ordered by f=g+h  -> f_min
    to_focal = [(h0, 0, k0, 0.0)]                # parallel copy, drained into focal
    focal = []                                   # ordered by secondary key
    seq_focal = itertools.count()
    closed = set()
    generated, expanded, peak_open, reopened = 1, 0, 1, 0

    def valid(k, g_push):
        return (k not in closed) and (g_push <= g[k] + 1e-12)

    while open_f:
        # 1. f_min from the admissible open list (clean stale lazily)
        while open_f and not valid(open_f[0][2], open_f[0][3]):
            heapq.heappop(open_f)
        if not open_f:
            break
        f_min = open_f[0][0]
        threshold = (1.0 + eps) * f_min

        # 2. drain qualifying nodes into FOCAL (f_min monotone => grow only)
        while to_focal and to_focal[0][0] <= threshold + 1e-12:
            f_v, _s, k, gp = heapq.heappop(to_focal)
            if valid(k, gp):
                heapq.heappush(focal, (sec(state_of[k]), next(seq_focal), k, gp))

        # 3. pick FOCAL node with min secondary key (clean stale lazily)
        while focal and not valid(focal[0][2], focal[0][3]):
            heapq.heappop(focal)
        if not focal:
            # no valid focal node (can happen if all drained nodes became stale);
            # fall back to expanding the f_min node directly
            f_v, _s, k, gp = heapq.heappop(open_f)
            if not valid(k, gp):
                continue
        else:
            _sk, _s, k, gp = heapq.heappop(focal)

        s = state_of[k]
        if problem.is_goal(s):
            res.solved, res.cost, res.length = True, g[k], _length(parent, k)
            break
        closed.add(k)
        expanded += 1
        try:
            limits.check(expanded, generated, time.perf_counter() - t0)
        except LimitExceeded as e:
            res.status = f"dnf:{e.which}"
            break
        gk = g[k]
        for _a, s2, c in problem.successors(s):
            k2 = problem.key(s2)
            ng = gk + c
            if k2 not in g or ng < g[k2] - 1e-12:
                if k2 in closed:
                    closed.discard(k2); reopened += 1
                g[k2] = ng; parent[k2] = k; state_of[k2] = s2
                generated += 1
                f2 = ng + problem.h(s2)
                heapq.heappush(open_f, (f2, next(cnt), k2, ng))
                heapq.heappush(to_focal, (f2, 0, k2, ng))
                if f2 <= threshold + 1e-12:
                    heapq.heappush(focal, (sec(s2), next(seq_focal), k2, ng))
        peak_open = max(peak_open, len(open_f))

    res.generated, res.expanded = generated, expanded
    res.runtime_s = time.perf_counter() - t0
    res.peak_open, res.reopened = peak_open, reopened
    if not res.solved and res.status == "ok":
        res.status = "no-solution"
    return res


def ees(problem: Problem, eps: float, limits: Optional[Limits] = None) -> SearchResult:
    """Explicit Estimation Search (Thayer & Ruml 2011).

    Maintains three orderings over the frontier:
        * f      = g + h    (admissible)  -> best_f gives the lower bound f_min
        * f_hat  = g + h_hat (inadmissible) -> best_fhat
        * FOCAL on d_hat over {n : f_hat(n) <= (1+eps) f_hat(best_fhat)} -> best_dhat
    selectNode:
        if f_hat(best_dhat) <= (1+eps) f(best_f):  expand best_dhat
        elif f_hat(best_fhat) <= (1+eps) f(best_f): expand best_fhat
        else:                                       expand best_f
    Bound: cost <= (1+eps) C*.  (At a goal h=d=0 so f_hat=g, hence the tests
    bound g by (1+eps) f_min <= (1+eps) C* regardless of estimate quality.)

    The FOCAL f_hat-threshold is maintained monotone non-decreasing; this can
    leave a *superset* of the exact focal in the list, which is safe for the
    bound (selectNode re-checks every candidate) and affects efficiency only.
    """
    limits = limits or Limits()
    t0 = time.perf_counter()
    res = SearchResult(solver=f"EES(w={1+eps:g})", domain=problem.name)

    model = OnlineErrorModel()
    s0 = problem.initial_state()
    k0 = problem.key(s0)
    cnt = itertools.count()
    g = {k0: 0.0}
    hh = {k0: problem.h(s0)}
    dd = {k0: problem.d(s0)}
    parent = {k0: None}
    state_of = {k0: s0}

    open_f = [(g[k0] + hh[k0], next(cnt), k0, 0.0)]
    open_fhat = [(model.f_hat(0.0, hh[k0], dd[k0]), next(cnt), k0, 0.0)]
    to_focal = [(model.f_hat(0.0, hh[k0], dd[k0]), 0, k0, 0.0)]
    focal = [(model.d_hat(dd[k0]), next(cnt), k0, 0.0)]
    closed = set()
    generated, expanded, peak_open, reopened = 1, 0, 1, 0
    fhat_thresh = 0.0

    def valid(k, gp):
        return (k not in closed) and (gp <= g[k] + 1e-12)

    def clean(heap):
        while heap and not valid(heap[0][-2], heap[0][-1]):
            heapq.heappop(heap)

    while True:
        clean(open_f)
        if not open_f:
            break
        clean(open_fhat)
        clean(focal)

        best_f_key = open_f[0][2]
        f_min = g[best_f_key] + problem.h(state_of[best_f_key])

        best_fhat_key = open_fhat[0][2] if open_fhat else best_f_key
        fhat_of_bestfhat = model.f_hat(g[best_fhat_key], hh[best_fhat_key], dd[best_fhat_key])

        # grow focal threshold monotonically and drain qualifying nodes
        fhat_thresh = max(fhat_thresh, (1.0 + eps) * fhat_of_bestfhat)
        while to_focal and to_focal[0][0] <= fhat_thresh + 1e-12:
            _fv, _s, k, gp = heapq.heappop(to_focal)
            if valid(k, gp):
                heapq.heappush(focal, (model.d_hat(dd[k]), next(cnt), k, gp))
        clean(focal)

        best_dhat_key = focal[0][2] if focal else best_f_key

        # selectNode
        def fhat(k):
            return model.f_hat(g[k], hh[k], dd[k])
        if fhat(best_dhat_key) <= (1.0 + eps) * f_min + 1e-9:
            k = best_dhat_key
        elif fhat(best_fhat_key) <= (1.0 + eps) * f_min + 1e-9:
            k = best_fhat_key
        else:
            k = best_f_key

        s = state_of[k]
        if problem.is_goal(s):
            res.solved, res.cost, res.length = True, g[k], _length(parent, k)
            break
        if k in closed:  # safety
            continue
        closed.add(k)
        expanded += 1
        try:
            limits.check(expanded, generated, time.perf_counter() - t0)
        except LimitExceeded as e:
            res.status = f"dnf:{e.which}"
            break

        gk = g[k]
        child_obs = []
        for _a, s2, c in problem.successors(s):
            k2 = problem.key(s2)
            h2, d2 = problem.h(s2), problem.d(s2)
            child_obs.append((h2, d2, c))
            ng = gk + c
            if k2 not in g or ng < g[k2] - 1e-12:
                if k2 in closed:
                    closed.discard(k2); reopened += 1
                g[k2] = ng; hh[k2] = h2; dd[k2] = d2
                parent[k2] = k; state_of[k2] = s2
                generated += 1
                heapq.heappush(open_f, (ng + h2, next(cnt), k2, ng))
                fh2 = model.f_hat(ng, h2, d2)
                heapq.heappush(open_fhat, (fh2, next(cnt), k2, ng))
                heapq.heappush(to_focal, (fh2, 0, k2, ng))
                if fh2 <= fhat_thresh + 1e-12:
                    heapq.heappush(focal, (model.d_hat(d2), next(cnt), k2, ng))
        model.observe(problem.h(s), problem.d(s), child_obs)
        peak_open = max(peak_open, len(open_f))

    res.generated, res.expanded = generated, expanded
    res.runtime_s = time.perf_counter() - t0
    res.peak_open, res.reopened = peak_open, reopened
    res.extra["e_h"] = round(model.e_h, 4)
    res.extra["e_d"] = round(model.e_d, 4)
    if not res.solved and res.status == "ok":
        res.status = "no-solution"
    return res
