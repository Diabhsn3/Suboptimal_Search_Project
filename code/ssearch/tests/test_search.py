"""Verification harness: admissibility, consistency, and suboptimality bounds.

Run directly:  python -m ssearch.tests.test_search
Exits non-zero on any violation, so it doubles as a reproducibility gate.

What it checks
--------------
1. Pancake: by FULL ENUMERATION of all N! states (N<=7), the weighted-GAP h
   never exceeds the true optimal cost C*, and the GAP-count d never exceeds the
   true minimum number of flips.  Also checks h-consistency on every edge.
2. 15-Puzzle: h == d everywhere (the unit-cost identity) and h <= C* on solved
   instances; A*eps-d and A*eps-h expand identically (the predicted collapse).
3. Grid: h <= C* and h consistent on sampled instances.
4. Bounds: WA* <= w*C*, A*eps <= (1+eps)*C*, EES <= (1+eps)*C* across domains,
   seeds and bounds w in {1.5, 2, 3}.
"""
from __future__ import annotations

import heapq
import itertools
import sys
from collections import deque

from ..domains import WeightedPancake, FifteenPuzzle, WeightedGrid
from ..optimal import astar_optimal, idastar_optimal
from ..suboptimal import weighted_astar, astar_epsilon, ees

TOL = 1e-6
_fail = []


def check(cond, msg):
    if not cond:
        _fail.append(msg)
        print("  FAIL:", msg)
    return cond


# --------------------------------------------------------------------------
def _pancake_all_costs(n):
    """Backward Dijkstra (weighted) and BFS (unit) from the goal over ALL states."""
    goal = tuple(range(1, n + 1))
    prob = WeightedPancake(goal)
    # weighted cost-to-go via Dijkstra (edges undirected: flips are involutions)
    INF = float("inf")
    cstar = {goal: 0.0}
    pq = [(0.0, goal)]
    while pq:
        dc, s = heapq.heappop(pq)
        if dc > cstar.get(s, INF):
            continue
        for _a, s2, c in prob.successors(s):
            nd = dc + c
            if nd < cstar.get(s2, INF) - 1e-12:
                cstar[s2] = nd
                heapq.heappush(pq, (nd, s2))
    # unit min-flips via BFS
    minflips = {goal: 0}
    q = deque([goal])
    while q:
        s = q.popleft()
        for _a, s2, _c in prob.successors(s):
            if s2 not in minflips:
                minflips[s2] = minflips[s] + 1
                q.append(s2)
    return cstar, minflips


def test_pancake_enumeration(n):
    print(f"[pancake N={n}] full enumeration of {_fact(n)} states ...")
    cstar, minflips = _pancake_all_costs(n)
    bad_h = bad_d = bad_cons = 0
    for perm in itertools.permutations(range(1, n + 1)):
        prob = WeightedPancake(perm)
        h = prob.h(perm)
        d = prob.d(perm)
        if h > cstar[perm] + TOL:
            bad_h += 1
        if d > minflips[perm] + TOL:
            bad_d += 1
        # consistency: h(s) <= cost(s,s') + h(s') for every successor
        for _a, s2, c in prob.successors(perm):
            if h > c + prob.h(s2) + TOL:
                bad_cons += 1
                break
    check(bad_h == 0, f"pancake N={n}: {bad_h} states with h>C* (inadmissible)")
    check(bad_d == 0, f"pancake N={n}: {bad_d} states with d>min-flips")
    check(bad_cons == 0, f"pancake N={n}: {bad_cons} states with inconsistent h")
    print(f"   admissible & consistent: h_ok={bad_h==0} d_ok={bad_d==0} cons_ok={bad_cons==0}")


def _fact(n):
    r = 1
    for i in range(2, n + 1):
        r *= i
    return r


# --------------------------------------------------------------------------
def test_tiles():
    print("[tiles] h==d identity + admissibility + focal collapse ...")
    bad_eq = 0
    for seed in range(200):
        t = FifteenPuzzle.random_instance(seed=seed, walk_len=30)
        s = t.initial_state()
        if abs(t.h(s) - t.d(s)) > TOL:
            bad_eq += 1
    check(bad_eq == 0, f"tiles: {bad_eq}/200 states with h!=d")
    # admissibility + collapse on a few cheap instances
    collapse_ok = True
    adm_ok = True
    for seed in [1, 2, 3, 4, 5]:
        t = FifteenPuzzle.random_instance(seed=seed, walk_len=16)
        opt = idastar_optimal(t)
        if t.h(t.initial_state()) > opt.cost + TOL:
            adm_ok = False
        rd = astar_epsilon(t, 1.0, "d")
        rh = astar_epsilon(t, 1.0, "h")
        if rd.expanded != rh.expanded or rd.generated != rh.generated:
            collapse_ok = False
    check(adm_ok, "tiles: Manhattan h exceeded C* on some instance")
    check(collapse_ok, "tiles: A*eps-d and A*eps-h did NOT collapse (should be identical)")
    print(f"   h==d ok={bad_eq==0}  admissible={adm_ok}  d/h-collapse={collapse_ok}")


# --------------------------------------------------------------------------
def test_grid():
    print("[grid] admissibility + consistency on sampled instances ...")
    bad_h = bad_cons = 0
    n_inst = 0
    seed = 0
    while n_inst < 20:
        g = WeightedGrid.random_instance(seed=seed, rows=10, cols=10)
        seed += 1
        if g is None:
            continue
        n_inst += 1
        opt = astar_optimal(g)
        if g.h(g.initial_state()) > opt.cost + TOL:
            bad_h += 1
        # consistency on a sample of states
        for st in [g.start, (0, g.cols - 1), (g.rows - 1, 0), (g.rows // 2, g.cols // 2)]:
            if g.W[st[0]][st[1]] == 0:
                continue
            for _a, s2, c in g.successors(st):
                if g.h(st) > c + g.h(s2) + TOL:
                    bad_cons += 1
                    break
    check(bad_h == 0, f"grid: {bad_h}/20 instances with h>C*")
    check(bad_cons == 0, f"grid: {bad_cons} inconsistent edges sampled")
    print(f"   admissible={bad_h==0}  consistent={bad_cons==0}")


# --------------------------------------------------------------------------
def test_bounds():
    print("[bounds] WA* / A*eps / EES respect their suboptimality bounds ...")
    viol = 0
    total = 0
    # Pancake
    for seed in range(8):
        p = WeightedPancake.random_instance(n=8, seed=seed)
        C = astar_optimal(p).cost
        for w in (1.5, 2.0, 3.0):
            eps = w - 1.0
            for r in (weighted_astar(p, w), astar_epsilon(p, eps, "d"),
                      astar_epsilon(p, eps, "h"), ees(p, eps)):
                total += 1
                if r.solved and r.cost > w * C + 1e-6:
                    viol += 1
                    print(f"   VIOLATION pancake seed={seed} {r.solver}: {r.cost} > {w}*{C}")
    # Tiles
    for seed in range(8):
        t = FifteenPuzzle.random_instance(seed=seed, walk_len=16)
        C = idastar_optimal(t).cost
        for w in (1.5, 2.0, 3.0):
            eps = w - 1.0
            for r in (weighted_astar(t, w), astar_epsilon(t, eps, "d"),
                      astar_epsilon(t, eps, "h"), ees(t, eps)):
                total += 1
                if r.solved and r.cost > w * C + 1e-6:
                    viol += 1
                    print(f"   VIOLATION tiles seed={seed} {r.solver}: {r.cost} > {w}*{C}")
    # Grid
    s = 0
    got = 0
    while got < 8:
        g = WeightedGrid.random_instance(seed=s, rows=12, cols=12)
        s += 1
        if g is None:
            continue
        got += 1
        C = astar_optimal(g).cost
        for w in (1.5, 2.0, 3.0):
            eps = w - 1.0
            for r in (weighted_astar(g, w), astar_epsilon(g, eps, "d"),
                      astar_epsilon(g, eps, "h"), ees(g, eps)):
                total += 1
                if r.solved and r.cost > w * C + 1e-6:
                    viol += 1
                    print(f"   VIOLATION grid seed={s-1} {r.solver}: {r.cost} > {w}*{C}")
    check(viol == 0, f"bounds: {viol}/{total} runs exceeded their suboptimality bound")
    print(f"   {total} bounded runs checked, violations={viol}")


def main():
    test_pancake_enumeration(6)
    test_pancake_enumeration(7)
    test_tiles()
    test_grid()
    test_bounds()
    print()
    if _fail:
        print(f"VERIFICATION FAILED ({len(_fail)} issue(s)):")
        for m in _fail:
            print("  -", m)
        sys.exit(1)
    print("ALL VERIFICATION CHECKS PASSED")


if __name__ == "__main__":
    main()
