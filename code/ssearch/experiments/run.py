"""Experiment runner.

One command reproduces every number in the report from the fixed seed list:

    python -m ssearch.experiments.run --out ../results/results.csv --fresh

Behaviour
---------
* For each domain spec, build instances deterministically from SEEDS, compute C*
  once per instance with the optimal solver, then run every suboptimal config.
* Each result row is appended and flushed immediately, so progress survives
  interruptions and can be polled.  Re-running without --fresh resumes,
  skipping (domain, instance, solver) cells already present.
* Per-run guards (time / generated-node count) mark a config DNF instead of
  exhausting RAM; DNF rows are recorded with status and excluded from means.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

from ..domains import WeightedPancake, FifteenPuzzle, WeightedGrid
from ..optimal import astar_optimal, idastar_optimal
from ..problem import Limits
from ..suboptimal import gbfs, weighted_astar, astar_epsilon, ees
from . import config as C

FIELDS = [
    "domain_key", "domain_label", "size", "instance", "solver_id", "solver",
    "w", "order", "solved", "cost", "cstar", "suboptimality",
    "generated", "expanded", "runtime_s", "length", "peak_open", "status",
    "e_h", "e_d",
]


def build_instances(spec: C.DomainSpec):
    """Return a list of (instance_id, problem)."""
    out = []
    if spec.domain == "pancake":
        for seed in C.SEEDS:
            out.append((seed, WeightedPancake.random_instance(seed=seed, **spec.params)))
    elif spec.domain == "tiles":
        for seed in C.SEEDS:
            out.append((seed, FifteenPuzzle.random_instance(seed=seed, **spec.params)))
    elif spec.domain == "grid":
        seed = 0
        while len(out) < len(C.SEEDS) and seed < 100000:
            g = WeightedGrid.random_instance(seed=seed, **spec.params)
            seed += 1
            if g is not None:
                out.append((seed - 1, g))
    else:
        raise ValueError(spec.domain)
    return out


def compute_cstar(spec: C.DomainSpec, prob) -> Tuple[Optional[float], dict]:
    limits = Limits(time_limit_s=C.OPT_TIME_LIMIT_S, max_generated=C.OPT_MAX_GENERATED)
    solver = idastar_optimal if spec.optimal == "idastar" else astar_optimal
    r = solver(prob, limits)
    info = {"generated": r.generated, "expanded": r.expanded,
            "runtime_s": r.runtime_s, "status": r.status, "solver": r.solver}
    return (r.cost if r.solved else None), info


def run_solver(solver_id: str, kwargs: dict, prob, limits: Limits):
    if solver_id == "gbfs":
        return gbfs(prob, limits)
    if solver_id == "wastar":
        return weighted_astar(prob, kwargs["w"], limits)
    if solver_id == "astar_eps_d":
        return astar_epsilon(prob, kwargs["eps"], "d", limits)
    if solver_id == "astar_eps_h":
        return astar_epsilon(prob, kwargs["eps"], "h", limits)
    if solver_id == "ees":
        return ees(prob, kwargs["eps"], limits)
    raise ValueError(solver_id)


def load_done(path: str):
    done = set()
    if os.path.exists(path):
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                done.add((row["domain_key"], row["instance"], row["solver_id"]))
    return done


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--domains", nargs="*", default=None,
                    help="subset of domain keys; default = all")
    ap.add_argument("--fresh", action="store_true", help="truncate output first")
    ap.add_argument("--quick", action="store_true",
                    help="smoke mode: 4 seeds, weights {2}")
    ap.add_argument("--time-budget", type=float, default=None,
                    help="exit gracefully after this many seconds (resume later)")
    args = ap.parse_args(argv)

    specs = C.DOMAINS
    if args.domains:
        specs = [s for s in specs if s.key in args.domains]

    seeds = C.SEEDS[:4] if args.quick else C.SEEDS
    weights = [2.0] if args.quick else C.WEIGHTS

    # build solver matrix (respecting --quick)
    def solver_matrix():
        cfgs = [("gbfs", {})]
        for w in weights:
            cfgs.append(("wastar", {"w": w}))
        for w in weights:
            eps = w - 1.0
            cfgs.append(("astar_eps_d", {"eps": eps, "order": "d", "w": w}))
            cfgs.append(("astar_eps_h", {"eps": eps, "order": "h", "w": w}))
            cfgs.append(("ees", {"eps": eps, "w": w}))
        return cfgs

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fresh = args.fresh or not os.path.exists(args.out)
    done = set() if fresh else load_done(args.out)
    f = open(args.out, "w" if fresh else "a", newline="")
    writer = csv.DictWriter(f, fieldnames=FIELDS)
    if fresh:
        writer.writeheader()
        f.flush()

    limits = Limits(time_limit_s=C.RUN_TIME_LIMIT_S, max_generated=C.RUN_MAX_GENERATED)
    run_limits = Limits(time_limit_s=(5.0 if args.quick else C.RUN_TIME_LIMIT_S),
                        max_generated=C.RUN_MAX_GENERATED)

    t_start = time.time()
    budget_hit = False
    for spec in specs:
        if budget_hit:
            break
        insts = build_instances(spec)            # SEEDS for pancake/tiles; scan for grid
        if args.quick:
            insts = insts[:4]
        print(f"\n=== {spec.label} : {len(insts)} instances ===", flush=True)
        n_cstar_dnf = 0
        # cells we expect to write per instance, for the fully-done fast-skip
        expected_cells = ["optimal"] + [solver_id_label(sid, kw)
                                        for sid, kw in solver_matrix()]
        for iid, prob in insts:
            if args.time_budget is not None and (time.time() - t_start) > args.time_budget:
                print(f"  [time-budget {args.time_budget:g}s reached -- exiting gracefully; "
                      f"re-run to resume]", flush=True)
                budget_hit = True
                break
            # Resume fast-path: if every cell for this instance already exists,
            # skip WITHOUT recomputing C* (which can be many seconds at large N).
            if all((spec.key, str(iid), c) in done for c in expected_cells):
                continue
            cstar, oinfo = compute_cstar(spec, prob)
            size = str(spec.params)
            if cstar is None:
                n_cstar_dnf += 1
                print(f"  [seed {iid}] C* DNF ({oinfo['status']}) -- skipping instance", flush=True)
                continue
            # record the optimal reference row
            opt_key = (spec.key, str(iid), "optimal")
            if opt_key not in done:
                writer.writerow({
                    "domain_key": spec.key, "domain_label": spec.label, "size": size,
                    "instance": iid, "solver_id": "optimal", "solver": oinfo["solver"],
                    "w": "", "order": "", "solved": 1, "cost": cstar, "cstar": cstar,
                    "suboptimality": 1.0, "generated": oinfo["generated"],
                    "expanded": oinfo["expanded"], "runtime_s": round(oinfo["runtime_s"], 6),
                    "length": "", "peak_open": "", "status": oinfo["status"],
                    "e_h": "", "e_d": "",
                })
                done.add(opt_key)
                f.flush()
            for solver_id, kw in solver_matrix():
                cell = (spec.key, str(iid), solver_id_label(solver_id, kw))
                if cell in done:
                    continue
                if args.time_budget is not None and (time.time() - t_start) > args.time_budget:
                    budget_hit = True
                    break
                r = run_solver(solver_id, kw, prob, run_limits)
                subopt = (r.cost / cstar) if (r.solved and cstar) else ""
                writer.writerow({
                    "domain_key": spec.key, "domain_label": spec.label, "size": size,
                    "instance": iid, "solver_id": solver_id_label(solver_id, kw),
                    "solver": r.solver, "w": kw.get("w", ""), "order": kw.get("order", ""),
                    "solved": int(r.solved), "cost": r.cost if r.solved else "",
                    "cstar": cstar, "suboptimality": subopt,
                    "generated": r.generated, "expanded": r.expanded,
                    "runtime_s": round(r.runtime_s, 6), "length": r.length,
                    "peak_open": r.peak_open, "status": r.status,
                    "e_h": r.extra.get("e_h", ""), "e_d": r.extra.get("e_d", ""),
                })
                done.add(cell)
                f.flush()
            print(f"  [seed {iid}] C*={cstar:g} done", flush=True)
        if n_cstar_dnf:
            print(f"  ({n_cstar_dnf} instances skipped: optimal C* exceeded limits)", flush=True)
    f.close()
    tag = "PARTIAL (budget reached)" if budget_hit else "ALL DONE"
    print(f"\n{tag} in {time.time()-t_start:.1f}s -> {args.out}", flush=True)
    sys.exit(0 if not budget_hit else 7)  # 7 => more work remains


def solver_id_label(solver_id: str, kw: dict) -> str:
    """A unique solver cell id including its bound, for resume bookkeeping."""
    if solver_id == "gbfs":
        return "gbfs"
    if solver_id == "wastar":
        return f"wastar_w{kw['w']:g}"
    if solver_id == "astar_eps_d":
        return f"aeps_d_w{kw['w']:g}"
    if solver_id == "astar_eps_h":
        return f"aeps_h_w{kw['w']:g}"
    if solver_id == "ees":
        return f"ees_w{kw['w']:g}"
    return solver_id


if __name__ == "__main__":
    main()
