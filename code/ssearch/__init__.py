"""ssearch: a small, instrumented heuristic-search library for the BGU
"Search in AI" (237-2-5513) course project on node-ordering functions in
suboptimal search.

Modules
-------
problem      : Problem interface, SearchResult, search limits.
optimal      : optimal A* and IDA* (used to obtain C*).
suboptimal   : GBFS, Weighted A*, A*epsilon (focal), EES.
estimates    : online single-step error model for EES inadmissible estimates.
domains/     : Weighted Pancake, 15-Puzzle, Weighted Grid.
experiments/ : configuration, runner, table/figure generation.
tests/       : admissibility and suboptimality-bound verification.
"""

__version__ = "1.0.0"
