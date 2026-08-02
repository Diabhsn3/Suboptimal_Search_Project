# Comparing Node-Ordering Functions for Suboptimal Heuristic Search

Course project for **Search in Artificial Intelligence (237-2-5513)**, Ben-Gurion
University, Prof. Ariel Felner. Authors: **Hasan Diab, Aseel Zatout, Jawad Dabbah**.

We compare the *function that orders node expansion* in suboptimal search, given a
**single** admissible heuristic, across the two structures named in the
assignment:

* **Single-function:** GBFS (`f = h`, unbounded) and Weighted A\* (`f = g + w·h`, `w`-bounded).
* **Focal-list:** A\*ε with its focal list ordered by **distance-to-go `d`** vs **cost-to-go `h`**, plus **EES** as the sophisticated focal baseline.

Bounds tested: `w ∈ {1.5, 2, 3}`. Domains: **Weighted Pancake** (non-unit, main),
**15-Puzzle** (unit, control), **Weighted Grid** (non-unit, second case).

## Headline result

| Domain | d:h focal expansions ratio (w=1.5 / 2 / 3) | who wins |
|---|---|---|
| Weighted Pancake N=10 | 0.94 / 0.73 / **0.08** | distance `d` (grows with w) |
| Weighted Pancake N=11 | 0.98 / 0.83 / 1.82* | `d` at w≤2 (*w=3 mean is outlier-dominated) |
| Weighted Pancake N=12 | 0.76 / 0.90 / **0.01** | distance `d` (strongest; A\*ε rows at w≤2 are DNF-censored, n<25) |
| 15-Puzzle (unit) | 1.00 / 1.00 / 1.00 | **collapse** (`d≡h`) |
| Weighted Grid 25×25 | 1.11 / 1.82 / 0.94 | cost `h` (tighter bounds) |

The better focal ordering is the estimate that better predicts *remaining
expansions*: distance when it is well-informed (pancake), cost when the distance
estimate is structurally weak (grid), and neither under unit cost where they are
identical (puzzle). EES is the most efficient bounded solver in nearly every
configuration; the lone exception is the 15-Puzzle at w=3, where WA* edges it
(1058 vs 1264 expansions) within overlapping error bars.
Across **1,500 bounded runs, no completed solution exceeded its `w·C*` bound**
(1,472 completed; the other 28 — all A\*ε at N=12, w≤2 — hit the memory guard
and returned no solution).

## Directory layout

```
Suboptimal_Search_Project/
├── code/
│   ├── ssearch/                 # the library
│   │   ├── problem.py           # Problem interface, SearchResult, Limits
│   │   ├── optimal.py           # A* and IDA* (compute C*)
│   │   ├── suboptimal.py        # GBFS, WA*, A*ε (focal d/h), EES
│   │   ├── estimates.py         # EES online single-step error model
│   │   ├── domains/             # pancake.py, tiles.py, grid.py
│   │   ├── experiments/         # config.py, run.py, tables.py, figures.py
│   │   └── tests/test_search.py # admissibility (enumeration) + bound checks
│   ├── requirements.txt
│   └── reproduce.sh             # one command: verify → run → tables/figures
└── results/
    ├── results.csv              # the real data (every run)
    ├── tables/                  # generated LaTeX tables
    └── figures/                 # generated figure PDFs
```

## Reproduce

```bash
cd code
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash reproduce.sh        # verification + experiments + tables + figures
```

`reproduce.sh` runs the verification harness, then the full experiment from the
fixed seed list (`ssearch/experiments/config.py`), then regenerates every table
and figure. The experiment phase is **resumable**: re-running continues from
`results/results.csv` and skips completed cells.

**Note on the per-run guards.** The four A\*ε cells of the hardest pancake N=11
instance (seed 89) need up to ~2.26M generated nodes (~20 s), more than the
8 s / 2M guards most runs were produced under. The guards in `config.py`
(30 s / 3M) are sized so that a single `reproduce.sh` run covers every cell;
the search is deterministic, so re-runs yield identical node counts. To rebuild
only the report
artifacts from existing data:

```bash
python -m ssearch.experiments.tables  --csv ../results/results.csv --outdir ../results/tables
python -m ssearch.experiments.figures --csv ../results/results.csv --outdir ../results/figures
```

## Environments and completeness

Pancake N≤11, 15-Puzzle, and grid runs: Ubuntu 22.04 (aarch64, 4 cores,
3.8 GiB RAM, CPython 3.10); pancake N=12 (whose optimal searches exceed
3.8 GiB): Apple M1 (16 GB RAM, CPython 3.12). Effort metrics (nodes
generated/expanded) are machine-independent; N=12 wall-clock is not
comparable to the other domains.

* Weighted Pancake **N=10**: 25/25 — complete.
* Weighted Pancake **N=11**: 25/25 — complete (the single hardest instance, seed
  89, needed a raised optimal-search cap of 38 s to get its C\*=100, and its four
  A\*ε cells needed raised per-run guards — up to ~2.26M generated nodes, ~20 s —
  covered by the `config.py` defaults; all 25 then complete for every solver).
  Note: at the loosest bound w=3 the N=11 mean ratio is dominated
  by that one hard instance — read N=10 as the robust headline.
* 15-Puzzle: 25/25 — complete. Weighted Grid: 25/25 — complete.
* At N≤11 (and on the puzzle and grid), all **1,200 bounded runs** completed with
  **zero DNFs** and zero bound violations.
* Weighted Pancake **N=12** (same 25-seed list, optimal-search caps
  180 s / 12M in `config.py`): 25/25 optimal solves (~5×10^5 expansions each);
  28 of the 150 A\*ε runs (all at w≤2) hit the 3M generated memory guard and
  are recorded as DNF (the n<25 table rows). N≥13 was not attempted.
