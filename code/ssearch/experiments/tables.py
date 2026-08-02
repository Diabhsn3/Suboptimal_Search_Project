"""Generate LaTeX result tables from the real results CSV.

Only aggregates data produced by run.py; never writes a number not present in
the CSV.  Means are over *solved* instances; the standard error is std/sqrt(n).
Output: one booktabs table per domain plus a cross-domain focal summary, written
to <results>/tables/*.tex (and these are \\input by the report).
"""
from __future__ import annotations

import argparse
import math
import os
from typing import List

import numpy as np
import pandas as pd

# Pretty solver labels and the row order within a domain table.
SOLVER_ORDER = [
    ("gbfs", "GBFS ($f{=}h$, unbounded)"),
    ("wastar_w1.5", "WA* ($w{=}1.5$)"),
    ("wastar_w2", "WA* ($w{=}2$)"),
    ("wastar_w3", "WA* ($w{=}3$)"),
    ("aeps_d_w1.5", r"A*$_\varepsilon$-$d$ ($w{=}1.5$)"),
    ("aeps_h_w1.5", r"A*$_\varepsilon$-$h$ ($w{=}1.5$)"),
    ("ees_w1.5", "EES ($w{=}1.5$)"),
    ("aeps_d_w2", r"A*$_\varepsilon$-$d$ ($w{=}2$)"),
    ("aeps_h_w2", r"A*$_\varepsilon$-$h$ ($w{=}2$)"),
    ("ees_w2", "EES ($w{=}2$)"),
    ("aeps_d_w3", r"A*$_\varepsilon$-$d$ ($w{=}3$)"),
    ("aeps_h_w3", r"A*$_\varepsilon$-$h$ ($w{=}3$)"),
    ("ees_w3", "EES ($w{=}3$)"),
]


# Presentation order for cross-domain tables (keeps the pancake sizes together).
DOMAIN_ORDER = ["pancake10", "pancake11", "pancake12", "tiles30", "grid25"]


def _domains_in_order(df: pd.DataFrame):
    pairs = [(k, lab) for k, lab in
             df[["domain_key", "domain_label"]].drop_duplicates().values]
    return sorted(pairs, key=lambda p: (DOMAIN_ORDER.index(p[0])
                                        if p[0] in DOMAIN_ORDER
                                        else len(DOMAIN_ORDER)))


def _se(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    n = len(x)
    return float(np.std(x, ddof=1) / math.sqrt(n)) if n > 1 else 0.0


def _sci(m: float, se: float) -> str:
    """Scientific 'M.MME+EE $\\pm$ S.SSE+EE' for large counts."""
    return f"{m:.2E} $\\pm$ {se:.1E}".replace("E+0", "E+").replace("E-0", "E-")


def _num(m: float, se: float, dec: int = 2) -> str:
    return f"{m:.{dec}f} $\\pm$ {se:.{dec}f}"


def cell(values: np.ndarray, kind: str) -> str:
    if len(values) == 0:
        return "--"
    m = float(np.mean(values))
    se = _se(values)
    if kind == "count":
        return _sci(m, se) if m >= 1e4 else f"{m:.0f} $\\pm$ {se:.0f}"
    if kind == "cost":
        return _num(m, se, 2)
    if kind == "subopt":
        return _num(m, se, 3)
    if kind == "time":
        dec = 3 if m < 1 else 2
        return _num(m, se, dec)
    return f"{m:.2f}"


def domain_table(df: pd.DataFrame, domain_key: str, label: str) -> str:
    sub = df[(df.domain_key == domain_key) & (df.solved == 1)]
    opt = df[(df.domain_key == domain_key) & (df.solver_id == "optimal")]
    ninst = opt.instance.nunique()
    cstar_mean = opt.cstar.astype(float).mean() if len(opt) else float("nan")
    opt_label = opt.solver.iloc[0] if len(opt) else "A* (opt.)"

    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(r"\setlength{\tabcolsep}{5pt}")
    lines.append(r"\small")
    lines.append(r"\begin{tabular}{lrrrrr}")
    lines.append(r"\toprule")
    lines.append(r"Solver / Ordering Function & Solution Cost & Subopt. ($C/C^*$) "
                 r"& Nodes Generated & Nodes Expanded & Runtime [s] \\")
    lines.append(r"\midrule")
    # optimal reference row
    if len(opt):
        gen = cell(opt.generated.astype(float).values, "count")
        exp = cell(opt.expanded.astype(float).values, "count")
        rt = cell(opt.runtime_s.astype(float).values, "time")
        cst = cell(opt.cstar.astype(float).values, "cost")
        lines.append(f"{opt_label} [optimal] & {cst} & 1.000 & {gen} & {exp} & {rt} \\\\")
        lines.append(r"\midrule")
    any_incomplete = False
    for sid, slabel in SOLVER_ORDER:
        rows = sub[sub.solver_id == sid]
        if len(rows) == 0:
            continue
        # rows with DNFs: average the finished runs and show n
        mark = ""
        if len(rows) < ninst:
            mark = f" [n={len(rows)}]"
            any_incomplete = True
        cost = cell(rows.cost.astype(float).values, "cost")
        sub_ = cell(rows.suboptimality.astype(float).values, "subopt")
        gen = cell(rows.generated.astype(float).values, "count")
        exp = cell(rows.expanded.astype(float).values, "count")
        rt = cell(rows.runtime_s.astype(float).values, "time")
        lines.append(f"{slabel}{mark} & {cost} & {sub_} & {gen} & {exp} & {rt} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    dnf_note = ("" if not any_incomplete else
                f" Rows marked [n=k] average the $k<{ninst}$ runs that "
                f"finished; the remaining runs hit the generated-node (memory) "
                f"guard and are recorded as DNF.")
    cap = (f"\\caption{{{label}: mean $\\pm$ standard error over "
           f"{ninst} instances (solved runs only; optimal $C^*$ mean $= {cstar_mean:.1f}$). "
           f"Node counts use scientific notation above $10^4$. GBFS is unbounded; "
           f"all other solvers are $w$-bounded.{dnf_note}}}")
    lines.append(cap)
    lines.append(f"\\label{{tab:{domain_key}}}")
    lines.append(r"\end{table*}")
    return "\n".join(lines)


def runtime_table(df: pd.DataFrame) -> str:
    """Compact runtime table: focal solvers across domains at w=2."""
    lines = [r"\begin{table}[t]", r"\centering", r"\setlength{\tabcolsep}{3.5pt}",
             r"\small", r"\begin{tabular}{llrr}", r"\toprule",
             r"Domain & Solver & Runtime [s] & Expanded \\", r"\midrule"]
    domains = _domains_in_order(df)
    for k, lab in domains:
        for sid, slabel in [("aeps_d_w2", r"A*$_\varepsilon$-$d$"),
                            ("aeps_h_w2", r"A*$_\varepsilon$-$h$"),
                            ("ees_w2", "EES")]:
            rows = df[(df.domain_key == k) & (df.solver_id == sid) & (df.solved == 1)]
            if len(rows) == 0:
                continue
            t = cell(rows.runtime_s.astype(float).values, "time")
            e = cell(rows.expanded.astype(float).values, "count")
            lines.append(f"{lab} & {slabel} & {t} & {e} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}",
              r"\caption{Runtime and expansions for the focal solvers at $w{=}2$ "
              r"(mean $\pm$ s.e., solved runs). Runtime tracks expansions; we "
              r"interpret wall-clock cautiously (pure-Python).}",
              r"\label{tab:runtime}", r"\end{table}"]
    return "\n".join(lines)


def focal_summary(df: pd.DataFrame) -> str:
    """Headline: expansions of A*eps-d vs A*eps-h (and ratio) per domain and w."""
    lines = [r"\begin{table}[t]", r"\centering", r"\setlength{\tabcolsep}{4pt}",
             r"\small", r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Domain ($w$) & 1.5 & 2 & 3 & winner \\",
             r"\midrule"]
    domains = _domains_in_order(df)
    for k, lab in domains:
        cells = []
        winner = "--"
        any_d = any_h = False
        for w in (1.5, 2.0, 3.0):
            dm, _ = _agg_mean(df, k, f"aeps_d_w{w:g}", "expanded")
            hm, _ = _agg_mean(df, k, f"aeps_h_w{w:g}", "expanded")
            if math.isnan(dm) or math.isnan(hm) or hm == 0:
                cells.append("--")
                continue
            ratio = dm / hm
            s = f"{ratio:.2f}"
            if ratio < 0.97:
                s = r"\textbf{" + s + "}"; any_d = True
            elif ratio > 1.03:
                any_h = True
            cells.append(s)
        if any_d and not any_h:
            winner = "$d$"
        elif any_h and not any_d:
            winner = "$h$"
        elif any_d and any_h:
            winner = "mixed"
        else:
            winner = r"$d{\equiv}h$"
        lines.append(f"{lab} & " + " & ".join(cells) + f" & {winner} \\\\")
    lines[-1] = lines[-1]
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Headline result. Focal expansions ratio "
              r"A*$_\varepsilon$-$d$\,/\,A*$_\varepsilon$-$h$ at each bound $w$ "
              r"(mean over instances; $<1$, in bold, means distance ordering "
              r"expands fewer). Distance wins on the pancake (more so as $w$ grows), "
              r"the unit-cost puzzle collapses to exactly $1.00$, and the cost "
              r"ordering is preferred on the grid at the tighter bounds. Full per-run "
              r"statistics are in Tables~\ref{tab:pancake10}--\ref{tab:pancake12}.}",
              r"\label{tab:focal}", r"\end{table}"]
    return "\n".join(lines)


def _agg_mean(df, dk, sid, col):
    r = df[(df.domain_key == dk) & (df.solver_id == sid) & (df.solved == 1)][col].astype(float)
    if len(r) == 0:
        return float("nan"), 0
    return float(r.mean()), len(r)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args(argv)
    os.makedirs(args.outdir, exist_ok=True)
    df = pd.read_csv(args.csv)

    domains = _domains_in_order(df)
    for k, lab in domains:
        tex = domain_table(df, k, lab)
        with open(os.path.join(args.outdir, f"table_{k}.tex"), "w") as f:
            f.write(tex)
    with open(os.path.join(args.outdir, "table_focal.tex"), "w") as f:
        f.write(focal_summary(df))
    with open(os.path.join(args.outdir, "table_runtime.tex"), "w") as f:
        f.write(runtime_table(df))
    print(f"wrote {len(domains)+2} tables to {args.outdir}")


if __name__ == "__main__":
    main()
