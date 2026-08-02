"""Generate figures (vector PDF) from the real results CSV.

fig_dh_ratio.pdf       : headline -- the A*eps d/h expansion ratio vs w per
                         domain (ratio<1 means d expands fewer; =1 is the
                         unit-cost collapse).
fig_expansions.pdf     : expansions vs w for WA*, A*eps-d, A*eps-h, EES, one
                         panel per domain (log scale), with GBFS as a reference.
fig_subopt.pdf         : achieved suboptimality (cost/C*) vs w, showing bounded
                         solvers stay under the w line while GBFS does not.
"""
from __future__ import annotations

import argparse
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

WEIGHTS = [1.5, 2.0, 3.0]
DOMAIN_ORDER = ["pancake10", "pancake11", "pancake12", "tiles30", "grid25"]


def _agg(df, dk, sid, col):
    r = df[(df.domain_key == dk) & (df.solver_id == sid) & (df.solved == 1)][col].astype(float)
    if len(r) == 0:
        return float("nan"), 0.0
    m = float(r.mean())
    se = float(r.std(ddof=1) / math.sqrt(len(r))) if len(r) > 1 else 0.0
    return m, se


def fig_dh_ratio(df, outdir):
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    labels = {"pancake10": "Pancake N=10", "pancake11": "Pancake N=11",
              "pancake12": "Pancake N=12",
              "tiles30": "15-Puzzle (unit)", "grid25": "Grid 25x25"}
    markers = {"pancake10": "o", "pancake11": "s", "pancake12": "v",
               "tiles30": "^", "grid25": "D"}
    for dk in DOMAIN_ORDER:
        if dk not in df.domain_key.values:
            continue
        ys = []
        for w in WEIGHTS:
            dm, _ = _agg(df, dk, f"aeps_d_w{w:g}", "expanded")
            hm, _ = _agg(df, dk, f"aeps_h_w{w:g}", "expanded")
            ys.append(dm / hm if hm else float("nan"))
        ax.plot(WEIGHTS, ys, marker=markers[dk], label=labels.get(dk, dk), linewidth=1.6, markersize=5)
    ax.axhline(1.0, color="grey", linestyle="--", linewidth=1.0)
    ax.set_xlabel("suboptimality bound $w = 1+\\varepsilon$")
    ax.set_ylabel(r"expansions ratio  A*$_\varepsilon$-$d$ / A*$_\varepsilon$-$h$")
    ax.set_xticks(WEIGHTS)
    ax.set_yscale("log")
    ax.legend(fontsize=6.5, frameon=False, loc="lower left")
    ax.set_title("d-ordering vs h-ordering (focal)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    p = os.path.join(outdir, "fig_dh_ratio.pdf")
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return p


def fig_expansions(df, outdir):
    present = [d for d in DOMAIN_ORDER if d in df.domain_key.values]
    n = len(present)
    ncols = 2 if n <= 4 else 3
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.5 * ncols, 2.6 * nrows))
    axes = np.atleast_1d(axes).flatten()
    series = [("wastar", "WA*", "o"), ("aeps_d", r"A*$_\varepsilon$-$d$", "s"),
              ("aeps_h", r"A*$_\varepsilon$-$h$", "^"), ("ees", "EES", "D")]
    for i, dk in enumerate(present):
        ax = axes[i]
        lab = df[df.domain_key == dk].domain_label.iloc[0]
        for base, slab, mk in series:
            ms, es = [], []
            for w in WEIGHTS:
                sid = {"wastar": f"wastar_w{w:g}", "aeps_d": f"aeps_d_w{w:g}",
                       "aeps_h": f"aeps_h_w{w:g}", "ees": f"ees_w{w:g}"}[base]
                m, se = _agg(df, dk, sid, "expanded")
                ms.append(m); es.append(se)
            ax.errorbar(WEIGHTS, ms, yerr=es, marker=mk, label=slab, capsize=2, linewidth=1.4, markersize=4)
        gm, _ = _agg(df, dk, "gbfs", "expanded")
        if not math.isnan(gm):
            ax.axhline(gm, color="grey", linestyle=":", linewidth=1.0)
            ax.text(WEIGHTS[-1], gm, " GBFS", fontsize=6, color="grey", va="bottom", ha="right")
        ax.set_yscale("log")
        ax.set_title(lab, fontsize=8)
        ax.set_xlabel("$w$", fontsize=8)
        ax.set_ylabel("nodes expanded", fontsize=8)
        ax.set_xticks(WEIGHTS)
        ax.tick_params(labelsize=7)
        ax.grid(True, which="both", alpha=0.25)
        if i == 0:
            ax.legend(fontsize=6.5, frameon=False)
    for j in range(len(present), len(axes)):
        axes[j].axis("off")
    fig.tight_layout()
    p = os.path.join(outdir, "fig_expansions.pdf")
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return p


def fig_subopt(df, outdir):
    present = [d for d in DOMAIN_ORDER if d in df.domain_key.values]
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    # show achieved suboptimality of A*eps-d vs the w line, plus GBFS, on pancake10
    dk = "pancake10" if "pancake10" in present else present[0]
    for base, slab, mk in [("wastar", "WA*", "o"), ("aeps_d", r"A*$_\varepsilon$-$d$", "s"),
                           ("ees", "EES", "D")]:
        ys, es = [], []
        for w in WEIGHTS:
            sid = {"wastar": f"wastar_w{w:g}", "aeps_d": f"aeps_d_w{w:g}", "ees": f"ees_w{w:g}"}[base]
            m, se = _agg(df, dk, sid, "suboptimality")
            ys.append(m); es.append(se)
        ax.errorbar(WEIGHTS, ys, yerr=es, marker=mk, label=slab, capsize=2, linewidth=1.4, markersize=4)
    gm, gse = _agg(df, dk, "gbfs", "suboptimality")
    if not math.isnan(gm):
        ax.axhline(gm, color="crimson", linestyle=":", linewidth=1.2)
        ax.text(WEIGHTS[0], gm, f" GBFS={gm:.2f}", fontsize=6, color="crimson", va="bottom")
    ax.plot(WEIGHTS, WEIGHTS, color="grey", linestyle="--", linewidth=1.0, label="$w$ (bound)")
    ax.set_xlabel("suboptimality bound $w$")
    ax.set_ylabel("achieved suboptimality  cost/$C^*$")
    ax.set_xticks(WEIGHTS)
    ax.set_title(f"Solution quality ({df[df.domain_key==dk].domain_label.iloc[0]})", fontsize=8)
    ax.legend(fontsize=6.5, frameon=False)
    ax.tick_params(labelsize=7)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    p = os.path.join(outdir, "fig_subopt.pdf")
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return p


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args(argv)
    os.makedirs(args.outdir, exist_ok=True)
    df = pd.read_csv(args.csv)
    p1 = fig_dh_ratio(df, args.outdir)
    p2 = fig_expansions(df, args.outdir)
    p3 = fig_subopt(df, args.outdir)
    print("wrote:", p1, p2, p3, sep="\n  ")


if __name__ == "__main__":
    main()
