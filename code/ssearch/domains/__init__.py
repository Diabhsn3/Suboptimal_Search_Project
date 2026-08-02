"""Search domains for the study.

* ``WeightedPancake`` : non-unit cost (a prefix reversal of the top k pancakes
  costs the size of the largest disc moved).  This is the *main* domain, where
  the cost-to-go h (weighted GAP) and the distance-to-go d (GAP count) diverge.
* ``FifteenPuzzle``   : unit cost (the control).  Here h = d = Manhattan, so the
  focal orderings by d and by h must coincide.
* ``WeightedGrid``    : non-unit cost terrain.  A second divergence domain; h is
  an admissible, non-Manhattan-proportional cost-to-go (obstacle-free terrain
  Dijkstra) and d is Manhattan steps.
"""
from .pancake import WeightedPancake
from .tiles import FifteenPuzzle
from .grid import WeightedGrid

__all__ = ["WeightedPancake", "FifteenPuzzle", "WeightedGrid"]
