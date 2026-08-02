"""Online single-step error model for EES inadmissible estimates.

EES (Thayer & Ruml 2011) orders nodes with *inadmissible* estimates of the
cost-to-go (h-hat) and distance-to-go (d-hat).  Following Thayer & Ruml (2009,
2011) we obtain them from the admissible h and the distance estimate d by
learning the average *single-step error* online:

    e_h  =  mean over expansions of [ c(n, bc) + h(bc) - h(n) ]
    e_d  =  mean over expansions of [ 1 + d(bc) - d(n) ]

where ``bc`` is the successor of n that minimises the corrected f-hat.  The
corrected estimates assume the per-step error persists over the (corrected)
number of remaining steps:

    d_hat(n) = d(n) / (1 - e_d)                 (geometric correction)
    h_hat(n) = h(n) + d_hat(n) * e_h
    f_hat(n) = g(n) + h_hat(n)

We clamp the running means to be non-negative and clamp the d-hat denominator
away from zero for numerical stability.  These corrections affect *efficiency*
only; the suboptimality bound of EES rests on the admissible f-list, not on
h-hat/d-hat (see report, Methodology).
"""
from __future__ import annotations

from typing import List, Tuple


class OnlineErrorModel:
    def __init__(self, denom_floor: float = 1e-3):
        self._sum_h = 0.0
        self._sum_d = 0.0
        self._n = 0
        self._floor = denom_floor

    @property
    def e_h(self) -> float:
        return max(0.0, self._sum_h / self._n) if self._n else 0.0

    @property
    def e_d(self) -> float:
        # clamp into [0, 1 - floor] so the geometric correction stays positive
        if not self._n:
            return 0.0
        e = self._sum_d / self._n
        if e < 0.0:
            e = 0.0
        if e > 1.0 - self._floor:
            e = 1.0 - self._floor
        return e

    def d_hat(self, d: float) -> float:
        return d / (1.0 - self.e_d)

    def h_hat(self, h: float, d: float) -> float:
        return h + self.d_hat(d) * self.e_h

    def f_hat(self, g: float, h: float, d: float) -> float:
        return g + self.h_hat(h, d)

    def observe(self, parent_h: float, parent_d: float,
                children: List[Tuple[float, float, float]]) -> None:
        """Update the model from one expansion.

        ``children`` is a list of ``(h_child, d_child, step_cost)``.  The "best
        child" is the one minimising ``step_cost + h_hat(child)`` under the
        current model.
        """
        if not children:
            return
        bc = min(children, key=lambda c: c[2] + self.h_hat(c[0], c[1]))
        ch, cd, cc = bc
        self._sum_h += (cc + ch - parent_h)
        self._sum_d += (1.0 + cd - parent_d)
        self._n += 1
