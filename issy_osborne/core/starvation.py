from __future__ import annotations

import math

from issy_osborne.core.params import Params


class StarvationModel:
    """Starvation coefficient caluclation."""

    def __init__(self, params: Params, derived: dict):
        self.params = params
        self.derived = derived

    def gamma(self, v: float) -> float:
        p = self.params
        estar = self.derived["Estar"]
        u = 0.5 * v * p.eta0 / (2 * estar * p.rb * 1e-3)
        g = p.alpha * 1e-9 * 2 * estar
        w = p.fn / (2 * estar * (p.rb * 1e-3) ** 2)
        k = 1.0339
        hc = (2.69 * u**0.67 * g**0.53 * w**(-0.067) * (1 - 0.61 * math.exp(-0.73 * k))) * p.rb * 1e-3
        return 8.1836e6 * hc
