from __future__ import annotations

import numpy as np


class WaveInterpolator:
    """Interpolation of a tabulated quantity as a function of the physical coordinate X."""

    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = np.asarray(x, dtype=float)
        self.y = np.asarray(y, dtype=float)

    def __call__(self, xp: float, *, outside="clamp") -> float:
        xp = float(xp)
        if not np.isfinite(xp) or xp < float(self.x[0]) or xp > float(self.x[-1]):
            if outside == "clamp":
                return float(np.interp(xp, self.x, self.y, left=self.y[0], right=self.y[-1]))
            return float("nan")
        return float(np.interp(xp, self.x, self.y))


def interp_wave(x: np.ndarray, y: np.ndarray, xp: float, *, outside=np.nan) -> float:
    """Convenience method for evaluating the interpolated quantity at xp."""
    return WaveInterpolator(x, y)(xp, outside=outside)
