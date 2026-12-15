from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Results:
    """Transient calculation results."""

    dx: np.ndarray
    hu0: np.ndarray
    temps: np.ndarray
    velocity: np.ndarray
    dimensionless_velocity: np.ndarray
    profiles: np.ndarray
    center_thickness: np.ndarray
    branch_counts: dict[str, int] = field(default_factory=dict)


@dataclass
class Profile:
    """Profil initial h(x,0)."""

    x: np.ndarray
    h: np.ndarray
    derived: dict[str, Any] = field(default_factory=dict)
