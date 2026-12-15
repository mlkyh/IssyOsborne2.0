from __future__ import annotations

import math

import numpy as np


def round_last_decimal_to_even(x: float) -> float:
    """Round the last decimal digit to the next even integer."""
    if x == 0 or not math.isfinite(x):
        return x
    i = 0
    while i < 12 and abs(10**i * x - math.floor(10**i * x)) > 1e-12:
        i += 1
    scaled = round(10**i * x)
    return x if scaled % 2 == 0 else (scaled + 1) / (10**i)


def automatic_time_step(tau: float) -> float:
    """Automatically compute the time step Δt from τ using 20 equally spaced intervals."""
    if tau <= 0:
        raise ValueError("τ doit être strictement positif pour calculer Δt automatiquement.")
    return round_last_decimal_to_even(tau / 20.0)


def triangular_signal(t, tau: float, amplitude: float):
    """Generate a triangular waveform with period 2τ and a prescribed amplitude."""
    t_arr = np.asarray(t, dtype=float)
    n_to = np.floor(t_arr / (2 * tau))
    return ((-1.0) ** (n_to - 1.0)) * amplitude * (t_arr / tau - 2 * n_to - 1.0)


def sign_value(x: float) -> float:
    """Return the numerical sign of a value: -1, 0 or 1."""
    x = float(x)
    if x > 0:
        return 1.0
    if x < 0:
        return -1.0
    return 0.0


def strict_sqrt(x: float, context: str = "", tol: float = 1e-12) -> float:
    """Compute a square root, allowing only tiny negative values caused by round-off noise."""
    x = float(x)
    if not math.isfinite(x):
        raise RuntimeError(f"sqrt domain error: argument non fini {x!r}. {context}")
    if x < -tol:
        raise RuntimeError(f"sqrt domain error: argument={x:.17g}. {context}")
    return math.sqrt(0.0 if x < 0.0 else x)


def pow_three_quarters_positive(base: float) -> float:
    """Compute base raised to the power 3/4 for positive bases, otherwise return NaN."""
    try:
        b = float(base)
    except Exception:
        return float("nan")
    if not math.isfinite(b) or b <= 0.0:
        return float("nan")
    return b ** 0.75
