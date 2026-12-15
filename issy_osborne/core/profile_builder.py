from __future__ import annotations

"""
Initial profile builder.

This module generates the initial film-thickness profile h(x, 0).

The profile is built from several analytical regions. The only unknown profile
parameter is the minimum film thickness `hmin`. It is estimated automatically
using a local continuity criterion near the outlet transition.

Two spatial grids are intentionally separated:

1. internal grid
   Used only to determine `hmin` in a way that does not depend on the display
   interval.

2. display grid
   Used to return the final profile shown in the GUI and passed to the transient
   calculation.

This separation makes the computed physical profile less sensitive to the
chosen plotting interval.
"""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from issy_osborne.core.params import Params
from issy_osborne.core.results import Profile


# =============================================================================
# Elementary numerical functions
# =============================================================================

def hp(A: float, B: float, C: float, D: float, x):
    """Evaluate one analytical segment of the initial profile.

    Parameters
    ----------
    A:
        Reference thickness level, in meters.

    B:
        Amplitude coefficient, in meters.

    C:
        Horizontal scaling coefficient.

    D:
        Shape exponent.

    x:
        Dimensionless spatial coordinate.

    Returns
    -------
    float or ndarray
        Film thickness in nanometers.

    Notes
    -----
    The expression contains C/x. The point x = 0 is therefore handled
    explicitly. The limiting value of the inner branch is A.
    """
    x_arr = np.asarray(x, dtype=float)
    out = np.empty_like(x_arr, dtype=float)

    # Inner analytical expression.
    inner = np.abs(x_arr) < 1.5
    x_inner = x_arr[inner]

    out_inner = np.empty_like(x_inner, dtype=float)

    # Explicit limit at x = 0.
    zero = np.abs(x_inner) < 1e-15
    out_inner[zero] = A * 1e9

    # General inner expression.
    nonzero = ~zero
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        out_inner[nonzero] = (
            A + B / (1.0 + (C / x_inner[nonzero]) ** D)
        ) * 1e9

    out[inner] = out_inner

    # Outer tail expression.
    out[~inner] = (
        A + B * (np.abs(x_arr[~inner]) - 1.0) ** math.sqrt(3.0 / 2.0)
    ) * 1e9

    return out if out.ndim else float(out)


def line_fit_r2(x: np.ndarray, y: np.ndarray) -> float:
    """Return the coefficient of determination R² of a linear fit.

    This function is used as a local smoothness indicator. If the profile is
    almost linear in the tested interval, R² is close to 1.

    Non-finite values are ignored before fitting.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    ok = np.isfinite(x) & np.isfinite(y)
    x = x[ok]
    y = y[ok]

    if x.size < 2:
        return float("nan")

    a, b = np.polyfit(x, y, 1)
    yfit = a * x + b

    ss_res = float(np.sum((y - yfit) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))

    return 1.0 if ss_tot <= 0.0 else 1.0 - ss_res / ss_tot


# =============================================================================
# Internal data containers
# =============================================================================

@dataclass
class Constants:
    """Physical and geometrical constants used to build the profile."""

    # Reduced elastic modulus.
    Estar: float

    # Hertz contact radius, in micrometers.
    b: float

    # Central film thickness from the Hamrock-Dowson equation, in meters.
    hc: float

    # Minimum film thickness from the Hamrock-Dowson equation, in meters.
    hHDmin: float

    # Central film thickness from the Moes-Venner equation, in meters.
    hcen: float

    # Hertz pressure, in pascals.
    PH: float

    # Inlet reference location.
    X1: float

    # Minimum-thickness location.
    Xm: float


@dataclass
class Pieces:
    """Coefficients of the analytical profile segments.

    The profile is made of five analytical regions. Each region is defined by a
    set of coefficients A, B, C and D passed to `hp()`.
    """

    A1: float
    A2: float
    A4: float

    B1: float
    B2: float
    B3: float
    B4: float

    C1: float
    C2: float
    C3: float
    C4: float
    C5: float

    D1: float
    D2: float


# =============================================================================
# Main builder
# =============================================================================

class InitialProfileBuilder:
    """Build the initial profile h(x, 0).

    The builder follows this workflow:

    1. compute the physical constants;
    2. estimate hmin on an internal computational grid;
    3. rebuild the final profile on the display grid.

    The search for hmin is deliberately performed on an internal grid so that
    changing the plot interval does not change the optimized physical profile.
    """

    def __init__(self, params: Params):
        self.params = params

    # -------------------------------------------------------------------------
    # Physical quantities
    # -------------------------------------------------------------------------
    def constants(self) -> Constants:
        """Compute all physical constants needed by the profile model."""
        p = self.params

        # Reduced elastic modulus.
        Estar = 1e9 / (
            (1.0 - p.nubille**2) / p.ebille
            + (1.0 - p.nuplan**2) / p.eplan
        )

        # Hertz contact radius.
        b = (3.0 * p.fn * p.rb * 1e-3 / (4.0 * Estar)) ** (1.0 / 3.0) * 1e6

        # Dimensionless lubrication groups.
        U = 0.5 * p.u0 * 1e-3 * p.eta0 / (2.0 * Estar * p.rb * 1e-3)
        G = p.alpha * 1e-9 * 2.0 * Estar
        W = p.fn / (2.0 * Estar * (p.rb * 1e-3) ** 2)
        k = 1.0339

        # Hamrock-Dowson central film thickness.
        hc = (
            2.69
            * U**0.67
            * G**0.53
            * W**(-0.067)
            * (1.0 - 0.61 * math.exp(-0.73 * k))
        ) * p.rb * 1e-3

        # Hamrock-Dowson minimum film thickness.
        hHDmin = (
            3.63
            * U**0.68
            * G**0.49
            * W**(-0.073)
            * (1.0 - 0.61 * math.exp(-0.73 * k))
        ) * p.rb * 1e-3

        # Moes-Venner central film thickness.
        M = W * (2.0 * U) ** (-3.0 / 4.0)
        L = G * (2.0 * U) ** (1.0 / 4.0)
        rh = math.exp(1.0 - 6.0 / (L + 8.0))
        sh = 12.0 - 10.0 * math.exp(-M ** (-2.0))
        th = 1.0 - math.exp(-0.7 * M ** (1.0 / 22.0) * L**0.5)

        hcen = (
            (
                (
                    (1.56 * M ** (-0.055) * L**0.52 * th) ** rh
                    + (2.0 * M ** (-1.0 / 8.0)) ** rh
                )
                ** (sh / rh)
                + (47.3 * M ** (-2.0)) ** sh
            )
            ** (1.0 / sh)
        ) * p.rb * 1e-3 * (2.0 * U) ** 0.5

        # Hertz pressure.
        PH = p.fn / (math.pi * (b * 1e-6) ** 2)

        # Characteristic profile locations.
        X1 = -1.0
        Xm = -0.30393 * math.exp(-0.13147 * hHDmin * 1e9) + 0.92515

        return Constants(
            Estar=Estar,
            b=b,
            hc=hc,
            hHDmin=hHDmin,
            hcen=hcen,
            PH=PH,
            X1=X1,
            Xm=Xm,
        )

    # -------------------------------------------------------------------------
    # Analytical segment coefficients
    # -------------------------------------------------------------------------
    def pieces(self, hmin: float, c: Constants) -> Pieces:
        """Compute the coefficients of all analytical profile segments.

        The coefficients depend mainly on:
        - hcen: central film thickness;
        - hmin: unknown minimum film thickness;
        - Xm: position of the minimum film thickness.
        """
        p = self.params

        # Reference levels.
        A1 = c.hcen
        A2 = hmin
        A4 = c.hcen - hmin

        # Amplitude coefficients.
        B1 = 2.0 * p.rb * 1e-3 * (4.0 * c.PH / (math.pi * c.Estar)) ** 2
        B2 = math.pi * (c.hcen - hmin) / (2.0 + c.Xm)
        B3 = 7.0 * (c.hcen - hmin) / math.pi
        B4 = 10.0 * math.pi * (c.hcen - hmin)

        # Horizontal scaling coefficients.
        C1 = -math.pi / 2.0
        C2 = 2.0
        C3 = c.Xm - 2.0 * (math.pi / 3.0 + c.X1)
        C4 = math.pi / 3.0
        C5 = math.pi / 2.0

        # Shape exponents.
        D1 = 2.0 * math.pi
        D2 = -9.0 * math.pi

        return Pieces(A1, A2, A4, B1, B2, B3, B4, C1, C2, C3, C4, C5, D1, D2)

    # -------------------------------------------------------------------------
    # Spatial grids
    # -------------------------------------------------------------------------
    def internal_interval(self, c: Constants) -> float:
        """Return the computational interval used to determine hmin.

        The interval must contain every characteristic location involved in the
        continuity test and in the profile construction. It is intentionally
        independent of the display interval.
        """
        x_out = math.pi / (2.0 + c.Xm)

        landmarks = [
            0.0,
            c.Xm,
            c.X1,
            -c.X1,
            x_out,
            1.5,
            -1.5,
        ]

        return max(1.6, max(abs(x) for x in landmarks) + 0.15)

    def internal_grid(self, c: Constants) -> np.ndarray:
        """Build the internal grid used for hmin estimation.

        The number of points is linked to the user-selected profile size so that
        the computational cost remains consistent with the requested resolution.
        """
        n = max(501, int(self.params.np_points))
        r = self.internal_interval(c)

        # Same endpoint convention as the rest of the model:
        # x_i = r * (2*i/N - 1)
        return r * (2.0 * np.arange(n, dtype=float) / n - 1.0)

    def display_grid(self) -> np.ndarray:
        """Build the final grid returned to the application.

        This grid is controlled by the user display interval `Rdist`.
        """
        p = self.params
        return p.rdist * (
            2.0 * np.arange(int(p.np_points), dtype=float) / p.np_points - 1.0
        )

    # -------------------------------------------------------------------------
    # Piecewise profile construction
    # -------------------------------------------------------------------------
    def fill_profile(self, x: np.ndarray, hmin: float, c: Constants) -> np.ndarray:
        """Evaluate the complete initial profile on a given grid.

        The profile is filled sequentially by analytical regions:

        1. left inlet region;
        2. central approach region;
        3. minimum-thickness region;
        4. outlet transition region;
        5. outer outlet tail.

        The sequential structure is intentional because each region is valid
        only until the next characteristic boundary is reached.
        """
        x = np.asarray(x, dtype=float)
        n = len(x)
        h = np.full(n, np.nan, dtype=float)
        q = self.pieces(hmin, c)

        i = 0

        def put(value: float) -> None:
            """Store one profile value and advance the current index."""
            nonlocal i
            h[i] = value
            i += 1

        # Region 1: left side up to the center.
        while True:
            put(hp(q.A1, q.B1, q.C1, q.D1, x[i]))
            if not (i < n - 1 and x[i] <= 0.0):
                break

        # Region 2: central approach.
        limit_2 = c.Xm - 4.0 * (math.pi / 3.0 + c.X1)
        while True:
            put(hp(q.A1, q.B1, q.C2, q.D1, x[i]))
            if not (i < n - 1 and x[i] <= limit_2):
                break

        # Region 3: approach to the minimum film thickness.
        while True:
            put(hp(q.A2, q.B2, q.C3, q.D2, x[i]))
            if not (i < n - 1 and x[i] <= c.Xm):
                break

        # Region 4: outlet transition after the minimum.
        limit_4 = math.pi / (2.0 + c.Xm)
        while True:
            put(hp(q.A2, q.B3, q.C4, -q.D2, x[i]))
            if not (i < n - 1 and ((x[i] < -c.X1) or (x[i] <= limit_4))):
                break

        # Region 5: outer outlet tail.
        while i < n:
            put(hp(q.A4, q.B4, q.C5, q.D1, x[i]))

        return h

    # -------------------------------------------------------------------------
    # Minimum thickness search
    # -------------------------------------------------------------------------
    def continuity_r2(self, x: np.ndarray, h: np.ndarray, c: Constants) -> float:
        """Evaluate the local continuity score near the outlet transition.

        The tested location is:

            x_center = pi / (2 + Xm)

        A linear fit is performed in a small window around this point. A higher
        R² means the profile is locally closer to a straight line, which is used
        here as a smoothness indicator.
        """
        x_center = math.pi / (2.0 + c.Xm)

        # The test-window width is tied to the internal interval, not to the
        # display interval. This avoids changing hmin when only the plot range
        # is changed.
        half_width = self.internal_interval(c) / 50.0

        mask = (x >= x_center - half_width) & (x <= x_center + half_width)
        return line_fit_r2(x[mask], h[mask])

    def find_hmin(self, c: Constants) -> tuple[float, dict[str, Any]]:
        """Find the minimum film thickness hmin.

        The search starts from hmin = 0 and increases it by:

            h_step = Ctest / Np

        expressed as a fraction of hcen.

        The search stops when the local continuity score stops improving.
        """
        p = self.params

        if p.ctest <= 0:
            raise ValueError("Continuity test step must be strictly positive.")

        x_int = self.internal_grid(c)

        # Relative search step.
        hpas = p.ctest / p.np_points

        hmin = 0.0
        previous_r2 = None
        last_delta = 1.0
        iterations = 0

        hmin_used = 0.0
        last_r2 = float("nan")

        while hmin < c.hcen:
            h = self.fill_profile(x_int, hmin, c)
            r2 = self.continuity_r2(x_int, h, c)

            if previous_r2 is None:
                last_delta = 1.0
            else:
                last_delta = r2 - previous_r2

            if last_delta < 0.0:
                break

            hmin_used = hmin
            previous_r2 = r2
            last_r2 = r2

            iterations += 1
            hmin = c.hcen * iterations * hpas

            # Safety guard against numerical cases where the score never
            # decreases.
            if iterations > int(p.np_points) + 5:
                break

        info = {
            "continuity_mode": "r2_internal_grid",
            "continuity_step": hpas,
            "continuity_iterations": iterations,
            "continuity_last_r2": last_r2,
            "continuity_last_delta": last_delta,
            "profile_internal_interval": self.internal_interval(c),
            "profile_internal_points": len(x_int),
        }

        return hmin_used, info

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------
    def build(self) -> Profile:
        """Build and return the initial profile."""
        p = self.params

        if int(p.np_points) < 10:
            raise ValueError("Size(points) must be >= 10.")

        # Physical constants.
        c = self.constants()

        # Estimate hmin on the internal computational grid.
        hmin, search_info = self.find_hmin(c)

        # Rebuild the final profile on the display grid.
        x = self.display_grid()
        h = self.fill_profile(x, hmin, c)

        # Basic profile validation.
        finite = np.isfinite(h)
        warnings: list[str] = []

        if not np.all(finite):
            warnings.append("initial profile contains non-finite values")

        if np.any(h[finite] <= 0.0):
            warnings.append("initial profile contains zero or negative thickness values")

        # Store secondary values for display, export and downstream models.
        derived: dict[str, Any] = {
            "Estar": c.Estar,
            "b": c.b,
            "hc": c.hc,
            "hHDmin": c.hHDmin,
            "hcen": c.hcen,
            "hmin": hmin,
            "PH": c.PH,
            "Xm": c.Xm,
            "X1": c.X1,
            "profile_builder": "clean_interval_independent",
            "profile_warnings": warnings,
            **search_info,
        }

        return Profile(x=x, h=h, derived=derived)
