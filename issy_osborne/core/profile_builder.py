from __future__ import annotations

"""Analytical initial profile builder for IssyOsborne.

Five sigmoid regions with local C2 transitions, followed by C1 Crook/Hertz
extensions. The hmin construction parameter is determined analytically.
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

def hp(A: float, B: float, C: float, D: float, x,
       b: float, rb: float, hcen: float):
    """One profile segment. A, B, hcen: m; b: µm; rb: mm. Output: nm."""
    r = np.abs(np.asarray(x, dtype=float))
    h = np.full_like(r, np.nan, dtype=float)
    z1, z2 = 1.464416486, 3.0

    # 1. Sigmoid
    m = r < z1
    with np.errstate(divide="ignore", over="ignore"):
        h[m] = A + B / (1.0 + (abs(C) / r[m]) ** D)
    h[r == 0] = A if D > 0 else A + B if D < 0 else A + B / 2

    # 2. Crook: exact matching of value and first derivative
    S = 1.0 / (1.0 + (abs(C) / z1) ** D)
    Bc = B * D * S * (1.0 - S) / (1.5 * z1 * math.sqrt(z1 - 1.0))
    Ac = A + B * S - Bc * (z1 - 1.0) ** 1.5

    m = (r >= z1) & (r < z2)
    h[m] = Ac + Bc * (r[m] - 1.0) ** 1.5

    # 3. Hertz: exact matching of value and first derivative
    m = r >= z2
    if np.any(m):
        K = (b * 1e-6) ** 2 / (math.pi * rb * 1e-3)

        def g(r):
            return K * ((r**2 - 2.0) * np.arccos(1.0 / r)
                        + np.sqrt(r**2 - 1.0))

        g0 = g(z2)
        A2 = Ac + Bc * (z2 - 1.0) ** 1.5 - hcen - g0
        B2 = (1.5 * z2 * Bc * math.sqrt(z2 - 1.0)
              - 2.0 * g0 - 4.0 * K * math.acos(1.0 / z2))
        u = z2 / r[m]
        h[m] = hcen + g(r[m]) + u * (A2 + (A2 + B2) * (1.0 - u))

    h *= 1e9
    return float(h) if h.ndim == 0 else h


def hp_blend(x, x0, w, h_left, h_right):
    """Quintic transition, matching values and first two derivatives at edges."""
    t = np.clip((x - x0 + w) / (2.0 * w), 0.0, 1.0)
    T = t**3 * (10.0 - 15.0 * t + 6.0 * t**2)
    return (1.0 - T) * h_left + T * h_right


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
    """Build h(x, 0) analytically, independently of display discretization."""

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
        # Equality of sigmoid heights at Xm.
        C3 = c.Xm * (
            math.pi**2 / (7.0 * (2.0 + c.Xm))
            * (1.0 + (math.pi / (3.0 * c.Xm)) ** (9.0 * math.pi)) - 1.0
        ) ** (-1.0 / (9.0 * math.pi))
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
        """Return the interval retained for optional continuity diagnostics.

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
        """Build the internal grid retained for continuity diagnostics.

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
        """Vectorized equivalent of Igor hpProfil; no discrete smoothing."""
        x = np.asarray(x, dtype=float)
        h = np.full_like(x, np.nan, dtype=float)
        q = self.pieces(hmin, c)

        xa = c.Xm - 4.0 * (math.pi / 3.0 + c.X1)
        xr = math.pi / (2.0 + c.Xm)
        w = (math.pi / 3.0 + c.X1) / 2.0

        def f1(z): return hp(q.A1, q.B1, q.C1, q.D1, z, c.b, self.params.rb, c.hcen)
        def f2(z): return hp(q.A1, q.B1, q.C2, q.D1, z, c.b, self.params.rb, c.hcen)
        def f3(z): return hp(q.A2, q.B2, q.C3, q.D2, z, c.b, self.params.rb, c.hcen)
        def f4(z): return hp(q.A2, q.B3, q.C4, -q.D2, z, c.b, self.params.rb, c.hcen)
        def f5(z): return hp(q.A4, q.B4, q.C5, q.D1, z, c.b, self.params.rb, c.hcen)

        # Original sigmoid regions.
        m = x <= 0.0
        h[m] = f1(x[m])
        m = (x > 0.0) & (x < xa - w)
        h[m] = f2(x[m])
        m = (x > xa + w) & (x < c.Xm - w)
        h[m] = f3(x[m])
        m = (x > c.Xm + w) & (x < xr - w)
        h[m] = f4(x[m])
        m = x > xr + w
        h[m] = f5(x[m])

        # Three local C2 transitions.
        for x0, left, right in ((xa, f2, f3), (c.Xm, f3, f4), (xr, f4, f5)):
            m = (x >= x0 - w) & (x <= x0 + w)
            z = x[m]
            h[m] = hp_blend(z, x0, w, left(z), right(z))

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
        """Determine the sigmoid construction level by h4(Xr) = h5(Xr)."""
        xr = math.pi / (2.0 + c.Xm)
        S4 = 1.0 / (1.0 + (math.pi / (3.0 * xr)) ** (9.0 * math.pi))
        S5 = 1.0 / (1.0 + (math.pi / (2.0 * xr)) ** (2.0 * math.pi))
        Q = 1.0 + 10.0 * math.pi * S5 - 7.0 / math.pi * S4
        hmin = c.hcen * Q / (1.0 + Q)

        # Optional diagnostic, retained for compatibility; no optimization.
        x_int = self.internal_grid(c)
        h_int = self.fill_profile(x_int, hmin, c)
        info = {
            "continuity_mode": "analytical",
            "continuity_step": 0.0,
            "continuity_iterations": 0,
            "continuity_last_r2": self.continuity_r2(x_int, h_int, c),
            "continuity_last_delta": float("nan"),
            "profile_internal_interval": self.internal_interval(c),
            "profile_internal_points": len(x_int),
        }
        return hmin, info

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

        # Determine hmin analytically (no iterative search).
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
            "profile_builder": "analytical_c1_crook_hertz",
            "hmin_real": float(np.min(h[finite])) * 1e-9 if np.any(finite) else float("nan"),
            "profile_warnings": warnings,
            **search_info,
        }

        return Profile(x=x, h=h, derived=derived)
