from __future__ import annotations

import math

import numpy as np
from scipy.special import erfc, erfi

from issy_osborne.core.params import Params
from issy_osborne.core.results import Profile, Results
from issy_osborne.core.starvation import StarvationModel
from issy_osborne.utils.interpolation import WaveInterpolator
from issy_osborne.utils.math_utils import (
    automatic_time_step,
    pow_three_quarters_positive,
    sign_value,
    strict_sqrt,
    triangular_signal,
)


class TransientEHLModel:
    """Compute the transient film thickness h(x, t).

    The model evolves an initial film profile under a reciprocating sliding
    motion. The computation is split into physical phases: first deceleration,
    starvation correction, later deceleration phases, and acceleration phases.

    Important implementation idea
    -----------------------------
    NumPy arrays store values only. They do not carry their own physical x-axis.
    Therefore `wave_x` stores the coordinate axis associated with `hu0`,
    `htemp`, and `h`. Every evaluation h(x) must be done through
    `WaveInterpolator(wave_x, values)`.
    """

    def __init__(self, params: Params):
        self.params = params
        self.derived: dict = {}
        
    def run(self, profile: Profile) -> Results:
        """Run the transient calculation from an initial film profile."""
        p = self.params

        # ------------------------------------------------------------------
        # 1. Motion parameters
        # ------------------------------------------------------------------
        if p.frequency_mode:
            # In frequency mode, velocity amplitude comes from the imposed
            # sinusoidal displacement x(t) = delta * sin(2*pi*f*t).
            p.u0 = 2 * math.pi * p.freq * p.delta
            p.tau = 1 / (4 * p.freq)
        else:
            # Otherwise, infer the equivalent frequency from u0 and delta.
            p.freq = p.u0 / (2 * math.pi * p.delta) if p.delta else 0.0

        # Automatic time step: 20 steps per acceleration/deceleration branch.
        if p.auto_timestep:
            p.deltat = automatic_time_step(p.tau)

        # ------------------------------------------------------------------
        # 2. Initial profile preparation
        # ------------------------------------------------------------------
        dx_raw = profile.x
        hu0_raw = profile.h
        derived = dict(profile.derived)

        # Keep only the symmetric part of the initial spatial domain.
        minspread = min(abs(np.nanmin(dx_raw)), np.nanmax(dx_raw))

        # Remove left-side points outside the symmetric interval.
        left = 0
        while left + 1 < len(dx_raw):
            left += 1
            if dx_raw[left] >= -minspread:
                break

        dx = dx_raw[left:].copy()
        hu0 = hu0_raw[left:].copy()

        # Remove right-side points outside the symmetric interval.
        right = len(dx) - 1
        while right - 1 >= 0:
            right -= 1
            if dx[right] <= minspread:
                break

        # Keep at least two points to avoid degenerate interpolation.
        right = max(2, right)
        dx = dx[:right].copy()
        hu0 = hu0[:right].copy()
        npnt = len(dx)

        # Coordinate axis used for all profile evaluations h(x).
        wave_x = np.linspace(-minspread, minspread, npnt)

        # ------------------------------------------------------------------
        # 3. Time grid and imposed velocity
        # ------------------------------------------------------------------
        nt = int(math.floor(p.ntau * (p.tau / p.deltat) + 1))
        temps = np.arange(nt) * p.deltat
        velocity = triangular_signal(temps, p.tau, p.u0)
        sx_values = velocity / p.u0

        # Shifted velocity used in the starvation law.
        temps_shifted = temps + 0.8 * p.tau
        shifted_velocity = triangular_signal(temps_shifted, p.tau, p.u0)

        # Main arrays.
        h = np.full(npnt, np.nan)
        htemp = h.copy()
        profiles = np.full((max(nt - 1, 1), npnt), np.nan)
        center_thickness = np.full(nt, np.nan)

        # ------------------------------------------------------------------
        # 4. Dimensionless groups and model parameters
        # ------------------------------------------------------------------
        b = derived["b"]
        ph = p.fn / (math.pi * (b * 1e-6) ** 2)
        rho_p = (0.5910e9 + 1.346 * ph) / (0.5910e9 + ph)

        nh = (
            p.eta0 * p.u0 * 1e-3 / (ph * p.rstar * 1e-9)
            if p.hersey_rstar
            else p.eta0 * p.freq / ph
        )
        nh_limit = 0.01 if p.hersey_rstar else 4.8e-8

        # Minimum location of the initial profile.
        xm = wave_x[int(np.nanargmin(hu0))]
        x1 = -1.0

        # Distance travelled during one acceleration/deceleration branch,
        # normalized by the Hertz contact radius.
        sigma = p.tau * p.u0 * 1e-3 / (b * 1e-6)

        # Sliding amplitude normalized by the Hertz contact radius.
        cof = p.delta * 1e-3 / (b * 1e-6)

        # Threshold for large-sigma asymptotic expressions.
        sig_lim = 1200.0

        # Auxiliary thickness scale used in later deceleration phases.
        hteg = max(float(np.nanmax(hu0)), 1e-30)

        # Starvation multiplier.
        ks = 1.0

        # Interpolator for the initial profile.
        hu = WaveInterpolator(wave_x, hu0)

        # Diagnostic counters.
        branch_counts = {
            "first_decel": 0,
            "starvation": 0,
            "decel": 0,
            "accel": 0,
            "nan_outputs": 0,
        }

        starvation = StarvationModel(p, derived)
        stemp_global = 0.0
        eps_phase = 1e-9 * p.tau
        # ------------------------------------------------------------------
        # 5. Time integration
        # ------------------------------------------------------------------
        for n in range(nt - 1):
            sx = float(sx_values[n])
            sg = sign_value(sx)
            ht = WaveInterpolator(wave_x, htemp)
            
            phase = int(math.floor((temps[n] + eps_phase) / p.tau))
            is_first_decel = temps[n] <= p.tau + eps_phase
            is_decel = temps[n] > p.tau + eps_phase and phase % 2 == 0
            is_accel = temps[n] >= p.tau - eps_phase and phase % 2 == 1
            
            # ==============================================================
            # 5.1 First deceleration
            # ==============================================================
            if is_first_decel:
                branch_counts["first_decel"] += 1

                for j, x in enumerate(dx):
                    if x - x1 - sigma * (1 - sx**2) / 2 >= 0:
                        h[j] = hu(x)
                    else:
                        if x < x1:
                            stemp_global = strict_sqrt(
                                sx**2,
                                f"n={n}, j={j}, x={x}, first_decel_abs",
                            )
                        else:
                            stemp_global = strict_sqrt(
                                sx**2 - 2 * (x1 - x) / sigma,
                                f"n={n}, j={j}, x={x}, first_decel",
                            )

                    if sigma > sig_lim:
                        h[j] = hu0[j] * stemp_global ** 0.75
                    else:
                        den = math.exp(-sigma / 3) + math.sqrt(sigma * math.pi / 3) * (
                            -erfc(math.sqrt(sigma / 3))
                            + erfc(stemp_global * math.sqrt(sigma / 3))
                        )
                        h[j] = (
                            hu0[j]
                            * math.exp(-sigma * stemp_global**2 / 4)
                            / pow_three_quarters_positive(den)
                        )

                htemp = h.copy()
                ht = WaveInterpolator(wave_x, htemp)

            # ==============================================================
            # 5.2 Starvation correction
            # ==============================================================
            if p.starv_on:
                h0 = max(ht(0), p.hzero)

                inlet_ratio = ht(sg * x1) / (rho_p * h0)
                wake_ratio = ht(-sg * xm) / (rho_p * h0)

                if nh > nh_limit:
                     gam = max(starvation.gamma(abs(shifted_velocity[n]) * 1e-3), 1e-12)

                     if temps[n] >= p.tau and int(math.floor(temps[n] / p.tau)) % 2 == 1:
                         ks = inlet_ratio / (1.0 + wake_ratio**gam) ** (1.0 / gam) + 0.3
                     else:
                         ks = inlet_ratio / (1.0 + wake_ratio**gam) ** (1.0 / gam) + 0.38

                     branch_counts["starvation"] += 1

                else:
                    if temps[n] >= p.tau and int(math.floor(temps[n] / p.tau)) % 2 == 1:
                        gam = max(starvation.gamma(p.u0 * 1e-3), 1e-12)
                        ks = inlet_ratio / (1.0 + wake_ratio**gam) ** (1.0 / gam)
                        branch_counts["starvation"] += 1

            # ==============================================================
            # 5.3 Later deceleration phases
            # ==============================================================
            
            if is_decel:
                branch_counts["decel"] += 1

                for j, x in enumerate(dx):
                    u = j if sx >= 0 else npnt - 1 - j

                    if (
                        x + xm - cof * (1 - sx**2) / 2 > cof / 2
                        and x - xm - cof * (1 - sx**2) / 2 < -cof / 2
                    ):
                        h[u] = p.hzero

                    elif x - xm - sigma * (1 - sx**2) / 4 < -sigma / 4 or cof > 2:
                        stemp = (
                            abs(sx)
                            if x < x1
                            else strict_sqrt(
                                sx**2 + 2 * (-x1 + x) / sigma,
                                f"n={n}, j={j}, x={x}, decel",
                            )
                        )

                        if sigma > sig_lim:
                            h[u] = ks * hu0[j] * stemp ** 0.75
                        else:
                            base = (
                                (hu(-xm) / max(hteg, 1e-300)) ** (4 / 3)
                                * math.exp(-sigma / 3)
                            )
                            base += math.sqrt(sigma * math.pi / 3) * (
                                -erfc(math.sqrt(sigma / 3))
                                + erfc(stemp * math.sqrt(sigma / 3))
                            )
                            h[u] = (
                                ks
                                * hu0[j]
                                * math.exp(-sigma * stemp**2 / 4)
                                / pow_three_quarters_positive(base)
                            )

                htemp = h.copy()

            # ==============================================================
            # 5.4 Acceleration phases
            # ==============================================================
            if is_accel:
                branch_counts["accel"] += 1
                ht = WaveInterpolator(wave_x, htemp)

                for j, x in enumerate(dx):
                    u = j if sx > 0 else npnt - 1 - j

                    if (
                        cof < 2
                        and x - xm - cof * sx**2 / 2 < -cof
                        and x + xm - cof * sx**2 / 2 > 0
                    ):
                        h[u] = p.hzero

                    elif x - x1 - sigma * sx**2 / 2 >= 0:
                        if sigma >= 4 or x + xm - sigma * sx**2 / 4 <= 0:
                            if x >= xm:
                                if abs(sx) <= 1.6 * sigma ** (-0.8) + 0.08:
                                    h[u] = ht(sg * x)
                                else:
                                    if abs(sx) > strict_sqrt(
                                        4.0 * xm / sigma,
                                        f"n={n}, j={j}, x={x}, accel_threshold",
                                    ):
                                        stemp = -strict_sqrt(
                                            sx**2 - 4.0 * xm / sigma,
                                            f"n={n}, j={j}, x={x}, accel_outlet",
                                        )
                                        base = (
                                            (ks * hu(xm) / ht(-sg * xm)) ** (4.0 / 3.0)
                                            - math.sqrt(sigma * math.pi / 3.0)
                                            * erfi(stemp * math.sqrt(sigma / 3.0))
                                        )
                                    else:
                                        stemp = -strict_sqrt(
                                            sx**2 + 2.0 * (x + x1) / sigma,
                                            f"n={n}, j={j}, x={x}, accel_connection",
                                        )
                                        base = (
                                            (ks * hu(-x1) / ht(sg * xm)) ** (4.0 / 3.0)
                                            - math.sqrt(sigma * math.pi / 3.0)
                                            * erfi(stemp * math.sqrt(sigma / 3.0))
                                        )

                                    h[u] = (
                                        ks
                                        * hu0[j]
                                        * math.exp(sigma * stemp**2 / 4.0)
                                        / pow_three_quarters_positive(base)
                                    )
                            else:
                                h[u] = ht(sg * (x - sigma * sx**2 / 2))

                    else:
                        if x < -xm:
                            stemp = -abs(sx)

                            if cof < 2:
                                base = (
                                    ks * hu(-xm) / max(ht(-sg * -x1), 1e-300)
                                ) ** (4 / 3)
                            else:
                                base = (
                                    ks * hu(x1) / max(ht(-sg * xm), 1e-300)
                                ) ** (4 / 3)

                            base -= math.sqrt(sigma * math.pi / 3) * erfi(
                                stemp * math.sqrt(sigma / 3)
                            )
                            h[u] = (
                                ks
                                * hu0[j]
                                * math.exp(sigma * stemp**2 / 4)
                                / pow_three_quarters_positive(base)
                            )

                        else:
                            stemp = -strict_sqrt(
                                sx**2 - 2 * (x + xm) / sigma,
                                f"n={n}, j={j}, x={x}, accel_inlet",
                            )
                            base = (
                                ks * hu0[j] / max(ht(-sg * xm), 1e-300)
                            ) ** (4 / 3)
                            base -= math.sqrt(sigma * math.pi / 3) * erfi(
                                stemp * math.sqrt(sigma / 3)
                            )
                            h[u] = (
                                ks
                                * hu0[j]
                                * math.exp(sigma * stemp**2 / 4)
                                / pow_three_quarters_positive(base)
                            )

                    if not np.isfinite(h[u]) or h[u] == 0:
                        h[u] = p.hzero

                htemp = h.copy()
                ht = WaveInterpolator(wave_x, htemp)

                if np.isfinite(ht(sg * x1)):
                    hteg = ht(sg * x1) / max(ks, 1e-300)

            # ==============================================================
            # 5.5 Numerical cleanup and storage
            # ==============================================================
            invalid = ~np.isfinite(h)
            if np.any(invalid):
                branch_counts["nan_outputs"] += int(np.sum(invalid))
                h[invalid] = p.hzero

            huge_limit = 1e9 * max(float(np.nanmedian(hu0)), 1.0)
            huge = np.isfinite(h) & (h > huge_limit)
            if np.any(huge):
                branch_counts["nan_outputs"] += int(np.sum(huge))
                h[huge] = p.hzero

            ht = WaveInterpolator(wave_x, h)
            center_thickness[n] = ht(0)
            profiles[n] = h.copy()

        # ------------------------------------------------------------------
        # 6. Derived output values
        # ------------------------------------------------------------------
        self.derived = {
            **derived,
            "Nt": nt,
            "PH": ph,
            "rhoP": rho_p,
            "NH": nh,
            "NHlimit": nh_limit,
            "Sigma": sigma,
            "COF": cof,
            "Xm": xm,
            "wave_x_min": float(wave_x[0]),
            "wave_x_max": float(wave_x[-1]),
            "branch_counts": branch_counts,
        }

        return Results(
            dx=dx,
            hu0=hu0,
            temps=temps,
            velocity=velocity,
            dimensionless_velocity=sx_values,
            profiles=profiles,
            center_thickness=center_thickness,
            branch_counts=branch_counts,
        )
