from __future__ import annotations

import numpy as np
import matplotlib
from matplotlib.colors import LogNorm, Normalize


class PlotManager:
    """Matplotlib plotting functions independent of the graphical user interface."""

    # Colors used to distinguish the two kinematic phases.
    #
    # The phase index is defined from tau:
    #
    #   phase = floor(t / tau)
    #
    # phase = 0 : first deceleration
    # even phases after that : deceleration
    # odd phases : acceleration
    DECEL_COLOR = "tab:blue"
    ACCEL_COLOR = "tab:orange"

    @staticmethod
    def visible_slice(results, params):
        """Return the visible profile-index interval.

        If range hiding is disabled, the full time range is returned.
        If it is enabled, the visible range is computed from nmin/nmax in
        multiples of tau.
        """
        start, stop = 0, results.profiles.shape[0]

        if params.hide_range:
            start = max(0, int(params.nmin * params.tau / params.deltat))
            stop = min(
                results.profiles.shape[0],
                max(start + 1, int(params.nmax * params.tau / params.deltat)),
            )

        return start, stop

    @staticmethod
    def visible_time_mask(results, params):
        """Return a boolean mask for visible time-series points."""
        t = results.temps
        mask = np.ones_like(t, dtype=bool)

        if params.hide_range:
            start, stop = PlotManager.visible_slice(results, params)
            mask[:start] = False
            mask[stop:] = False

        return mask

    @staticmethod
    def phase_masks(t: np.ndarray, tau: float):
        """Return deceleration and acceleration masks for a time array.

        The motion is split into consecutive branches of duration tau.

        Branch convention
        -----------------
        phase = floor(t / tau)

        phase 0:
            first deceleration

        even phases:
            deceleration

        odd phases:
            acceleration
        """
        t = np.asarray(t, dtype=float)

        if tau <= 0:
            decel = np.ones_like(t, dtype=bool)
            accel = np.zeros_like(t, dtype=bool)
            return decel, accel

        phase = np.floor(t / tau).astype(int)

        accel = phase % 2 == 1
        decel = ~accel

        return decel, accel

    @staticmethod
    def plot_phase_points(ax, t, y, params, ylabel: str, title: str):
        """Plot a time series with phase-colored points.

        Deceleration and acceleration points are displayed with different
        colors. No line is drawn between points, so the phase change remains
        visually explicit.
        """
        t = np.asarray(t, dtype=float)
        y = np.asarray(y, dtype=float)

        finite = np.isfinite(t) & np.isfinite(y)
        decel, accel = PlotManager.phase_masks(t, params.tau)

        decel = decel & finite
        accel = accel & finite

        ax.scatter(
            t[decel],
            y[decel],
            s=12,
            color=PlotManager.DECEL_COLOR,
            label="Deceleration",
            alpha=0.9,
        )
        ax.scatter(
            t[accel],
            y[accel],
            s=12,
            color=PlotManager.ACCEL_COLOR,
            label="Acceleration",
            alpha=0.9,
        )

        # Mark phase boundaries with faint vertical lines.
        if params.tau > 0 and t.size > 0:
            t_min = float(np.nanmin(t[finite])) if np.any(finite) else 0.0
            t_max = float(np.nanmax(t[finite])) if np.any(finite) else 0.0

            first_phase = int(np.floor(t_min / params.tau))
            last_phase = int(np.ceil(t_max / params.tau))

            for k in range(first_phase + 1, last_phase + 1):
                ax.axvline(k * params.tau, lw=0.5, color="0.7", alpha=0.35)

        ax.set_xlabel("Time, t (s)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize=8, frameon=True)

    @staticmethod
    def plot_initial(ax, profile):
        """Plot the initial film-thickness profile."""
        ax.clear()
        ax.plot(profile.x, profile.h, lw=1.2)
        ax.set_title("Initial_Profile — h(x,0)")
        ax.set_xlabel("Relative distance, X = x/a")
        ax.set_ylabel("Profile h(x,0) (nm)")
        ax.grid(True, alpha=0.25)

    @staticmethod
    def plot_profiles(ax, results, params, dense=False):
        """Plot selected transient profiles h(x,t)."""
        ax.clear()

        profiles = results.profiles
        start, stop = PlotManager.visible_slice(results, params)
        count = max(1, stop - start)

        step = 1 if dense and count <= 250 else max(1, count // (180 if dense else 90))
        cmap = matplotlib.colormaps.get_cmap("rainbow")

        for i in range(start, stop, step):
            frac = 0 if count <= 1 else (i - start) / (count - 1)
            ax.plot(results.dx, profiles[i], lw=0.75, color=cmap(frac), alpha=0.9)

        ax.set_xlabel("Relative distance, X = x/a")
        ax.set_ylabel("Profiles, h(x,t) (nm)")
        ax.grid(True, alpha=0.25)
        ax.set_title("Profiles")

    @staticmethod
    def plot_center(ax, results, params):
        """Plot central film thickness with phase-colored points."""
        ax.clear()

        t = results.temps.copy()
        h = results.center_thickness.copy()

        mask = PlotManager.visible_time_mask(results, params)
        t, h = t[mask], h[mask]

        PlotManager.plot_phase_points(
            ax,
            t,
            h,
            params,
            ylabel="Central thickness, h(0,t) (nm)",
            title="Central_Thickness",
        )

    @staticmethod
    def plot_velocity(ax, results, params):
        """Plot velocity with phase-colored points."""
        ax.clear()

        t = results.temps.copy()
        u = results.velocity.copy()

        mask = PlotManager.visible_time_mask(results, params)
        t, u = t[mask], u[mask]

        PlotManager.plot_phase_points(
            ax,
            t,
            u,
            params,
            ylabel="Velocity, u(t) (mm/s)",
            title="Velocity",
        )

        ax.axhline(0, lw=0.8, color="0.2", alpha=0.8)

    @staticmethod
    def plot_waterfall(ax, fig, results, params, with_colorbar=True):
        """Plot the waterfall with a film-thickness colorbar.

        The waterfall is always enabled. The color scale is recomputed from the
        positive finite thickness values that are actually displayed.
        """
        ax.clear()

        start, stop = PlotManager.visible_slice(results, params)
        count = max(1, stop - start)
        step = max(1, count // 400)

        data = results.profiles[start:stop:step].T.astype(float, copy=True)
        data[~np.isfinite(data)] = np.nan
        data[data <= 0] = np.nan

        finite_positive = data[np.isfinite(data) & (data > 0)]

        if finite_positive.size == 0:
            ax.text(
                0.5,
                0.5,
                "No positive thickness to display",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_axis_off()
            return None

        raw_min = float(np.nanmin(finite_positive))
        raw_max = float(np.nanmax(finite_positive))
        vmin = float(np.nanpercentile(finite_positive, 1.0))
        vmax = float(np.nanpercentile(finite_positive, 99.0))

        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
            vmin, vmax = raw_min, raw_max

        if vmax <= vmin:
            center = vmax if vmax > 0 else 1.0
            vmin = max(center * 0.98, np.nextafter(0.0, 1.0))
            vmax = center * 1.02

        use_log = (vmin > 0) and (vmax / vmin >= 1.15)
        norm = (
            LogNorm(vmin=max(vmin, np.nextafter(0.0, 1.0)), vmax=vmax)
            if use_log
            else Normalize(vmin=vmin, vmax=vmax)
        )
        scale_label = "log" if use_log else "lin"

        im = ax.imshow(
            data,
            origin="lower",
            aspect="auto",
            cmap="rainbow",
            norm=norm,
            extent=[start, stop, results.dx[0], results.dx[-1]],
            interpolation="nearest",
        )

        ax.set_title(f"ImWaterF — Waterfall {scale_label} [{vmin:.3g}, {vmax:.3g}] nm")
        ax.set_xlabel("Profile number")
        ax.set_ylabel("Relative distance, X")

        if with_colorbar:
            cb = fig.colorbar(
                im,
                ax=ax,
                label=f"h (nm), {scale_label} scale",
                fraction=0.046,
                pad=0.04,
            )
            cb.ax.set_in_layout(False)

        return im
