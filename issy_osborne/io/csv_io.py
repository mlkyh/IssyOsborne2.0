from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from issy_osborne.core.results import Profile, Results


def read_profile_file(path: str | Path) -> Profile:
    """Read the initial profile from CSV/TXT/DAT.

    Accepted formats: two columns X,h. h is in nm.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig", errors="replace")

    first = next((ln.strip() for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")), "")
    if ";" in first:
        delimiter = ";"
    elif "," in first:
        delimiter = ","
    elif "\t" in first:
        delimiter = "\t"
    else:
        delimiter = None

    def try_load(skip_header):
        return np.genfromtxt(path, delimiter=delimiter, comments="#", skip_header=skip_header, dtype=float, invalid_raise=False)

    arr = try_load(0)
    if arr.ndim == 0 or (arr.size and np.isnan(arr).all()):
        arr = try_load(1)
    if arr.ndim == 1:
        if arr.size < 2:
            arr = try_load(1)
        if arr.ndim == 1 and arr.size >= 2:
            arr = arr.reshape(1, -1)

    if arr.ndim != 2 or arr.shape[1] < 2:
        named = np.genfromtxt(path, delimiter=delimiter, comments="#", names=True, dtype=float, invalid_raise=False)
        names = named.dtype.names or ()
        if len(names) < 2:
            raise ValueError("The profile must contain two numerical columns: X et h(x,0) in nm.")
        x = np.asarray(named[names[0]], dtype=float)
        h = np.asarray(named[names[1]], dtype=float)
    else:
        x = np.asarray(arr[:, 0], dtype=float)
        h = np.asarray(arr[:, 1], dtype=float)

    mask = np.isfinite(x) & np.isfinite(h)
    x, h = x[mask], h[mask]
    if len(x) < 10:
        raise ValueError("The loaded profil must contain at list 10 data points.")

    order = np.argsort(x)
    return Profile(x=x[order], h=h[order], derived={"imported_profile": str(path)})


def export_results_csv(results: Results, directory: str | Path) -> None:
    """Export the central film-thickness history and all transient profiles as CSV files."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)

    with (d / "central_thickness.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s", "velocity_mm_s", "h_center_nm"])
        for t, u, h in zip(results.temps, results.velocity, results.center_thickness):
            writer.writerow([t, u, h])

    with (d / "profiles.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["profile_index", "x_over_a", "h_nm"])
        for i, prof in enumerate(results.profiles):
            for x, h in zip(results.dx, prof):
                writer.writerow([i, x, h])


def export_profile_csv(profile: Profile, path: str | Path) -> None:
    """Export the initial profile in CSV."""
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["X", "h_nm"])
        writer.writerows(zip(profile.x, profile.h))
