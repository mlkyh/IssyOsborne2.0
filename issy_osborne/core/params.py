from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Params:
    """Parameters list.
    """

    # Mouvement
    u0: float = 100.0
    tau: float = 0.05
    deltat: float = 0.0025
    auto_timestep: bool = True
    ntau: int = 4
    freq: float = 10.0
    delta: float = 0.5
    frequency_mode: bool = True

    # Profil initial / contact
    auto_profile: bool = True
    np_points: int = 500
    rdist: float = 1.5
    rb: float = 12.7
    fn: float = 20.0
    ebille: float = 210.0
    eplan: float = 70.0
    nubille: float = 0.30
    nuplan: float = 0.17
    eta0: float = 0.83
    alpha: float = 20.0
    rstar: float = 20.0
    hersey_rstar: bool = False
    starv_on: bool = True
    hzero: float = 1e-12
    ctest: float = 1.0

    # Affichage/export
    hide_range: bool = False
    nmin: int = 0
    nmax: int = 4
