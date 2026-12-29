"""Bearing and gear kinematic fault-order calculations and catalog presets."""

from __future__ import annotations

import math

from rotordsp.types import BearingGeometry

__all__ = [
    "BEARING_CATALOG",
    "ER16K",
    "N205",
    "SKF_6203",
    "SKF_6205_2RS",
    "bearing_fault_orders",
    "gear_mesh_order",
]

# Verified presets matching major public rotating-machinery benchmark test rigs.

# uOttawa Time-Varying Speed Bearing Dataset (NSK ER16K)
ER16K = BearingGeometry(
    name="ER16K",
    n_balls=9,
    ball_diameter_mm=7.94,
    pitch_diameter_mm=38.52,
    contact_angle_deg=0.0,
)

# Case Western Reserve University (CWRU) Drive-End Bearing (SKF 6205-2RS JEM)
SKF_6205_2RS = BearingGeometry(
    name="SKF_6205_2RS",
    n_balls=9,
    ball_diameter_mm=7.94,
    pitch_diameter_mm=39.04,
    contact_angle_deg=0.0,
)

# Paderborn University (KAt) Modular Test Rig Bearing (6203 deep-groove ball bearing)
SKF_6203 = BearingGeometry(
    name="SKF_6203",
    n_balls=8,
    ball_diameter_mm=6.75,
    pitch_diameter_mm=28.55,
    contact_angle_deg=0.0,
)

# Standard N205 cylindrical roller bearing
N205 = BearingGeometry(
    name="N205",
    n_balls=13,
    ball_diameter_mm=7.5,
    pitch_diameter_mm=38.5,
    contact_angle_deg=0.0,
)

BEARING_CATALOG: dict[str, BearingGeometry] = {
    ER16K.name: ER16K,
    SKF_6205_2RS.name: SKF_6205_2RS,
    SKF_6203.name: SKF_6203,
    N205.name: N205,
}


def bearing_fault_orders(geom: BearingGeometry) -> dict[str, float]:
    """Compute theoretical bearing characteristic fault orders (cycles per shaft rev).

    Uses standard kinematic equations for a stationary outer race and rotating
    inner race:

    - ``ratio = (d / D) * cos(phi)``
    - ``FTF  = 0.5 * (1 - ratio)`` (Fundamental Train / Cage Frequency)
    - ``BPFO = 0.5 * N_b * (1 - ratio)`` (Ball Pass Frequency Outer race)
    - ``BPFI = 0.5 * N_b * (1 + ratio)`` (Ball Pass Frequency Inner race)
    - ``BSF  = (D / (2 * d)) * (1 - ratio**2)`` (Ball Spin Frequency; note that
      a single ball spall strikes both races per spin, producing impacts at ``2 * BSF``)

    Parameters
    ----------
    geom:
        Validated :class:`BearingGeometry`.

    Returns
    -------
    dict[str, float]
        Mapping with keys ``"FTF"``, ``"BPFO"``, ``"BPFI"``, and ``"BSF"``.
    """
    phi_rad = math.radians(geom.contact_angle_deg)
    d = geom.ball_diameter_mm
    D = geom.pitch_diameter_mm
    n_b = float(geom.n_balls)

    ratio = (d / D) * math.cos(phi_rad)
    ftf = 0.5 * (1.0 - ratio)
    bpfo = 0.5 * n_b * (1.0 - ratio)
    bpfi = 0.5 * n_b * (1.0 + ratio)
    bsf = (D / (2.0 * d)) * (1.0 - ratio * ratio)

    return {
        "FTF": ftf,
        "BPFO": bpfo,
        "BPFI": bpfi,
        "BSF": bsf,
    }


def gear_mesh_order(n_teeth: int) -> float:
    """Return the fundamental gear mesh order (GMF) relative to its shaft."""
    if isinstance(n_teeth, bool) or not isinstance(n_teeth, int) or n_teeth < 1:
        raise ValueError(f"n_teeth must be a positive integer, got {n_teeth!r}.")
    return float(n_teeth)
