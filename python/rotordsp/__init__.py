"""rotordsp — Physics-first variable-speed rotating machinery vibration diagnostics."""

from __future__ import annotations

from rotordsp._backend import Backend, has_rust_backend
from rotordsp.kinematics import (
    BEARING_CATALOG,
    ER16K,
    N205,
    SKF_6203,
    SKF_6205_2RS,
    bearing_fault_orders,
    gear_mesh_order,
)
from rotordsp.types import (
    BearingGeometry,
    EnvelopeSpectrum,
    FaultDiagnosisReport,
    FaultScore,
    KurtogramResult,
    OrderSignal,
    SpeedProfile,
    VibrationSignal,
    VoldKalmanResult,
)

__version__ = "0.1.0"

__all__ = [
    "BEARING_CATALOG",
    "ER16K",
    "N205",
    "SKF_6203",
    "SKF_6205_2RS",
    "Backend",
    "BearingGeometry",
    "EnvelopeSpectrum",
    "FaultDiagnosisReport",
    "FaultScore",
    "KurtogramResult",
    "OrderSignal",
    "SpeedProfile",
    "VibrationSignal",
    "VoldKalmanResult",
    "__version__",
    "bearing_fault_orders",
    "gear_mesh_order",
    "has_rust_backend",
]
