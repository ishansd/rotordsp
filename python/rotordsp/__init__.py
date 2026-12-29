"""rotordsp — Physics-first variable-speed rotating machinery vibration diagnostics."""

from __future__ import annotations

from rotordsp._backend import Backend, has_rust_backend
from rotordsp.diagnose import diagnose_bearing
from rotordsp.envelope import squared_envelope_spectrum
from rotordsp.kinematics import (
    BEARING_CATALOG,
    ER16K,
    N205,
    SKF_6203,
    SKF_6205_2RS,
    bearing_fault_orders,
    gear_mesh_order,
)
from rotordsp.kurtogram import extract_kurtogram_band, fast_kurtogram
from rotordsp.order import computed_order_tracking
from rotordsp.speed import speed_from_encoder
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
from rotordsp.whitening import cepstrum_prewhiten, tsa_residual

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
    "cepstrum_prewhiten",
    "computed_order_tracking",
    "diagnose_bearing",
    "extract_kurtogram_band",
    "fast_kurtogram",
    "gear_mesh_order",
    "has_rust_backend",
    "speed_from_encoder",
    "squared_envelope_spectrum",
    "tsa_residual",
]
