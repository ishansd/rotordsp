"""Canonical immutable, validated data models for rotordsp."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from rotordsp._backend import Backend

__all__ = [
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
]


def _as_contiguous_float64_1d(arr: Any, name: str, *, min_len: int = 1) -> NDArray[np.float64]:
    out = np.ascontiguousarray(arr, dtype=np.float64)
    if out.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {out.shape}.")
    if out.size < min_len:
        raise ValueError(f"{name} must have at least {min_len} samples, got {out.size}.")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain only finite values (no NaN or Inf).")
    return out


def _as_contiguous_complex128_1d(
    arr: Any, name: str, *, min_len: int = 1
) -> NDArray[np.complex128]:
    out = np.ascontiguousarray(arr, dtype=np.complex128)
    if out.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {out.shape}.")
    if out.size < min_len:
        raise ValueError(f"{name} must have at least {min_len} samples, got {out.size}.")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain only finite values (no NaN or Inf).")
    return out


def _validate_positive_finite(val: float, name: str) -> float:
    fval = float(val)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {val!r}.")
    return fval


def _validate_finite(val: float, name: str) -> float:
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}.")
    return fval


@dataclass(frozen=True, slots=True)
class VibrationSignal:
    """Time-domain uniformly sampled vibration waveform."""

    samples: NDArray[np.float64]
    fs: float
    unit: str = "g"

    def __post_init__(self) -> None:
        samples = _as_contiguous_float64_1d(self.samples, "samples", min_len=64)
        fs = _validate_positive_finite(self.fs, "fs")
        if not isinstance(self.unit, str) or not self.unit:
            raise ValueError("unit must be a non-empty string.")
        object.__setattr__(self, "samples", samples)
        object.__setattr__(self, "fs", fs)

    @property
    def n_samples(self) -> int:
        return int(self.samples.size)

    @property
    def duration_s(self) -> float:
        return float(self.samples.size) / self.fs

    @property
    def time_s(self) -> NDArray[np.float64]:
        return np.arange(self.samples.size, dtype=np.float64) / self.fs


@dataclass(frozen=True, slots=True)
class SpeedProfile:
    """Instantaneous shaft angular position and rotational speed profile."""

    time_s: NDArray[np.float64]
    theta_rad: NDArray[np.float64]
    rpm: NDArray[np.float64]
    method: Literal["encoder", "tacholess", "synthetic"]

    def __post_init__(self) -> None:
        time_s = _as_contiguous_float64_1d(self.time_s, "time_s", min_len=2)
        theta_rad = _as_contiguous_float64_1d(self.theta_rad, "theta_rad", min_len=2)
        rpm = _as_contiguous_float64_1d(self.rpm, "rpm", min_len=2)
        if not (time_s.size == theta_rad.size == rpm.size):
            raise ValueError(
                f"Length mismatch in SpeedProfile: time_s={time_s.size}, "
                f"theta_rad={theta_rad.size}, rpm={rpm.size}."
            )
        if np.any(np.diff(time_s) <= 0.0):
            raise ValueError("time_s must be strictly monotonically increasing.")
        if np.any(np.diff(theta_rad) < -1e-9):
            raise ValueError("theta_rad must be monotonically non-decreasing.")
        if np.any(rpm < 0.0):
            raise ValueError("rpm must be >= 0 everywhere.")
        if self.method not in ("encoder", "tacholess", "synthetic"):
            raise ValueError(
                f"Invalid SpeedProfile method {self.method!r}; "
                "expected 'encoder', 'tacholess', or 'synthetic'."
            )
        object.__setattr__(self, "time_s", time_s)
        object.__setattr__(self, "theta_rad", theta_rad)
        object.__setattr__(self, "rpm", rpm)


@dataclass(frozen=True, slots=True)
class OrderSignal:
    """Signal uniformly resampled in the shaft-angle domain."""

    samples: NDArray[np.float64]
    samples_per_rev: float
    n_revolutions: float
    theta_start_rad: float

    def __post_init__(self) -> None:
        samples = _as_contiguous_float64_1d(self.samples, "samples", min_len=1)
        spr = _validate_positive_finite(self.samples_per_rev, "samples_per_rev")
        n_rev = _validate_positive_finite(self.n_revolutions, "n_revolutions")
        theta0 = _validate_finite(self.theta_start_rad, "theta_start_rad")
        object.__setattr__(self, "samples", samples)
        object.__setattr__(self, "samples_per_rev", spr)
        object.__setattr__(self, "n_revolutions", n_rev)
        object.__setattr__(self, "theta_start_rad", theta0)


@dataclass(frozen=True, slots=True)
class BearingGeometry:
    """Rolling-element bearing kinematic geometry."""

    name: str
    n_balls: int
    ball_diameter_mm: float
    pitch_diameter_mm: float
    contact_angle_deg: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("name must be a non-empty string.")
        if isinstance(self.n_balls, bool) or not isinstance(self.n_balls, int) or self.n_balls < 3:
            raise ValueError(f"n_balls must be an integer >= 3, got {self.n_balls!r}.")
        d = _validate_positive_finite(self.ball_diameter_mm, "ball_diameter_mm")
        D = _validate_positive_finite(self.pitch_diameter_mm, "pitch_diameter_mm")
        if d >= D:
            raise ValueError(
                f"pitch_diameter_mm ({D}) must be strictly greater than ball_diameter_mm ({d})."
            )
        phi = _validate_finite(self.contact_angle_deg, "contact_angle_deg")
        if not (0.0 <= phi < 90.0):
            raise ValueError(f"contact_angle_deg must be in [0, 90), got {phi}.")
        object.__setattr__(self, "ball_diameter_mm", d)
        object.__setattr__(self, "pitch_diameter_mm", D)
        object.__setattr__(self, "contact_angle_deg", phi)


@dataclass(frozen=True, slots=True)
class KurtogramResult:
    """Output of the Antoni 1/3-binary Fast Kurtogram."""

    kurtosis_map: NDArray[np.float64]
    levels: NDArray[np.float64]
    best_level: float
    best_center_freq: float
    best_bandwidth: float
    max_kurtosis: float
    filtered_analytic: NDArray[np.complex128]
    node_analytic: NDArray[np.complex128]

    def __post_init__(self) -> None:
        kmap = np.ascontiguousarray(self.kurtosis_map, dtype=np.float64)
        if kmap.ndim != 2 or kmap.shape[0] < 1 or kmap.shape[1] < 1:
            raise ValueError(f"kurtosis_map must be a non-empty 2D array, got shape {kmap.shape}.")
        if np.any(np.isinf(kmap)):
            raise ValueError("kurtosis_map must not contain Inf values (NaN padding is allowed).")
        levels = _as_contiguous_float64_1d(self.levels, "levels", min_len=1)
        if levels.size != kmap.shape[0]:
            raise ValueError(
                f"levels length ({levels.size}) must match kurtosis_map rows ({kmap.shape[0]})."
            )
        best_level = _validate_finite(self.best_level, "best_level")
        best_cf = _validate_finite(self.best_center_freq, "best_center_freq")
        if best_cf < 0.0:
            raise ValueError(f"best_center_freq must be >= 0, got {best_cf}.")
        best_bw = _validate_positive_finite(self.best_bandwidth, "best_bandwidth")
        max_k = _validate_finite(self.max_kurtosis, "max_kurtosis")
        filtered = _as_contiguous_complex128_1d(
            self.filtered_analytic, "filtered_analytic", min_len=1
        )
        node = _as_contiguous_complex128_1d(self.node_analytic, "node_analytic", min_len=1)
        object.__setattr__(self, "kurtosis_map", kmap)
        object.__setattr__(self, "levels", levels)
        object.__setattr__(self, "best_level", best_level)
        object.__setattr__(self, "best_center_freq", best_cf)
        object.__setattr__(self, "best_bandwidth", best_bw)
        object.__setattr__(self, "max_kurtosis", max_k)
        object.__setattr__(self, "filtered_analytic", filtered)
        object.__setattr__(self, "node_analytic", node)


@dataclass(frozen=True, slots=True)
class VoldKalmanResult:
    """Output of the 2nd-generation multi-order Vold-Kalman Filter."""

    orders: tuple[float, ...]
    complex_envelopes: NDArray[np.complex128]
    reconstructed: NDArray[np.float64]
    residual: NDArray[np.float64]

    def __post_init__(self) -> None:
        orders = tuple(_validate_finite(o, "order") for o in self.orders)
        if len(orders) == 0:
            raise ValueError("orders must be non-empty.")
        env = np.ascontiguousarray(self.complex_envelopes, dtype=np.complex128)
        rec = np.ascontiguousarray(self.reconstructed, dtype=np.float64)
        res = _as_contiguous_float64_1d(self.residual, "residual", min_len=1)
        if env.ndim != 2 or env.shape != (len(orders), res.size):
            raise ValueError(
                f"complex_envelopes shape must be {(len(orders), res.size)}, got {env.shape}."
            )
        if rec.ndim != 2 or rec.shape != (len(orders), res.size):
            raise ValueError(
                f"reconstructed shape must be {(len(orders), res.size)}, got {rec.shape}."
            )
        if not np.all(np.isfinite(env)):
            raise ValueError("complex_envelopes must contain only finite values.")
        if not np.all(np.isfinite(rec)):
            raise ValueError("reconstructed must contain only finite values.")
        object.__setattr__(self, "orders", orders)
        object.__setattr__(self, "complex_envelopes", env)
        object.__setattr__(self, "reconstructed", rec)
        object.__setattr__(self, "residual", res)


@dataclass(frozen=True, slots=True)
class EnvelopeSpectrum:
    """Squared-envelope spectrum in either order or frequency domain."""

    axis: NDArray[np.float64]
    amplitude: NDArray[np.float64]
    domain: Literal["order", "frequency"]

    def __post_init__(self) -> None:
        axis = _as_contiguous_float64_1d(self.axis, "axis", min_len=1)
        amp = _as_contiguous_float64_1d(self.amplitude, "amplitude", min_len=1)
        if axis.size != amp.size:
            raise ValueError(f"axis ({axis.size}) and amplitude ({amp.size}) length mismatch.")
        if axis.size > 1 and np.any(np.diff(axis) < 0.0):
            raise ValueError("axis must be monotonically non-decreasing.")
        if np.any(amp < 0.0):
            raise ValueError("amplitude must be >= 0 everywhere.")
        if self.domain not in ("order", "frequency"):
            raise ValueError(f"Invalid domain {self.domain!r}; expected 'order' or 'frequency'.")
        object.__setattr__(self, "axis", axis)
        object.__setattr__(self, "amplitude", amp)


@dataclass(frozen=True, slots=True)
class FaultScore:
    """Kinematic comb-SNR score for a single bearing fault mode."""

    fault_type: Literal["BPFO", "BPFI", "BSF", "FTF"]
    theoretical_order: float
    detected_order: float
    snr_db: float
    sideband_snr_db: float
    harmonic_hits: int
    is_detected: bool

    def __post_init__(self) -> None:
        if self.fault_type not in ("BPFO", "BPFI", "BSF", "FTF"):
            raise ValueError(f"Invalid fault_type {self.fault_type!r}.")
        object.__setattr__(
            self,
            "theoretical_order",
            _validate_positive_finite(self.theoretical_order, "theoretical_order"),
        )
        object.__setattr__(
            self, "detected_order", _validate_finite(self.detected_order, "detected_order")
        )
        object.__setattr__(self, "snr_db", _validate_finite(self.snr_db, "snr_db"))
        object.__setattr__(
            self, "sideband_snr_db", _validate_finite(self.sideband_snr_db, "sideband_snr_db")
        )
        if self.harmonic_hits < 0:
            raise ValueError(f"harmonic_hits must be >= 0, got {self.harmonic_hits}.")
        object.__setattr__(self, "is_detected", bool(self.is_detected))

    def to_dict(self) -> dict[str, Any]:
        return {
            "fault_type": self.fault_type,
            "theoretical_order": self.theoretical_order,
            "detected_order": self.detected_order,
            "snr_db": self.snr_db,
            "sideband_snr_db": self.sideband_snr_db,
            "harmonic_hits": self.harmonic_hits,
            "is_detected": self.is_detected,
        }


@dataclass(frozen=True, slots=True)
class FaultDiagnosisReport:
    """End-to-end deterministic bearing diagnosis report."""

    predicted_state: Literal["healthy", "BPFO", "BPFI", "BSF", "FTF", "combined"]
    scores: dict[str, FaultScore]
    kurtogram_center: float
    kurtogram_bw: float
    max_kurtosis: float
    mean_rpm: float
    rpm_range: tuple[float, float]

    def __post_init__(self) -> None:
        valid_states = ("healthy", "BPFO", "BPFI", "BSF", "FTF", "combined")
        if self.predicted_state not in valid_states:
            raise ValueError(f"Invalid predicted_state {self.predicted_state!r}.")
        object.__setattr__(
            self, "kurtogram_center", _validate_finite(self.kurtogram_center, "kurtogram_center")
        )
        object.__setattr__(
            self, "kurtogram_bw", _validate_positive_finite(self.kurtogram_bw, "kurtogram_bw")
        )
        object.__setattr__(
            self, "max_kurtosis", _validate_finite(self.max_kurtosis, "max_kurtosis")
        )
        object.__setattr__(self, "mean_rpm", _validate_finite(self.mean_rpm, "mean_rpm"))
        lo = _validate_finite(self.rpm_range[0], "rpm_range[0]")
        hi = _validate_finite(self.rpm_range[1], "rpm_range[1]")
        if lo < 0.0 or hi < lo:
            raise ValueError(f"Invalid rpm_range {(lo, hi)}; expected 0 <= lo <= hi.")
        object.__setattr__(self, "rpm_range", (lo, hi))

    def to_dict(self) -> dict[str, Any]:
        """Serialize report into a plain JSON-compatible dictionary."""
        return {
            "predicted_state": self.predicted_state,
            "scores": {k: v.to_dict() for k, v in self.scores.items()},
            "kurtogram_center": self.kurtogram_center,
            "kurtogram_bw": self.kurtogram_bw,
            "max_kurtosis": self.max_kurtosis,
            "mean_rpm": self.mean_rpm,
            "rpm_range": [self.rpm_range[0], self.rpm_range[1]],
        }
